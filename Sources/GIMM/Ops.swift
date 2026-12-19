// Low-level ops for GIMM-VFI, matching PyTorch semantics exactly (see gimm_mlx/ops.py).
// All image-like tensors are NHWC; pixel coordinates / flows are (x, y) in the last axis.

import Foundation
import MLX
import MLXNN

enum Ops {

    // MARK: resize

    /// PyTorch bilinear (align_corners=False) source indices for each output index.
    /// `scale` is input/output as PyTorch uses it (1/scale_factor, or in/out for a size).
    static func srcIndex(outSize: Int, inSize: Int, scale: Double) -> (MLXArray, MLXArray, MLXArray) {
        var i0 = [Int32](), i1 = [Int32](), lam = [Float]()
        i0.reserveCapacity(outSize); i1.reserveCapacity(outSize); lam.reserveCapacity(outSize)
        for d in 0 ..< outSize {
            let s = max((Double(d) + 0.5) * scale - 0.5, 0)
            let a = min(Int(s.rounded(.down)), inSize - 1)
            i0.append(Int32(a))
            i1.append(Int32(min(a + 1, inSize - 1)))
            lam.append(Float(s - Double(a)))
        }
        return (MLXArray(i0), MLXArray(i1), MLXArray(lam))
    }

    /// F.interpolate(x, mode: bilinear, align_corners: false) on NHWC input.
    static func resize(_ x: MLXArray, scale: Double) -> MLXArray {
        let H = x.dim(1), W = x.dim(2)
        let oh = Int((Double(H) * scale).rounded(.down)), ow = Int((Double(W) * scale).rounded(.down))
        if oh == H && ow == W && scale == 1.0 { return x }
        return resizeImpl(x, oh: oh, ow: ow, sh: 1.0 / scale, sw: 1.0 / scale)
    }

    static func resize(_ x: MLXArray, size: (Int, Int)) -> MLXArray {
        let H = x.dim(1), W = x.dim(2)
        if size.0 == H && size.1 == W { return x }
        return resizeImpl(x, oh: size.0, ow: size.1, sh: Double(H) / Double(size.0), sw: Double(W) / Double(size.1))
    }

    private static func resizeImpl(_ x: MLXArray, oh: Int, ow: Int, sh: Double, sw: Double) -> MLXArray {
        let (y0, y1, ly) = srcIndex(outSize: oh, inSize: x.dim(1), scale: sh)
        let (x0, x1, lx) = srcIndex(outSize: ow, inSize: x.dim(2), scale: sw)
        let lyb = ly.reshaped([1, oh, 1, 1]), lxb = lx.reshaped([1, 1, ow, 1])
        let rows = take(x, y0, axis: 1) * (1 - lyb) + take(x, y1, axis: 1) * lyb
        return take(rows, x0, axis: 2) * (1 - lxb) + take(rows, x1, axis: 2) * lxb
    }

    // MARK: grids, padding, shuffles

    /// (N, H, W, 2) pixel grid with (x, y) channels.
    static func coordsGrid(_ N: Int, _ H: Int, _ W: Int) -> MLXArray {
        let ys = MLXArray(0 ..< H).asType(.float32), xs = MLXArray(0 ..< W).asType(.float32)
        let g = meshGrid([ys, xs], indexing: .ij)
        let grid = stacked([g[1], g[0]], axis: -1).expandedDimensions(axis: 0)
        return broadcast(grid, to: [N, H, W, 2])
    }

    /// nn.PixelShuffle(r) on NHWC with PyTorch's channel order.
    static func pixelShuffle(_ x: MLXArray, _ r: Int) -> MLXArray {
        let N = x.dim(0), H = x.dim(1), W = x.dim(2), c = x.dim(3) / (r * r)
        return x.reshaped([N, H, W, c, r, r]).transposed(0, 1, 4, 2, 5, 3).reshaped([N, H * r, W * r, c])
    }

    /// Reflect padding by one pixel (PyTorch padding_mode="reflect", pad 1).
    static func reflectPad1(_ x: MLXArray) -> MLXArray {
        let H = x.dim(1), W = x.dim(2)
        let rows = concatenated([x[0..., 1 ..< 2], x, x[0..., (H - 2) ..< (H - 1)]], axis: 1)
        return concatenated([rows[0..., 0..., 1 ..< 2], rows, rows[0..., 0..., (W - 2) ..< (W - 1)]], axis: 2)
    }

    /// F.avg_pool2d(x, 2, stride: 2) on NHWC (floors odd sizes).
    static func avgPool2(_ x: MLXArray) -> MLXArray {
        let N = x.dim(0), H2 = x.dim(1) / 2, W2 = x.dim(2) / 2, C = x.dim(3)
        return x[0..., 0 ..< (H2 * 2), 0 ..< (W2 * 2)].reshaped([N, H2, 2, W2, 2, C]).mean(axes: [2, 4])
    }

    /// FlowFormer/RAFT convex 8x upsampling. flow (N,H,W,2), mask (N,H,W,576) -> (N,8H,8W,2).
    static func convexUpsample8(_ flow: MLXArray, _ mask: MLXArray) -> MLXArray {
        let N = flow.dim(0), H = flow.dim(1), W = flow.dim(2)
        let m = softmax(mask.reshaped([N, H, W, 9, 8, 8]), axis: 3)
        let f = padded(8 * flow, widths: [0, 1, 1, 0])
        var nb = [MLXArray]()
        for i in 0 ..< 3 { for j in 0 ..< 3 { nb.append(f[0..., i ..< (i + H), j ..< (j + W)]) } }
        let n = stacked(nb, axis: 3)                                             // (N,H,W,9,2)
        let up = (m.expandedDimensions(axis: -1) * n[0..., 0..., 0..., 0..., .newAxis, .newAxis, 0...]).sum(axis: 3)
        return up.transposed(0, 1, 3, 2, 4, 5).reshaped([N, 8 * H, 8 * W, 2])
    }

    /// FlowFormer LinearPositionEmbeddingSine (uses 3.14, not pi). xy (..., 2) as (x, y).
    static func linearPosEmbed(_ xy: MLXArray, dim: Int) -> MLXArray {
        let freq = MLXArray(0 ..< (dim / 4)).asType(.float32) * Float(3.14 / 200.0)
        let x = xy[.ellipsis, 0 ..< 1] * freq, y = xy[.ellipsis, 1 ..< 2] * freq
        return concatenated([sin(x), cos(x), sin(y), cos(y)], axis: -1)
    }

    // MARK: splatting

    /// Forward bilinear splatting (sum). x (N,H,W,C), flow (N,H,W,2) -> (N,H,W,C).
    static func splat(_ x: MLXArray, _ flow: MLXArray) -> MLXArray {
        let N = x.dim(0), H = x.dim(1), W = x.dim(2), C = x.dim(3)
        let g = coordsGrid(N, H, W) + flow
        let fx = g[.ellipsis, 0].reshaped([-1]), fy = g[.ellipsis, 1].reshaped([-1])
        let x0f = floor(fx), y0f = floor(fy)
        let batch = repeated(MLXArray(0 ..< N).asType(.int32), count: H * W)
        let src = x.reshaped([-1, C])
        var out = MLXArray.zeros([N * H * W, C], dtype: x.dtype)
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let xi = x0f + Float(dx), yi = y0f + Float(dy)
            var w = (1 - abs(fx - xi)) * (1 - abs(fy - yi))
            let valid = (xi .>= 0) .&& (xi .< Float(W)) .&& (yi .>= 0) .&& (yi .< Float(H))
            w = which(valid, w, MLXArray(Float(0)))
            let idx = batch * Int32(H * W)
                + clip(yi, min: 0, max: Float(H - 1)).asType(.int32) * Int32(W)
                + clip(xi, min: 0, max: Float(W - 1)).asType(.int32)
            out = out.at[idx].add(src * w.expandedDimensions(axis: 1))
        }
        return out.reshaped([N, H, W, C])
    }

    /// GIMM softsplat(strMode: "linear-zeroeps").
    static func softsplatLinearZeroEps(_ x: MLXArray, _ flow: MLXArray, _ metric: MLXArray) -> MLXArray {
        let out = splat(concatenated([x * metric, metric], axis: -1), flow)
        let C = out.dim(3)
        var norm = out[.ellipsis, (C - 1) ..< C]
        norm = which(norm .== 0, MLXArray(Float(1)), norm)
        return out[.ellipsis, 0 ..< (C - 1)] / norm
    }
}
