// Minimal PNG/JPEG I/O for the CLI: (1, H, W, 3) float32 in [0, 1] <-> image files.

import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers

public enum GIMMImageIO {
    public static func load(_ url: URL) throws -> MLXArray {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw NSError(domain: "GIMM", code: 1, userInfo: [NSLocalizedDescriptionKey: "cannot read \(url.path)"])
        }
        let W = img.width, H = img.height
        var rgba = [UInt8](repeating: 0, count: W * H * 4)
        let ctx = CGContext(data: &rgba, width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: W, height: H))
        let a = MLXArray(rgba, [1, H, W, 4])[.ellipsis, 0 ..< 3]
        return a.asType(.float32) / 255
    }

    public static func save(_ x: MLXArray, to url: URL) throws {
        let H = x.dim(1), W = x.dim(2)
        let u8 = (clip(x[0], min: 0, max: 1) * 255).round().asType(.uint8)
        let rgba = concatenated([u8, MLXArray.full([H, W, 1], values: MLXArray(UInt8(255)))], axis: -1)
        var bytes = rgba.asArray(UInt8.self)
        let ctx = CGContext(data: &bytes, width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        let img = ctx.makeImage()!
        let type = url.pathExtension.lowercased() == "png" ? UTType.png : UTType.jpeg
        guard let dst = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil) else {
            throw NSError(domain: "GIMM", code: 2, userInfo: [NSLocalizedDescriptionKey: "cannot write \(url.path)"])
        }
        CGImageDestinationAddImage(dst, img, nil)
        CGImageDestinationFinalize(dst)
    }
}
