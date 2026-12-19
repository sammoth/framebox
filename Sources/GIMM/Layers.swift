// Shared layer helpers.

import MLX
import MLXNN

/// Applies an array of layers in order, like a PyTorch nn.Sequential (keys "name.<i>").
/// Elements may themselves be arrays (nested Sequentials, e.g. convrelu).
func runSeq(_ layers: [Any], _ x: MLXArray) -> MLXArray {
    var h = x
    for l in layers {
        if let u = l as? UnaryLayer { h = u(h) } else if let a = l as? [Any] { h = runSeq(a, h) }
        else { fatalError("runSeq: unsupported layer \(type(of: l))") }
    }
    return h
}

/// A parameter-free layer wrapping a function (keeps Sequential indices aligned).
final class Fn: Module, UnaryLayer {
    let f: (MLXArray) -> MLXArray
    init(_ f: @escaping (MLXArray) -> MLXArray) { self.f = f }
    func callAsFunction(_ x: MLXArray) -> MLXArray { f(x) }
}

func lrelu(_ x: MLXArray) -> MLXArray { leakyRelu(x, negativeSlope: 0.1) }

/// conv2d with stored weight (Cout, kh, kw, Cin). Optionally zero-padded channels:
/// `cin`/`cout` are the real counts, the weight may be larger (see WeightPrep.padTable).
/// Input channels are zero-padded up to the weight's and extra outputs are sliced off.
final class Conv: Module, UnaryLayer {
    let weight: MLXArray
    let bias: MLXArray?
    let stride: IntOrPair, padding: IntOrPair, groups: Int
    let cin: Int, cout: Int

    init(_ cin: Int, _ cout: Int, _ k: IntOrPair, stride: IntOrPair = 1, padding: IntOrPair = 0,
         groups: Int = 1, bias: Bool = true, cinTo: Int? = nil, coutTo: Int? = nil) {
        self.cin = cin; self.cout = cout
        let ci = cinTo ?? cin, co = coutTo ?? cout
        self.weight = MLXArray.zeros([co, k.first, k.second, ci / groups])
        self.bias = bias ? MLXArray.zeros([co]) : nil
        self.stride = stride; self.padding = padding; self.groups = groups
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        let ci = weight.dim(3) * groups
        if ci > x.dim(3) { h = padded(h, widths: [0, 0, 0, [0, ci - x.dim(3)]]) }
        var y = conv2d(h, weight, stride: stride, padding: padding, groups: groups)
        if let b = bias { y = y + b }
        return weight.dim(0) > cout ? y[.ellipsis, 0 ..< cout] : y
    }
}

/// Conv2d(k=3, padding=1, padding_mode="reflect").
final class ReflectConv: Module, UnaryLayer {
    let weight: MLXArray
    let bias: MLXArray
    init(_ cin: Int, _ cout: Int) {
        weight = MLXArray.zeros([cout, 3, 3, cin]); bias = MLXArray.zeros([cout])
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { conv2d(Ops.reflectPad1(x), weight) + bias }
}

/// PyTorch convrelu: nn.Sequential(Conv2d, PReLU) -> keys "<i>.0", "<i>.1".
func convrelu(_ cin: Int, _ cout: Int, k: Int = 3, s: Int = 1, p: Int = 1,
              cinTo: Int? = nil, coutTo: Int? = nil) -> [Module] {
    [Conv(cin, cout, IntOrPair(k), stride: IntOrPair(s), padding: IntOrPair(p), cinTo: cinTo, coutTo: coutTo),
     PReLU(count: cout)]
}

extension IntOrPair {
    init(_ v: Int) { self.init(integerLiteral: v) }
}
