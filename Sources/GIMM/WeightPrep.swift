// Derived from GIMM-VFI (https://github.com/GSeanCDAT/GIMM-VFI): S-Lab License 1.0, non-commercial use only.
// See LICENSES/GIMM-VFI-S-Lab-1.0.txt. (The rest of Framebox is MIT; see LICENSE.)

// Transforms the converted weights (PyTorch key names, from gimm_mlx/convert.py) into the
// shapes the Swift modules are declared with: zero-padded channels for layers where MLX's
// convolution is much faster at a rounder channel count, and the decoder GRU's z/r gate
// convolutions concatenated into one. Mathematically identical (see gimm_mlx/fast.py).

import MLX

enum WeightPrep {
    /// module path -> (input channels to pad to, output channels to pad to)
    static let padTable: [String: (Int?, Int?)] = [
        "amt_final_decoder.convblock.0.0": (288, nil),
        "amt_comb_block.0": (16, 32),
        "amt_comb_block.2": (32, nil),
        "amt_init_decoder.convblock.4": (nil, 160),
        "amt_update4_low.convc1": (656, nil),
        "amt_update4_high.convc1": (656, nil),
        "amt_update4_low.conv": (nil, 192),
        "amt_update4_high.conv": (nil, 192),
        "flow_estimator.memory_decoder.update_block.encoder.convc1": (160, nil),   // F only
        "flow_estimator.memory_decoder.update_block.encoder.conv": (nil, 128),     // F only
        "flow_estimator.update_block.encoder.conv": (nil, 128),                    // R only
    ]

    static func prepare(_ raw: [String: MLXArray]) -> [String: MLXArray] {
        var w = raw
        for (path, (cinTo, coutTo)) in padTable {
            guard let weight = w[path + ".weight"] else {
                if path.hasPrefix("flow_estimator.") { continue }   // the other variant's flow network
                fatalError("missing \(path).weight")
            }
            let cout = weight.dim(0), cin = weight.dim(3)
            w[path + ".weight"] = padded(weight, widths: [[0, (coutTo ?? cout) - cout], 0, 0, [0, (cinTo ?? cin) - cin]])
            if let b = w[path + ".bias"] { w[path + ".bias"] = padded(b, widths: [[0, (coutTo ?? cout) - cout]]) }
        }
        let gru = w["flow_estimator.fnet.conv1.weight"] != nil
            ? "flow_estimator.update_block.gru." : "flow_estimator.memory_decoder.update_block.gru."
        for k in ["1", "2"] {
            for p in ["weight", "bias"] {
                let z = w.removeValue(forKey: "\(gru)convz\(k).\(p)")!, r = w.removeValue(forKey: "\(gru)convr\(k).\(p)")!
                w["\(gru)convzr\(k).\(p)"] = concatenated([z, r], axis: 0)
            }
        }
        return w
    }
}
