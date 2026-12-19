// AVAssetWriter output: 10-bit HEVC (VideoToolbox) with the source's colour tags and pixel
// aspect, plus pass-through audio interleaved as video is written.

import AVFoundation
import CoreVideo
import Foundation
import MLX
import VideoToolbox

final class VideoWriter {
    let width: Int, height: Int
    private let writer: AVAssetWriter
    private let videoInput: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let matrix: ColorMatrix, fullRange: Bool
    private var audioInput: AVAssetWriterInput?
    private var audioReader: AVAssetReader?, audioOutput: AVAssetReaderTrackOutput?
    private var pendingAudio: CMSampleBuffer?
    private var audioDone = true
    private let timescale: CMTimeScale = 90000
    private var waits = 0

    /// How often a fragment (with its own index) is written: a file cut off by a crash or the app being
    /// killed still plays up to its last fragment, losing at most this much from the end.
    static let fragmentInterval = 2.0

    /// width/height must be even (4:2:0). replaceExisting: delete a file already at `url` (else refuse).
    init(url: URL, width: Int, height: Int, info: MediaInfo, quality: Double, frameRate: Double, audioFile: URL?,
         replaceExisting: Bool = false) throws {
        self.width = width; self.height = height
        matrix = info.matrix; fullRange = info.fullRange
        if FileManager.default.fileExists(atPath: url.path) {
            guard replaceExisting else { throw RenderError.writer("“\(url.lastPathComponent)” already exists") }
            try FileManager.default.removeItem(at: url)
        }
        let type: AVFileType = url.pathExtension.lowercased() == "mp4" ? .mp4 : .mov
        writer = try AVAssetWriter(outputURL: url, fileType: type)
        // Fragmented while writing (a header up front, then an index every few seconds) rather than one
        // index written at the end: finishWriting turns it into an ordinary movie, but if writing never
        // finishes the file is still playable. (A "faststart" moov can't do this: it is only written at the end.)
        writer.movieFragmentInterval = CMTime(seconds: Self.fragmentInterval, preferredTimescale: 600)

        var settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoQualityKey: quality,
                AVVideoProfileLevelKey: kVTProfileLevel_HEVC_Main10_AutoLevel as String,
                AVVideoExpectedSourceFrameRateKey: frameRate,
            ] as [String: Any],
            AVVideoColorPropertiesKey: VideoWriter.colorProperties(info),
        ]
        if info.sampleAspect != (1, 1) {
            settings[AVVideoPixelAspectRatioKey] = [AVVideoPixelAspectRatioHorizontalSpacingKey: info.sampleAspect.0,
                                                    AVVideoPixelAspectRatioVerticalSpacingKey: info.sampleAspect.1]
        }
        videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        videoInput.expectsMediaDataInRealTime = false
        let pixFmt = fullRange ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: videoInput, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: pixFmt,
            kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height,
        ])
        writer.add(videoInput)

        if let audioFile {
            let asset = AVURLAsset(url: audioFile)
            if let track = asset.tracks(withMediaType: .audio).first,
               let fmt = track.formatDescriptions.first {
                let reader = try AVAssetReader(asset: asset)
                let out = AVAssetReaderTrackOutput(track: track, outputSettings: nil)   // compressed pass-through
                reader.add(out)
                let ai = AVAssetWriterInput(mediaType: .audio, outputSettings: nil, sourceFormatHint: (fmt as! CMFormatDescription))
                ai.expectsMediaDataInRealTime = false
                writer.add(ai)
                audioInput = ai; audioReader = reader; audioOutput = out; audioDone = false
            }
        }
        guard writer.startWriting() else { throw RenderError.writer(writer.error?.localizedDescription ?? "cannot start") }
        audioReader?.startReading()
        writer.startSession(atSourceTime: .zero)
    }

    static func colorProperties(_ info: MediaInfo) -> [String: String] {
        let primaries: String = switch info.colorPrimaries {
        case "bt2020": AVVideoColorPrimaries_ITU_R_2020
        case "smpte170m": AVVideoColorPrimaries_SMPTE_C
        case "bt470bg": AVVideoColorPrimaries_EBU_3213
        case "smpte432": AVVideoColorPrimaries_P3_D65
        default: info.matrix == .bt2020 ? AVVideoColorPrimaries_ITU_R_2020
            : info.matrix == .bt601 ? AVVideoColorPrimaries_SMPTE_C : AVVideoColorPrimaries_ITU_R_709_2
        }
        let transfer: String = switch info.colorTransfer {
        case "smpte2084": AVVideoTransferFunction_SMPTE_ST_2084_PQ
        case "arib-std-b67": AVVideoTransferFunction_ITU_R_2100_HLG
        case "linear": AVVideoTransferFunction_Linear
        default: AVVideoTransferFunction_ITU_R_709_2
        }
        let matrix: String = switch info.matrix {
        case .bt601: AVVideoYCbCrMatrix_ITU_R_601_4
        case .bt709: AVVideoYCbCrMatrix_ITU_R_709_2
        case .bt2020: AVVideoYCbCrMatrix_ITU_R_2020
        }
        return [AVVideoColorPrimariesKey: primaries, AVVideoTransferFunctionKey: transfer, AVVideoYCbCrMatrixKey: matrix]
    }

    /// RGB (1,H,W,3) in [0,1] -> 10-bit Y and interleaved CbCr planes (values in the top 10 bits).
    func yuvPlanes(_ rgb: MLXArray) -> (MLXArray, MLXArray) {
        let kr = matrix.kr, kb = matrix.kb, kg = 1 - kr - kb
        let r = rgb[0, 0..., 0..., 0], g = rgb[0, 0..., 0..., 1], b = rgb[0, 0..., 0..., 2]
        let y = kr * r + kg * g + kb * b
        let cb = (b - y) / (2 * (1 - kb)), cr = (r - y) / (2 * (1 - kr))
        func sub(_ c: MLXArray) -> MLXArray { c.reshaped([height / 2, 2, width / 2, 2]).mean(axes: [1, 3]) }
        let (ys, yo, cs, co): (Float, Float, Float, Float) = fullRange ? (1023, 0, 1023, 512) : (876, 64, 896, 512)
        func q(_ v: MLXArray) -> MLXArray { (clip(v.round(), min: 0, max: 1023).asType(.uint16)) * UInt16(64) }
        let yq = q(y * ys + yo)
        let uv = q(stacked([sub(cb), sub(cr)], axis: -1) * cs + co)
        return (yq, uv)
    }

    private var audioQueue = [CMSampleBuffer]()

    /// Next audio packet: pass-through buffers can hold many packets (even the whole track), so
    /// split them into single-packet buffers for fine-grained interleaving and trimming.
    private func nextAudioPacket(_ out: AVAssetReaderTrackOutput) -> CMSampleBuffer? {
        if audioQueue.isEmpty, let sb = out.copyNextSampleBuffer() {
            let n = CMSampleBufferGetNumSamples(sb)
            if n > 1 {
                for i in 0 ..< n {
                    var one: CMSampleBuffer?
                    if CMSampleBufferCopySampleBufferForRange(allocator: nil, sampleBuffer: sb,
                                                              sampleRange: CFRange(location: i, length: 1),
                                                              sampleBufferOut: &one) == noErr, let one {
                        audioQueue.append(one)
                    }
                }
            } else {
                audioQueue.append(sb)
            }
        }
        return audioQueue.isEmpty ? nil : audioQueue.removeFirst()
    }

    private func appendAudio(upTo t: CMTime, maxBuffers: Int = .max) {
        guard let ai = audioInput, let out = audioOutput, !audioDone else { return }
        var appended = 0
        while appended < maxBuffers {
            if pendingAudio == nil { pendingAudio = nextAudioPacket(out) }
            guard let sb = pendingAudio else { audioDone = true; ai.markAsFinished(); return }
            // pass-through readers can emit marker buffers with no timestamp: skip empty ones and
            // append the rest immediately rather than comparing an invalid time (which never passes)
            let pts = CMSampleBufferGetPresentationTimeStamp(sb)
            if !pts.isValid && CMSampleBufferGetNumSamples(sb) == 0 { pendingAudio = nil; continue }
            if pts.isValid && CMTimeCompare(pts, t) > 0 { return }
            if !ai.isReadyForMoreMediaData { return }
            ai.append(sb)
            pendingAudio = nil
            appended += 1
        }
    }

    func append(_ rgb: MLXArray, time: Double) throws {
        let (yq, uv) = yuvPlanes(rgb)
        eval(yq, uv)
        let pts = CMTime(seconds: time, preferredTimescale: timescale)
        // keep audio up to ~0.5 s ahead of video so the writer can interleave
        let horizon = CMTimeAdd(pts, CMTime(seconds: 0.5, preferredTimescale: timescale))
        while !videoInput.isReadyForMoreMediaData {
            // the writer is holding video back to interleave: feed it audio one buffer at a time, past
            // the horizon if needed, until video is accepted again (AVAssetWriter keeps at least one
            // input ready, so this cannot deadlock, and audio never runs far ahead of video)
            appendAudio(upTo: .positiveInfinity, maxBuffers: 1)
            if writer.status == .failed { throw RenderError.writer(writer.error?.localizedDescription ?? "failed") }
            waits += 1
            if ProcessInfo.processInfo.environment["GIMM_DEBUG_WRITER"] != nil && waits % 2000 == 0 {
                let next = pendingAudio.map { CMSampleBufferGetPresentationTimeStamp($0).seconds } ?? -1
                FileHandle.standardError.write(("\n[writer] waiting at video t=\(time): videoReady=\(videoInput.isReadyForMoreMediaData) "
                    + "audioReady=\(audioInput?.isReadyForMoreMediaData ?? false) audioDone=\(audioDone) "
                    + "readerStatus=\(audioReader?.status.rawValue ?? -1) nextAudio=\(next) status=\(writer.status.rawValue)\n").data(using: .utf8)!)
            }
            usleep(500)
        }
        guard let pool = adaptor.pixelBufferPool else { throw RenderError.writer("no pixel buffer pool") }
        var pbOut: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut)
        guard let pb = pbOut else { throw RenderError.writer("cannot allocate pixel buffer") }
        CVPixelBufferLockBaseAddress(pb, [])
        let yData = yq.asArray(UInt16.self), uvData = uv.asArray(UInt16.self)
        for (plane, data, rows, rowElems) in [(0, yData, height, width), (1, uvData, height / 2, width)] {
            let base = CVPixelBufferGetBaseAddressOfPlane(pb, plane)!
            let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, plane)
            data.withUnsafeBytes { src in
                for row in 0 ..< rows {
                    memcpy(base + row * stride, src.baseAddress! + row * rowElems * 2, rowElems * 2)
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        if !adaptor.append(pb, withPresentationTime: pts) {
            throw RenderError.writer(writer.error?.localizedDescription ?? "append failed")
        }
        appendAudio(upTo: horizon)
    }

    /// audioUpTo: stop audio at this time (e.g. the last video frame after a cancel); nil = all of it.
    func finish(audioUpTo: Double? = nil) throws {
        videoInput.markAsFinished()
        if let end = audioUpTo {
            let t = CMTime(seconds: end, preferredTimescale: timescale)
            var guardCount = 0
            while !audioDone, let out = audioOutput, let sb = pendingAudio ?? nextAudioPacket(out) {
                pendingAudio = sb
                let pts = CMSampleBufferGetPresentationTimeStamp(sb)
                if pts.isValid && CMTimeCompare(pts, t) > 0 { break }
                appendAudio(upTo: t)
                guardCount += 1
                if pendingAudio != nil { usleep(500) }
                if guardCount > 100_000 { break }
            }
            if !audioDone { audioDone = true; audioInput?.markAsFinished() }
        }
        while !audioDone {
            appendAudio(upTo: .positiveInfinity)
            if !audioDone { usleep(500) }
        }
        let sem = DispatchSemaphore(value: 0)
        writer.finishWriting { sem.signal() }
        sem.wait()
        if writer.status != .completed { throw RenderError.writer(writer.error?.localizedDescription ?? "finish failed") }
    }
}
