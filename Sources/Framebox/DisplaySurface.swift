// Everything the main view shows goes through one AVSampleBufferDisplayLayer per video: timed
// playback frames (presented on the right display refresh by the player's timebase) and stills
// (scrub frames, live-render frames, preview frames), which are displayed immediately.

import AVFoundation
import AppKit
import GIMM
import SwiftUI

final class DisplaySurface: NSObject, PreviewVideoSink, @unchecked Sendable {
    let layer = AVSampleBufferDisplayLayer()
    private var renderer: AVSampleBufferVideoRenderer { layer.sampleBufferRenderer }
    private var stillFormat: (CMVideoFormatDescription, Int, Int)?

    override init() {
        super.init()
        layer.videoGravity = .resizeAspect
        layer.backgroundColor = NSColor.black.cgColor
    }

    // MARK: PreviewVideoSink (called from the player's thread)

    func begin(timebase: CMTimebase) {
        let set = { [layer, renderer] in
            renderer.flush()
            layer.controlTimebase = timebase
        }
        if Thread.isMainThread { set() } else { DispatchQueue.main.sync(execute: set) }
    }

    var isReadyForMoreMediaData: Bool { renderer.isReadyForMoreMediaData }

    func enqueue(_ sampleBuffer: CMSampleBuffer) { renderer.enqueue(sampleBuffer) }

    // MARK: stills

    /// Shows an image now (replacing anything queued).
    @MainActor func show(_ image: CGImage) {
        guard let pb = Self.pixelBuffer(from: image) else { return }
        let w = image.width, h = image.height
        if stillFormat == nil || stillFormat!.1 != w || stillFormat!.2 != h {
            var f: CMVideoFormatDescription?
            CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: pb, formatDescriptionOut: &f)
            stillFormat = f.map { ($0, w, h) }
        }
        guard let format = stillFormat?.0 else { return }
        var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: .zero, decodeTimeStamp: .invalid)
        var sbOut: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: pb, formatDescription: format,
                                                 sampleTiming: &timing, sampleBufferOut: &sbOut)
        guard let sb = sbOut else { return }
        if let attachments = CMSampleBufferGetSampleAttachmentsArray(sb, createIfNecessary: true) as? [NSMutableDictionary] {
            attachments.first?[kCMSampleAttachmentKey_DisplayImmediately] = true
        }
        renderer.flush()
        renderer.enqueue(sb)
    }

    static func pixelBuffer(from image: CGImage) -> CVPixelBuffer? {
        let w = image.width, h = image.height
        let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
                                    kCVPixelBufferCGImageCompatibilityKey as String: true,
                                    kCVPixelBufferCGBitmapContextCompatibilityKey as String: true]
        var out: CVPixelBuffer?
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &out)
        guard let pb = out else { return nil }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let space = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let ctx = CGContext(data: CVPixelBufferGetBaseAddress(pb), width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: CVPixelBufferGetBytesPerRow(pb), space: space,
                                  bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue)
        else { return nil }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        CVBufferSetAttachment(pb, kCVImageBufferCGColorSpaceKey, space, .shouldPropagate)
        return pb
    }
}

/// Hosts a DisplaySurface's layer in SwiftUI.
struct VideoSurfaceView: NSViewRepresentable {
    let surface: DisplaySurface

    func makeNSView(context: Context) -> HostView { HostView(surface: surface) }

    func updateNSView(_ view: HostView, context: Context) { view.attach(surface) }

    final class HostView: NSView {
        private var surface: DisplaySurface

        init(surface: DisplaySurface) {
            self.surface = surface
            super.init(frame: .zero)
            wantsLayer = true
            layer?.backgroundColor = NSColor.black.cgColor
            layer?.addSublayer(surface.layer)
        }

        required init?(coder: NSCoder) { fatalError() }

        func attach(_ s: DisplaySurface) {
            guard s !== surface else { return }
            surface.layer.removeFromSuperlayer()
            surface = s
            layer?.addSublayer(s.layer)
            needsLayout = true
        }

        override func layout() {
            super.layout()
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            surface.layer.frame = bounds
            CATransaction.commit()
        }
    }
}
