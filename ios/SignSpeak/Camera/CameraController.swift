// CameraController.swift — front camera -> Vision -> Recognizer, off the main thread.

import AVFoundation
import UIKit

/// Anything that can deliver frames into the pipeline: the camera, or (in debug
/// builds) a video file, so the whole app can be exercised in the Simulator.
protocol FrameSource: AnyObject {
    var onFrame: ((CVPixelBuffer, Double) -> Void)? { get set }
    func start()
    func stop()
}

final class CameraController: NSObject, FrameSource, AVCaptureVideoDataOutputSampleBufferDelegate {
    enum Status { case idle, running, denied, unavailable }

    let session = AVCaptureSession()
    var onFrame: ((CVPixelBuffer, Double) -> Void)?
    var onStatus: ((Status) -> Void)?

    private let sessionQueue = DispatchQueue(label: "signspeak.camera.session")
    private let videoQueue = DispatchQueue(label: "signspeak.camera.frames", qos: .userInitiated)
    private let output = AVCaptureVideoDataOutput()
    private var configured = false
    private var rotation: AVCaptureDevice.RotationCoordinator?
    private var rotationObservation: NSKeyValueObservation?
    weak var previewLayer: AVCaptureVideoPreviewLayer? {
        didSet { sessionQueue.async { self.attachRotation() } }
    }

    func start() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            sessionQueue.async { self.configureAndRun() }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { ok in
                if ok { self.sessionQueue.async { self.configureAndRun() } } else { self.report(.denied) }
            }
        default:
            report(.denied)
        }
    }

    func stop() {
        sessionQueue.async { if self.session.isRunning { self.session.stopRunning() } }
    }

    private func report(_ s: Status) { DispatchQueue.main.async { self.onStatus?(s) } }

    private func configureAndRun() {
        if !configured {
            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
                  let input = try? AVCaptureDeviceInput(device: device) else {
                report(.unavailable); return
            }
            session.beginConfiguration()
            // 640x480 is plenty for pose and keeps Vision fast and the phone cool.
            session.sessionPreset = session.canSetSessionPreset(.vga640x480) ? .vga640x480 : .high
            if session.canAddInput(input) { session.addInput(input) }
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            output.alwaysDiscardsLateVideoFrames = true
            output.setSampleBufferDelegate(self, queue: videoQueue)
            if session.canAddOutput(output) { session.addOutput(output) }
            if let conn = output.connection(with: .video), conn.isVideoMirroringSupported {
                // Vision must see the UNMIRRORED image, the way WLASL was filmed.
                // Only the on-screen preview is mirrored.
                conn.automaticallyAdjustsVideoMirroring = false
                conn.isVideoMirrored = false
            }
            session.commitConfiguration()
            rotation = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: previewLayer)
            observeRotation()
            configured = true
        }
        if !session.isRunning { session.startRunning() }
        report(session.isRunning ? .running : .unavailable)
    }

    private func attachRotation() {
        guard configured, let device = (session.inputs.first as? AVCaptureDeviceInput)?.device else { return }
        rotation = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: previewLayer)
        observeRotation()
    }

    /// Keep frames upright: Vision finds people far better when they're vertical.
    private func observeRotation() {
        guard let rotation else { return }
        applyRotation(rotation)
        rotationObservation = rotation.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.new]) {
            [weak self] coord, _ in self?.sessionQueue.async { self?.applyRotation(coord) }
        }
    }

    private func applyRotation(_ coord: AVCaptureDevice.RotationCoordinator) {
        let capture = coord.videoRotationAngleForHorizonLevelCapture
        if let conn = output.connection(with: .video), conn.isVideoRotationAngleSupported(capture) {
            conn.videoRotationAngle = capture
        }
        let preview = coord.videoRotationAngleForHorizonLevelPreview
        DispatchQueue.main.async {
            if let pconn = self.previewLayer?.connection, pconn.isVideoRotationAngleSupported(preview) {
                pconn.videoRotationAngle = preview
            }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        onFrame?(pb, CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds)
    }
}

#if DEBUG
/// Plays a video file through the pipeline at real-time speed (Simulator testing:
/// launch with `-demoVideo /path/to/clip.mp4`). Loops, with a short rest between
/// plays so each pass reads as one sign.
final class VideoFileSource: FrameSource {
    var onFrame: ((CVPixelBuffer, Double) -> Void)?
    let url: URL
    private var running = false
    private let queue = DispatchQueue(label: "signspeak.videofile")
    init(url: URL) { self.url = url }

    func start() {
        running = true
        queue.async { self.loop() }
    }

    func stop() { running = false }

    private func loop() {
        var clock = 0.0
        while running {
            let asset = AVURLAsset(url: url)
            guard let track = asset.tracks(withMediaType: .video).first,
                  let reader = try? AVAssetReader(asset: asset) else { return }
            let out = AVAssetReaderTrackOutput(track: track, outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
            reader.add(out)
            reader.startReading()
            var frames: [CVPixelBuffer] = []
            while let s = out.copyNextSampleBuffer() {
                if let pb = CMSampleBufferGetImageBuffer(s) { frames.append(pb) }
            }
            let fps = Double(track.nominalFrameRate > 0 ? track.nominalFrameRate : 25)
            // rest (first frame held) -> sign -> rest (last frame held)
            let rest = Int(1.5 * fps)
            let sequence = Array(repeating: frames.first!, count: rest) + frames
                + Array(repeating: frames.last!, count: rest)
            for pb in sequence where running {
                let t0 = CACurrentMediaTime()
                onFrame?(pb, clock)
                clock += 1 / fps
                let wait = 1 / fps - (CACurrentMediaTime() - t0)
                if wait > 0 { Thread.sleep(forTimeInterval: wait) }
            }
        }
    }
}
#endif
