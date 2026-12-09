// LiveSession.swift — one running camera + recognizer, observed by a screen.

import AVFoundation
import Observation
import SwiftUI

@MainActor
@Observable
final class LiveSession {
    enum Status: Equatable { case starting, running, denied, unavailable, modelMissing(String) }

    // What the screen shows.
    var status: Status = .starting
    var frame: RawFrame?
    var guesses: [Guess] = []
    var word: String?                 // last committed sign
    var lastRejected: Guess?          // "not sure" feedback for the last sign
    var glosses: [String] = []
    var isSigning = false
    var fps = 0.0
    /// Set when a sentence is ready to translate (the builder hit its pause).
    var sentenceReady = 0

    let camera = CameraController()
    private var source: FrameSource
    private var pipeline: Pipeline?
    private var lastFrameAt = 0.0
    private var lastUIAt = 0.0

    init() {
        source = camera
        #if DEBUG
        if let path = UserDefaults.standard.string(forKey: "demoVideo") {
            source = VideoFileSource(url: URL(fileURLWithPath: path))
        }
        #endif
        do {
            pipeline = Pipeline(recognizer: Recognizer(classifier: try AppServices.classifier()))
        } catch {
            status = .modelMissing(error.localizedDescription)
        }
        camera.onStatus = { [weak self] s in
            guard let self else { return }
            switch s {
            case .running: self.status = .running
            case .denied: self.status = .denied
            case .unavailable: self.status = .unavailable
            case .idle: break
            }
        }
        pipeline?.onResult = { [weak self] out in
            DispatchQueue.main.async { self?.apply(out) }
        }
        let pipe = pipeline
        source.onFrame = { pb, t in pipe?.process(pb, t) }
    }

    var usesCamera: Bool { source === camera }

    func start() {
        guard pipeline != nil else { return }
        source.start()
        if !usesCamera { status = .running }
    }

    func stop() { source.stop() }

    func clear() {
        pipeline?.perform { $0.reset() }
        glosses = []; word = nil; guesses = []; lastRejected = nil
    }

    func undo() {
        pipeline?.perform { $0.builder.removeLast() }
        if !glosses.isEmpty { glosses.removeLast() }
        word = glosses.last
    }

    /// Mark the current sentence as handled (translated now / by the pause).
    func finalize() {
        pipeline?.perform { $0.builder.finalized = true }
    }

    private func apply(_ out: Pipeline.Output) {
        let r = out.result, t = out.time
        frame = out.raw
        isSigning = r.isSigning
        if !r.topK.isEmpty { guesses = r.topK }
        if let w = r.committed { word = w; lastRejected = nil }
        if let rej = r.rejected { lastRejected = rej }
        if r.isSigning || r.committed != nil || r.rejected != nil { lastUIAt = t }
        if !r.isSigning && !guesses.isEmpty && t - lastUIAt > 1.5 {
            guesses = []   // let the bars clear once the hands have rested a while
        }
        if glosses != out.glosses { glosses = out.glosses }
        if out.sentenceReady { sentenceReady += 1 }
        let dt = t - lastFrameAt
        lastFrameAt = t
        if dt > 0 && dt < 1 { fps = 0.9 * fps + 0.1 / dt }
    }

    /// One-line coaching shown over the camera.
    var hint: String? {
        guard status == .running, let f = frame else { return nil }
        if !f.posePresent { return "Step back so both shoulders are in view" }
        if !f.handPresent && !isSigning && glosses.isEmpty { return "Sign one word, then rest your hands" }
        return nil
    }
}

/// The off-main-thread half: Vision + recognizer, fed one frame at a time.
final class Pipeline {
    struct Output {
        var raw: RawFrame
        var result: StepResult
        var glosses: [String]
        var sentenceReady: Bool
        var time: Double
    }

    var onResult: ((Output) -> Void)?
    private let detector = PoseDetector()
    private let recognizer: Recognizer
    private let lock = NSLock()

    init(recognizer: Recognizer) { self.recognizer = recognizer }

    /// Called on the camera queue. Vision runs outside the lock; the recognizer
    /// state is only touched while holding it.
    func process(_ pb: CVPixelBuffer, _ t: Double) {
        let raw = detector.detect(pb, orientation: .up)
        let vec = FeatureMath.normalize(raw)
        lock.lock()
        let r = recognizer.step(vector: vec, handPresent: vec != nil && raw.handPresent, now: t)
        let ready = recognizer.builder.shouldFinalize(now: t)
        if ready { recognizer.builder.finalized = true }
        let glosses = recognizer.builder.glosses
        lock.unlock()
        onResult?(Output(raw: raw, result: r, glosses: glosses, sentenceReady: ready, time: t))
    }

    func perform(_ body: @escaping (Recognizer) -> Void) {
        lock.lock(); body(recognizer); lock.unlock()
    }
}

/// App-wide singletons.
enum AppServices {
    private static var cached: SignClassifier?
    static func classifier() throws -> SignClassifier {
        if let c = cached { return c }
        let c = try SignClassifier()
        cached = c
        return c
    }
}
