// SignRecognizer.swift — the live loop: frames in, committed words out.
// A port of asl/infer_live.py (SignWindow, SignSegmenter, SentenceBuilder,
// Recognizer) so the phone behaves like the tool the numbers were measured on.

import CoreML
import Foundation

/// Live-loop constants. Mirrors asl/config.py's VISION_* values (tuned with
/// `python -m scripts.verify_vision --live`).
enum LiveConfig {
    static let windowSeconds = 2.5
    static var confidenceThreshold: Float = 0.4   // user-adjustable in Settings
    static let motionStart = 0.8     // shoulder-widths / s
    static let motionStill = 0.3
    static let stillSeconds = 0.7
    static let minSignSeconds = 0.4
    static let finalizePause = 2.5   // seconds without a new sign -> sentence done
}

/// The last `seconds` of frames, resampled in time to `length` (training squeezes
/// each whole sign into 32 frames, so sampling by time keeps the tempo matched).
struct SignWindow {
    var seconds = LiveConfig.windowSeconds
    var length = FeatureLayout.seqLen
    private(set) var times: [Double] = []
    private(set) var vectors: [[Float]] = []

    mutating func push(_ t: Double, _ v: [Float]) {
        times.append(t); vectors.append(v)
        while let first = times.first, t - first > seconds {
            times.removeFirst(); vectors.removeFirst()
        }
    }

    var ready: Bool { times.count >= length / 4 }

    var fill: Double {
        guard times.count >= 2 else { return 0 }
        return min(1, (times.last! - times.first!) / seconds)
    }

    /// Same as numpy: linspace targets, interp to fractional indices, round.
    func sample() -> [Float] {
        var flat = [Float](); flat.reserveCapacity(length * FeatureLayout.dim)
        let t0 = times.first!, t1 = times.last!
        var j = 0
        for i in 0..<length {
            let target = length == 1 ? t0 : t0 + (t1 - t0) * Double(i) / Double(length - 1)
            while j < times.count - 2 && times[j + 1] < target { j += 1 }
            var idx = Double(j)
            if j + 1 < times.count {
                let span = times[j + 1] - times[j]
                if span > 0 { idx += max(0, min(1, (target - times[j]) / span)) }
            }
            let k = min(times.count - 1, Int(idx.rounded(.toNearestOrEven)))
            flat.append(contentsOf: vectors[k])
        }
        return flat
    }

    mutating func clear() { times.removeAll(); vectors.removeAll() }
}

/// Finds where each sign ends: hands move fast, then settle (or leave) for a moment.
struct SignSegmenter {
    private(set) var signingSince: Double?
    private var stillSince: Double?

    var isSigning: Bool { signingSince != nil }

    /// `speed` nil = no hand this frame. Returns true when a sign just ended.
    mutating func update(speed: Double?, now: Double) -> Bool {
        if let s = speed, s > LiveConfig.motionStart {
            if signingSince == nil { signingSince = now }
            stillSince = nil
            return false
        }
        guard let start = signingSince else { return false }
        let settled = speed == nil || speed! < LiveConfig.motionStill
        guard settled else { stillSince = nil; return false }
        if stillSince == nil { stillSince = now }
        // A missing hand counts as settled but needs the same quiet time: the
        // tracker drops fast-moving hands for a few frames mid-sign.
        guard now - stillSince! >= LiveConfig.stillSeconds else { return false }
        let ended = stillSince! - start >= LiveConfig.minSignSeconds
        signingSince = nil; stillSince = nil
        return ended
    }

    mutating func reset() { signingSince = nil; stillSince = nil }
}

/// Collects committed words and decides when the sentence is finished.
struct SentenceBuilder {
    var pause = LiveConfig.finalizePause
    private(set) var glosses: [String] = []
    private(set) var lastCommit: Double?
    var finalized = false

    mutating func add(_ word: String, now: Double) {
        glosses.append(word); lastCommit = now; finalized = false
    }

    mutating func removeLast() {
        guard !glosses.isEmpty else { return }
        glosses.removeLast(); finalized = false
    }

    func shouldFinalize(now: Double) -> Bool {
        guard !glosses.isEmpty, !finalized, let last = lastCommit else { return false }
        return now - last >= pause
    }

    mutating func clear() { glosses.removeAll(); lastCommit = nil; finalized = false }
}

/// The Core ML sign classifier (exported by scripts/export_coreml.py).
final class SignClassifier {
    let labels: [String]
    private let model: MLModel

    init() throws {
        guard let url = Bundle.main.url(forResource: "SignLSTM", withExtension: "mlmodelc"),
              let labelsURL = Bundle.main.url(forResource: "labels", withExtension: "json")
        else { throw NSError(domain: "SignSpeak", code: 1,
                             userInfo: [NSLocalizedDescriptionKey: "Model files missing from the app bundle"]) }
        let config = MLModelConfiguration()
        config.computeUnits = .all
        model = try MLModel(contentsOf: url, configuration: config)
        labels = try JSONDecoder().decode([String].self, from: Data(contentsOf: labelsURL))
    }

    /// Softmax probabilities for one (seqLen x dim) window, flattened.
    func probabilities(_ window: [Float]) throws -> [Float] {
        let shape: [NSNumber] = [1, NSNumber(value: FeatureLayout.seqLen), NSNumber(value: FeatureLayout.dim)]
        let arr = try MLMultiArray(shape: shape, dataType: .float32)
        let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: window.count)
        window.withUnsafeBufferPointer { ptr.update(from: $0.baseAddress!, count: window.count) }
        let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["landmarks": arr]))
        guard let logits = out.featureValue(for: "logits")?.multiArrayValue else { return [] }
        let n = logits.count
        var v = (0..<n).map { Float(truncating: logits[$0]) }
        let m = v.max() ?? 0
        v = v.map { expf($0 - m) }
        let s = v.reduce(0, +)
        return v.map { $0 / s }
    }
}

struct Guess: Identifiable, Equatable {
    let label: String
    let prob: Float
    var id: String { label }
}

/// What one frame produced.
struct StepResult {
    var topK: [Guess] = []          // empty when not signing
    var committed: String?          // set on the frame a word is committed
    var rejected: Guess?            // a sign ended but the best guess was too unsure
    var isSigning = false
    var windowFill = 0.0
}

/// Per-frame live logic, shared by Translate and Practice.
final class Recognizer {
    let classifier: SignClassifier
    private(set) var window = SignWindow()
    private(set) var segmenter = SignSegmenter()
    var builder = SentenceBuilder()
    private var prev: (t: Double, v: [Float])?
    private var frameCount = 0

    init(classifier: SignClassifier) { self.classifier = classifier }

    func step(vector: [Float]?, handPresent: Bool, now: Double) -> StepResult {
        if let v = vector { window.push(now, v) }

        var speed: Double? = nil
        if let v = vector, handPresent {
            if let p = prev, now > p.t { speed = FeatureMath.handSpeed(p.v, v, dt: now - p.t) } else { speed = 0 }
            prev = (now, v)
        } else {
            prev = nil
        }
        let ended = segmenter.update(speed: speed, now: now)

        var result = StepResult(isSigning: segmenter.isSigning, windowFill: window.fill)
        frameCount += 1
        guard window.ready, ended || segmenter.isSigning else { return result }
        // Live bars every 3rd frame are plenty; the commit frame always runs.
        guard ended || frameCount % 3 == 0 else { result.topK = []; return result }

        guard let probs = try? classifier.probabilities(window.sample()), !probs.isEmpty else { return result }
        let ranked = probs.enumerated().sorted { $0.element > $1.element }.prefix(3)
        result.topK = ranked.map { Guess(label: classifier.labels[$0.offset], prob: $0.element) }
        if ended, let best = result.topK.first {
            if best.prob >= LiveConfig.confidenceThreshold {
                builder.add(best.label, now: now)
                result.committed = best.label
            } else {
                result.rejected = best
            }
        }
        return result
    }

    func reset() {
        window.clear(); segmenter.reset(); builder.clear(); prev = nil
    }
}
