// PoseFeatures.swift — one frame -> one normalized feature vector, via Apple Vision.
//
// This file is compiled into BOTH the iPhone app and the macOS training-data
// extractor (tools/vision_extract), so the phone computes features exactly the
// way the training clips were computed. Nothing here touches the camera or UI.
//
// Layout (must match asl/vision_layout.py):
//   54 points x (x, y, c)  = 162 floats
//   points  0-11  body: nose, eyes, ears, neck, shoulders, elbows, wrists
//   points 12-32  the signer's LEFT hand  (MediaPipe joint order, wrist first)
//   points 33-53  the signer's RIGHT hand
// x, y are in pixels relative to the shoulder midpoint, divided by shoulder
// width (y points down). c is Vision's confidence; a missing point is (0, 0, 0).

import CoreGraphics
import Foundation
import Vision

enum FeatureLayout {
    static let bodyCount = 12
    static let handCount = 21
    static let pointCount = bodyCount + 2 * handCount   // 54
    static let channels = 3
    static let dim = pointCount * channels              // 162
    static let seqLen = 32
    static let leftHandStart = bodyCount                 // 12
    static let rightHandStart = bodyCount + handCount    // 33

    static let bodyJoints: [VNHumanBodyPoseObservation.JointName] = [
        .nose, .leftEye, .rightEye, .leftEar, .rightEar, .neck,
        .leftShoulder, .rightShoulder, .leftElbow, .rightElbow, .leftWrist, .rightWrist,
    ]
    static let lShoulder = 6, rShoulder = 7, lWrist = 10, rWrist = 11

    static let handJoints: [VNHumanHandPoseObservation.JointName] = [
        .wrist,
        .thumbCMC, .thumbMP, .thumbIP, .thumbTip,
        .indexMCP, .indexPIP, .indexDIP, .indexTip,
        .middleMCP, .middlePIP, .middleDIP, .middleTip,
        .ringMCP, .ringPIP, .ringDIP, .ringTip,
        .littleMCP, .littlePIP, .littleDIP, .littleTip,
    ]

    /// Lines to draw (indices into one hand's 21 points / into the body's 12).
    static let handBones: [(Int, Int)] = [
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
    ]
    static let bodyBones: [(Int, Int)] = [(6, 7), (6, 8), (8, 10), (7, 9), (9, 11), (5, 0)]
}

/// One detected point in image pixels (origin top-left, y down).
struct RawPoint {
    var x: CGFloat
    var y: CGFloat
    var c: Float
    static let missing = RawPoint(x: 0, y: 0, c: 0)
    var present: Bool { c > 0 }
}

/// What Vision saw in one frame, before normalization. Also what the overlay draws.
struct RawFrame {
    var body: [RawPoint]        // 12
    var leftHand: [RawPoint]?   // 21, the signer's left
    var rightHand: [RawPoint]?  // 21, the signer's right
    var imageSize: CGSize

    var posePresent: Bool {
        body[FeatureLayout.lShoulder].present && body[FeatureLayout.rShoulder].present
    }
    var handPresent: Bool { leftHand != nil || rightHand != nil }
}

/// Runs Vision on one image and returns the raw points. Stateless per frame on
/// purpose: training extraction treats every frame independently, so live does too.
final class PoseDetector {
    static let minPointConfidence: Float = 0.1
    static let minHandConfidence: Float = 0.3

    private let bodyRequest = VNDetectHumanBodyPoseRequest()
    private let handRequest: VNDetectHumanHandPoseRequest = {
        let r = VNDetectHumanHandPoseRequest()
        r.maximumHandCount = 2
        return r
    }()

    /// `orientation` tells Vision how the buffer is rotated. Pass an UNMIRRORED
    /// image (what someone facing you would see) — that's how WLASL was filmed.
    func detect(_ pixelBuffer: CVPixelBuffer, orientation: CGImagePropertyOrientation = .up) -> RawFrame {
        let w = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let h = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let rotated = [.left, .right, .leftMirrored, .rightMirrored].contains(orientation)
        let size = rotated ? CGSize(width: h, height: w) : CGSize(width: w, height: h)
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
        do {
            try handler.perform([bodyRequest, handRequest])
        } catch {
            return RawFrame(body: Array(repeating: .missing, count: FeatureLayout.bodyCount),
                            leftHand: nil, rightHand: nil, imageSize: size)
        }
        return Self.assemble(body: bodyRequest.results?.first,
                             hands: handRequest.results ?? [], size: size)
    }

    static func assemble(body: VNHumanBodyPoseObservation?, hands: [VNHumanHandPoseObservation],
                         size: CGSize) -> RawFrame {
        var bodyPts = Array(repeating: RawPoint.missing, count: FeatureLayout.bodyCount)
        if let body, let pts = try? body.recognizedPoints(.all) {
            for (i, name) in FeatureLayout.bodyJoints.enumerated() {
                if let p = pts[name], p.confidence >= minPointConfidence {
                    bodyPts[i] = toPixels(p, size)
                }
            }
        }

        var handPts: [(pts: [RawPoint], chirality: VNChirality)] = []
        for obs in hands where obs.confidence >= minHandConfidence {
            guard let pts = try? obs.recognizedPoints(.all) else { continue }
            let arr = FeatureLayout.handJoints.map { name -> RawPoint in
                guard let p = pts[name], p.confidence >= minPointConfidence else { return .missing }
                return toPixels(p, size)
            }
            if arr[0].present { handPts.append((arr, obs.chirality)) }  // need a wrist
        }

        let (left, right) = assignHands(handPts, body: bodyPts)
        return RawFrame(body: bodyPts, leftHand: left, rightHand: right, imageSize: size)
    }

    private static func toPixels(_ p: VNRecognizedPoint, _ size: CGSize) -> RawPoint {
        // Vision: normalized, origin bottom-left. We want pixels, origin top-left,
        // so x and y share one unit whatever the aspect ratio.
        RawPoint(x: p.location.x * size.width, y: (1 - p.location.y) * size.height, c: p.confidence)
    }

    /// Decide which detected hand is the signer's left vs right. Matching each
    /// hand's wrist to the body's wrists is the most reliable signal; Vision's
    /// chirality guess is the fallback, then which side of the body it's on.
    static func assignHands(_ hands: [(pts: [RawPoint], chirality: VNChirality)],
                            body: [RawPoint]) -> ([RawPoint]?, [RawPoint]?) {
        guard !hands.isEmpty else { return (nil, nil) }
        let lw = body[FeatureLayout.lWrist], rw = body[FeatureLayout.rWrist]
        let ls = body[FeatureLayout.lShoulder], rs = body[FeatureLayout.rShoulder]
        func dist(_ a: RawPoint, _ b: RawPoint) -> CGFloat { hypot(a.x - b.x, a.y - b.y) }

        // Is this hand the signer's left? (true/false), by the best available cue.
        func isLeft(_ h: (pts: [RawPoint], chirality: VNChirality)) -> Bool {
            let wrist = h.pts[0]
            if lw.present && rw.present { return dist(wrist, lw) <= dist(wrist, rw) }
            if h.chirality == .left { return true }
            if h.chirality == .right { return false }
            if ls.present && rs.present {
                // Unmirrored image: the signer's left side is on the image's right.
                return wrist.x > (ls.x + rs.x) / 2
            }
            return wrist.x > 0  // no information at all; arbitrary but stable
        }

        if hands.count == 1 {
            return isLeft(hands[0]) ? (hands[0].pts, nil) : (nil, hands[0].pts)
        }
        let a = hands[0], b = hands[1]
        if lw.present && rw.present {
            let straight = dist(a.pts[0], lw) + dist(b.pts[0], rw)
            let swapped = dist(a.pts[0], rw) + dist(b.pts[0], lw)
            return straight <= swapped ? (a.pts, b.pts) : (b.pts, a.pts)
        }
        let aLeft = isLeft(a), bLeft = isLeft(b)
        if aLeft != bLeft { return aLeft ? (a.pts, b.pts) : (b.pts, a.pts) }
        // Both look the same side: the one further toward the signer's left wins.
        return a.pts[0].x >= b.pts[0].x ? (a.pts, b.pts) : (b.pts, a.pts)
    }
}

enum FeatureMath {
    /// RawFrame -> (dim,) vector. nil when the shoulders weren't found (nothing to
    /// normalize against); training skips those frames, so live does too.
    static func normalize(_ f: RawFrame) -> [Float]? {
        guard f.posePresent else { return nil }
        let ls = f.body[FeatureLayout.lShoulder], rs = f.body[FeatureLayout.rShoulder]
        let refX = (ls.x + rs.x) / 2, refY = (ls.y + rs.y) / 2
        var width = hypot(ls.x - rs.x, ls.y - rs.y)
        if width < 1e-6 { width = 1 }

        var out = [Float](repeating: 0, count: FeatureLayout.dim)
        func put(_ p: RawPoint, _ index: Int) {
            guard p.present else { return }
            let o = index * FeatureLayout.channels
            out[o] = Float((p.x - refX) / width)
            out[o + 1] = Float((p.y - refY) / width)
            out[o + 2] = p.c
        }
        for (i, p) in f.body.enumerated() { put(p, i) }
        if let lh = f.leftHand { for (i, p) in lh.enumerated() { put(p, FeatureLayout.leftHandStart + i) } }
        if let rh = f.rightHand { for (i, p) in rh.enumerated() { put(p, FeatureLayout.rightHandStart + i) } }
        return out
    }

    /// Fastest hand's mean joint speed between two vectors, in shoulder-widths/s.
    /// Joints missing in either frame are skipped. Mirrors asl/vision_layout.py.
    static func handSpeed(_ a: [Float], _ b: [Float], dt: Double) -> Double {
        guard dt > 0 else { return 0 }
        var best = 0.0
        for start in [FeatureLayout.leftHandStart, FeatureLayout.rightHandStart] {
            var sum = 0.0, n = 0
            for j in 0..<FeatureLayout.handCount {
                let o = (start + j) * FeatureLayout.channels
                guard a[o + 2] > 0, b[o + 2] > 0 else { continue }
                sum += Double(hypotf(b[o] - a[o], b[o + 1] - a[o + 1]))
                n += 1
            }
            if n >= 5 { best = max(best, sum / Double(n)) }
        }
        return best / dt
    }
}
