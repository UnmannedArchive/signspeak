// vision_extract — run the iPhone app's exact feature code over WLASL videos.
//
// Built and driven by `python -m asl.vision_dataset` (it writes the manifest and
// compiles this together with ios/SignSpeak/Recognition/PoseFeatures.swift).
//
//   vision_extract <manifest.json> <out_dir>
//
// manifest: [{"video_id": "...", "path": "...", "frame_start": 1, "frame_end": -1}]
// For each video writes <out_dir>/<video_id>.npy, float32 (n_frames, 2 + 162):
//   col 0 = timestamp (s), col 1 = pose present (0/1), cols 2... = features
//   (zeros when the pose is absent). Frame numbers are 1-based like OpenCV.

import AVFoundation
import CoreVideo
import Foundation
import Vision

struct Item: Decodable {
    let video_id: String
    let path: String
    let frame_start: Int
    let frame_end: Int
}

func orientation(for t: CGAffineTransform) -> CGImagePropertyOrientation {
    switch (t.a, t.b, t.c, t.d) {
    case (0, 1, -1, 0): return .right
    case (0, -1, 1, 0): return .left
    case (-1, 0, 0, -1): return .down
    default: return .up
    }
}

func extract(_ item: Item) throws -> [Float] {
    let asset = AVURLAsset(url: URL(fileURLWithPath: item.path))
    guard let track = asset.tracks(withMediaType: .video).first else { return [] }
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    ])
    output.alwaysCopiesSampleData = false
    reader.add(output)
    guard reader.startReading() else { throw reader.error ?? NSError(domain: "reader", code: 1) }

    let orient = orientation(for: track.preferredTransform)
    let detector = PoseDetector()
    var rows: [Float] = []
    var frame = 0
    while let sample = output.copyNextSampleBuffer() {
        frame += 1
        if frame < item.frame_start { continue }
        if item.frame_end != -1 && frame > item.frame_end { break }
        guard let pb = CMSampleBufferGetImageBuffer(sample) else { continue }
        let t = CMSampleBufferGetPresentationTimeStamp(sample).seconds
        let raw = detector.detect(pb, orientation: orient)
        if let vec = FeatureMath.normalize(raw) {
            rows.append(Float(t)); rows.append(1); rows.append(contentsOf: vec)
        } else {
            rows.append(Float(t)); rows.append(0)
            rows.append(contentsOf: [Float](repeating: 0, count: FeatureLayout.dim))
        }
    }
    reader.cancelReading()
    return rows
}

func writeNpy(_ data: [Float], cols: Int, to url: URL) throws {
    let n = data.count / cols
    var header = "{'descr': '<f4', 'fortran_order': False, 'shape': (\(n), \(cols)), }"
    let total = 10 + header.utf8.count + 1
    header += String(repeating: " ", count: (64 - total % 64) % 64) + "\n"
    var out = Data([0x93]) + "NUMPY".data(using: .ascii)! + Data([1, 0])
    let len = UInt16(header.utf8.count)
    out += Data([UInt8(len & 0xff), UInt8(len >> 8)])
    out += header.data(using: .ascii)!
    data.withUnsafeBufferPointer { out += Data(buffer: $0) }
    try out.write(to: url)
}

let args = CommandLine.arguments
guard args.count == 3 else {
    FileHandle.standardError.write("usage: vision_extract <manifest.json> <out_dir>\n".data(using: .utf8)!)
    exit(2)
}
let items = try JSONDecoder().decode([Item].self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
let outDir = URL(fileURLWithPath: args[2])
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

let cols = 2 + FeatureLayout.dim
let lock = NSLock()
var done = 0, failed = 0
DispatchQueue.concurrentPerform(iterations: items.count) { i in
    let item = items[i]
    do {
        let rows = try extract(item)
        try writeNpy(rows, cols: cols, to: outDir.appendingPathComponent("\(item.video_id).npy"))
        lock.lock(); done += 1; lock.unlock()
    } catch {
        lock.lock(); failed += 1; lock.unlock()
        FileHandle.standardError.write("failed \(item.video_id): \(error)\n".data(using: .utf8)!)
    }
}
print("extracted \(done) videos, \(failed) failed -> \(outDir.path)")
