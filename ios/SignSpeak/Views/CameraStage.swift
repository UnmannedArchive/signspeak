// CameraStage.swift — the camera view with the tracked skeleton drawn on top.

import AVFoundation
import SwiftUI

enum Theme {
    static let bg = Color(red: 0.04, green: 0.04, blue: 0.045)
    static let panel = Color.white.opacity(0.05)
    static let border = Color.white.opacity(0.09)
    static let accent = Color(red: 0.204, green: 0.827, blue: 0.6)   // #34d399
    static let blue = Color(red: 0.376, green: 0.647, blue: 0.98)    // #60a5fa
    static let amber = Color(red: 0.984, green: 0.749, blue: 0.141)  // #fbbf24
    static let muted = Color.white.opacity(0.55)
}

struct CameraPreview: UIViewRepresentable {
    let camera: CameraController

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.backgroundColor = .black
        v.previewLayer.session = camera.session
        v.previewLayer.videoGravity = .resizeAspectFill   // front camera preview is mirrored by default
        camera.previewLayer = v.previewLayer
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}

/// Draws the tracked body + hands in the same aspect-fill (and mirror) as the preview.
struct SkeletonOverlay: View {
    let frame: RawFrame?
    let mirrored: Bool

    var body: some View {
        Canvas { ctx, size in
            guard let f = frame, f.imageSize.width > 0 else { return }
            let scale = max(size.width / f.imageSize.width, size.height / f.imageSize.height)
            let dx = (size.width - f.imageSize.width * scale) / 2
            let dy = (size.height - f.imageSize.height * scale) / 2
            func pt(_ p: RawPoint) -> CGPoint {
                let x = p.x * scale + dx
                return CGPoint(x: mirrored ? size.width - x : x, y: p.y * scale + dy)
            }
            func draw(_ pts: [RawPoint], _ bones: [(Int, Int)], _ color: Color, _ r: CGFloat) {
                var path = Path()
                for (a, b) in bones where pts[a].present && pts[b].present {
                    path.move(to: pt(pts[a])); path.addLine(to: pt(pts[b]))
                }
                ctx.stroke(path, with: .color(color.opacity(0.9)), style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                for p in pts where p.present {
                    let c = pt(p)
                    ctx.fill(Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r)), with: .color(color))
                }
            }
            draw(f.body, FeatureLayout.bodyBones, Theme.blue.opacity(0.8), 3)
            if let lh = f.leftHand { draw(lh, FeatureLayout.handBones, Theme.accent, 3.5) }
            if let rh = f.rightHand { draw(rh, FeatureLayout.handBones, Theme.amber, 3.5) }
        }
        .allowsHitTesting(false)
    }
}

/// Camera + overlay + status messages. Starts/stops the session with the view.
struct CameraStage: View {
    let session: LiveSession
    @AppStorage("showSkeleton") private var showSkeleton = true

    var body: some View {
        ZStack {
            Color.black
            if session.usesCamera { CameraPreview(camera: session.camera) }
            if showSkeleton || !session.usesCamera {
                SkeletonOverlay(frame: session.frame, mirrored: session.usesCamera)
            }
            statusOverlay
            VStack {
                Spacer()
                if let hint = session.hint {
                    Text(hint)
                        .font(.footnote.weight(.medium))
                        .padding(.horizontal, 14).padding(.vertical, 7)
                        .background(.black.opacity(0.6), in: Capsule())
                        .transition(.opacity)
                }
            }
            .padding(.bottom, 14)
            .animation(.easeInOut(duration: 0.2), value: session.hint)
        }
        .clipped()
        .onAppear { session.start() }
        .onDisappear { session.stop() }
    }

    @ViewBuilder private var statusOverlay: some View {
        switch session.status {
        case .starting:
            ProgressView().tint(.white)
        case .denied:
            message("Camera access is off",
                    "SignSpeak needs the camera to see your hands. Video never leaves your phone.",
                    button: "Open Settings") {
                if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
            }
        case .unavailable:
            message("No camera available", "This device doesn't have a front camera SignSpeak can use.")
        case .modelMissing(let why):
            message("Model didn't load", why)
        case .running:
            EmptyView()
        }
    }

    private func message(_ title: String, _ body: String, button: String? = nil,
                         action: (() -> Void)? = nil) -> some View {
        VStack(spacing: 10) {
            Image(systemName: "video.slash").font(.title)
            Text(title).font(.headline)
            Text(body).font(.subheadline).foregroundStyle(Theme.muted).multilineTextAlignment(.center)
            if let button, let action {
                Button(button, action: action).buttonStyle(.borderedProminent).tint(Theme.accent).padding(.top, 4)
            }
        }
        .padding(28)
    }
}

/// Live top-3 confidence bars.
struct GuessBars: View {
    let guesses: [Guess]
    var highlight: String? = nil

    var body: some View {
        VStack(spacing: 7) {
            ForEach(0..<3, id: \.self) { i in
                let g = i < guesses.count ? guesses[i] : nil
                HStack(spacing: 10) {
                    Text(g?.label ?? " ")
                        .font(.footnote.weight(i == 0 ? .semibold : .regular))
                        .foregroundStyle(g?.label == highlight ? Theme.accent : (i == 0 ? .white : Theme.muted))
                        .frame(width: 78, alignment: .leading)
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.07))
                            Capsule().fill(i == 0 ? Theme.accent : Theme.accent.opacity(0.45))
                                .frame(width: geo.size.width * CGFloat(g?.prob ?? 0))
                        }
                    }
                    .frame(height: 7)
                    Text(g.map { "\(Int(($0.prob * 100).rounded()))%" } ?? "")
                        .font(.caption.monospacedDigit()).foregroundStyle(Theme.muted)
                        .frame(width: 38, alignment: .trailing)
                }
            }
        }
        .animation(.linear(duration: 0.12), value: guesses)
    }
}
