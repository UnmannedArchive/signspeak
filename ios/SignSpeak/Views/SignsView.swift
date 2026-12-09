// SignsView.swift — the 18 signs SignSpeak knows: how to make each one, a real
// reference clip, and a practice mode that tells you if the app recognized it.

import AVKit
import SwiftUI

struct SignInfo: Decodable, Identifiable, Hashable {
    let gloss: String
    let howTo: String
    let clips: [String]
    var id: String { gloss }

    static let all: [SignInfo] = {
        guard let url = Bundle.main.url(forResource: "signs", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let signs = try? JSONDecoder().decode([SignInfo].self, from: data) else { return [] }
        return signs
    }()
}

struct SignsView: View {
    var body: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(SignInfo.all) { sign in
                        NavigationLink(value: sign) {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(sign.gloss.uppercased()).font(.headline)
                                Text(sign.howTo).font(.caption).foregroundStyle(Theme.muted).lineLimit(2)
                            }
                            .padding(.vertical, 2)
                        }
                    }
                } footer: {
                    Text("Reference clips stream from the public sites in the WLASL dataset, so they need a connection. Recognition itself runs entirely on your phone.")
                }
            }
            .navigationTitle("Signs")
            .navigationDestination(for: SignInfo.self) { SignDetailView(sign: $0) }
            .scrollContentBackground(.hidden)
            .background(Theme.bg)
        }
    }
}

struct SignDetailView: View {
    let sign: SignInfo
    @State private var clipIndex = 0
    @State private var player = AVQueuePlayer()
    @State private var looper: AVPlayerLooper?
    @State private var failed = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                ZStack {
                    RoundedRectangle(cornerRadius: 16).fill(Color.black)
                    VideoPlayer(player: player).disabled(true)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                    if failed {
                        Label("Couldn't load the clip", systemImage: "wifi.slash")
                            .font(.subheadline).foregroundStyle(Theme.muted)
                    }
                }
                .aspectRatio(4 / 3, contentMode: .fit)

                if sign.clips.count > 1 {
                    Picker("Clip", selection: $clipIndex) {
                        ForEach(sign.clips.indices, id: \.self) { Text("Signer \($0 + 1)").tag($0) }
                    }
                    .pickerStyle(.segmented)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("HOW TO SIGN IT").font(.caption2.weight(.semibold)).tracking(1).foregroundStyle(Theme.muted)
                    Text(sign.howTo).font(.body)
                    Text("Watch the clip for the exact movement. Signers vary, and so does this description.")
                        .font(.caption).foregroundStyle(Theme.muted)
                }

                NavigationLink {
                    PracticeView(target: sign.gloss)
                } label: {
                    Label("Practice this sign", systemImage: "camera.fill")
                        .font(.headline).frame(maxWidth: .infinity).padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent).tint(Theme.accent).foregroundStyle(.black)
            }
            .padding(16)
        }
        .background(Theme.bg)
        .navigationTitle(sign.gloss.uppercased())
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { load() }
        .onChange(of: clipIndex) { _, _ in load() }
        .onDisappear { player.pause() }
    }

    private func load() {
        guard sign.clips.indices.contains(clipIndex), let url = URL(string: sign.clips[clipIndex]) else { return }
        failed = false
        player.removeAllItems()
        let item = AVPlayerItem(url: url)
        looper = AVPlayerLooper(player: player, templateItem: item)
        player.isMuted = true
        player.play()
        Task {
            try? await Task.sleep(for: .seconds(8))
            if player.currentItem?.status == .failed || (player.currentItem == nil) { failed = true }
        }
    }
}

/// Sign a target word and get told whether SignSpeak saw it.
struct PracticeView: View {
    let target: String
    @State private var session = LiveSession()
    @State private var attempts = 0
    @State private var hits = 0
    @State private var feedback: (ok: Bool, text: String)?

    var body: some View {
        VStack(spacing: 0) {
            CameraStage(session: session)
                .frame(maxHeight: .infinity)
                .overlay(alignment: .top) {
                    VStack(spacing: 4) {
                        Text("Sign").font(.caption).foregroundStyle(Theme.muted)
                        Text(target.uppercased()).font(.system(size: 30, weight: .bold, design: .rounded))
                    }
                    .padding(.horizontal, 18).padding(.vertical, 8)
                    .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 14))
                    .padding(.top, 12)
                }
            VStack(alignment: .leading, spacing: 14) {
                if let f = feedback {
                    Label(f.text, systemImage: f.ok ? "checkmark.circle.fill" : "arrow.counterclockwise.circle.fill")
                        .font(.headline).foregroundStyle(f.ok ? Theme.accent : Theme.amber)
                } else {
                    Text("Make the sign, then rest your hands.").font(.headline).foregroundStyle(Theme.muted)
                }
                GuessBars(guesses: session.guesses, highlight: target)
                Text(attempts == 0 ? "No tries yet" : "\(hits) of \(attempts) recognized")
                    .font(.footnote).foregroundStyle(Theme.muted)
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.bg)
        }
        .background(Theme.bg)
        .navigationTitle("Practice")
        .navigationBarTitleDisplayMode(.inline)
        .onChange(of: session.glosses) { _, g in
            guard let last = g.last else { return }
            attempts += 1
            if last == target { hits += 1; feedback = (true, "Got it — that read as \(target.uppercased())") }
            else { feedback = (false, "That read as \(last.uppercased()). Try again.") }
            session.clear()
        }
        .onChange(of: session.lastRejected) { _, r in
            guard let r else { return }
            attempts += 1
            feedback = (false, r.label == target ? "Close — \(target.uppercased()) but not confident. Again!"
                                                 : "Not sure what that was. Try again.")
            session.lastRejected = nil
        }
    }
}
