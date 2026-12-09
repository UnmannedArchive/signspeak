// TranslateView.swift — sign words, get an English sentence (spoken aloud if you like).

import AVFoundation
import SwiftUI

@MainActor
final class Speaker {
    static let shared = Speaker()
    private let synth = AVSpeechSynthesizer()
    func say(_ text: String) {
        guard !text.isEmpty else { return }
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
        synth.stopSpeaking(at: .immediate)
        synth.speak(AVSpeechUtterance(string: text))
    }
}

struct TranslateView: View {
    @State private var session = LiveSession()
    @State private var sentence = ""
    @State private var note: String?
    @State private var usedClaude = false
    @State private var translating = false
    @State private var translateTask: Task<Void, Never>?
    @AppStorage("autoSpeak") private var autoSpeak = false

    var body: some View {
        VStack(spacing: 0) {
            CameraStage(session: session)
                .frame(maxHeight: .infinity)
                .overlay(alignment: .topLeading) { currentWord }
                .overlay(alignment: .topTrailing) { liveDot }

            VStack(alignment: .leading, spacing: 14) {
                GuessBars(guesses: session.guesses)
                glossRow
                sentenceCard
                controls
            }
            .padding(16)
            .background(Theme.bg)
        }
        .background(Theme.bg)
        .onChange(of: session.sentenceReady) { _, _ in translate() }
        .onChange(of: session.glosses) { _, new in
            if new.isEmpty { sentence = ""; note = nil }
        }
    }

    private var currentWord: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(session.word?.uppercased() ?? " ")
                .font(.system(size: 34, weight: .bold, design: .rounded))
                .contentTransition(.numericText())
            if let r = session.lastRejected {
                Text("Not sure — maybe \(r.label)?").font(.caption).foregroundStyle(Theme.amber)
            }
        }
        .shadow(color: .black.opacity(0.6), radius: 6)
        .padding(16)
        .animation(.snappy, value: session.word)
    }

    private var liveDot: some View {
        HStack(spacing: 6) {
            Circle().fill(session.isSigning ? Theme.accent : Theme.muted).frame(width: 8, height: 8)
            Text(session.isSigning ? "signing" : "\(Int(session.fps.rounded())) fps")
                .font(.caption2.monospacedDigit())
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(.black.opacity(0.5), in: Capsule())
        .padding(14)
    }

    private var glossRow: some View {
        ScrollViewReader { proxy in
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    if session.glosses.isEmpty {
                        Text("Signs you make collect here")
                            .font(.subheadline).foregroundStyle(Theme.muted)
                    }
                    ForEach(Array(session.glosses.enumerated()), id: \.offset) { i, g in
                        Text(g.uppercased())
                            .font(.footnote.weight(.semibold))
                            .padding(.horizontal, 10).padding(.vertical, 5)
                            .background(Theme.panel, in: Capsule())
                            .overlay(Capsule().stroke(Theme.border))
                            .id(i)
                    }
                }
            }
            .frame(height: 30)
            .onChange(of: session.glosses.count) { _, n in
                withAnimation { proxy.scrollTo(n - 1, anchor: .trailing) }
            }
        }
    }

    private var sentenceCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("ENGLISH").font(.caption2.weight(.semibold)).tracking(1).foregroundStyle(Theme.muted)
                Spacer()
                if translating { ProgressView().controlSize(.mini) }
                else if !sentence.isEmpty {
                    Text(usedClaude ? "Claude Fable 5.2" : "offline")
                        .font(.caption2).foregroundStyle(Theme.muted)
                }
            }
            Text(sentence.isEmpty ? "Pause for a moment after your last sign." : sentence)
                .font(sentence.isEmpty ? .subheadline : .title3.weight(.medium))
                .foregroundStyle(sentence.isEmpty ? Theme.muted : .white)
                .frame(maxWidth: .infinity, minHeight: 28, alignment: .leading)
            if let note { Text(note).font(.caption).foregroundStyle(Theme.muted) }
        }
        .padding(14)
        .background(Theme.panel, in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Theme.border))
    }

    private var controls: some View {
        HStack(spacing: 10) {
            Button { Speaker.shared.say(sentence) } label: {
                Label("Speak", systemImage: "speaker.wave.2.fill").frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent).tint(Theme.accent).foregroundStyle(.black)
            .disabled(sentence.isEmpty)

            Button { session.finalize(); translate() } label: {
                Image(systemName: "text.bubble").frame(width: 30)
            }
            .buttonStyle(.bordered).disabled(session.glosses.isEmpty)
            .accessibilityLabel("Translate now")

            Button { session.undo(); sentence = ""; note = nil } label: {
                Image(systemName: "delete.left").frame(width: 30)
            }
            .buttonStyle(.bordered).disabled(session.glosses.isEmpty)
            .accessibilityLabel("Remove last sign")

            Button {
                translateTask?.cancel(); translating = false
                session.clear(); sentence = ""; note = nil
            } label: {
                Image(systemName: "xmark").frame(width: 30)
            }
            .buttonStyle(.bordered).disabled(session.glosses.isEmpty && sentence.isEmpty)
            .accessibilityLabel("Clear")
        }
        .controlSize(.large)
        .tint(.white)
    }

    private func translate() {
        let glosses = session.glosses
        guard !glosses.isEmpty else { return }
        translateTask?.cancel()
        translating = true
        translateTask = Task {
            let r = await SentenceTranslator.translate(glosses, apiKey: KeychainStore.load())
            guard !Task.isCancelled else { return }   // a newer request owns the spinner
            translating = false
            guard glosses == session.glosses else { return }  // signs changed meanwhile
            sentence = r.text; usedClaude = r.usedClaude; note = r.note
            if autoSpeak { Speaker.shared.say(r.text) }
        }
    }
}
