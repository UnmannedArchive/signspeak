// SettingsView.swift — Claude key, speech, sensitivity, and an honest About.

import SwiftUI

struct SettingsView: View {
    @State private var key = KeychainStore.load() ?? ""
    @State private var checking = false
    @State private var keyStatus: String?
    @AppStorage("autoSpeak") private var autoSpeak = false
    @AppStorage("showSkeleton") private var showSkeleton = true
    @AppStorage("confidence") private var confidence = 0.4

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    SecureField("sk-ant-…", text: $key)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                        .onSubmit(save)
                    HStack {
                        Button("Save") { save() }.disabled(key == (KeychainStore.load() ?? ""))
                        Spacer()
                        Button(checking ? "Checking…" : "Test key") { test() }
                            .disabled(key.isEmpty || checking)
                    }
                    if let keyStatus { Text(keyStatus).font(.footnote).foregroundStyle(Theme.muted) }
                } header: {
                    Text("Claude API key")
                } footer: {
                    Text("Optional. With a key, \(ClaudeConfig.model) turns your signs into natural English (\"ME WANT DRINK\" → \"I'd like a drink.\"). Without one, the words are just joined. The key is stored in this phone's Keychain and only sent to api.anthropic.com, with nothing but the recognized words.")
                }

                Section("Translate") {
                    Toggle("Speak sentences aloud automatically", isOn: $autoSpeak)
                    Toggle("Show tracked skeleton", isOn: $showSkeleton)
                }

                Section {
                    VStack(alignment: .leading) {
                        Slider(value: $confidence, in: 0.2...0.7, step: 0.05)
                        HStack {
                            Text("Accept more").font(.caption)
                            Spacer()
                            Text("\(Int(confidence * 100))%").font(.caption.monospacedDigit())
                            Spacer()
                            Text("Fewer mistakes").font(.caption)
                        }
                        .foregroundStyle(Theme.muted)
                    }
                } header: {
                    Text("Sensitivity")
                } footer: {
                    Text("How sure the model must be before it adds a word.")
                }
                .onChange(of: confidence) { _, v in LiveConfig.confidenceThreshold = Float(v) }

                Section("About") {
                    Text("SignSpeak recognizes 18 individual ASL signs, one at a time. It is a proof of concept, not a full translator: fluent ASL also lives in facial grammar, space, and classifiers that this doesn't read.")
                    Text("Your camera feed is turned into a skeleton by Apple Vision on the phone and never leaves it. The model is a small LSTM trained on the public WLASL dataset.")
                    Link("Source on GitHub", destination: URL(string: "https://github.com/UnmannedArchive/signspeak")!)
                }
                .font(.footnote)
            }
            .navigationTitle("Settings")
            .scrollContentBackground(.hidden)
            .background(Theme.bg)
        }
    }

    private func save() {
        KeychainStore.save(key.trimmingCharacters(in: .whitespacesAndNewlines))
        keyStatus = key.isEmpty ? "Key removed." : "Saved."
    }

    private func test() {
        save()
        checking = true
        Task {
            let err = await SentenceTranslator.check(apiKey: key)
            keyStatus = err.map { "Didn't work: \($0)" } ?? "Works — Claude is connected."
            checking = false
        }
    }
}
