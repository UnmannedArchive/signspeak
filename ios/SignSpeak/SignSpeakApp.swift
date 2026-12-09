// SignSpeakApp.swift — real-time ASL word recognition on the iPhone.

import SwiftUI

@main
struct SignSpeakApp: App {
    init() {
        let saved = UserDefaults.standard.object(forKey: "confidence") as? Double
        LiveConfig.confidenceThreshold = Float(saved ?? 0.4)
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .preferredColorScheme(.dark)
                .tint(Theme.accent)
        }
    }
}

struct RootView: View {
    @State private var tab = RootView.initialTab

    var body: some View {
        TabView(selection: $tab) {
            TranslateView()
                .tabItem { Label("Translate", systemImage: "hand.raised.fingers.spread") }
                .tag("translate")
            SignsView()
                .tabItem { Label("Signs", systemImage: "book") }
                .tag("signs")
            SettingsView()
                .tabItem { Label("Settings", systemImage: "gearshape") }
                .tag("settings")
        }
    }

    /// Debug builds accept `-tab signs|settings` for screenshots.
    static var initialTab: String {
        #if DEBUG
        return UserDefaults.standard.string(forKey: "tab") ?? "translate"
        #else
        return "translate"
        #endif
    }
}
