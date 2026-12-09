// SentenceTranslator.swift — recognized glosses -> one natural English sentence.
//
// Calls Claude Fable 5.2 over the Messages API with the user's own API key (kept
// in the Keychain; the app ships with none). Same prompt and settings as
// asl/translator.py + asl/llm.py. Without a key, or on any failure, it falls
// back to joining the words, so the app works fully offline.

import Foundation
import Security

enum ClaudeConfig {
    static let model = "claude-fable-5-2"
    static let effort = "low"
    static let apiVersion = "2026-10-21"
    static let fallbackBeta = "server-side-fallback-2026-07-01"
    static let endpoint = URL(string: "https://api.anthropic.com/v1/messages")!

    static let systemPrompt = """
    You translate sequences of American Sign Language (ASL) glosses into natural \
    English. ASL grammar differs from English: it commonly drops articles and the \
    copula, fronts the topic, and marks tense and negation separately. You are \
    given the glosses a signer produced, in order, as uppercase labels. Return the \
    single most natural English sentence they most likely meant. Reply with ONLY \
    that sentence — no quotes, no explanation, no alternatives.
    """
}

struct TranslationResult {
    var text: String
    var usedClaude: Bool
    var note: String?   // why Claude wasn't used, if it wasn't
}

enum SentenceTranslator {
    static func fallback(_ glosses: [String]) -> String {
        let words = glosses.map { $0.replacingOccurrences(of: "_", with: " ").lowercased() }
            .joined(separator: " ")
        return words.prefix(1).uppercased() + words.dropFirst()
    }

    /// The exact JSON body sent to Claude (kept separate so it's easy to check).
    static func requestBody(for glosses: [String]) -> [String: Any] {
        [
            "model": ClaudeConfig.model,
            // Fable's thinking is always on and counts toward max_tokens.
            "max_tokens": 2048,
            "output_config": ["effort": ClaudeConfig.effort],
            // If a safety classifier declines, the API retries on a fallback model.
            "fallbacks": "default",
            "system": ClaudeConfig.systemPrompt,
            "messages": [["role": "user", "content": glosses.map { $0.uppercased() }.joined(separator: " ")]],
        ]
    }

    static func translate(_ glosses: [String], apiKey: String?) async -> TranslationResult {
        let offline = fallback(glosses)
        guard !glosses.isEmpty else { return TranslationResult(text: "", usedClaude: false) }
        guard let key = apiKey?.trimmingCharacters(in: .whitespacesAndNewlines), !key.isEmpty else {
            return TranslationResult(text: offline, usedClaude: false, note: "Add a Claude API key in Settings for natural English.")
        }
        do {
            let text = try await send(requestBody(for: glosses), apiKey: key)
            let line = text.split(whereSeparator: \.isNewline).first.map(String.init)?
                .trimmingCharacters(in: CharacterSet(charactersIn: "\" ").union(.whitespaces)) ?? ""
            return line.isEmpty ? TranslationResult(text: offline, usedClaude: false, note: "Claude returned nothing.")
                                : TranslationResult(text: line, usedClaude: true)
        } catch {
            return TranslationResult(text: offline, usedClaude: false, note: error.localizedDescription)
        }
    }

    /// Sends a tiny request to check a key works. Returns nil on success, else why.
    static func check(apiKey: String) async -> String? {
        do { _ = try await send(requestBody(for: ["HELLO"]), apiKey: apiKey); return nil }
        catch { return error.localizedDescription }
    }

    struct APIError: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    private static func send(_ body: [String: Any], apiKey: String) async throws -> String {
        var req = URLRequest(url: ClaudeConfig.endpoint, timeoutInterval: 60)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "content-type")
        req.setValue(apiKey, forHTTPHeaderField: "x-api-key")
        req.setValue(ClaudeConfig.apiVersion, forHTTPHeaderField: "anthropic-version")
        req.setValue(ClaudeConfig.fallbackBeta, forHTTPHeaderField: "anthropic-beta")
        req.httpBody = try JSONSerialization.data(withJSONObject: body)

        let (data, response) = try await URLSession.shared.data(for: req)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        guard status == 200 else {
            let msg = (json["error"] as? [String: Any])?["message"] as? String
            switch status {
            case 401: throw APIError(message: "That API key was rejected.")
            case 429: throw APIError(message: "Rate limited — try again in a moment.")
            default: throw APIError(message: msg ?? "Claude request failed (HTTP \(status)).")
            }
        }
        // "refusal" = the whole fallback chain declined; "max_tokens" = cut off.
        guard (json["stop_reason"] as? String) == "end_turn" else {
            throw APIError(message: "Claude didn't finish an answer.")
        }
        let blocks = json["content"] as? [[String: Any]] ?? []
        return blocks.filter { $0["type"] as? String == "text" }
            .compactMap { $0["text"] as? String }.joined()
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// Minimal Keychain wrapper for the one secret the app stores.
enum KeychainStore {
    private static let service = "dev.josephsolomon.signspeak"
    private static let account = "anthropic-api-key"

    static func load() -> String? {
        let q: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                kSecAttrService as String: service, kSecAttrAccount as String: account,
                                kSecReturnData as String: true, kSecMatchLimit as String: kSecMatchLimitOne]
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return nil }
        return String(data: d, encoding: .utf8)
    }

    static func save(_ value: String?) {
        let base: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                   kSecAttrService as String: service, kSecAttrAccount as String: account]
        SecItemDelete(base as CFDictionary)
        guard let value, !value.isEmpty else { return }
        var add = base
        add[kSecValueData as String] = Data(value.utf8)
        add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        SecItemAdd(add as CFDictionary, nil)
    }
}
