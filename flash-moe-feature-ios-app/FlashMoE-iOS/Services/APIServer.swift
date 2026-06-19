// APIServer.swift — Local HTTP API server for Flash-MoE
// Exposes an OpenAI-compatible Chat Completions API on the LAN.
// Endpoints:
//   POST /v1/chat/completions
//   GET  /v1/models
//   GET  /health
//
// Auth:  Authorization: Bearer 123456
// Model: "123456" (internal — the engine uses whatever the user has loaded).

import Foundation

final class APIServer: @unchecked Sendable {
    nonisolated(unsafe) static let shared = APIServer()

    nonisolated(unsafe) private var webServer: GCDWebServer?
    private let port: UInt = 8080
    private let apiKey = "123456"
    private let exposedModelID = "123456"

    // Concurrency gate: the engine is single-threaded; only one caller at a time.
    private let requestSemaphore = DispatchSemaphore(value: 1)

    private(set) var isRunning = false
    private(set) var boundURL: String?

    private init() {}

    // MARK: - Lifecycle

    func start(with engine: FlashMoEEngine) {
        guard webServer == nil else { return }

        let server = GCDWebServer()

        // ── /health ───────────────────────────────────────────────────────
        server.addHandler(
            forMethod: "GET",
            path: "/health",
            request: GCDWebServerRequest.self,
            asyncProcessBlock: { [weak self] _, completion in
                guard let self else {
                    completion(GCDWebServerResponse(statusCode: 500))
                    return
                }
                completion(GCDWebServerDataResponse(jsonObject: ["status": "ok"])
                           ?? GCDWebServerResponse(statusCode: 200))
            }
        )

        // ── /v1/models ────────────────────────────────────────────────────
        server.addHandler(
            forMethod: "GET",
            path: "/v1/models",
            request: GCDWebServerRequest.self,
            asyncProcessBlock: { [weak self] _, completion in
                guard let self else {
                    completion(GCDWebServerResponse(statusCode: 500))
                    return
                }
                let actualName = engine.modelInfo?.name ?? ""
                let body: [String: Any] = [
                    "object": "list",
                    "data": [[
                        "id": self.exposedModelID,
                        "object": "model",
                        "owned_by": "flash-moe",
                        "actual_model": actualName
                    ]]
                ]
                completion(GCDWebServerDataResponse(jsonObject: body)
                           ?? GCDWebServerResponse(statusCode: 500))
            }
        )

        // ── /v1/chat/completions ─────────────────────────────────────────
        server.addHandler(
            forMethod: "POST",
            path: "/v1/chat/completions",
            request: GCDWebServerDataRequest.self,
            asyncProcessBlock: { [weak self] rawRequest, completion in
                guard let self else {
                    completion(GCDWebServerResponse(statusCode: 500))
                    return
                }

                // Auth check
                guard self.validateAuth(rawRequest) else {
                    completion(self.unauthResponse())
                    return
                }

                // Engine readiness check
                guard engine.state == .ready else {
                    completion(self.errorResponse(
                        statusCode: 503,
                        message: "No model loaded. Load one from the app first."
                    ))
                    return
                }

                // Parse JSON body
                guard let dataReq = rawRequest as? GCDWebServerDataRequest,
                      let json = dataReq.jsonObject as? [String: Any] else {
                    completion(self.errorResponse(
                        statusCode: 400,
                        message: "Invalid JSON body"
                    ))
                    return
                }

                guard let messages = json["messages"] as? [[String: Any]] else {
                    completion(self.errorResponse(
                        statusCode: 400,
                        message: "'messages' array is required"
                    ))
                    return
                }

                let stream = json["stream"] as? Bool ?? false
                let maxTokens = json["max_tokens"] as? Int ?? 2048

                // Engine concurrency gate
                guard self.requestSemaphore.wait(timeout: .now() + 0.3) == .success else {
                    completion(self.errorResponse(
                        statusCode: 429,
                        message: "Engine is busy — only one request at a time."
                    ))
                    return
                }

                // Build prompt from messages (Qwen chat template).
                let prompt = Self.buildQwenPrompt(from: messages)

                // Dispatch inference off the GCDWebServer thread.
                DispatchQueue.global(qos: .userInitiated).async { [weak self, weak engine] in
                    defer { self?.requestSemaphore.signal() }
                    guard let self, let engine else { return }

                    if stream {
                        completion(self.streamingResponse(
                            prompt: prompt,
                            maxTokens: maxTokens,
                            engine: engine
                        ))
                    } else {
                        completion(self.nonStreamingResponse(
                            prompt: prompt,
                            maxTokens: maxTokens,
                            engine: engine
                        ))
                    }
                }
            }
        )

        // Start the server.
        let success = server.start(withPort: port, bonjourName: "Flash-MoE API")
        if success {
            webServer = server
            isRunning = true
            let ip = Self.primaryIPAddress() ?? "127.0.0.1"
            boundURL = "http://\(ip):\(port)"
            print("[APIServer] listening on \(boundURL ?? "unknown")")
        } else {
            print("[APIServer] failed to bind port \(port)")
        }
    }

    func stop() {
        webServer?.stop()
        webServer = nil
        isRunning = false
        boundURL = nil
    }

    // MARK: - Auth + helpers

    private func validateAuth(_ request: GCDWebServerRequest) -> Bool {
        guard let auth = request.headers["Authorization"] as? String ??
                          request.headers["authorization"] as? String else {
            return false
        }
        return auth == "Bearer \(apiKey)"
    }

    private func unauthResponse() -> GCDWebServerResponse {
        let body: [String: Any] = ["error": ["message": "Unauthorized — expected Bearer 123456"]]
        let resp = GCDWebServerDataResponse(jsonObject: body) ?? GCDWebServerResponse()
        resp.statusCode = 401
        return resp
    }

    private func errorResponse(statusCode: Int, message: String) -> GCDWebServerResponse {
        let body: [String: Any] = ["error": ["message": message]]
        let resp = GCDWebServerDataResponse(jsonObject: body) ?? GCDWebServerResponse()
        resp.statusCode = statusCode
        return resp
    }

    // Format an OpenAI messages array as a Qwen-style chat prompt.
    private static func buildQwenPrompt(from messages: [[String: Any]]) -> String {
        var prompt = ""
        for msg in messages {
            let role = (msg["role"] as? String) ?? "user"
            let content: String
            if let text = msg["content"] as? String {
                content = text
            } else if let parts = msg["content"] as? [[String: Any]] {
                content = parts.compactMap { $0["text"] as? String }
                    .joined(separator: " ")
            } else {
                content = ""
            }
            prompt += "<|im_start|>\(role)\n\(content)<|im_end|>\n"
        }
        prompt += "<|im_start|>assistant\n"
        return prompt
    }

    // MARK: - Streaming (SSE) response

    private func streamingResponse(
        prompt: String,
        maxTokens: Int,
        engine: FlashMoEEngine
    ) -> GCDWebServerResponse {
        let actualName = engine.modelInfo?.name ?? ""
        let requestID = "chatcmpl-\(UUID().uuidString)"
        let created = Int(Date().timeIntervalSince1970)
        let tokenStream = engine.generate(prompt: prompt, maxTokens: maxTokens)

        // Box mutable state so the async stream block can safely mutate it
        // from multiple asynchronous invocations of the GCDWebServer callback.
        let stateBox = StateBox()
        stateBox.iterator = tokenStream.makeAsyncIterator()

        return GCDWebServerStreamedResponse(
            contentType: "text/event-stream",
            asyncStreamBlock: { completion in
                Task { @Sendable in
                    if stateBox.didSendStop {
                        completion(Data(), nil)
                        return
                    }

                    if let token = await stateBox.iterator?.next() {
                        let clean = token.text
                            .replacingOccurrences(of: "<|im_end|>", with: "")
                            .replacingOccurrences(of: "<|im_start|>", with: "")
                            .replacingOccurrences(of: "<|endoftext|>", with: "")
                        if let chunk = Self.sseChunk(
                            requestID: requestID,
                            created: created,
                            model: self.exposedModelID,
                            actualName: actualName,
                            content: clean
                        ) {
                            completion(chunk, nil)
                            return
                        }
                    }

                    // Iterator exhausted — emit [DONE] and mark terminal.
                    stateBox.didSendStop = true
                    if let tail = Self.sseDoneChunk(
                        requestID: requestID,
                        created: created,
                        model: self.exposedModelID,
                        actualName: actualName
                    ) {
                        completion(tail, nil)
                    } else {
                        completion(Data(), nil)
                    }
                }
            }
        )
    }

    // Actor-like box to hold mutable state shared across async stream
    // callbacks. We don't need strict synchronization — GCDWebServer
    // serializes these callbacks anyway — but Swift 6's concurrency
    // checker does.
    private final class StateBox {
        var iterator: AsyncStream<GenerationToken>.AsyncIterator?
        var didSendStop: Bool = false
    }

    private static func sseChunk(
        requestID: String,
        created: Int,
        model: String,
        actualName: String,
        content: String
    ) -> Data? {
        let body: [String: Any] = [
            "id": requestID,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "actual_model": actualName,
            "choices": [[
                "delta": ["content": content],
                "index": 0,
                "finish_reason": NSNull()
            ]]
        ]
        return sseLine(from: body)
    }

    private static func sseDoneChunk(
        requestID: String,
        created: Int,
        model: String,
        actualName: String
    ) -> Data? {
        let stop: [String: Any] = [
            "id": requestID,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "actual_model": actualName,
            "choices": [[
                "delta": [:],
                "index": 0,
                "finish_reason": "stop"
            ]]
        ]
        guard var data = sseLine(from: stop) else { return nil }
        if let done = "data: [DONE]\n\n".data(using: .utf8) {
            data.append(done)
        }
        return data
    }

    private static func sseLine(from jsonObject: [String: Any]) -> Data? {
        guard JSONSerialization.isValidJSONObject(jsonObject) else { return nil }
        do {
            let json = try JSONSerialization.data(withJSONObject: jsonObject)
            var out = Data()
            out.append("data: ".data(using: .utf8)!)
            out.append(json)
            out.append("\n\n".data(using: .utf8)!)
            return out
        } catch {
            return nil
        }
    }

    // MARK: - Non-streaming response

    private func nonStreamingResponse(
        prompt: String,
        maxTokens: Int,
        engine: FlashMoEEngine
    ) -> GCDWebServerResponse {
        let actualName = engine.modelInfo?.name ?? ""
        let requestID = "chatcmpl-\(UUID().uuidString)"
        let created = Int(Date().timeIntervalSince1970)

        let stream = engine.generate(prompt: prompt, maxTokens: maxTokens)

        // Collect tokens synchronously (running on a background thread).
        let sema = DispatchSemaphore(value: 0)
        var fullText = ""
        var tokenCount = 0

        Task {
            for await token in stream {
                let clean = token.text
                    .replacingOccurrences(of: "<|im_end|>", with: "")
                    .replacingOccurrences(of: "<|im_start|>", with: "")
                    .replacingOccurrences(of: "<|endoftext|>", with: "")
                fullText += clean
                tokenCount += 1
            }
            sema.signal()
        }
        sema.wait()

        let body: [String: Any] = [
            "id": requestID,
            "object": "chat.completion",
            "created": created,
            "model": exposedModelID,
            "actual_model": actualName,
            "choices": [[
                "index": 0,
                "message": [
                    "role": "assistant",
                    "content": fullText
                ],
                "finish_reason": "stop"
            ]],
            "usage": [
                "completion_tokens": tokenCount,
                "total_tokens": tokenCount
            ]
        ]

        return GCDWebServerDataResponse(jsonObject: body)
            ?? GCDWebServerDataResponse(text: "{}")!
    }

    // MARK: - IP detection
    //
    // Naively iterating getifaddrs() and returning the first non-loopback IPv4
    // frequently picks the wrong one on iOS (pdp_ip0 / utun0 / hotspot bridge).
    // We iterate all interfaces and prefer:
    //   1. en0 / en1  (iPhone's Wi-Fi interface)
    //   2. private-address-space IPv4 (192.168.* / 10.* / 172.16-31.*)
    //   3. any other up & running IPv4 as a fallback

    private static func primaryIPAddress() -> String? {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0 else { return nil }
        defer { freeifaddrs(ifaddr) }
        guard let first = ifaddr else { return nil }

        var candidates: [(name: String, addr: String)] = []

        for ptr in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let interface = ptr.pointee
            let flags = Int32(interface.ifa_flags)

            // Must be up / running, not loopback
            guard flags & (IFF_UP | IFF_RUNNING) != 0,
                  flags & IFF_LOOPBACK == 0 else { continue }
            guard let sa = interface.ifa_addr else { continue }
            guard sa.pointee.sa_family == AF_INET else { continue }

            var hostname = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            guard getnameinfo(
                sa,
                socklen_t(sa.pointee.sa_len),
                &hostname,
                socklen_t(hostname.count),
                nil,
                0,
                NI_NUMERICHOST
            ) == 0 else { continue }

            let ip = String(cString: hostname)
            guard let namePtr = interface.ifa_name else { continue }
            let ifname = String(cString: namePtr)

            candidates.append((ifname, ip))
        }

        // Priority 1: Wi-Fi interface (en0 on iPhone)
        if let wifi = candidates.first(where: { $0.name == "en0" }) {
            return wifi.addr
        }

        // Priority 2: any private-range IPv4 (192.168 / 10 / 172.16-31)
        if let lan = candidates.first(where: { isPrivateIP($0.addr) }) {
            return lan.addr
        }

        // Fallback: first candidate (e.g. when the phone has internet only via cell)
        return candidates.first?.addr
    }

    private static func isPrivateIP(_ ip: String) -> Bool {
        ip.hasPrefix("192.168.") || ip.hasPrefix("10.")
        || ip.hasPrefix("172.16.") || ip.hasPrefix("172.17.")
        || ip.hasPrefix("172.18.") || ip.hasPrefix("172.19.")
        || ip.hasPrefix("172.20.") || ip.hasPrefix("172.21.")
        || ip.hasPrefix("172.22.") || ip.hasPrefix("172.23.")
        || ip.hasPrefix("172.24.") || ip.hasPrefix("172.25.")
        || ip.hasPrefix("172.26.") || ip.hasPrefix("172.27.")
        || ip.hasPrefix("172.28.") || ip.hasPrefix("172.29.")
        || ip.hasPrefix("172.30.") || ip.hasPrefix("172.31.")
    }
}
