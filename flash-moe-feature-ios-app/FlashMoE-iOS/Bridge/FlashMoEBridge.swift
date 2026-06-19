/*
 * FlashMoEBridge.swift — Async Swift wrapper for the FlashMoE C engine
 *
 * Provides a Swift-native interface with:
 * - AsyncStream for token-by-token generation
 * - Observable properties for SwiftUI integration
 * - Automatic background thread management
 */

import Foundation
import Observation

// MARK: - Data Types

/// Generation result with streaming tokens
struct GenerationToken {
    let text: String
    let tokenId: Int
    let tokensGenerated: Int
    let tokensPerSecond: Double
}

/// Model information after loading
struct ModelInfo {
    let name: String
    let numLayers: Int
    let numExperts: Int
    let activeExpertsK: Int
    let hiddenDim: Int
    let vocabSize: Int
    let weightFileBytes: UInt64
    let expertFileBytes: UInt64
    let metalBufferBytes: UInt64

    var weightFileMB: Double { Double(weightFileBytes) / 1_048_576 }
    var expertFileMB: Double { Double(expertFileBytes) / 1_048_576 }
    var totalSizeMB: Double { weightFileMB + expertFileMB }
}

/// Engine state for UI binding
enum EngineState: Equatable {
    case idle
    case loading
    case ready
    case generating
    case error(String)
}

// MARK: - FlashMoEEngine (Observable)

@Observable
final class FlashMoEEngine: @unchecked Sendable {
    static let shared = FlashMoEEngine()

    // Observable state for SwiftUI
    private(set) var state: EngineState = .idle
    private(set) var modelInfo: ModelInfo?
    private(set) var tokensPerSecond: Double = 0
    private(set) var tokensGenerated: Int = 0
    private(set) var timeToFirstToken: Double = 0
    /// Total lifetime tokens served via the API (for UI display)
    private(set) var totalTokensServed: Int64 = 0
    /// API request counter for UI display
    private(set) var apiRequestsServed: Int64 = 0

    // Private engine state
    private var context: OpaquePointer?  // FlashMoEContext*
    private let engineQueue = DispatchQueue(label: "com.flashmoe.engine", qos: .userInitiated)
    private var isGenerating = false

    /// Serializes access to the underlying C context. The engine is strictly
    /// single-threaded: two concurrent `generate()` calls would corrupt state
    /// and crash. Any public API that touches `context` must acquire this lock.
    private let engineLock = NSLock()

    private init() {}

    deinit {
        if let ctx = context {
            flashmoe_destroy(ctx)
        }
    }

    // MARK: - Model Loading

    /// Load a model from the given path. Runs on a background thread.
    func loadModel(at path: String, maxContext: Int = 0, thinkBudget: Int = 2048,
                   useTiered: Bool = false, cacheIOSplit: Int = 1,
                   verbose: Bool = false) async throws {
        guard state != .loading && state != .generating else {
            throw FlashMoEError.busy
        }

        await MainActor.run { state = .loading }

        return try await withCheckedThrowingContinuation { continuation in
            engineQueue.async { [weak self] in
                guard let self else {
                    continuation.resume(throwing: FlashMoEError.engineDestroyed)
                    return
                }

                // Create context if needed
                if self.context == nil {
                    self.context = flashmoe_create()
                }
                guard let ctx = self.context else {
                    DispatchQueue.main.async { self.state = .error("Failed to create engine context") }
                    continuation.resume(throwing: FlashMoEError.initFailed)
                    return
                }

                // Configure
                var config = FlashMoEConfig()
                let pathCStr = (path as NSString).utf8String
                config.model_path = pathCStr
                config.max_context = Int32(maxContext)
                config.think_budget = Int32(thinkBudget)
                config.use_tiered = useTiered ? 1 : 0
                config.cache_io_split = Int32(cacheIOSplit)
                config.verbose = verbose ? 1 : 0

                // Load
                let result = flashmoe_load(ctx, &config)
                if result != 0 {
                    let error = String(cString: flashmoe_last_error(ctx))
                    DispatchQueue.main.async { self.state = .error(error) }
                    continuation.resume(throwing: FlashMoEError.loadFailed(error))
                    return
                }

                // Get stats for model info
                var stats = FlashMoEStats()
                flashmoe_get_stats(ctx, &stats)

                let modelName = withUnsafePointer(to: &stats.model_name) {
                    $0.withMemoryRebound(to: CChar.self, capacity: 256) { String(cString: $0) }
                }
                let info = ModelInfo(
                    name: modelName,
                    numLayers: Int(stats.num_layers),
                    numExperts: Int(stats.num_experts),
                    activeExpertsK: Int(stats.active_experts_k),
                    hiddenDim: Int(stats.hidden_dim),
                    vocabSize: Int(stats.vocab_size),
                    weightFileBytes: UInt64(stats.weight_file_bytes),
                    expertFileBytes: UInt64(stats.expert_file_bytes),
                    metalBufferBytes: UInt64(stats.metal_buffer_bytes)
                )

                DispatchQueue.main.async {
                    self.modelInfo = info
                    self.state = .ready
                }
                continuation.resume()
            }
        }
    }

    /// Unload the current model
    func unloadModel() {
        guard let ctx = context else { return }
        engineQueue.sync {
            flashmoe_unload(ctx)
        }
        modelInfo = nil
        state = .idle
    }

    // MARK: - Generation

    /// Generate tokens from a prompt, returning an AsyncStream of tokens.
    /// Thread-safe: if the engine is already generating on another call,
    /// the returned stream finishes immediately (no tokens, no crash).
    func generate(prompt: String, maxTokens: Int = 200) -> AsyncStream<GenerationToken> {
        AsyncStream { continuation in
            // Fast-path exclusive lock. The underlying C engine shares a single
            // FlashMoEContext; two concurrent generate() calls would scribble
            // KV cache / hidden buffers and crash.
            guard engineLock.try() else {
                continuation.finish()
                return
            }
            defer { engineLock.unlock() }

            guard let ctx = context, state == .ready || state == .generating else {
                continuation.finish()
                return
            }

            DispatchQueue.main.async {
                self.state = .generating
                self.tokensGenerated = 0
                self.tokensPerSecond = 0
                self.isGenerating = true
            }

            // Set up cancellation
            nonisolated(unsafe) let ctxForCancel = ctx
            continuation.onTermination = { @Sendable _ in
                flashmoe_cancel(ctxForCancel)
            }

            // Run blocking C call synchronously on the caller thread (we are
            // already serialized by the lock; the DispatchQueue below is a
            // historical detail that can be revisited).
            let userDataPtr = Unmanaged.passRetained(
                TokenCallbackContext(continuation: continuation, engine: self)
            ).toOpaque()

            _ = flashmoe_generate(
                ctx,
                prompt,
                Int32(maxTokens),
                { tokenText, tokenId, tokensGenerated, tokensPerSecond, userData -> Int32 in
                    guard let userData else { return 1 }
                    let context = Unmanaged<TokenCallbackContext>.fromOpaque(userData)
                        .takeUnretainedValue()

                    guard let text = tokenText else { return 0 }
                    let token = GenerationToken(
                        text: String(cString: text),
                        tokenId: Int(tokenId),
                        tokensGenerated: Int(tokensGenerated),
                        tokensPerSecond: tokensPerSecond
                    )

                    if let engine = context.engine {
                        DispatchQueue.main.async {
                            engine.tokensGenerated = Int(tokensGenerated)
                            engine.tokensPerSecond = tokensPerSecond
                        }
                    }

                    context.continuation.yield(token)
                    return 0
                },
                userDataPtr
            )

            Unmanaged<TokenCallbackContext>.fromOpaque(userDataPtr).release()

            var stats = FlashMoEStats()
            flashmoe_get_stats(ctx, &stats)

            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.timeToFirstToken = stats.ttft_ms
                self.tokensPerSecond = stats.tokens_per_second
                self.tokensGenerated = Int(stats.tokens_generated)
                self.totalTokensServed += Int64(stats.tokens_generated)
                self.apiRequestsServed += 1
                self.state = .ready
                self.isGenerating = false
            }

            continuation.finish()
        }
    }

    /// Generate continuation — reuses KV cache from previous turns.
    /// Thread-safe: returns an empty (finished) stream if the engine is busy.
    func generateContinuation(userMessage: String, maxTokens: Int = 200) -> AsyncStream<GenerationToken> {
        AsyncStream { continuation in
            guard engineLock.try() else {
                continuation.finish()
                return
            }
            defer { engineLock.unlock() }

            guard let ctx = context, state == .ready || state == .generating else {
                continuation.finish()
                return
            }

            DispatchQueue.main.async {
                self.state = .generating
                self.tokensGenerated = 0
                self.tokensPerSecond = 0
                self.isGenerating = true
            }

            nonisolated(unsafe) let ctxForCancel = ctx
            continuation.onTermination = { @Sendable _ in
                flashmoe_cancel(ctxForCancel)
            }

            let userDataPtr = Unmanaged.passRetained(
                TokenCallbackContext(continuation: continuation, engine: self)
            ).toOpaque()

            let result = flashmoe_generate_continuation(
                ctx,
                userMessage,
                Int32(maxTokens),
                { tokenText, tokenId, tokensGenerated, tokensPerSecond, userData -> Int32 in
                    guard let userData else { return 1 }
                    let context = Unmanaged<TokenCallbackContext>.fromOpaque(userData)
                        .takeUnretainedValue()

                    guard let text = tokenText else { return 0 }
                    let token = GenerationToken(
                        text: String(cString: text),
                        tokenId: Int(tokenId),
                        tokensGenerated: Int(tokensGenerated),
                        tokensPerSecond: tokensPerSecond
                    )

                    if let engine = context.engine {
                        DispatchQueue.main.async {
                            engine.tokensGenerated = Int(tokensGenerated)
                            engine.tokensPerSecond = tokensPerSecond
                        }
                    }

                    context.continuation.yield(token)
                    return 0
                },
                userDataPtr
            )

            Unmanaged<TokenCallbackContext>.fromOpaque(userDataPtr).release()

            if result == -2 {
                DispatchQueue.main.async { [weak self] in
                    self?.state = .ready
                    self?.isGenerating = false
                }
                continuation.finish()
                return
            }

            var stats = FlashMoEStats()
            flashmoe_get_stats(ctx, &stats)

            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.timeToFirstToken = stats.ttft_ms
                self.tokensPerSecond = stats.tokens_per_second
                self.tokensGenerated = Int(stats.tokens_generated)
                self.totalTokensServed += Int64(stats.tokens_generated)
                self.apiRequestsServed += 1
                self.state = .ready
                self.isGenerating = false
            }

            continuation.finish()
        }
    }

    /// Whether the engine has conversation state that can be continued
    var canContinue: Bool {
        guard let ctx = context else { return false }
        return flashmoe_turn_count(ctx) > 0
    }

    /// Cancel an in-progress generation (idempotent and thread-safe).
    func cancel() {
        engineLock.lock()
        defer { engineLock.unlock() }
        guard let ctx = context, isGenerating else { return }
        flashmoe_cancel(ctx)
    }

    /// Reset conversation state (KV cache, attention state).
    func reset() {
        engineLock.lock()
        defer { engineLock.unlock() }
        guard let ctx = context else { return }
        flashmoe_reset(ctx)
    }

    // MARK: - Model Validation

    /// Check if a model directory contains a valid Flash-MoE model
    static func validateModel(at path: String) -> Bool {
        return flashmoe_validate_model(path) == 0
    }
}

// MARK: - Helper Types

/// Bridging class to pass Swift state through C void* callback
private final class TokenCallbackContext {
    let continuation: AsyncStream<GenerationToken>.Continuation
    weak var engine: FlashMoEEngine?

    init(continuation: AsyncStream<GenerationToken>.Continuation, engine: FlashMoEEngine?) {
        self.continuation = continuation
        self.engine = engine
    }
}

/// Errors from the Flash-MoE engine
enum FlashMoEError: LocalizedError {
    case busy
    case engineDestroyed
    case initFailed
    case loadFailed(String)
    case generateFailed(String)
    case notLoaded

    var errorDescription: String? {
        switch self {
        case .busy: return "Engine is busy"
        case .engineDestroyed: return "Engine was destroyed"
        case .initFailed: return "Failed to initialize engine"
        case .loadFailed(let msg): return "Failed to load model: \(msg)"
        case .generateFailed(let msg): return "Generation failed: \(msg)"
        case .notLoaded: return "No model loaded"
        }
    }
}
