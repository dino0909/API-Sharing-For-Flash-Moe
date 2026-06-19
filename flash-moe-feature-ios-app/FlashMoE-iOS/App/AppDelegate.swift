#if canImport(UIKit) && !isMacro
/*
 * AppDelegate.swift — Background URL session + local HTTP API server
 *
 * - Handles URL session background events (existing model download flow).
 * - Starts the APIServer (GCDWebServer, port 8080) once the app launches
 *   so other devices on the LAN can call the on-device LLM.
 */

import UIKit

class AppDelegate: NSObject, UIApplicationDelegate {
    func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil
    ) -> Bool {
        // Start the local HTTP API server (OpenAI Chat Completions style).
        // Auth:  Bearer 123456
        // Model: "123456"  (currently loaded model on the device)
        Task { @MainActor in
            APIServer.shared.start(with: .shared)
        }
        return true
    }

    func applicationWillTerminate(_ application: UIApplication) {
        Task { @MainActor in
            APIServer.shared.stop()
        }
    }

    func application(
        _ application: UIApplication,
        handleEventsForBackgroundURLSession identifier: String,
        completionHandler: @escaping () -> Void
    ) {
        if identifier == "com.flashmoe.model-download" {
            DownloadManager.shared.backgroundCompletionHandler = completionHandler
        }
    }
}
#endif
