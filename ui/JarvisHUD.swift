import Cocoa
import WebKit

final class HUDPanel: NSPanel {
    override var canBecomeKey: Bool { return false }
    override var canBecomeMain: Bool { return false }
}

final class HUDAppDelegate: NSObject, NSApplicationDelegate, WKScriptMessageHandler {
    private var panel: HUDPanel!
    private var webView: WKWebView!
    private let htmlPath: String
    private var currentMode: String = "expanded"
    private let expandedSize = NSSize(width: 760, height: 485)
    private let orbSize = NSSize(width: 124, height: 124)

    init(htmlPath: String) {
        self.htmlPath = htmlPath
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)

        let startFrame = computeExpandedFrame()
        panel = HUDPanel(
            contentRect: startFrame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.isMovableByWindowBackground = true
        panel.hidesOnDeactivate = false

        let contentController = WKUserContentController()
        contentController.add(self, name: "jarvis")

        let config = WKWebViewConfiguration()
        config.userContentController = contentController

        webView = WKWebView(frame: NSRect(origin: .zero, size: startFrame.size), configuration: config)
        webView.autoresizingMask = [.width, .height]
        webView.setValue(false, forKey: "drawsBackground")
        webView.wantsLayer = true
        webView.layer?.backgroundColor = NSColor.clear.cgColor

        let htmlURL = URL(fileURLWithPath: htmlPath)
        webView.loadFileURL(htmlURL, allowingReadAccessTo: htmlURL.deletingLastPathComponent())

        panel.contentView = webView
        panel.orderOut(nil)

        startStdinLoop()
    }

    private func computeExpandedFrame() -> NSRect {
        let visible = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1280, height: 800)
        let x = visible.midX - expandedSize.width / 2.0
        let y = visible.midY - expandedSize.height / 2.0
        return NSRect(origin: NSPoint(x: x, y: y), size: expandedSize)
    }

    private func computeOrbFrame() -> NSRect {
        let visible = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1280, height: 800)
        let x = visible.maxX - orbSize.width - 28.0
        let y = visible.minY + 28.0
        return NSRect(origin: NSPoint(x: x, y: y), size: orbSize)
    }

    private func sendToJS(_ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
              let json = String(data: data, encoding: .utf8) else {
            return
        }
        webView.evaluateJavaScript("if (window.jarvisUpdate) { window.jarvisUpdate(\(json)); }", completionHandler: nil)
    }

    private func animateToFrame(_ target: NSRect, after: (() -> Void)? = nil) {
        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.28
            ctx.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            panel.animator().setFrame(target, display: true)
        }, completionHandler: after)
    }

    private func emitStdout(_ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
              var line = String(data: data, encoding: .utf8) else {
            return
        }
        line.append("\n")
        if let outData = line.data(using: .utf8) {
            FileHandle.standardOutput.write(outData)
        }
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any],
              let action = body["action"] as? String else {
            return
        }
        handleCommand(["cmd": action])
        emitStdout(["action": action])
    }

    private func handleCommand(_ dict: [String: Any]) {
        guard let cmd = dict["cmd"] as? String else { return }

        switch cmd {
        case "show":
            let requestedMode = (dict["mode"] as? String) ?? currentMode
            currentMode = (requestedMode == "orb") ? "orb" : "expanded"
            let targetFrame = (currentMode == "orb") ? computeOrbFrame() : computeExpandedFrame()
            panel.setFrame(targetFrame, display: true)
            panel.orderFrontRegardless()
            var jsPayload: [String: Any] = ["mode": currentMode]
            if let st = dict["state"] as? String { jsPayload["state"] = st }
            if let ut = dict["user_text"] as? String { jsPayload["user_text"] = ut }
            if let at = dict["assistant_text"] as? String { jsPayload["assistant_text"] = at }
            sendToJS(jsPayload)

        case "minimize":
            currentMode = "orb"
            sendToJS(["mode": "orb"])
            if !panel.isVisible {
                panel.setFrame(computeOrbFrame(), display: true)
                panel.orderFrontRegardless()
            } else {
                animateToFrame(computeOrbFrame())
            }

        case "expand":
            currentMode = "expanded"
            if !panel.isVisible {
                panel.setFrame(computeExpandedFrame(), display: true)
                panel.orderFrontRegardless()
                sendToJS(["mode": "expanded"])
            } else {
                animateToFrame(computeExpandedFrame()) { [weak self] in
                    self?.sendToJS(["mode": "expanded"])
                }
            }

        case "state":
            var jsPayload: [String: Any] = [:]
            if let st = dict["state"] as? String { jsPayload["state"] = st }
            if let ut = dict["user_text"] as? String { jsPayload["user_text"] = ut }
            if let at = dict["assistant_text"] as? String { jsPayload["assistant_text"] = at }
            if let mode = dict["mode"] as? String { jsPayload["mode"] = mode }
            sendToJS(jsPayload)

        case "hide":
            panel.orderOut(nil)

        case "quit":
            NSApp.terminate(nil)

        default:
            break
        }
    }

    private func startStdinLoop() {
        DispatchQueue.global(qos: .userInteractive).async { [weak self] in
            while let line = readLine(strippingNewline: true) {
                guard let data = line.data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                    continue
                }
                DispatchQueue.main.async {
                    self?.handleCommand(obj)
                }
            }
            DispatchQueue.main.async {
                NSApp.terminate(nil)
            }
        }
    }
}

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: JarvisHUD <path-to-hud.html>\n", stderr)
    exit(64)
}

let app = NSApplication.shared
let delegate = HUDAppDelegate(htmlPath: CommandLine.arguments[1])
app.delegate = delegate
app.run()
