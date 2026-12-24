import AVFoundation
import Cocoa
import WebKit

final class HUDAudioStreamer {
    private let queue = DispatchQueue(label: "com.jarvis.hud.audio")
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: 24000,
        channels: 1,
        interleaved: false
    )!
    private let onEvent: ([String: Any]) -> Void
    private var attached = false
    private var needsRestart = true
    private var pendingBuffers = 0
    private var queuedSamples = 0
    private var startedPlayback = false
    private var pendingEndId: String? = nil
    private let prebufferSamples = 1440 // ~60 ms @ 24 kHz

    init(onEvent: @escaping ([String: Any]) -> Void) {
        self.onEvent = onEvent
        NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: nil
        ) { [weak self] _ in
            guard let self = self else { return }
            self.queue.async {
                self.needsRestart = true
            }
        }
    }

    private func ensureRunning() -> Bool {
        if !attached {
            engine.attach(player)
            engine.connect(player, to: engine.mainMixerNode, format: format)
            attached = true
        }
        if !engine.isRunning || needsRestart {
            if engine.isRunning {
                player.stop()
                engine.stop()
            }
            do {
                engine.prepare()
                try engine.start()
                needsRestart = false
            } catch {
                onEvent(["action": "audio_error", "error": error.localizedDescription])
                return false
            }
        }
        return true
    }

    private func maybeFinishPendingEnd() {
        if pendingBuffers == 0 {
            startedPlayback = false
            queuedSamples = 0
            if let endId = pendingEndId {
                pendingEndId = nil
                onEvent(["action": "audio_done", "id": endId])
            }
        }
    }

    func enqueue(pcmBase64: String) {
        queue.async { [weak self] in
            guard let self = self else { return }
            guard let rawData = Data(base64Encoded: pcmBase64) else {
                return
            }
            let usableBytes = rawData.count - (rawData.count % 2)
            guard usableBytes >= 2 else { return }
            let frameCount = AVAudioFrameCount(usableBytes / 2)
            guard let buffer = AVAudioPCMBuffer(pcmFormat: self.format, frameCapacity: frameCount),
                  let channelData = buffer.floatChannelData?[0] else {
                return
            }
            buffer.frameLength = frameCount
            rawData.withUnsafeBytes { rawPtr in
                let src = rawPtr.bindMemory(to: UInt8.self)
                let count = Int(frameCount)
                for i in 0..<count {
                    let lo = UInt16(src[i * 2])
                    let hi = UInt16(src[i * 2 + 1]) << 8
                    let sample = Int16(bitPattern: lo | hi)
                    let val = Float(sample) / 32768.0
                    channelData[i] = max(-0.95, min(0.95, val))
                }
            }

            guard self.ensureRunning() else {
                return
            }

            self.pendingBuffers += 1
            self.queuedSamples += Int(frameCount)
            self.player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
                guard let self = self else { return }
                self.queue.async {
                    if self.pendingBuffers > 0 {
                        self.pendingBuffers -= 1
                    }
                    self.maybeFinishPendingEnd()
                }
            }

            if !self.startedPlayback && self.queuedSamples >= self.prebufferSamples {
                self.player.play()
                self.startedPlayback = true
            }
        }
    }

    func finishTurn(id: String) {
        queue.async { [weak self] in
            guard let self = self else { return }
            if self.pendingBuffers == 0 {
                self.startedPlayback = false
                self.queuedSamples = 0
                self.pendingEndId = nil
                self.onEvent(["action": "audio_done", "id": id])
                return
            }
            self.pendingEndId = id
            if !self.startedPlayback {
                if self.ensureRunning() {
                    self.player.play()
                    self.startedPlayback = true
                } else {
                    self.pendingBuffers = 0
                    self.queuedSamples = 0
                    self.pendingEndId = nil
                    self.onEvent(["action": "audio_done", "id": id])
                }
            }
        }
    }

    func stop() {
        queue.async { [weak self] in
            guard let self = self else { return }
            if self.attached {
                self.player.stop()
            }
            self.pendingBuffers = 0
            self.queuedSamples = 0
            self.startedPlayback = false
            if let endId = self.pendingEndId {
                self.pendingEndId = nil
                self.onEvent(["action": "audio_done", "id": endId])
            }
        }
    }
}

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
    private var audioStreamer: HUDAudioStreamer!

    init(htmlPath: String) {
        self.htmlPath = htmlPath
        super.init()
        self.audioStreamer = HUDAudioStreamer { [weak self] event in
            self?.emitStdout(event)
        }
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
            stdoutLock.lock()
            FileHandle.standardOutput.write(outData)
            stdoutLock.unlock()
        }
    }

    private let stdoutLock = NSLock()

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
            audioStreamer.stop()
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
                if let cmd = obj["cmd"] as? String {
                    if cmd == "audio_chunk" {
                        if let pcm = obj["pcm_b64"] as? String {
                            self?.audioStreamer.enqueue(pcmBase64: pcm)
                        }
                        continue
                    } else if cmd == "audio_end" {
                        let id = (obj["id"] as? String) ?? ""
                        self?.audioStreamer.finishTurn(id: id)
                        continue
                    } else if cmd == "audio_stop" {
                        self?.audioStreamer.stop()
                        continue
                    }
                }
                DispatchQueue.main.async {
                    self?.handleCommand(obj)
                }
            }
            DispatchQueue.main.async {
                self?.audioStreamer.stop()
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
