# Uninstalling JARVIS Completely (macOS)

This guide removes **every** JARVIS file, background service, compiled helper, local AI model, SQLite database, log, and macOS permission from your MacBook.

> **Warning:** Deleting these files is permanent. Run these commands yourself in Terminal only when you are ready to completely remove JARVIS.

---

## Before You Start (Optional Backup)

If you want to keep your saved memories, reminders, or configuration before deleting:

```bash
mkdir -p ~/jarvis_backup
cp ~/Desktop/JARVIS/data/jarvis.db ~/jarvis_backup/ 2>/dev/null || true
cp ~/Desktop/JARVIS/.env ~/jarvis_backup/ 2>/dev/null || true
```

*(Delete `~/jarvis_backup` later once you no longer need it—and never commit `.env` or `jarvis.db` to Git.)*

---

## Step 1 — Stop & Uninstall the Background Service

First, stop and unregister the `com.jarvis.assistant` macOS LaunchAgent using JARVIS itself:

```bash
cd ~/Desktop/JARVIS && .venv/bin/python main.py --service-uninstall
```

### Manual fallback (if `.venv` is already missing or `--service-uninstall` fails)

```bash
launchctl bootout gui/$(id -u)/com.jarvis.assistant 2>/dev/null || true
pkill -f "JarvisHUD" 2>/dev/null || true
pkill -f "JarvisPCMPlayer" 2>/dev/null || true
pkill -f "JARVIS/main.py" 2>/dev/null || true
```

---

## Step 2 — Remove macOS Helper Files, App Bundle, Plist & Service Logs

Remove everything installed outside `~/Desktop/JARVIS`:

```bash
rm -f ~/Library/LaunchAgents/com.jarvis.assistant.plist
rm -rf ~/Applications/JARVIS.app
rm -rf ~/Library/Application\ Support/JARVIS
rm -rf ~/Library/Logs/JARVIS
```

What each path holds:
- `~/Library/LaunchAgents/com.jarvis.assistant.plist` — auto-start background service definition
- `~/Applications/JARVIS.app` — app wrapper used for macOS Microphone/Folder permissions
- `~/Library/Application Support/JARVIS` — compiled `JarvisHUD` / `JarvisPCMPlayer` binaries and HUD assets
- `~/Library/Logs/JARVIS` — `service.out.log` and `service.err.log`

---

## Step 3 — Delete the Main JARVIS Project Folder

This deletes all source code, `.venv`, downloaded wake-word/Whisper/Piper models, `.env`, local SQLite memory (`data/jarvis.db`), TLS certs (if any), and runtime logs (`logs/jarvis.log`):

```bash
cd ~ && rm -rf ~/Desktop/JARVIS
```

*(If you also want to remove the VS Code workspace or any separate backup folder you created, delete `~/jarvis_backup` too.)*

---

## Step 4 — Clear macOS Privacy & Security Permissions (Optional)

macOS stores app permissions separately from files. You can remove JARVIS entries manually in:

1. **System Settings → Privacy & Security → Microphone** — toggle off / remove **JARVIS**
2. **System Settings → Privacy & Security → Files and Folders** — toggle off / remove **JARVIS**
3. **System Settings → Privacy & Security → Automation** — toggle off / remove **JARVIS**

You can also reset JARVIS's Microphone permission entry from Terminal:

```bash
tccutil reset Microphone com.jarvis.assistant
```

*(Only reset `com.jarvis.assistant`—do not reset Terminal or VS Code unless you intend to re-grant them.)*

---

## Step 5 — Optional Security & Remote Cleanup

1. **Revoke your API key:** If you no longer plan to use your Gemini key (or any other key you placed in `.env`), delete or revoke it in [Google AI Studio](https://aistudio.google.com/apikey) (and OpenAI/Anthropic dashboards if used).
2. **Delete the GitHub repo (optional):** If you also want to remove the remote copy, go to `https://github.com/Arjunjayraj/JARVIS` → **Settings** → **Danger Zone** → **Delete this repository**.
3. **Unpair Android (optional):** If you set up Termux or an Android companion shortcut/script, delete those scripts/tokens on the phone too.

---

## Step 6 — Verify Complete Removal

Run these checks in Terminal:

```bash
# Should print nothing
launchctl list | grep -i jarvis
ps aux | grep -i jarvis | grep -v grep

# Every path should report "No such file or directory"
ls -ld \
  ~/Desktop/JARVIS \
  ~/Applications/JARVIS.app \
  ~/Library/Application\ Support/JARVIS \
  ~/Library/Logs/JARVIS \
  ~/Library/LaunchAgents/com.jarvis.assistant.plist
```

If none of the processes or paths appear, JARVIS has been completely removed from your MacBook.
