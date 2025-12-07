# dashboard_ui.py  — modern dark UI, UI-only launcher
import subprocess
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext
import os
import signal
from pathlib import Path

# ---------- Resolve project root & prefer venv python ----------
PROJECT_ROOT = Path(__file__).resolve().parent
if os.name == "nt":
    VENV_PY = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
else:
    VENV_PY = PROJECT_ROOT / ".venv" / "bin" / "python"
PY_EXE = str(VENV_PY) if VENV_PY.exists() else sys.executable

# ---------- Game entry points (updated to your layout) ----------
# We set cwd to each game's folder, so the command is just the file.
PARTY_CHARADES_CMD = [PY_EXE, "party_charades_cv.py"]
DUCK_HUNT_CMD      = [PY_EXE, "duck_hunt_overlay.py"]

PARTY_CHARADES_CWD = str(PROJECT_ROOT / "ui_overlay_charades")
DUCK_HUNT_CWD      = str(PROJECT_ROOT / "ui")

OCR_SCRIPT = "OCRDemo.py"
OCR_CWD    = str(PROJECT_ROOT / "poc" / "Garrett")

GESTURE_SCRIPT = "gesture_websocket_client.py"
GESTURE_CWD    = str(PROJECT_ROOT / "ml_model")

OCR_CMD = [PY_EXE, OCR_SCRIPT]
GESTURE_CMD = [PY_EXE, GESTURE_SCRIPT]
# ---------------------------------------------------------------


# ====================== Styling helpers ========================
DARK_BG     = "#0f1115"
CARD_BG     = "#151923"
ACCENT      = "#6ee7ff"
ACCENT_HOVER= "#94f0ff"
FG_MAIN     = "#e6e6e6"
FG_MUTED    = "#9aa3ac"
BORDER      = "#232a36"
BADGE       = "#1f6feb"

def apply_dark_theme(root: tk.Tk):
    root.configure(bg=DARK_BG)
    style = ttk.Style()
    # Use 'clam' for better theming control
    style.theme_use("clam")

    # Base colors
    style.configure(".", background=DARK_BG, foreground=FG_MAIN, fieldbackground=CARD_BG)

    # Frames & LabelFrames
    style.configure("Card.TFrame", background=CARD_BG, relief="flat", borderwidth=1)
    style.configure("Soft.TFrame", background=DARK_BG)
    style.configure("Card.TLabelframe", background=DARK_BG, bordercolor=BORDER, relief="flat")
    style.configure("Card.TLabelframe.Label", background=DARK_BG, foreground=FG_MUTED)

    # Labels
    style.configure("Title.TLabel", background=DARK_BG, foreground=FG_MAIN, font=("Segoe UI", 18, "bold"))
    style.configure("Subtitle.TLabel", background=DARK_BG, foreground=FG_MUTED, font=("Segoe UI", 10))
    style.configure("CardTitle.TLabel", background=CARD_BG, foreground=FG_MAIN, font=("Segoe UI Semibold", 14))
    style.configure("Muted.TLabel", background=DARK_BG, foreground=FG_MUTED)

    # Buttons
    style.configure("Accent.TButton",
                    font=("Segoe UI Semibold", 11),
                    padding=10,
                    background=ACCENT,
                    foreground="#001018",
                    borderwidth=0)
    style.map("Accent.TButton",
              background=[("active", ACCENT_HOVER)],
              relief=[("pressed", "sunken"), ("!pressed", "flat")])

    style.configure("Ghost.TButton",
                    font=("Segoe UI", 10),
                    padding=8,
                    background="#1a2030",
                    foreground=FG_MAIN,
                    borderwidth=0)
    style.map("Ghost.TButton",
              background=[("active", "#252d42")])

    # Text (log) widget colors happen via direct config later
    return style
# ===============================================================


class ProcessGroup:
    """Manage a child process (start/stop/read stdout) cleanly."""
    def __init__(self):
        self.proc = None
        self._creationflags = 0
        if os.name == "nt":
            self._creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

    def start(self, cmd, cwd=None):
        self.stop()
        self.proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            creationflags=self._creationflags
        )

    def is_running(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc and self.is_running():
            try:
                if os.name == "nt":
                    try:
                        self.proc.send_signal(signal.CTRL_BREAK_EVENT)
                        time.sleep(0.25)
                    except Exception:
                        pass
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            except Exception:
                pass
        self.proc = None

    def read_available_output(self):
        if not self.proc or not self.proc.stdout:
            return ""
        out = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            out.append(line)
        return "".join(out)


class GameCard(ttk.Frame):
    """Pretty 'card' with title, description and start button."""
    def __init__(self, master, title, emoji, blurb, button_text, command):
        super().__init__(master, style="Card.TFrame")
        self.configure(borderwidth=1)
        # inner padding frame (for rounded-ish look)
        container = ttk.Frame(self, style="Card.TFrame")
        container.pack(fill="both", expand=True, padx=12, pady=12)

        title_row = ttk.Frame(container, style="Card.TFrame")
        title_row.pack(fill="x")

        icon = ttk.Label(title_row, text=emoji, style="CardTitle.TLabel", font=("Segoe UI Emoji", 18))
        icon.pack(side="left", padx=(0, 8))

        title_lbl = ttk.Label(title_row, text=title, style="CardTitle.TLabel")
        title_lbl.pack(side="left")

        desc = ttk.Label(container, text=blurb, style="Subtitle.TLabel", wraplength=460, justify="left")
        desc.pack(anchor="w", pady=(8, 14))

        btn = ttk.Button(container, text=button_text, style="Accent.TButton", command=command)
        btn.pack(anchor="w")

        # hover outline effect
        self.bind("<Enter>", lambda e: self.configure(style="CardHover.TFrame"))
        self.bind("<Leave>", lambda e: self.configure(style="Card.TFrame"))
        container.bind("<Enter>", lambda e: self.configure(style="CardHover.TFrame"))
        container.bind("<Leave>", lambda e: self.configure(style="Card.TFrame"))


class Dashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CV Games Dashboard")
        self.geometry("920x620")
        self.minsize(860, 580)
        self.game = ProcessGroup()
        self.charades_ocr = ProcessGroup()
        self.charades_gesture = ProcessGroup()

        # Center window
        self.update_idletasks()
        W, H = 940, 640
        x = (self.winfo_screenwidth() // 2) - (W // 2)
        y = (self.winfo_screenheight() // 2) - (H // 2)
        self.geometry(f"{W}x{H}+{x}+{y}")

        style = apply_dark_theme(self)
        # subtle hover border style
        style.configure("CardHover.TFrame", background=CARD_BG, bordercolor=ACCENT, relief="solid", borderwidth=1)

        self._build_ui()

        # Tail logs
        self._stop_tail = threading.Event()
        self._tail_thread = threading.Thread(target=self._tail_logs_loop, daemon=True)
        self._tail_thread.start()

        # Close handler
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Shortcuts
        self.bind("<Key-p>", lambda e: self.launch_party_charades())
        self.bind("<Key-P>", lambda e: self.launch_party_charades())
        self.bind("<Key-d>", lambda e: self.launch_duck_hunt())
        self.bind("<Key-D>", lambda e: self.launch_duck_hunt())
        self.bind("<Control-q>", lambda e: self._on_close())
        self.bind("<Escape>", lambda e: self.stop_game())

        # First log lines
        self._append_log(f"[env] Python: {PY_EXE}\n")
        if ".venv" not in str(PY_EXE):
            self._append_log("[env] NOTE: not using .venv — start from venv or install deps in this interpreter.\n")

    def _build_ui(self):
        # Header
        header = ttk.Frame(self, style="Soft.TFrame")
        header.pack(fill="x", padx=20, pady=(16, 8))

        ttk.Label(header, text="Computer Vision Game Hub", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="Launch your game UIs. Start your backend separately.",
                  style="Subtitle.TLabel").pack(anchor="w", pady=(4, 0))

        # Cards row
        cards = ttk.Frame(self, style="Soft.TFrame")
        cards.pack(fill="x", padx=20, pady=8)

        party_text = ("Act it out! Reads your card with OCR and tracks motion.\n"
                      "Tip: Ensure Tesseract is installed and the path is set in the script.")
        duck_text = ("Classic aim-and-shoot overlay using hand/pose tracking.\n"
                     "Tip: Camera should be free (close other apps).")

        party = GameCard(cards, "Party Charades", "🎭",
                         party_text, "Play Party Charades  (P)", self.launch_party_charades)
        duck  = GameCard(cards, "Duck Hunt", "🦆",
                         duck_text, "Play Duck Hunt  (D)", self.launch_duck_hunt)

        party.pack(side="left", fill="both", expand=True, padx=(0, 10))
        duck.pack(side="left", fill="both", expand=True, padx=(10, 0))

        # Control row
        control = ttk.Frame(self, style="Soft.TFrame")
        control.pack(fill="x", padx=20, pady=(10, 4))
        ttk.Button(control, text="Stop Current Game (Esc)", style="Ghost.TButton",
                   command=self.stop_game).pack(side="left")
        ttk.Button(control, text="Exit (Ctrl+Q)", style="Ghost.TButton",
                   command=self._on_close).pack(side="left", padx=8)

        # Log area
        log_frame = ttk.Frame(self, style="Soft.TFrame")
        log_frame.pack(fill="both", expand=True, padx=20, pady=(8, 6))

        self.log = scrolledtext.ScrolledText(log_frame, height=14, wrap="word", font=("Consolas", 10))
        self.log.pack(fill="both", expand=True)
        # Dark text area palette
        self.log.configure(background="#0c0f14", foreground=FG_MAIN, insertbackground=FG_MAIN,
                           borderwidth=1, relief="solid", highlightthickness=0)

        # Status bar
        status = ttk.Frame(self, style="Soft.TFrame")
        status.pack(fill="x", padx=20, pady=(0, 12))
        self.status_label = ttk.Label(
            status,
            text=f"Ready • Using {('venv' if '.venv' in PY_EXE else 'system python')} • CWD: {PROJECT_ROOT}",
            style="Subtitle.TLabel"
        )
        self.status_label.pack(anchor="w")

    # ---------- game control ----------
    def launch_party_charades(self):
        self._append_log("[dashboard] launching Party Charades (UI + OCR + Gesture)\n")
        # just in case, stop previous
        self.stop_game()
        self._start_game(PARTY_CHARADES_CMD, PARTY_CHARADES_CWD, "Party Charades")
        self._start_charades_sensors()

    def launch_duck_hunt(self):
        self._start_game(DUCK_HUNT_CMD, DUCK_HUNT_CWD, "Duck Hunt")

    def _start_game(self, cmd, cwd, label):
        if self.game.is_running():
            self._append_log("[game] stopping previous game...\n")
            self.game.stop()
        self._append_log(f"[game] starting {label}: {' '.join(cmd)} (cwd={cwd})\n")
        self.game.start(cmd, cwd=cwd)
        self.status_label.config(text=f"Running: {label} • {('venv' if '.venv' in PY_EXE else 'system python')} • CWD: {PROJECT_ROOT}")

    def _start_charades_sensors(self):
        try:
            self._append_log(f"[charades] starting OCR process: {' '.join(OCR_CMD)} (cwd={OCR_CWD})\n")
            self.charades_ocr.start(OCR_CMD, cwd=OCR_CWD)
        except Exception as e:
            self._append_log(f"[charades] failed to start OCR process: {e}\n")

        try:
            self._append_log(f"[charades] starting Gesture process: {' '.join(GESTURE_CMD)} (cwd={GESTURE_CWD})\n")
            self.charades_gesture.start(GESTURE_CMD, cwd=GESTURE_CWD)
        except Exception as e:
            self._append_log(f"[charades] failed to start Gesture process: {e}\n")

    def stop_game(self):
        if self.game.is_running():
            self._append_log("[game] stopping current game...\n")
        self.game.stop()

        if self.charades_ocr.is_running():
            self._append_log("[charades] stopping OCR process...\n")
        self.charades_ocr.stop()

        if self.charades_gesture.is_running():
            self._append_log("[charades] stopping Gesture process...\n")
        self.charades_gesture.stop()

        self.status_label.config(text=f"Ready • Using {('venv' if '.venv' in PY_EXE else 'system python')} • CWD: {PROJECT_ROOT}")

    # ---------- logging ----------
    def _tail_logs_loop(self):
        while not self._stop_tail.is_set():
            out = self.game.read_available_output()
            if out:
                self._append_log(out)

            out = self.charades_ocr.read_available_output()
            if out:
                self._append_log(out)
            
            out = self.charades_gesture.read_available_output()
            if out:
                self._append_log(out)
                
            time.sleep(0.18)

    def _append_log(self, text):
        self.log.insert("end", text)
        self.log.see("end")

    # ---------- close ----------
    def _on_close(self):
        try:
            self.stop_game()
        finally:
            self._stop_tail.set()
            self.destroy()


if __name__ == "__main__":
    Dashboard().mainloop()
