"""
Sentinel Dispatch AI - Desktop Emergency Response Prototype
============================================================
Single-window Tkinter application demonstrating AI-first emergency response.
"""

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk
import tkintermapview
import threading
import json
import time
import uuid
import os
import sys
import queue
import numpy as np
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from audio_stream import AudioStream
from vosk_handler import VoskHandler
from speaker_manager import SpeakerManager
from gemini_analyzer import GeminiAnalyzer
from location_ai import LocationAnalyzer
from mysql_logger import MySQLLogger
from tts_engine import TTSEngine

# ═══════════════════════════════════════════════════════════
# Design Tokens — Dark Command Console Palette
# ═══════════════════════════════════════════════════════════
C = {
    # Surfaces
    "root":       "#0b0f17",   # App canvas
    "header":     "#0f1522",   # Top command bar
    "surface":    "#111827",   # Card surface
    "surface_alt": "#151e2f",  # Alternating row / inset panel
    "elevated":   "#1a2538",   # Pills / subtle badges
    "input":      "#0d1320",   # Transcript console background
    # Borders
    "border":     "#1f2b3f",   # Card hairline border
    "border_hi":  "#2e3f5c",   # Subtle divider / pill border
    # Text
    "txt":        "#f1f5f9",   # Primary headings & values
    "txt2":       "#cbd5e1",   # Body text
    "muted":      "#7c8ba1",   # Field labels & metadata
    "dim":        "#4b5a73",   # Placeholders & disabled
    # Semantic Accents
    "accent":     "#3b82f6",   # Primary brand blue
    "cyan":       "#38bdf8",   # Coordinates / speaker tag
    "green":      "#10b981",   # Listening / resolved / OK
    "amber":      "#f59e0b",   # Initializing / warning / high
    "red":        "#ef4444",   # Critical / alert / takeover
    "purple":     "#8b5cf6",   # Analyzing
    # Tinted Status Backgrounds
    "danger_bg":  "#2a1419",
    "danger_hover": "#dc2626",
    "success_bg": "#0e261f",
    "warn_bg":    "#2a2011",
    "info_bg":    "#12243d",
    "purple_bg":  "#1f1936",
}

TAKEOVER_SEC = 10
ANALYSIS_COOLDOWN = 4
POLL_MS = 500
TEMP_JSON = "temp.json"

# Grouped parameter layout for scannable triage view
PARAM_GROUPS = [
    ("INCIDENT", [
        ("emergency_category",   "Category"),
        ("emergency_sub_type",   "Sub-Type"),
        ("severity_level",       "Severity"),
        ("incident_description", "Description"),
    ]),
    ("CALLER", [
        ("caller_name",           "Caller Name"),
        ("caller_contact_number", "Contact"),
        ("caller_gender",         "Gender"),
        ("reporter_type",         "Reporter"),
    ]),
    ("LOCATION", [
        ("state",         "State"),
        ("district_city", "District / City"),
        ("locality_area", "Locality"),
        ("pin_code",      "PIN Code"),
    ]),
    ("RISK ASSESSMENT", [
        ("threat_to_human_life",   "Life Threat"),
        ("number_of_casualties",   "Casualties"),
        ("number_of_injuries",     "Injuries"),
        ("weapon_hazard_involved", "Weapon / Hazard"),
    ]),
]

PARAM_FIELDS = [item for _, items in PARAM_GROUPS for item in items]

SEVERITY_STYLES = {
    "critical": (C["red"],   C["danger_bg"]),
    "high":     (C["amber"], C["warn_bg"]),
    "medium":   (C["cyan"],  C["info_bg"]),
    "low":      (C["green"], C["success_bg"]),
}


# ═══════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════

def pick_font(root, candidates, fallback):
    """Return the first installed font family from candidates."""
    try:
        available = {f.lower(): f for f in tkfont.families(root)}
        for name in candidates:
            if name.lower() in available:
                return available[name.lower()]
    except Exception:
        pass
    return fallback


def get_seq_id():
    f = "situation_seq.txt"
    if not os.path.exists(f):
        with open(f, "w", encoding="utf-8") as fp:
            fp.write("1000")
    with open(f, "r", encoding="utf-8") as fp:
        seq = int(fp.read().strip())
    with open(f, "w", encoding="utf-8") as fp:
        fp.write(str(seq + 1))
    return f"SIT-{seq}"


def detect_gender(chunk):
    try:
        d = np.frombuffer(chunk, dtype=np.int16)
        if len(d) == 0:
            return "Unknown"
        w = np.fft.fft(d)
        fr = np.fft.fftfreq(len(w), 1.0 / 16000)
        idx = np.where((fr > 80) & (fr < 300))[0]
        if len(idx) == 0:
            return "Unknown"
        peak = fr[idx[np.argmax(np.abs(w[idx]))]]
        if 85 <= peak < 165:
            return "Male"
        elif 165 <= peak <= 255:
            return "Female"
    except Exception:
        pass
    return "Unknown"


def format_coords(lat, lon):
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.4f}° {ns},  {abs(lon):.4f}° {ew}"


class SentinelApp:
    """Main desktop application."""

    def __init__(self, root):
        self.root = root
        self.root.title("Sentinel Dispatch AI — Operations Console")
        self.root.geometry("1520x960")
        self.root.minsize(1220, 760)
        self.root.configure(bg=C["root"])

        # Resolve cross-platform fonts cleanly
        self.ui_font = pick_font(
            root,
            ["Segoe UI", "Inter", "SF Pro Text", "Liberation Sans", "DejaVu Sans", "Helvetica"],
            "TkDefaultFont",
        )
        self.mono_font = pick_font(
            root,
            ["Cascadia Mono", "Consolas", "JetBrains Mono", "Menlo", "Liberation Mono", "DejaVu Sans Mono"],
            "TkFixedFont",
        )

        # Shared state
        self.lock = threading.Lock()
        self.history = []
        self.txt_queue = queue.Queue()
        self.params = {}
        self.coords = (None, None)
        self.dispatches = []

        # UI diff caches (prevent flicker / map reset on poll)
        self._rendered_coords = None
        self._rendered_dispatches = None
        self._status_color = C["amber"]

        # Session
        self.doc_id = str(uuid.uuid4())
        self.seq_id = get_seq_id()

        # Flags
        self.running = True
        self.first_speech_ts = None
        self.loc_resolved = False
        self.op_takeover = False
        self.ai_state = "Initializing"
        self.last_analysis = 0
        self.last_loc_text = ""
        self.last_reply = ""
        self.marker = None
        self.pulse_on = True

        # Configure ttk dark scrollbars
        self._configure_styles()

        # Build UI
        self._build()

        # Init temp.json
        with open(TEMP_JSON, "w", encoding="utf-8") as f:
            json.dump({}, f)

        # Delayed backend start
        self.root.after(800, self._start_backend)
        self.root.after(POLL_MS, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._shutdown)

    # ───────────────────────────────────────────────
    # Styles & Reusable Builders
    # ───────────────────────────────────────────────
    def _configure_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.Vertical.TScrollbar",
            gripcount=0,
            background=C["elevated"],
            darkcolor=C["surface"],
            lightcolor=C["surface"],
            troughcolor=C["surface"],
            bordercolor=C["surface"],
            arrowcolor=C["muted"],
            width=10,
        )
        style.map(
            "Dark.Vertical.TScrollbar",
            background=[("active", C["border_hi"]), ("pressed", C["accent"])],
        )

    def _make_card(self, parent, **pack_kw):
        card = tk.Frame(
            parent,
            bg=C["surface"],
            bd=0,
            highlightthickness=1,
            highlightbackground=C["border"],
            highlightcolor=C["border"],
        )
        if pack_kw:
            card.pack(**pack_kw)
        return card

    def _make_pill(self, parent, text, fg=C["txt2"], bg=C["elevated"],
                   border=C["border_hi"], font=None, padx=10, pady=3):
        box = tk.Frame(
            parent,
            bg=bg,
            highlightthickness=1,
            highlightbackground=border,
            highlightcolor=border,
        )
        lbl = tk.Label(
            box,
            text=text,
            font=font or (self.ui_font, 8, "bold"),
            fg=fg,
            bg=bg,
            padx=padx,
            pady=pady,
        )
        lbl.pack()
        return box, lbl

    def _make_card_header(self, card, title, right_widget_factory=None):
        hdr = tk.Frame(card, bg=C["surface"], height=40)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        left = tk.Frame(hdr, bg=C["surface"])
        left.pack(side="left", fill="y", padx=(14, 0))
        tk.Frame(left, bg=C["accent"], width=3, height=14).pack(side="left", pady=13)
        tk.Label(
            left,
            text=title,
            font=(self.ui_font, 9, "bold"),
            fg=C["txt"],
            bg=C["surface"],
        ).pack(side="left", padx=(8, 0))

        right_box = tk.Frame(hdr, bg=C["surface"])
        right_box.pack(side="right", fill="y", padx=(0, 14))
        widget = right_widget_factory(right_box) if right_widget_factory else None

        tk.Frame(card, bg=C["border"], height=1).pack(fill="x")
        return widget

    # ───────────────────────────────────────────────
    # UI Build
    # ───────────────────────────────────────────────
    def _build(self):
        self._build_header()

        # ── Main content area ──
        body = tk.Frame(self.root, bg=C["root"])
        body.pack(fill="both", expand=True, padx=12, pady=(12, 8))

        # Left column: Live Map
        map_card = self._make_card(body, side="left", fill="both", expand=True, padx=(0, 6))

        def _coords_badge(parent):
            wrap = tk.Frame(parent, bg=C["surface"])
            wrap.pack(side="right", pady=8)
            _, lbl = self._make_pill(
                wrap,
                "AWAITING FIX",
                fg=C["muted"],
                bg=C["elevated"],
                border=C["border_hi"],
                font=(self.mono_font, 8),
                padx=8,
                pady=2,
            )
            return lbl

        self.lbl_coords = self._make_card_header(map_card, "LIVE LOCATION MAP", _coords_badge)

        map_wrap = tk.Frame(map_card, bg=C["input"], highlightthickness=0)
        map_wrap.pack(fill="both", expand=True, padx=10, pady=10)
        self.map = tkintermapview.TkinterMapView(map_wrap, corner_radius=0)
        self.map.pack(fill="both", expand=True)
        self.map.set_position(20.5937, 78.9629)  # Default: India center
        self.map.set_zoom(5)

        # Right column: Parameters + Dispatches
        right = tk.Frame(body, bg=C["root"], width=470)
        right.pack(side="right", fill="both", padx=(6, 0))
        right.pack_propagate(False)

        self._build_parameters_panel(right)
        self._build_dispatches_panel(right)

        # Bottom: Transcript panel
        self._build_transcript_panel()

        # Slim status footer
        self._build_footer()

    def _build_header(self):
        hdr = tk.Frame(self.root, bg=C["header"], height=64)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        # Subtle left brand strip
        tk.Frame(hdr, bg=C["accent"], width=4).pack(side="left", fill="y")

        # Brand block
        brand = tk.Frame(hdr, bg=C["header"])
        brand.pack(side="left", padx=(16, 0), pady=12)

        title_row = tk.Frame(brand, bg=C["header"])
        title_row.pack(anchor="w")
        tk.Label(
            title_row,
            text="SENTINEL",
            font=(self.ui_font, 14, "bold"),
            fg=C["txt"],
            bg=C["header"],
        ).pack(side="left")
        tk.Label(
            title_row,
            text=" DISPATCH AI",
            font=(self.ui_font, 14),
            fg=C["cyan"],
            bg=C["header"],
        ).pack(side="left")

        tk.Label(
            brand,
            text="EMERGENCY OPERATIONS CONSOLE",
            font=(self.ui_font, 7, "bold"),
            fg=C["muted"],
            bg=C["header"],
        ).pack(anchor="w")

        # Right action zone (takeover button + session metadata)
        actions = tk.Frame(hdr, bg=C["header"])
        actions.pack(side="right", padx=(0, 18))

        self.btn_takeover = tk.Button(
            actions,
            text="TAKEOVER",
            font=(self.ui_font, 9, "bold"),
            bg=C["red"],
            fg="#ffffff",
            activebackground=C["danger_hover"],
            activeforeground="#ffffff",
            disabledforeground=C["red"],
            relief="flat",
            bd=0,
            highlightthickness=0,
            padx=16,
            pady=7,
            cursor="hand2",
            command=self._manual_takeover,
        )
        self.btn_takeover.pack(side="right", pady=14)
        self.btn_takeover.bind("<Enter>", self._on_takeover_enter)
        self.btn_takeover.bind("<Leave>", self._on_takeover_leave)

        # Vertical divider
        tk.Frame(hdr, bg=C["border_hi"], width=1, height=28).pack(side="right", padx=16, pady=18)

        # Status pills cluster
        status_row = tk.Frame(hdr, bg=C["header"])
        status_row.pack(side="right", pady=16)

        self.pill_ai_box, self.lbl_ai = self._make_pill(
            status_row,
            "●  INITIALIZING",
            fg=C["amber"],
            bg=C["warn_bg"],
            border=C["border_hi"],
            font=(self.ui_font, 8, "bold"),
            padx=10,
            pady=4,
        )
        self.pill_ai_box.pack(side="left", padx=(0, 8))

        self.pill_op_box, self.lbl_op = self._make_pill(
            status_row,
            "OPERATOR: STANDBY",
            fg=C["txt2"],
            bg=C["elevated"],
            border=C["border_hi"],
            font=(self.ui_font, 8, "bold"),
            padx=10,
            pady=4,
        )
        self.pill_op_box.pack(side="left", padx=(0, 8))

        timer_box, self.lbl_timer = self._make_pill(
            status_row,
            "00:00",
            fg=C["txt"],
            bg=C["input"],
            border=C["border_hi"],
            font=(self.mono_font, 9, "bold"),
            padx=10,
            pady=3,
        )
        timer_box.pack(side="left", padx=(0, 8))

        sess_box, _ = self._make_pill(
            status_row,
            f"{self.seq_id}  ·  {self.doc_id[:8].upper()}",
            fg=C["muted"],
            bg=C["header"],
            border=C["border"],
            font=(self.mono_font, 8),
            padx=9,
            pady=4,
        )
        sess_box.pack(side="left")

        # Bottom hairline border
        tk.Frame(self.root, bg=C["border"], height=1).pack(fill="x")

    def _on_takeover_enter(self, _event=None):
        if not self.op_takeover:
            self.btn_takeover.configure(bg=C["danger_hover"])

    def _on_takeover_leave(self, _event=None):
        if not self.op_takeover:
            self.btn_takeover.configure(bg=C["red"])

    def _build_parameters_panel(self, parent):
        pf = self._make_card(parent, fill="both", expand=True, pady=(0, 6))

        def _triage_badge(box):
            lbl = tk.Label(
                box,
                text="LIVE EXTRACTION",
                font=(self.ui_font, 7, "bold"),
                fg=C["muted"],
                bg=C["surface"],
            )
            lbl.pack(side="right", pady=13)
            return lbl

        self._make_card_header(pf, "INCIDENT PARAMETERS", _triage_badge)

        body = tk.Frame(pf, bg=C["surface"])
        body.pack(fill="both", expand=True)

        self.param_canvas = tk.Canvas(
            body, bg=C["surface"], highlightthickness=0, bd=0
        )
        self.param_scroll = ttk.Scrollbar(
            body, orient="vertical", command=self.param_canvas.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self.param_inner = tk.Frame(self.param_canvas, bg=C["surface"])

        self._param_window_id = self.param_canvas.create_window(
            (0, 0), window=self.param_inner, anchor="nw"
        )
        self.param_inner.bind(
            "<Configure>",
            lambda e: self.param_canvas.configure(
                scrollregion=self.param_canvas.bbox("all")
            ),
        )
        self.param_canvas.bind(
            "<Configure>",
            lambda e: self.param_canvas.itemconfigure(
                self._param_window_id, width=e.width
            ),
        )
        self.param_canvas.configure(yscrollcommand=self.param_scroll.set)

        self.param_canvas.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=6)
        self.param_scroll.pack(side="right", fill="y", padx=(2, 4), pady=6)

        # Mouse-wheel scrolling
        def _on_wheel(event):
            if event.num == 4:
                self.param_canvas.yview_scroll(-2, "units")
            elif event.num == 5:
                self.param_canvas.yview_scroll(2, "units")
            else:
                self.param_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_wheel(_event):
            self.param_canvas.bind_all("<MouseWheel>", _on_wheel)
            self.param_canvas.bind_all("<Button-4>", _on_wheel)
            self.param_canvas.bind_all("<Button-5>", _on_wheel)

        def _unbind_wheel(_event):
            self.param_canvas.unbind_all("<MouseWheel>")
            self.param_canvas.unbind_all("<Button-4>")
            self.param_canvas.unbind_all("<Button-5>")

        self.param_canvas.bind("<Enter>", _bind_wheel)
        self.param_canvas.bind("<Leave>", _unbind_wheel)

        self.param_labels = {}
        self.param_row_bgs = {}

        for g_idx, (group_name, fields) in enumerate(PARAM_GROUPS):
            top_pad = 4 if g_idx == 0 else 10
            tk.Label(
                self.param_inner,
                text=group_name,
                font=(self.ui_font, 7, "bold"),
                fg=C["accent"],
                bg=C["surface"],
                anchor="w",
            ).pack(fill="x", padx=6, pady=(top_pad, 3))

            group_box = tk.Frame(
                self.param_inner,
                bg=C["surface"],
                highlightthickness=1,
                highlightbackground=C["border"],
            )
            group_box.pack(fill="x", padx=4, pady=(0, 2))

            for i, (key, label) in enumerate(fields):
                bg = C["surface"] if i % 2 == 0 else C["surface_alt"]
                row = tk.Frame(group_box, bg=bg)
                row.pack(fill="x")
                if i > 0:
                    tk.Frame(group_box, bg=C["border"], height=1).pack(fill="x")

                tk.Label(
                    row,
                    text=label,
                    font=(self.ui_font, 9),
                    fg=C["muted"],
                    bg=bg,
                    width=15,
                    anchor="w",
                ).pack(side="left", padx=(10, 6), pady=6)

                if key == "severity_level":
                    val_wrap = tk.Frame(row, bg=bg)
                    val_wrap.pack(side="left", fill="x", expand=True, padx=(0, 10), pady=4)
                    vl = tk.Label(
                        val_wrap,
                        text="—",
                        font=(self.ui_font, 8, "bold"),
                        fg=C["dim"],
                        bg=bg,
                        padx=8,
                        pady=2,
                        anchor="w",
                    )
                    vl.pack(side="left")
                else:
                    vl = tk.Label(
                        row,
                        text="—",
                        font=(self.ui_font, 9, "bold") if key == "emergency_category" else (self.ui_font, 9),
                        fg=C["dim"],
                        bg=bg,
                        anchor="w",
                        wraplength=265,
                        justify="left",
                    )
                    vl.pack(side="left", fill="x", expand=True, padx=(0, 10), pady=6)

                self.param_labels[key] = vl
                self.param_row_bgs[key] = bg

    def _build_dispatches_panel(self, parent):
        df = self._make_card(parent, fill="x", pady=(6, 0))
        df.configure(height=210)
        df.pack_propagate(False)

        def _count_badge(box):
            wrap = tk.Frame(box, bg=C["surface"])
            wrap.pack(side="right", pady=9)
            _, lbl = self._make_pill(
                wrap,
                "0 ACTIVE",
                fg=C["green"],
                bg=C["success_bg"],
                border=C["border_hi"],
                font=(self.ui_font, 7, "bold"),
                padx=8,
                pady=2,
            )
            return lbl

        self.lbl_dispatch_count = self._make_card_header(df, "ALERTED DISPATCHES", _count_badge)

        body = tk.Frame(df, bg=C["surface"])
        body.pack(fill="both", expand=True, padx=10, pady=8)

        self.dispatch_text = tk.Text(
            body,
            bg=C["surface"],
            fg=C["txt2"],
            font=(self.ui_font, 9),
            relief="flat",
            wrap="word",
            state="disabled",
            highlightthickness=0,
            bd=0,
            spacing1=3,
            spacing3=4,
            cursor="arrow",
        )
        d_scroll = ttk.Scrollbar(
            body, orient="vertical", command=self.dispatch_text.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self.dispatch_text.configure(yscrollcommand=d_scroll.set)
        self.dispatch_text.pack(side="left", fill="both", expand=True, padx=(2, 0))
        d_scroll.pack(side="right", fill="y", padx=(4, 0))

        self.dispatch_text.tag_configure(
            "badge", foreground=C["red"], background=C["danger_bg"],
            font=(self.ui_font, 8, "bold"),
        )
        self.dispatch_text.tag_configure(
            "alert", foreground=C["txt"], font=(self.ui_font, 9, "bold")
        )
        self.dispatch_text.tag_configure(
            "reason", foreground=C["txt2"], font=(self.ui_font, 9),
            lmargin1=10, lmargin2=10,
        )
        self.dispatch_text.tag_configure(
            "sep", foreground=C["border_hi"], font=(self.ui_font, 6)
        )
        self.dispatch_text.tag_configure(
            "ok", foreground=C["muted"], font=(self.ui_font, 9, "italic")
        )

    def _build_transcript_panel(self):
        tf = self._make_card(self.root, fill="x", padx=12, pady=(0, 8))

        def _partial_lbl(box):
            lbl = tk.Label(
                box,
                text="",
                font=(self.ui_font, 9, "italic"),
                fg=C["cyan"],
                bg=C["surface"],
            )
            lbl.pack(side="right", pady=10)
            return lbl

        self.lbl_partial = self._make_card_header(tf, "LIVE TRANSCRIPT", _partial_lbl)

        body = tk.Frame(tf, bg=C["input"])
        body.pack(fill="x", padx=10, pady=10)

        self.transcript = tk.Text(
            body,
            bg=C["input"],
            fg=C["txt2"],
            font=(self.mono_font, 9),
            relief="flat",
            wrap="word",
            height=8,
            state="disabled",
            highlightthickness=0,
            bd=0,
            padx=10,
            pady=8,
            spacing1=2,
            spacing3=2,
            insertbackground=C["txt"],
        )
        t_scroll = ttk.Scrollbar(
            body, orient="vertical", command=self.transcript.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self.transcript.configure(yscrollcommand=t_scroll.set)
        self.transcript.pack(side="left", fill="x", expand=True)
        t_scroll.pack(side="right", fill="y", padx=(2, 2), pady=2)

        self.transcript.tag_configure("ts", foreground=C["dim"], font=(self.mono_font, 8))
        self.transcript.tag_configure("speaker", foreground=C["cyan"], font=(self.mono_font, 9, "bold"))
        self.transcript.tag_configure("speech", foreground=C["txt"], font=(self.mono_font, 9))
        self.transcript.tag_configure("sys_tag", foreground=C["amber"], font=(self.mono_font, 8, "bold"))
        self.transcript.tag_configure("system", foreground=C["muted"], font=(self.mono_font, 9))
        self.transcript.tag_configure("ai_tag", foreground=C["purple"], font=(self.mono_font, 8, "bold"))
        self.transcript.tag_configure("ai_msg", foreground=C["txt2"], font=(self.mono_font, 9, "italic"))
        self.transcript.tag_configure("warn_tag", foreground=C["red"], font=(self.mono_font, 8, "bold"))
        self.transcript.tag_configure("ok_tag", foreground=C["green"], font=(self.mono_font, 8, "bold"))

    def _build_footer(self):
        tk.Frame(self.root, bg=C["border"], height=1).pack(fill="x")
        ftr = tk.Frame(self.root, bg=C["header"], height=26)
        ftr.pack(fill="x")
        ftr.pack_propagate(False)

        tk.Label(
            ftr,
            text=f"SESSION {self.seq_id}  ·  AUDIO 16kHz MONO  ·  AUTO-TAKEOVER {TAKEOVER_SEC}s  ·  POLL {POLL_MS}ms",
            font=(self.mono_font, 7),
            fg=C["dim"],
            bg=C["header"],
        ).pack(side="left", padx=14)

        self.lbl_footer_right = tk.Label(
            ftr,
            text="SYSTEM INITIALIZING",
            font=(self.mono_font, 7),
            fg=C["muted"],
            bg=C["header"],
        )
        self.lbl_footer_right.pack(side="right", padx=14)

    # ───────────────────────────────────────────────
    # Backend
    # ───────────────────────────────────────────────
    def _start_backend(self):
        """Initialize heavy components in a background thread."""
        threading.Thread(target=self._init_components, daemon=True).start()

    def _init_components(self):
        self._set_status("Initializing", C["amber"])
        try:
            self._log("Initializing VOSK speech recognition…")
            self.vosk = VoskHandler()
            self._log("Initializing speaker identification…")
            self.speaker_mgr = SpeakerManager(threshold=0.8)
            self._log("Initializing Gemini analyzer…")
            self.gemini = GeminiAnalyzer()
            self._log("Initializing Location AI…")
            self.location_ai = LocationAnalyzer()
            self._log("Initializing MySQL logger…")
            self.mysql = MySQLLogger()
            self._log("Initializing TTS engine…")
            self.tts = TTSEngine()
            self._log("Opening microphone…")
            self.audio = AudioStream()
            self._log("System ready — listening for emergency calls", kind="ok")
            self._set_status("Listening", C["green"])

            # Launch worker threads
            threading.Thread(target=self._audio_loop, daemon=True).start()
            threading.Thread(target=self._analysis_loop, daemon=True).start()
            threading.Thread(target=self._location_loop, daemon=True).start()
        except Exception as e:
            self._log(f"Initialization failed: {e}", kind="warn")
            self._set_status("Error", C["red"])

    def _set_status(self, text, color):
        self.ai_state = text
        self._status_color = color
        bg_map = {
            "Initializing": C["warn_bg"],
            "Listening":    C["success_bg"],
            "Analyzing":    C["purple_bg"],
            "Error":        C["danger_bg"],
        }
        bg = bg_map.get(text, C["elevated"])

        def _apply():
            self.pill_ai_box.configure(bg=bg)
            self.lbl_ai.configure(text=f"●  {text.upper()}", fg=color, bg=bg)
            self.lbl_footer_right.configure(text=f"STATUS: {text.upper()}")

        self.root.after(0, _apply)

    def _log(self, msg, kind="system"):
        """Append a system message to the transcript."""
        self.txt_queue.put((kind, msg))

    def _append_transcript(self, kind, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        self.transcript.configure(state="normal")
        self.transcript.insert("end", f"{ts}  ", "ts")

        if kind == "speech":
            if "]: " in msg:
                spk, body = msg.split("]: ", 1)
                self.transcript.insert("end", f"{spk}] ", "speaker")
                self.transcript.insert("end", f"{body}\n", "speech")
            else:
                self.transcript.insert("end", f"{msg}\n", "speech")
        elif kind == "ai":
            self.transcript.insert("end", "AI      ", "ai_tag")
            self.transcript.insert("end", f"{msg}\n", "ai_msg")
        elif kind == "warn":
            self.transcript.insert("end", "ALERT   ", "warn_tag")
            self.transcript.insert("end", f"{msg}\n", "system")
        elif kind == "ok":
            self.transcript.insert("end", "READY   ", "ok_tag")
            self.transcript.insert("end", f"{msg}\n", "system")
        else:
            self.transcript.insert("end", "SYSTEM  ", "sys_tag")
            self.transcript.insert("end", f"{msg}\n", "system")

        self.transcript.see("end")
        self.transcript.configure(state="disabled")

    # ───────────────────────────────────────────────
    # Audio Loop (Thread 2)
    # ───────────────────────────────────────────────
    def _audio_loop(self):
        last_partial = ""
        for chunk in self.audio.get_audio_chunks():
            if not self.running:
                break
            gender = detect_gender(chunk)
            g_tag = f" · {gender}" if gender != "Unknown" else ""
            text, spk_vec = self.vosk.process_chunk(chunk)

            if text:
                label = self.speaker_mgr.get_speaker_label(spk_vec) + g_tag
                utterance = f"[{label}]: {text}"
                with self.lock:
                    self.history.append(utterance)
                    if self.first_speech_ts is None:
                        self.first_speech_ts = time.time()
                self.txt_queue.put(("speech", utterance))
                last_partial = ""
            else:
                partial = self.vosk.get_partial()
                if partial and partial != last_partial:
                    self.txt_queue.put(("partial", partial))
                    last_partial = partial

    # ───────────────────────────────────────────────
    # Analysis Loop (Thread 3) — Main Gemini
    # ───────────────────────────────────────────────
    def _analysis_loop(self):
        analyzed_len = 0
        while self.running:
            time.sleep(1)
            with self.lock:
                cur_len = len(self.history)
                if cur_len <= analyzed_len:
                    continue
                if time.time() - self.last_analysis < ANALYSIS_COOLDOWN:
                    continue
                snapshot = list(self.history)

            self.last_analysis = time.time()
            self._set_status("Analyzing", C["purple"])

            now = datetime.now()
            result = self.gemini.analyze_conversation(snapshot)
            if result:
                result["situation_id"] = self.seq_id
                result["report_date"] = now.strftime("%Y-%m-%d")
                result["report_time"] = now.strftime("%H:%M:%S")
                result["conversation_history"] = snapshot

                # TTS AI Response
                reply = result.get("system_reply")
                if reply and reply != self.last_reply and not self.op_takeover:
                    self.last_reply = reply
                    self._log(reply, kind="ai")
                    try:
                        self.tts.speak_async("AI", reply)
                    except Exception as e:
                        print(f"TTS Error: {e}")

                with self.lock:
                    self.params = dict(result)
                    # Check dispatch
                    if result.get("dispatch_needed"):
                        reason = result.get("dispatch_reason") or "Emergency dispatch required"
                        cat = result.get("emergency_category") or "General"
                        entry = (str(cat), str(reason))
                        if entry not in self.dispatches:
                            self.dispatches.append(entry)

                # Write to MySQL
                try:
                    self.mysql.log_report(self.doc_id, result)
                except Exception as e:
                    print(f"[MySQL] {e}")

                analyzed_len = cur_len

            self._set_status("Listening", C["green"])

    # ───────────────────────────────────────────────
    # Location Loop (Thread 4) — Second AI
    # ───────────────────────────────────────────────
    def _location_loop(self):
        while self.running:
            time.sleep(2)
            with self.lock:
                loc_parts = [
                    self.params.get("locality_area"),
                    self.params.get("district_city"),
                    self.params.get("state"),
                    self.params.get("pin_code"),
                ]
            loc_text = ", ".join([str(p) for p in loc_parts if p and str(p).lower() != "null"])
            if not loc_text or loc_text == self.last_loc_text:
                continue
            self.last_loc_text = loc_text
            self._log(f"Resolving location: {loc_text}")

            lat, lon = self.location_ai.resolve_coordinates(loc_text)
            if lat is not None and lon is not None:
                with self.lock:
                    self.coords = (lat, lon)
                    self.loc_resolved = True
                    self.params["latitude"] = lat
                    self.params["longitude"] = lon
                self._log(f"Coordinates resolved: {format_coords(lat, lon)}", kind="ok")

                # Update temp.json with coords
                try:
                    with open(TEMP_JSON, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    data["latitude"] = lat
                    data["longitude"] = lon
                    with open(TEMP_JSON, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2)
                except Exception:
                    pass

    # ───────────────────────────────────────────────
    # UI Polling (Main Thread)
    # ───────────────────────────────────────────────
    def _poll(self):
        if not self.running:
            return

        # ── Process transcript queue ──
        while not self.txt_queue.empty():
            kind, msg = self.txt_queue.get_nowait()
            if kind == "partial":
                self.lbl_partial.configure(text=f"Listening: {msg}…")
            elif kind == "speech":
                self.lbl_partial.configure(text="")
                self._append_transcript("speech", msg)
            else:
                self._append_transcript(kind, msg)

        # ── Snapshot shared state ──
        with self.lock:
            p = dict(self.params)
            lat, lon = self.coords
            d_list = list(self.dispatches)

        # ── Update parameters panel ──
        for key, _ in PARAM_FIELDS:
            val = p.get(key)
            has_val = val is not None and str(val).strip() != "" and str(val).lower() != "null"
            display = str(val) if has_val else "—"
            lbl = self.param_labels.get(key)
            if not lbl:
                continue

            row_bg = self.param_row_bgs[key]
            lbl.configure(text=display)

            if not has_val:
                lbl.configure(fg=C["dim"], bg=row_bg)
            elif key == "severity_level":
                fg, bg = SEVERITY_STYLES.get(display.lower(), (C["txt"], C["elevated"]))
                lbl.configure(text=display.upper(), fg=fg, bg=bg)
            elif key == "threat_to_human_life":
                if display.lower() == "yes":
                    lbl.configure(fg=C["red"], bg=row_bg)
                elif display.lower() == "no":
                    lbl.configure(fg=C["green"], bg=row_bg)
                else:
                    lbl.configure(fg=C["amber"], bg=row_bg)
            elif key in ("number_of_casualties", "number_of_injuries"):
                try:
                    num = int(val)
                    lbl.configure(fg=C["red"] if num > 0 else C["txt2"], bg=row_bg)
                except (ValueError, TypeError):
                    lbl.configure(fg=C["txt"], bg=row_bg)
            else:
                lbl.configure(fg=C["txt"], bg=row_bg)

        # ── Update coordinates + map (only when changed to allow panning/zoom) ──
        if lat is not None and lon is not None and (lat, lon) != self._rendered_coords:
            self._rendered_coords = (lat, lon)
            self.lbl_coords.configure(text=format_coords(lat, lon), fg=C["cyan"])
            if self.marker:
                self.marker.delete()
            self.marker = self.map.set_marker(lat, lon, text="Emergency Location")
            self.map.set_position(lat, lon)
            self.map.set_zoom(14)

        # ── Update dispatches (only when changed to avoid flicker) ──
        if d_list != self._rendered_dispatches:
            self._rendered_dispatches = list(d_list)
            self.dispatch_text.configure(state="normal")
            self.dispatch_text.delete("1.0", "end")

            if d_list:
                self.lbl_dispatch_count.configure(
                    text=f"{len(d_list)} ACTIVE", fg=C["red"], bg=C["danger_bg"]
                )
                for idx, entry in enumerate(d_list):
                    if isinstance(entry, tuple):
                        cat, reason = entry
                    else:
                        cat, reason = "DISPATCH", str(entry)
                    if idx > 0:
                        self.dispatch_text.insert("end", "────────────────────────────────────────\n", "sep")
                    self.dispatch_text.insert("end", f" UNIT #{idx + 1} ", "badge")
                    self.dispatch_text.insert("end", f"  {cat.upper()}\n", "alert")
                    self.dispatch_text.insert("end", f"{reason}\n", "reason")
            else:
                self.lbl_dispatch_count.configure(
                    text="0 ACTIVE", fg=C["green"], bg=C["success_bg"]
                )
                self.dispatch_text.insert(
                    "end", "No active dispatches — monitoring live call.\n", "ok"
                )
            self.dispatch_text.configure(state="disabled")

        # ── Timer + Operator Takeover ──
        if self.first_speech_ts:
            elapsed = time.time() - self.first_speech_ts
            mins = int(elapsed) // 60
            secs = int(elapsed) % 60
            self.lbl_timer.configure(text=f"{mins:02d}:{secs:02d}")

            if not self.loc_resolved and elapsed > TAKEOVER_SEC and not self.op_takeover:
                self._manual_takeover()
                self._log("Location not resolved in time — operator takeover activated", kind="warn")
            elif self.loc_resolved and self.op_takeover:
                self.pill_op_box.configure(bg=C["success_bg"])
                self.lbl_op.configure(text="OPERATOR: RESOLVED", fg=C["green"], bg=C["success_bg"])
            elif self.loc_resolved:
                self.pill_op_box.configure(bg=C["success_bg"])
                self.lbl_op.configure(text="OPERATOR: STANDBY", fg=C["green"], bg=C["success_bg"])

        # ── Subtle pulse on Listening status indicator ──
        if self.ai_state == "Listening":
            self.pulse_on = not self.pulse_on
            dot = "●" if self.pulse_on else "○"
            self.lbl_ai.configure(text=f"{dot}  LISTENING", fg=C["green"])

        self.root.after(POLL_MS, self._poll)

    def _manual_takeover(self):
        """Handle human operator taking over the call."""
        if not self.op_takeover:
            self.op_takeover = True
            self.pill_op_box.configure(bg=C["danger_bg"])
            self.lbl_op.configure(text="OPERATOR: TAKEOVER", fg=C["red"], bg=C["danger_bg"])
            self.btn_takeover.configure(
                state="disabled",
                bg=C["danger_bg"],
                text="TAKEOVER ACTIVE",
                cursor="arrow",
            )
            self._log("Manual operator takeover initiated — AI speech output disabled", kind="warn")
            if hasattr(self, "tts"):
                try:
                    self.tts.speak_async("System", "Human operator has taken over the call.")
                except Exception:
                    pass

    # ───────────────────────────────────────────────
    # Shutdown
    # ───────────────────────────────────────────────
    def _shutdown(self):
        self.running = False
        try:
            if hasattr(self, "audio"):
                self.audio.close()
            if hasattr(self, "tts"):
                self.tts.stop()
        except Exception:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SentinelApp(root)
    root.mainloop()
