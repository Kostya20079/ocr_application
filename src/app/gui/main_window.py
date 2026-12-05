"""Main Graphical User Interface (GUI) module for the OCR Application.

Provides a clean, intuitive, modern desktop interface with:
- Image source selection (bundled samples or custom files).
- OCR engine selection with descriptive hints.
- Scrollable image preview with zoom controls.
- Text metrics (characters, words, lines), clipboard copying, and file export.
- Asynchronous background execution with live status and progress indicator.
- Character accuracy evaluation for available OCR engines.
- Dynamic runtime language switching (Polish / English).
"""

import sys
import time
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None  # type: ignore
    ImageTk = None  # type: ignore

from src.app.config import SAMPLES_DIR, DEFAULT_LOCALE
from src.core.evaluator import CharacterAccuracyEvaluator, AccuracyComparisonReport
from src.engines import TemplateMatchingOCR, HogKnnOCR, TensorFlowOCR
from src.utils.language import language


def _enable_high_dpi() -> None:
    """Enables high DPI awareness on Windows to prevent blurry rendering."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def _setup_theme_styles(style: ttk.Style) -> None:
    """Configures a modern, colorful, and high-contrast theme palette."""
    try:
        style.theme_use("clam")
    except Exception:
        pass

    bg_main = "#f1f5f9"
    card_bg = "#ffffff"
    text_main = "#0f172a"
    text_muted = "#64748b"

    header_bg = "#1e293b"
    header_fg = "#ffffff"
    header_sub = "#94a3b8"

    style.configure(
        ".",
        background=bg_main,
        foreground=text_main,
        font=("Segoe UI", 9)
    )
    style.configure("TFrame", background=bg_main)
    style.configure(
        "Card.TFrame",
        background=card_bg,
        relief="solid",
        borderwidth=1
    )
    style.configure(
        "TLabelframe",
        background=card_bg,
        relief="solid",
        borderwidth=1
    )
    style.configure(
        "TLabelframe.Label",
        background=card_bg,
        foreground=text_main,
        font=("Segoe UI", 10, "bold")
    )

    style.configure(
        "TLabel",
        background=bg_main,
        foreground=text_main,
        font=("Segoe UI", 9)
    )
    style.configure(
        "Card.TLabel",
        background=card_bg,
        foreground=text_main,
        font=("Segoe UI", 9)
    )

    # Header bar
    style.configure(
        "Header.TFrame",
        background=header_bg,
        relief="flat"
    )
    style.configure(
        "HeaderInner.TFrame",
        background=header_bg
    )
    style.configure(
        "HeaderTitle.TLabel",
        background=header_bg,
        foreground=header_fg,
        font=("Segoe UI", 13, "bold")
    )
    style.configure(
        "HeaderSubtitle.TLabel",
        background=header_bg,
        foreground=header_sub,
        font=("Segoe UI", 9)
    )
    style.configure(
        "HeaderLang.TLabel",
        background=header_bg,
        foreground=header_fg,
        font=("Segoe UI", 9)
    )

    # Badges and hints
    style.configure(
        "SectionStep.TLabel",
        background="#eff6ff",
        foreground="#1d4ed8",
        font=("Segoe UI", 9, "bold")
    )
    style.configure(
        "Hint.TLabel",
        background=card_bg,
        foreground=text_muted,
        font=("Segoe UI", 8)
    )
    style.configure(
        "Stats.TLabel",
        background=card_bg,
        foreground=text_muted,
        font=("Segoe UI", 8)
    )
    style.configure(
        "FileBadge.TLabel",
        background="#f0fdf4",
        foreground="#15803d",
        font=("Segoe UI", 8, "bold")
    )
    style.configure(
        "Placeholder.TLabel",
        background=card_bg,
        foreground=text_muted,
        font=("Segoe UI", 10)
    )

    # Buttons
    style.configure(
        "TButton",
        font=("Segoe UI", 9),
        padding=(8, 4)
    )

    style.configure(
        "Primary.TButton",
        font=("Segoe UI", 10, "bold"),
        background="#2563eb",
        foreground="#ffffff",
        padding=(14, 6),
        borderwidth=0
    )
    style.map(
        "Primary.TButton",
        background=[
            ("pressed", "#1e40af"),
            ("active", "#3b82f6"),
            ("disabled", "#94a3b8")
        ],
        foreground=[("disabled", "#e2e8f0")]
    )

    style.configure(
        "Browse.TButton",
        font=("Segoe UI", 9, "bold"),
        background="#0ea5e9",
        foreground="#ffffff",
        padding=(8, 4),
        borderwidth=0
    )
    style.map(
        "Browse.TButton",
        background=[
            ("pressed", "#0369a1"),
            ("active", "#38bdf8")
        ]
    )

    style.configure(
        "Success.TButton",
        font=("Segoe UI", 9, "bold"),
        background="#10b981",
        foreground="#ffffff",
        padding=(10, 4),
        borderwidth=0
    )
    style.map(
        "Success.TButton",
        background=[
            ("pressed", "#047857"),
            ("active", "#34d399")
        ]
    )

    style.configure(
        "Indigo.TButton",
        font=("Segoe UI", 9, "bold"),
        background="#6366f1",
        foreground="#ffffff",
        padding=(10, 4),
        borderwidth=0
    )
    style.map(
        "Indigo.TButton",
        background=[
            ("pressed", "#4338ca"),
            ("active", "#818cf8")
        ]
    )

    style.configure(
        "Danger.TButton",
        font=("Segoe UI", 9, "bold"),
        background="#ef4444",
        foreground="#ffffff",
        padding=(8, 4),
        borderwidth=0
    )
    style.map(
        "Danger.TButton",
        background=[
            ("pressed", "#b91c1c"),
            ("active", "#f87171")
        ]
    )

    # Progress bar and status
    style.configure(
        "Horizontal.TProgressbar",
        background="#2563eb",
        troughcolor="#e2e8f0",
        borderwidth=0
    )
    style.configure(
        "Status.TFrame",
        background="#f8fafc",
        relief="solid",
        borderwidth=1
    )
    style.configure(
        "Status.TLabel",
        background="#f8fafc",
        foreground=text_main,
        font=("Segoe UI", 9)
    )


class OCRAppGUI:
    """Main Application GUI window controller."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        _enable_high_dpi()

        language.set_locale(DEFAULT_LOCALE)
        self.root.title(language("app_title"))
        self.root.geometry("960x680")
        self.root.minsize(800, 560)
        self.root.configure(bg="#f1f5f9")

        self.preview_zoom = 1.0

        self.style = ttk.Style(self.root)
        _setup_theme_styles(self.style)

        # Initialize OCR engines
        self.engines = {
            "template_matching": TemplateMatchingOCR(),
            "hog_knn": HogKnnOCR(),
            "tf_model": TensorFlowOCR(),
        }

        self.evaluator = CharacterAccuracyEvaluator()
        self.engine_keys = [
            "template_matching",
            "hog_knn",
            "tf_model"
        ]

        self.selected_image_path: Path | None = None
        self.original_image: Image.Image | None = None
        self.tk_image: ImageTk.PhotoImage | None = None

        self.image_canvas_item = None
        self.image_canvas_placeholder = None

        self._is_processing = False
        self._last_preview_size = (0, 0)
        self._ocr_queue: queue.Queue = queue.Queue()

        self._setup_ui()
        self._setup_shortcuts()
        self._load_sample_files()

    # ---------------------------------------------------------
    # UI construction
    # ---------------------------------------------------------

    def _setup_ui(self) -> None:
        """Constructs the application layout."""
        main_box = ttk.Frame(
            self.root,
            padding=(12, 10, 12, 10)
        )
        main_box.pack(fill=tk.BOTH, expand=True)

        # -----------------------------------------------------
        # 1. Header
        # -----------------------------------------------------

        header_card = ttk.Frame(
            main_box,
            style="Header.TFrame",
            padding=(14, 10, 14, 10)
        )
        header_card.pack(fill=tk.X, pady=(0, 8))

        brand_frame = ttk.Frame(
            header_card,
            style="HeaderInner.TFrame"
        )
        brand_frame.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True
        )

        self.lbl_title = ttk.Label(
            brand_frame,
            text=language("app_title"),
            style="HeaderTitle.TLabel"
        )
        self.lbl_title.pack(anchor=tk.W)

        self.lbl_subtitle = ttk.Label(
            brand_frame,
            text=language("app_subtitle"),
            style="HeaderSubtitle.TLabel"
        )
        self.lbl_subtitle.pack(anchor=tk.W)

        lang_frame = ttk.Frame(
            header_card,
            style="HeaderInner.TFrame"
        )
        lang_frame.pack(side=tk.RIGHT, anchor=tk.CENTER)

        self.lbl_language = ttk.Label(
            lang_frame,
            text=language("language_label"),
            style="HeaderLang.TLabel"
        )
        self.lbl_language.pack(side=tk.LEFT, padx=(0, 6))

        self.lang_combo = ttk.Combobox(
            lang_frame,
            values=["Polski (PL)", "English (EN)"],
            state="readonly",
            width=14
        )
        self.lang_combo.current(
            0 if language.locale == "pl" else 1
        )
        self.lang_combo.pack(side=tk.LEFT)
        self.lang_combo.bind(
            "<<ComboboxSelected>>",
            self._on_language_changed
        )

        # -----------------------------------------------------
        # 2. Configuration and controls
        # -----------------------------------------------------

        self.control_frame = ttk.LabelFrame(
            main_box,
            text=language("config_frame_title"),
            padding=(12, 8, 12, 10)
        )
        self.control_frame.pack(
            fill=tk.X,
            pady=(0, 8)
        )

        self.control_frame.columnconfigure(1, weight=1)

        # Step 1: Image source

        self.lbl_step1 = ttk.Label(
            self.control_frame,
            text=language("step1_title"),
            style="SectionStep.TLabel"
        )
        self.lbl_step1.grid(
            row=0,
            column=0,
            sticky=tk.W,
            padx=6,
            pady=3
        )

        source_box = ttk.Frame(
            self.control_frame,
            style="Card.TFrame"
        )
        source_box.grid(
            row=0,
            column=1,
            sticky=tk.EW,
            padx=6,
            pady=3
        )

        self.lbl_samples = ttk.Label(
            source_box,
            text=language("samples_label"),
            style="Card.TLabel"
        )
        self.lbl_samples.pack(
            side=tk.LEFT,
            padx=(0, 6)
        )

        self.samples_combo = ttk.Combobox(
            source_box,
            state="readonly",
            width=28
        )
        self.samples_combo.pack(
            side=tk.LEFT,
            padx=(0, 8)
        )
        self.samples_combo.bind(
            "<<ComboboxSelected>>",
            self._on_sample_selected
        )

        self.btn_browse = ttk.Button(
            source_box,
            text=language("browse_button"),
            style="Browse.TButton",
            command=self._browse_custom_image
        )
        self.btn_browse.pack(
            side=tk.LEFT,
            padx=(0, 8)
        )

        self.lbl_current_file = ttk.Label(
            source_box,
            text="",
            style="FileBadge.TLabel"
        )
        self.lbl_current_file.pack(
            side=tk.LEFT,
            padx=(4, 0)
        )

        # Step 2: OCR engine selection

        self.lbl_step2 = ttk.Label(
            self.control_frame,
            text=language("step2_title"),
            style="SectionStep.TLabel"
        )
        self.lbl_step2.grid(
            row=1,
            column=0,
            sticky=tk.W,
            padx=6,
            pady=3
        )

        engine_box = ttk.Frame(
            self.control_frame,
            style="Card.TFrame"
        )
        engine_box.grid(
            row=1,
            column=1,
            sticky=tk.EW,
            padx=6,
            pady=3
        )

        self.lbl_method = ttk.Label(
            engine_box,
            text=language("ocr_method_label"),
            style="Card.TLabel"
        )
        self.lbl_method.pack(
            side=tk.LEFT,
            padx=(0, 6)
        )

        self.engine_combo = ttk.Combobox(
            engine_box,
            state="readonly",
            width=36
        )
        self._refresh_engine_combo_values()
        self.engine_combo.pack(
            side=tk.LEFT,
            padx=(0, 8)
        )
        self.engine_combo.bind(
            "<<ComboboxSelected>>",
            self._on_engine_selected
        )

        self.lbl_engine_hint = ttk.Label(
            engine_box,
            text="",
            style="Hint.TLabel"
        )
        self.lbl_engine_hint.pack(
            side=tk.LEFT,
            padx=(6, 0)
        )
        self._update_engine_hint()

        # Action buttons

        action_box = ttk.Frame(
            self.control_frame,
            style="Card.TFrame"
        )
        action_box.grid(
            row=0,
            column=2,
            rowspan=2,
            padx=(10, 4),
            pady=2,
            sticky=tk.E
        )

        self.btn_run = ttk.Button(
            action_box,
            text=f"▶  {language('run_button')}",
            style="Primary.TButton",
            command=self._run_ocr
        )
        self.btn_run.pack(
            side=tk.TOP,
            fill=tk.X,
            pady=(0, 4)
        )

        self.btn_test = ttk.Button(
            action_box,
            text="📊  Test accuracy",
            command=self._run_accuracy_test
        )
        self.btn_test.pack(
            side=tk.TOP,
            fill=tk.X,
            pady=(0, 4)
        )

        self.btn_clear = ttk.Button(
            action_box,
            text=language("clear_button"),
            style="Danger.TButton",
            command=self._clear_all
        )
        self.btn_clear.pack(
            side=tk.TOP,
            fill=tk.X
        )

        # -----------------------------------------------------
        # 3. Main content
        # -----------------------------------------------------

        content_pane = ttk.PanedWindow(
            main_box,
            orient=tk.HORIZONTAL
        )
        content_pane.pack(
            fill=tk.BOTH,
            expand=True,
            pady=(0, 8)
        )

        # Left: Image preview

        self.img_frame = ttk.LabelFrame(
            content_pane,
            text=language("preview_frame_title"),
            padding=8
        )
        content_pane.add(
            self.img_frame,
            weight=1
        )

        # Zoom controls

        zoom_frame = ttk.Frame(
            self.img_frame,
            style="Card.TFrame"
        )
        zoom_frame.pack(
            fill=tk.X,
            pady=(0, 5)
        )

        ttk.Button(
            zoom_frame,
            text="−",
            width=4,
            command=lambda: self._change_zoom(0.8)
        ).pack(
            side=tk.LEFT,
            padx=2
        )

        ttk.Button(
            zoom_frame,
            text="+",
            width=4,
            command=lambda: self._change_zoom(1.25)
        ).pack(
            side=tk.LEFT,
            padx=2
        )

        ttk.Button(
            zoom_frame,
            text="100%",
            command=self._reset_zoom
        ).pack(
            side=tk.LEFT,
            padx=2
        )

        # Scrollable preview container

        self.preview_container = ttk.Frame(
            self.img_frame,
            style="Card.TFrame"
        )
        self.preview_container.pack(
            fill=tk.BOTH,
            expand=True
        )

        self.preview_container.grid_rowconfigure(
            0,
            weight=1
        )
        self.preview_container.grid_columnconfigure(
            0,
            weight=1
        )

        self.preview_canvas = tk.Canvas(
            self.preview_container,
            background="#ffffff",
            highlightthickness=0
        )
        self.preview_canvas.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        self.preview_vscroll = ttk.Scrollbar(
            self.preview_container,
            orient=tk.VERTICAL,
            command=self.preview_canvas.yview
        )
        self.preview_vscroll.grid(
            row=0,
            column=1,
            sticky="ns"
        )

        self.preview_hscroll = ttk.Scrollbar(
            self.preview_container,
            orient=tk.HORIZONTAL,
            command=self.preview_canvas.xview
        )
        self.preview_hscroll.grid(
            row=1,
            column=0,
            sticky="ew"
        )

        self.preview_canvas.configure(
            xscrollcommand=self.preview_hscroll.set,
            yscrollcommand=self.preview_vscroll.set
        )

        self.image_canvas_placeholder = self.preview_canvas.create_text(
            200,
            150,
            text=language("no_image_label"),
            fill="#64748b",
            font=("Segoe UI", 10),
            width=300
        )

        self.image_canvas_item = None

        self.preview_canvas.bind(
            "<Configure>",
            self._on_preview_resize
        )

        self.lbl_image_info = ttk.Label(
            self.img_frame,
            text="",
            style="Stats.TLabel",
            anchor=tk.W
        )
        self.lbl_image_info.pack(
            fill=tk.X,
            pady=(4, 0)
        )

        # Right: Recognized text

        self.text_frame = ttk.LabelFrame(
            content_pane,
            text=language("result_frame_title"),
            padding=8
        )
        content_pane.add(
            self.text_frame,
            weight=1
        )

        text_toolbar = ttk.Frame(
            self.text_frame,
            style="Card.TFrame"
        )
        text_toolbar.pack(
            fill=tk.X,
            pady=(0, 6)
        )

        self.lbl_stats = ttk.Label(
            text_toolbar,
            text="",
            style="Stats.TLabel"
        )
        self.lbl_stats.pack(side=tk.LEFT)

        self.btn_save = ttk.Button(
            text_toolbar,
            text=f"💾  {language('save_button')}",
            style="Indigo.TButton",
            command=self._save_to_file
        )
        self.btn_save.pack(
            side=tk.RIGHT,
            padx=(4, 0)
        )

        self.btn_copy = ttk.Button(
            text_toolbar,
            text=f"📋  {language('copy_button')}",
            style="Success.TButton",
            command=self._copy_to_clipboard
        )
        self.btn_copy.pack(
            side=tk.RIGHT,
            padx=(4, 0)
        )

        # Results notebook
        self.results_notebook = ttk.Notebook(self.text_frame)
        self.results_notebook.pack(fill=tk.BOTH, expand=True)

        # OCR result tab
        self.ocr_tab = ttk.Frame(self.results_notebook, style="Card.TFrame")
        self.results_notebook.add(self.ocr_tab, text="Wynik OCR")

        text_area_box = ttk.Frame(self.ocr_tab, style="Card.TFrame")
        text_area_box.pack(fill=tk.BOTH, expand=True)

        self.text_result = tk.Text(
            text_area_box,
            wrap=tk.WORD,
            font=("Consolas", 10),
            bg="#ffffff",
            fg="#0f172a",
            relief="solid",
            bd=1,
            padx=10,
            pady=10,
            selectbackground="#bfdbfe",
            undo=True
        )
        self.text_result.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.text_result.bind("<KeyRelease>", self._update_text_stats)

        self.text_scroll = ttk.Scrollbar(
            text_area_box,
            orient=tk.VERTICAL,
            command=self.text_result.yview
        )
        self.text_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text_result["yscrollcommand"] = self.text_scroll.set

        # Accuracy report tab
        self.accuracy_tab = ttk.Frame(self.results_notebook, style="Card.TFrame")
        self.results_notebook.add(self.accuracy_tab, text="Test dokładności")

        # Chart area
        self.accuracy_chart = tk.Canvas(
            self.accuracy_tab,
            height=260,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#e2e8f0"
        )
        self.accuracy_chart.pack(
            side=tk.BOTTOM,
            fill=tk.X,
            padx=4,
            pady=(4, 4)
        )

        # Report text area
        accuracy_box = ttk.Frame(self.accuracy_tab, style="Card.TFrame")
        accuracy_box.pack(fill=tk.BOTH, expand=True, padx=4, pady=(4, 0))

        self.accuracy_result = tk.Text(
            accuracy_box,
            wrap=tk.NONE,
            font=("Consolas", 10),
            bg="#ffffff",
            fg="#0f172a",
            relief="solid",
            bd=1,
            padx=10,
            pady=10,
            state=tk.NORMAL
        )
        self.accuracy_result.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        accuracy_scroll_y = ttk.Scrollbar(
            accuracy_box,
            orient=tk.VERTICAL,
            command=self.accuracy_result.yview
        )
        accuracy_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)

        accuracy_scroll_x = ttk.Scrollbar(
            accuracy_box,
            orient=tk.HORIZONTAL,
            command=self.accuracy_result.xview
        )
        accuracy_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)

        self.accuracy_result.configure(
            yscrollcommand=accuracy_scroll_y.set,
            xscrollcommand=accuracy_scroll_x.set
        )

        self.accuracy_result.insert(
            tk.END,
            "Raport dokładności OCR pojawi się tutaj po uruchomieniu testu."
        )

        self._update_text_stats()

        self._update_text_stats()

        # -----------------------------------------------------
        # 4. Bottom status bar
        # -----------------------------------------------------

        status_bar = ttk.Frame(
            main_box,
            style="Status.TFrame",
            padding=(10, 6, 10, 6)
        )
        status_bar.pack(fill=tk.X)

        self.lbl_status = ttk.Label(
            status_bar,
            text=f"● {language('status_ready')}",
            style="Status.TLabel"
        )
        self.lbl_status.pack(side=tk.LEFT)

        self.progress_bar = ttk.Progressbar(
            status_bar,
            mode="indeterminate",
            length=160,
            style="Horizontal.TProgressbar"
        )

    # ---------------------------------------------------------
    # Zoom and image preview
    # ---------------------------------------------------------

    def _change_zoom(self, factor: float) -> None:
        """Changes image preview zoom."""
        if self.original_image is None:
            return

        self.preview_zoom = max(
            0.25,
            min(4.0, self.preview_zoom * factor)
        )

        self._render_preview(
            self.preview_canvas.winfo_width(),
            self.preview_canvas.winfo_height()
        )

    def _reset_zoom(self) -> None:
        """Resets image preview zoom to the default fit size."""
        self.preview_zoom = 1.0

        self._render_preview(
            self.preview_canvas.winfo_width(),
            self.preview_canvas.winfo_height()
        )

    def _on_preview_resize(self, _event=None) -> None:
        """Handles responsive resizing of the image preview."""
        if self.original_image is None:
            return

        width = self.preview_canvas.winfo_width()
        height = self.preview_canvas.winfo_height()

        if width <= 10 or height <= 10:
            return

        if (
            abs(self._last_preview_size[0] - width) < 6
            and abs(self._last_preview_size[1] - height) < 6
        ):
            return

        self._last_preview_size = (width, height)
        self._render_preview(width, height)

    def _render_preview(self, max_w: int, max_h: int) -> None:
        """Scales and renders the image on a scrollable canvas."""
        if (
                self.original_image is None
                or Image is None
                or ImageTk is None
        ):
            return

        orig_w, orig_h = self.original_image.size

        if orig_w <= 0 or orig_h <= 0:
            return

        avail_w = max(50, max_w - 16)
        avail_h = max(50, max_h - 16)

        # Fit the image into the preview area at the default zoom.
        fit_scale = min(
            avail_w / orig_w,
            avail_h / orig_h
        )

        # Apply the selected zoom level to the fitted image.
        scale = fit_scale * self.preview_zoom

        new_w = max(1, int(orig_w * scale))
        new_h = max(1, int(orig_h * scale))

        resample_mode = getattr(
            Image,
            "Resampling",
            Image
        ).LANCZOS

        preview_img = self.original_image.resize(
            (new_w, new_h),
            resample=resample_mode
        )

        self.tk_image = ImageTk.PhotoImage(preview_img)

        if self.image_canvas_item is None:
            self.image_canvas_item = self.preview_canvas.create_image(
                0,
                0,
                anchor=tk.NW,
                image=self.tk_image
            )
        else:
            self.preview_canvas.itemconfigure(
                self.image_canvas_item,
                image=self.tk_image
            )

        self.preview_canvas.coords(
            self.image_canvas_item,
            0,
            0
        )

        self.preview_canvas.itemconfigure(
            self.image_canvas_placeholder,
            state=tk.HIDDEN
        )

        self.preview_canvas.configure(
            scrollregion=(0, 0, new_w, new_h)
        )

    # ---------------------------------------------------------
    # Keyboard shortcuts
    # ---------------------------------------------------------

    def _setup_shortcuts(self) -> None:
        """Binds convenient keyboard shortcuts."""
        self.root.bind(
            "<Control-o>",
            lambda _e: self._browse_custom_image()
        )
        self.root.bind(
            "<Control-O>",
            lambda _e: self._browse_custom_image()
        )
        self.root.bind(
            "<Control-r>",
            lambda _e: self._run_ocr()
        )
        self.root.bind(
            "<Control-R>",
            lambda _e: self._run_ocr()
        )
        self.root.bind(
            "<F5>",
            lambda _e: self._run_ocr()
        )
        self.root.bind(
            "<Control-s>",
            lambda _e: self._save_to_file()
        )
        self.root.bind(
            "<Control-S>",
            lambda _e: self._save_to_file()
        )

    # ---------------------------------------------------------
    # Engine selection and language
    # ---------------------------------------------------------

    def _refresh_engine_combo_values(self) -> None:
        """Refreshes OCR engine names in the selection box."""
        current_idx = self.engine_combo.current()

        if current_idx < 0:
            current_idx = 0

        display_names = [
            language(f"engines.{key}")
            for key in self.engine_keys
        ]

        self.engine_combo["values"] = display_names
        self.engine_combo.current(current_idx)

    def _update_engine_hint(self) -> None:
        """Updates the description of the selected OCR engine."""
        idx = self.engine_combo.current()

        if 0 <= idx < len(self.engine_keys):
            key = self.engine_keys[idx]
            hint = language(f"engine_hints.{key}")
            self.lbl_engine_hint.config(text=hint)

    def _on_engine_selected(self, _event=None) -> None:
        """Handles OCR engine selection."""
        self._update_engine_hint()

    def _on_language_changed(self, _event=None) -> None:
        """Handles dynamic locale change."""
        chosen = self.lang_combo.get()
        new_locale = "pl" if "PL" in chosen else "en"

        language.set_locale(new_locale)

        self.root.title(language("app_title"))
        self.lbl_title.config(text=language("app_title"))
        self.lbl_subtitle.config(text=language("app_subtitle"))
        self.lbl_language.config(text=language("language_label"))

        self.control_frame.config(
            text=language("config_frame_title")
        )
        self.lbl_step1.config(text=language("step1_title"))
        self.lbl_step2.config(text=language("step2_title"))
        self.lbl_samples.config(text=language("samples_label"))

        self.btn_browse.config(
            text=language("browse_button")
        )
        self.lbl_method.config(
            text=language("ocr_method_label")
        )
        self.btn_run.config(
            text=f"▶  {language('run_button')}"
        )
        self.btn_clear.config(
            text=language("clear_button")
        )
        self.btn_copy.config(
            text=f"📋  {language('copy_button')}"
        )
        self.btn_save.config(
            text=f"💾  {language('save_button')}"
        )

        self.img_frame.config(
            text=language("preview_frame_title")
        )
        self.text_frame.config(
            text=language("result_frame_title")
        )

        if not self.selected_image_path:
            self.preview_canvas.itemconfigure(
                self.image_canvas_placeholder,
                text=language("no_image_label"),
                state=tk.NORMAL
            )

        self._refresh_engine_combo_values()
        self._update_engine_hint()
        self._update_text_stats()
        self._update_image_meta()

        self.lbl_status.config(
            text=f"● {language('status_ready')}"
        )

    # ---------------------------------------------------------
    # Image loading
    # ---------------------------------------------------------

    def _load_sample_files(self) -> None:
        """Loads available sample images from the data/samples folder."""
        if SAMPLES_DIR.exists():
            samples = sorted([
                file.name
                for file in SAMPLES_DIR.iterdir()
                if (
                    file.is_file()
                    and file.suffix.lower() in [
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".bmp",
                        ".tiff"
                    ]
                )
            ])

            if samples:
                self.samples_combo["values"] = samples
                self.samples_combo.current(0)
                self._on_sample_selected()
            else:
                self.samples_combo["values"] = [
                    language("sample_no_files")
                ]
                self.samples_combo.current(0)
        else:
            self.samples_combo["values"] = [
                language("sample_no_files")
            ]
            self.samples_combo.current(0)

    def _on_sample_selected(self, _event=None) -> None:
        """Loads the selected bundled sample."""
        selected_name = self.samples_combo.get()

        if (
            not selected_name
            or selected_name == language("sample_no_files")
        ):
            return

        sample_path = SAMPLES_DIR / selected_name

        if sample_path.exists() and sample_path.is_file():
            self._display_image(sample_path)

    def _browse_custom_image(self) -> None:
        """Opens a dialog for selecting a custom image."""
        file_path = filedialog.askopenfilename(
            title=language("browse_button"),
            filetypes=[
                (
                    "Image files",
                    "*.png *.jpg *.jpeg *.bmp *.tiff"
                ),
                ("All files", "*.*")
            ]
        )

        if file_path:
            self._display_image(Path(file_path))

    def _display_image(self, path: Path) -> None:
        """Loads and prepares an image for rendering."""
        self.selected_image_path = path
        self.lbl_current_file.config(
            text=f"📁 {path.name}"
        )

        try:
            if Image is not None:
                self.original_image = Image.open(path).convert("RGB")
                self.preview_zoom = 1.0
                self._last_preview_size = (0, 0)

                self._update_image_meta()

                self.root.update_idletasks()

                width = self.preview_canvas.winfo_width()
                height = self.preview_canvas.winfo_height()

                self._render_preview(
                    max(width, 200),
                    max(height, 200)
                )
            else:
                self.preview_canvas.itemconfigure(
                    self.image_canvas_placeholder,
                    text=f"Selected: {path.name}",
                    state=tk.NORMAL
                )

            self.lbl_status.config(
                text=f"● {language('status_loaded', filename=path.name)}"
            )

        except Exception as e:
            messagebox.showerror(
                "Error",
                language("error_load_failed", error=str(e))
            )

    def _update_image_meta(self) -> None:
        """Updates resolution and file size label below preview."""
        if (
            not self.selected_image_path
            or self.original_image is None
        ):
            self.lbl_image_info.config(text="")
            return

        width, height = self.original_image.size
        size_bytes = self.selected_image_path.stat().st_size

        if size_bytes < 1024 * 1024:
            size_str = f"{size_bytes / 1024:.1f} KB"
        else:
            size_str = f"{size_bytes / (1024 * 1024):.2f} MB"

        self.lbl_image_info.config(
            text=(
                f"ℹ  {language('image_meta', width=width, height=height, size=size_str)}"
            )
        )

    # ---------------------------------------------------------
    # Text statistics
    # ---------------------------------------------------------

    def _render_accuracy_chart(self, comparison: AccuracyComparisonReport) -> None:
        """Draws accuracy and error comparison charts."""
        canvas = self.accuracy_chart
        canvas.delete("all")

        reports = list(comparison.reports.values())

        if not reports:
            canvas.create_text(
                20, 20,
                anchor=tk.NW,
                text="No accuracy results available.",
                fill="#64748b",
                font=("Segoe UI", 10)
            )
            return

        width = max(canvas.winfo_width(), 600)
        row_height = 28
        group_height = 35 + len(reports) * row_height
        canvas_height = 15 + 3 * group_height + 15

        canvas.configure(height=canvas_height, scrollregion=(0, 0, width, canvas_height))

        groups = [
            ("Accuracy (%)", "overall_accuracy_percent", 100.0, "#2563eb", "%"),
            ("Absolute error (characters)", "absolute_error", None, "#ef4444", ""),
            ("Relative error (%)", "relative_error_percent", 100.0, "#f59e0b", "%"),
        ]

        y = 12

        for title, attribute, fixed_max, color, suffix in groups:
            values = [getattr(report, attribute) for report in reports]
            max_value = fixed_max if fixed_max is not None else max(max(values), 1)

            canvas.create_text(
                12, y,
                anchor=tk.NW,
                text=title,
                fill="#0f172a",
                font=("Segoe UI", 10, "bold")
            )

            y += 24

            label_width = 170
            value_width = 75
            bar_start = label_width
            bar_width = max(100, width - label_width - value_width - 30)

            for report, value in zip(reports, values):
                canvas.create_text(
                    12, y + 8,
                    anchor=tk.W,
                    text=report.algorithm_name,
                    fill="#334155",
                    font=("Segoe UI", 9)
                )

                canvas.create_rectangle(
                    bar_start,
                    y,
                    bar_start + bar_width,
                    y + 16,
                    fill="#e2e8f0",
                    outline=""
                )

                filled_width = bar_width * max(0, min(value / max_value, 1.0))

                canvas.create_rectangle(
                    bar_start,
                    y,
                    bar_start + filled_width,
                    y + 16,
                    fill=color,
                    outline=""
                )

                value_text = f"{value:.2f}{suffix}" if suffix else f"{int(value)}"

                canvas.create_text(
                    bar_start + bar_width + 8,
                    y + 8,
                    anchor=tk.W,
                    text=value_text,
                    fill="#0f172a",
                    font=("Segoe UI", 9, "bold")
                )

                y += row_height

            y += 10

    def _update_text_stats(self, _event=None) -> None:
        """Calculates and updates character, word, and line count."""
        raw_text = self.text_result.get("1.0", tk.END)

        if raw_text.endswith("\n"):
            raw_text = raw_text[:-1]

        chars = len(raw_text)
        words = len(raw_text.split()) if raw_text.strip() else 0
        lines = len(raw_text.splitlines()) if raw_text.strip() else 0

        self.lbl_stats.config(
            text=language(
                "stats_info",
                chars=chars,
                words=words,
                lines=lines
            )
        )

    # ---------------------------------------------------------
    # OCR execution
    # ---------------------------------------------------------

    def _run_ocr(self) -> None:
        """Triggers asynchronous OCR recognition."""
        if self._is_processing:
            return

        if (
            not self.selected_image_path
            or not self.selected_image_path.exists()
        ):
            messagebox.showwarning(
                "Warning",
                language("warning_no_image")
            )
            return

        current_idx = self.engine_combo.current()

        engine_key = (
            self.engine_keys[current_idx]
            if 0 <= current_idx < len(self.engine_keys)
            else None
        )

        engine = self.engines.get(engine_key)

        if not engine:
            messagebox.showerror(
                "Error",
                language("error_no_engine")
            )
            return

        engine_display_name = language(
            f"engines.{engine_key}"
        )

        self._is_processing = True

        self.lbl_status.config(
            text=f"⏳ {language('status_processing', method=engine_display_name)}"
        )

        self.btn_run.config(state=tk.DISABLED)
        self.btn_test.config(state=tk.DISABLED)
        self.btn_clear.config(state=tk.DISABLED)

        self.progress_bar.pack(
            side=tk.RIGHT,
            padx=6
        )
        self.progress_bar.start(10)

        self.root.update_idletasks()

        image_path = self.selected_image_path
        start_time = time.perf_counter()

        def _worker() -> None:
            try:
                image_name = image_path.name

                if Image is not None:
                    import numpy as np

                    img_np = np.array(
                        Image.open(image_path).convert("RGB")
                    )

                    try:
                        result = engine.recognize(
                            img_np,
                            image_name=image_name
                        )
                    except TypeError:
                        result = engine.recognize(img_np)
                else:
                    try:
                        result = engine.recognize(
                            image_path,
                            image_name=image_name
                        )
                    except TypeError:
                        result = engine.recognize(image_path)

                elapsed = time.perf_counter() - start_time

                self._ocr_queue.put(
                    ("success", result, elapsed)
                )

            except Exception as e:
                self._ocr_queue.put(
                    ("ocr_error", str(e), 0.0)
                )

        threading.Thread(
            target=_worker,
            daemon=True
        ).start()

        self.root.after(
            40,
            self._poll_ocr_queue
        )

    # ---------------------------------------------------------
    # Accuracy evaluation
    # ---------------------------------------------------------

    def _run_accuracy_test(self) -> None:
        """Runs character accuracy tests for available OCR engines."""
        if self._is_processing:
            return

        active_engines = []

        for key in ("template_matching", "hog_knn"):
            engine = self.engines[key]

            if key == "template_matching" and engine.templates:
                active_engines.append(engine)

            elif key == "hog_knn" and engine.is_ready:
                active_engines.append(engine)

        if not active_engines:
            messagebox.showwarning(
                "Accuracy test",
                "No OCR engines are ready for accuracy evaluation."
            )
            return

        self._is_processing = True

        self.accuracy_result.delete("1.0", tk.END)
        self.accuracy_result.insert(
            tk.END,
            "Running accuracy tests..."
        )

        self.btn_run.config(state=tk.DISABLED)
        self.btn_test.config(state=tk.DISABLED)
        self.btn_clear.config(state=tk.DISABLED)

        self.lbl_status.config(
            text="⏳ Running character accuracy tests..."
        )

        self.progress_bar.pack(
            side=tk.RIGHT,
            padx=6
        )
        self.progress_bar.start(10)

        def worker() -> None:
            try:
                comparison = self.evaluator.evaluate_all(
                    engines=active_engines,
                    samples_per_char=2
                )

                self._ocr_queue.put(
                    ("accuracy_success", comparison, 0.0)
                )

            except Exception as e:
                self._ocr_queue.put(
                    ("accuracy_error", str(e), 0.0)
                )

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

        self.root.after(
            40,
            self._poll_ocr_queue
        )

    # ---------------------------------------------------------
    # Background task result handling
    # ---------------------------------------------------------

    def _poll_ocr_queue(self) -> None:
        """Polls the queue for OCR completion from the background thread."""
        try:
            status, payload, elapsed = self._ocr_queue.get_nowait()

            if status == "success":
                self.text_result.delete(
                    "1.0",
                    tk.END
                )
                self.text_result.insert(
                    tk.END,
                    payload
                )

                self._update_text_stats()

                self.lbl_status.config(
                    text=f"✓ {language('status_done_time', time=elapsed)}"
                )


            elif status == "accuracy_success":

                report = payload

                self.accuracy_result.config(state=tk.NORMAL)

                self.accuracy_result.delete("1.0", tk.END)

                self.accuracy_result.insert(

                    tk.END,

                    report.format_comparison_table()

                )

                self._render_accuracy_chart(report)

                self.results_notebook.select(self.accuracy_tab)

                self.lbl_status.config(text="✓ Accuracy tests completed")

            elif status == "accuracy_error":
                self.lbl_status.config(
                    text="✗ Accuracy test failed"
                )

                messagebox.showerror(
                    "Accuracy test error",
                    f"Character accuracy evaluation failed:\n{payload}"
                )

            else:
                self.lbl_status.config(
                    text=f"✗ {language('status_error')}"
                )

                messagebox.showerror(
                    "Error",
                    language(
                        "error_ocr_failed",
                        error=payload
                    )
                )

            self._finish_processing()

        except queue.Empty:
            if self._is_processing:
                self.root.after(
                    40,
                    self._poll_ocr_queue
                )

    def _finish_processing(self) -> None:
        """Resets execution state and control widgets."""
        self.progress_bar.stop()
        self.progress_bar.pack_forget()

        self.btn_run.config(state=tk.NORMAL)
        self.btn_clear.config(state=tk.NORMAL)
        self.btn_test.config(state=tk.NORMAL)

        self._is_processing = False

    # ---------------------------------------------------------
    # Clipboard and file export
    # ---------------------------------------------------------

    def _copy_to_clipboard(self) -> None:
        """Copies recognized text to OS clipboard."""
        text = self.text_result.get(
            "1.0",
            tk.END
        ).strip()

        if not text:
            messagebox.showinfo(
                "Clipboard",
                language("info_empty_clipboard")
            )
            return

        self.root.clipboard_clear()
        self.root.clipboard_append(text)

        self.lbl_status.config(
            text=f"✓ {language('status_copied')}"
        )

        self.btn_copy.config(
            text=f"✓  {language('copied_badge')}"
        )

        def _restore_button() -> None:
            if self.btn_copy.winfo_exists():
                self.btn_copy.config(
                    text=f"📋  {language('copy_button')}"
                )

        self.root.after(
            1600,
            _restore_button
        )

    def _save_to_file(self) -> None:
        """Exports recognized text to a chosen .txt file."""
        text = self.text_result.get(
            "1.0",
            tk.END
        ).strip()

        if not text:
            messagebox.showinfo(
                language("save_button"),
                language("info_empty_clipboard")
            )
            return

        default_name = (
            f"ocr_{self.selected_image_path.stem}.txt"
            if self.selected_image_path
            else "ocr_result.txt"
        )

        file_path = filedialog.asksaveasfilename(
            title=language("save_button"),
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[
                (
                    language("file_dialog_txt"),
                    "*.txt"
                ),
                ("All files", "*.*")
            ]
        )

        if file_path:
            try:
                with open(
                    file_path,
                    "w",
                    encoding="utf-8"
                ) as file:
                    file.write(text)

                self.lbl_status.config(
                    text=(
                        f"✓ {language('status_saved', filename=Path(file_path).name)}"
                    )
                )

            except Exception as e:
                messagebox.showerror(
                    "Error",
                    f"Failed to save file:\n{e}"
                )

    # ---------------------------------------------------------
    # Clear results
    # ---------------------------------------------------------

    def _clear_all(self) -> None:
        """Clears text result area and stats."""
        if self._is_processing:
            return

        self.text_result.delete(
            "1.0",
            tk.END
        )

        self._update_text_stats()

        self.lbl_status.config(
            text=f"● {language('status_ready')}"
        )


def run() -> None:
    """Entry point for launching the GUI application."""
    root = tk.Tk()
    _app = OCRAppGUI(root)
    root.mainloop()
