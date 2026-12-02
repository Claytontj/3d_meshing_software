"""Small Tk desktop interface for preparing masks and running COLMAP."""

import math
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .config import Config, load_config, save_config
from .mesh_cleanup import StlExports, export_fused_point_cloud_stl, export_solidworks_stl
from .pipeline import (
    collect_mesh_output,
    extract_frames,
    new_workspace,
    prepare_object_masks,
    run_colmap,
)
from .solidify import SolidOptions

# Voxels along the object's longest side for each "Detail" choice of the solid STL.
DETAIL_RESOLUTION = {"Draft": 200, "Standard": 300, "Fine": 400}


class CropSelector(tk.Toplevel):
    """Interactive crop rectangle for the first frame of the selected video."""

    def __init__(
        self,
        master: tk.Misc,
        image: np.ndarray,
        initial_crop: tuple[int, int, int, int],
    ) -> None:
        super().__init__(master)
        self.title("Choose video crop")
        self.transient(master)
        self.grab_set()
        self.result: tuple[int, int, int, int] | None = None
        self.image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.image_height, self.image_width = self.image.shape[:2]
        x, y, width, height = initial_crop
        if width <= 0 or height <= 0:
            x, y, width, height = 0, 0, self.image_width, self.image_height
        self.crop = [
            max(0, min(x, self.image_width - 2)),
            max(0, min(y, self.image_height - 2)),
            max(2, min(width, self.image_width)),
            max(2, min(height, self.image_height)),
        ]
        self._keep_crop_in_bounds()
        self.drag_edges: set[str] = set()
        self.drag_start = (0, 0)
        self.start_crop = self.crop[:]
        self.preview: ImageTk.PhotoImage | None = None
        self.preview_scale = 1.0
        self.preview_origin = (0, 0)

        ttk.Label(
            self,
            text="Drag the red borders or corner handles. Everything inside the rectangle is kept.",
        ).pack(fill="x", padx=8, pady=(8, 4))
        self.canvas = tk.Canvas(self, width=900, height=620, bg="#202020", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=4)
        self.canvas.bind("<Configure>", lambda _event: self._render())
        self.canvas.bind("<Button-1>", self._begin_drag)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", lambda _event: self._finish_drag())

        buttons = ttk.Frame(self)
        buttons.pack(fill="x", padx=8, pady=8)
        ttk.Button(buttons, text="Use full frame", command=self._full_frame).pack(side="left")
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="right", padx=(4, 0))
        ttk.Button(buttons, text="Apply crop", command=self._apply).pack(side="right")
        self.geometry("980x760")
        self._render()

    def _keep_crop_in_bounds(self) -> None:
        x, y, width, height = self.crop
        width = max(2, min(width, self.image_width))
        height = max(2, min(height, self.image_height))
        x = max(0, min(x, self.image_width - width))
        y = max(0, min(y, self.image_height - height))
        self.crop = [x, y, width, height]

    def _canvas_crop(self) -> tuple[float, float, float, float]:
        x, y, width, height = self.crop
        origin_x, origin_y = self.preview_origin
        return (
            origin_x + x * self.preview_scale,
            origin_y + y * self.preview_scale,
            origin_x + (x + width) * self.preview_scale,
            origin_y + (y + height) * self.preview_scale,
        )

    def _render(self) -> None:
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        self.preview_scale = min(
            canvas_width / self.image_width, canvas_height / self.image_height, 1.0
        )
        shown_width = max(1, round(self.image_width * self.preview_scale))
        shown_height = max(1, round(self.image_height * self.preview_scale))
        display = self.image.copy()
        left, top, right, bottom = self.crop[0], self.crop[1], self.crop[0] + self.crop[2], self.crop[1] + self.crop[3]
        outside = np.ones((self.image_height, self.image_width), dtype=bool)
        outside[top:bottom, left:right] = False
        display[outside] = (display[outside] * 0.35).astype(np.uint8)
        resized = Image.fromarray(display).resize((shown_width, shown_height), Image.Resampling.BILINEAR)
        self.preview = ImageTk.PhotoImage(resized)
        self.preview_origin = (
            (canvas_width - shown_width) // 2,
            (canvas_height - shown_height) // 2,
        )
        self.canvas.delete("all")
        self.canvas.create_image(*self.preview_origin, image=self.preview, anchor="nw")
        crop_left, crop_top, crop_right, crop_bottom = self._canvas_crop()
        self.canvas.create_rectangle(
            crop_left, crop_top, crop_right, crop_bottom, outline="#ff3030", width=3
        )
        handle_size = 7
        for handle_x, handle_y in (
            (crop_left, crop_top),
            (crop_right, crop_top),
            (crop_left, crop_bottom),
            (crop_right, crop_bottom),
            ((crop_left + crop_right) / 2, crop_top),
            ((crop_left + crop_right) / 2, crop_bottom),
            (crop_left, (crop_top + crop_bottom) / 2),
            (crop_right, (crop_top + crop_bottom) / 2),
        ):
            self.canvas.create_rectangle(
                handle_x - handle_size,
                handle_y - handle_size,
                handle_x + handle_size,
                handle_y + handle_size,
                fill="#ffffff",
                outline="#ff3030",
            )

    def _image_point(self, event: tk.Event) -> tuple[int, int]:
        origin_x, origin_y = self.preview_origin
        x = round((event.x - origin_x) / self.preview_scale)
        y = round((event.y - origin_y) / self.preview_scale)
        return (
            max(0, min(self.image_width - 1, x)),
            max(0, min(self.image_height - 1, y)),
        )

    def _begin_drag(self, event: tk.Event) -> None:
        x, y = self._image_point(event)
        crop_x, crop_y, width, height = self.crop
        crop_right, crop_bottom = crop_x + width, crop_y + height
        tolerance = max(8, round(12 / self.preview_scale))
        self.drag_edges = set()
        if abs(x - crop_x) <= tolerance:
            self.drag_edges.add("left")
        elif abs(x - crop_right) <= tolerance:
            self.drag_edges.add("right")
        if abs(y - crop_y) <= tolerance:
            self.drag_edges.add("top")
        elif abs(y - crop_bottom) <= tolerance:
            self.drag_edges.add("bottom")
        if not self.drag_edges and crop_x <= x <= crop_right and crop_y <= y <= crop_bottom:
            self.drag_edges.add("move")
        self.drag_start = (x, y)
        self.start_crop = self.crop[:]

    def _drag(self, event: tk.Event) -> None:
        if not self.drag_edges:
            return
        x, y = self._image_point(event)
        start_x, start_y, start_width, start_height = self.start_crop
        start_right, start_bottom = start_x + start_width, start_y + start_height
        if "move" in self.drag_edges:
            delta_x = x - self.drag_start[0]
            delta_y = y - self.drag_start[1]
            self.crop = [start_x + delta_x, start_y + delta_y, start_width, start_height]
        else:
            new_left = x if "left" in self.drag_edges else start_x
            new_right = x if "right" in self.drag_edges else start_right
            new_top = y if "top" in self.drag_edges else start_y
            new_bottom = y if "bottom" in self.drag_edges else start_bottom
            if new_right - new_left >= 2:
                self.crop[0] = new_left
                self.crop[2] = new_right - new_left
            if new_bottom - new_top >= 2:
                self.crop[1] = new_top
                self.crop[3] = new_bottom - new_top
        self._keep_crop_in_bounds()
        self._render()

    def _finish_drag(self) -> None:
        self.drag_edges = set()

    def _full_frame(self) -> None:
        self.crop = [0, 0, self.image_width, self.image_height]
        self._render()

    def _apply(self) -> None:
        self.result = (self.crop[0], self.crop[1], self.crop[2], self.crop[3])
        self.destroy()


class MeshApp(tk.Tk):
    def __init__(self, config_path: Path) -> None:
        super().__init__()
        self.config_path = config_path.resolve()
        self.config = load_config(self.config_path)
        self.title("Turntable Mesh")
        self.geometry("1120x900")
        self.minsize(850, 720)
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.workspace: Path | None = None
        self.prepared_config: Config | None = None
        self.frames: list[Path] = []
        self.masks: list[Path] = []
        self.frame_index = 0
        self.current_mask: np.ndarray | None = None
        self.current_image: np.ndarray | None = None
        self.preview: ImageTk.PhotoImage | None = None
        self.preview_scale = 1.0
        self.preview_origin = (0, 0)
        self.mask_dirty = False
        self.busy = False
        self.selected_video = False
        self.run_started = False
        self.fused_path: Path | None = None
        self.mesh_path: Path | None = None
        self.direct_stl_path: Path | None = None
        self.stl_path: Path | None = None
        self._build()
        self.after(100, self._poll_events)

    def _build(self) -> None:
        settings = ttk.LabelFrame(self, text="Settings")
        settings.pack(fill="x", padx=10, pady=8)
        self.video_var = tk.StringVar(value=str(self.config.video_path or ""))
        self.background_var = tk.StringVar(value=str(self.config.background_image or ""))
        self.fps_var = tk.StringVar(value=str(self.config.frame_sampling_rate))
        self.crop_vars = [tk.StringVar(value=str(value)) for value in self.config.crop]
        self.max_var = tk.StringVar(value=str(self.config.max_image_dimension))
        self.colmap_var = tk.StringVar(value=self.config.colmap_executable)
        self.output_var = tk.StringVar(value=str(self.config.output_folder))

        ttk.Label(settings, text="Video").grid(row=0, column=0, sticky="w")
        ttk.Entry(settings, textvariable=self.video_var, state="readonly").grid(row=0, column=1, columnspan=7, sticky="ew", padx=4)
        ttk.Button(settings, text="Choose video", command=self._choose_video).grid(row=0, column=8, padx=4)
        ttk.Label(settings, text="Empty background").grid(row=1, column=0, sticky="w")
        ttk.Entry(settings, textvariable=self.background_var).grid(row=1, column=1, columnspan=7, sticky="ew", padx=4)
        ttk.Button(settings, text="Browse", command=self._choose_background).grid(row=1, column=8, padx=4)
        ttk.Label(settings, text="FPS").grid(row=2, column=0, sticky="w")
        ttk.Entry(settings, textvariable=self.fps_var, width=8).grid(row=2, column=1, sticky="w")
        for column, (label, variable) in enumerate(zip(("Crop X", "Y", "Width", "Height"), self.crop_vars, strict=True), 2):
            ttk.Label(settings, text=label).grid(row=2, column=column, sticky="e")
            ttk.Entry(settings, textvariable=variable, width=7).grid(row=3, column=column, sticky="w")
        ttk.Label(settings, text="Max dimension").grid(row=2, column=6, sticky="e")
        ttk.Entry(settings, textvariable=self.max_var, width=8).grid(row=3, column=6, sticky="w")
        ttk.Button(settings, text="Choose crop...", command=self._choose_crop).grid(row=2, column=8, padx=4)
        ttk.Label(settings, text="COLMAP").grid(row=4, column=0, sticky="w")
        ttk.Entry(settings, textvariable=self.colmap_var).grid(row=4, column=1, columnspan=8, sticky="ew", padx=4)
        ttk.Label(settings, text="Output").grid(row=5, column=0, sticky="w")
        ttk.Entry(settings, textvariable=self.output_var).grid(row=5, column=1, columnspan=7, sticky="ew", padx=4)
        ttk.Button(settings, text="Browse", command=self._choose_output).grid(row=5, column=8, padx=4)
        ttk.Button(settings, text="Save settings", command=self._save_settings).grid(row=6, column=8, pady=5)
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(7, weight=1)

        controls = ttk.Frame(self)
        controls.pack(fill="x", padx=10)
        self.prepare_button = ttk.Button(controls, text="1. Extract frames + generate masks", command=self._prepare)
        self.prepare_button.pack(side="left", padx=3)
        self.reviewed_var = tk.BooleanVar()
        ttk.Checkbutton(controls, text="I reviewed the masks and removed the base", variable=self.reviewed_var,
                        command=self._update_run_button).pack(side="left", padx=12)
        self.run_button = ttk.Button(controls, text="2. Run COLMAP", command=self._run, state="disabled")
        self.run_button.pack(side="right", padx=3)

        editor = ttk.LabelFrame(self, text="Object mask editor â€” left drag paints selected mode; right drag erases")
        editor.pack(fill="both", expand=True, padx=10, pady=8)
        toolbar = ttk.Frame(editor)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Previous", command=lambda: self._show_frame(self.frame_index - 1)).pack(side="left")
        ttk.Button(toolbar, text="Next", command=lambda: self._show_frame(self.frame_index + 1)).pack(side="left")
        self.frame_label = ttk.Label(toolbar, text="Choose a video, then generate masks")
        self.frame_label.pack(side="left", padx=12)
        self.paint_mode = tk.StringVar(value="keep")
        ttk.Radiobutton(toolbar, text="Keep object", variable=self.paint_mode, value="keep").pack(side="left")
        ttk.Radiobutton(toolbar, text="Erase base/background", variable=self.paint_mode, value="erase").pack(side="left")
        ttk.Label(toolbar, text="Brush").pack(side="left", padx=(12, 2))
        self.brush_size = tk.IntVar(value=20)
        ttk.Scale(toolbar, from_=2, to=100, variable=self.brush_size, orient="horizontal", length=120).pack(side="left")
        self.canvas = tk.Canvas(editor, bg="#252525", width=900, height=500, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self.canvas.bind("<Button-1>", lambda event: self._paint(event, self.paint_mode.get()))
        self.canvas.bind("<B1-Motion>", lambda event: self._paint(event, self.paint_mode.get()))
        self.canvas.bind("<Button-3>", lambda event: self._paint(event, "erase"))
        self.canvas.bind("<B3-Motion>", lambda event: self._paint(event, "erase"))
        self.canvas.bind("<ButtonRelease-1>", lambda _event: self._save_mask())
        self.canvas.bind("<ButtonRelease-3>", lambda _event: self._save_mask())
        self.canvas.bind("<Configure>", lambda _event: self._render())

        result = ttk.Frame(self)
        result.pack(fill="x", padx=10)
        self.result_var = tk.StringVar(value="Fused cloud and surface mesh: waiting for a video")
        ttk.Label(result, textvariable=self.result_var).pack(side="left", fill="x", expand=True)
        ttk.Button(result, text="Open output folder", command=self._open_output).pack(side="right")
        export = ttk.Frame(self)
        export.pack(fill="x", padx=10, pady=4)
        self.export_button = ttk.Button(export, text="3. STL from surface mesh", command=self._export_stl)
        self.export_button.pack(side="left")
        self.fused_export_button = ttk.Button(
            export, text="3a. STL from fused cloud", command=self._export_fused_stl
        )
        self.fused_export_button.pack(side="left", padx=(8, 0))
        self.cleanup_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(export, text="Also create watertight solid STL", variable=self.cleanup_var).pack(side="left", padx=8)
        self.stl_var = tk.StringVar(value="STL: choose a surface mesh or reconstruct one from the fused cloud")
        ttk.Label(export, textvariable=self.stl_var, wraplength=700).pack(side="left", padx=10)
        solid = ttk.Frame(self)
        solid.pack(fill="x", padx=10)
        ttk.Label(solid, text="Solid STL:  real height (mm)").pack(side="left")
        self.height_var = tk.StringVar(value="")
        ttk.Entry(solid, textvariable=self.height_var, width=9).pack(side="left", padx=(4, 2))
        ttk.Label(solid, text="(blank keeps COLMAP units)").pack(side="left", padx=(0, 12))
        self.flat_base_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            solid, text="Flat base (close the unseen bottom)", variable=self.flat_base_var
        ).pack(side="left", padx=(0, 12))
        ttk.Label(solid, text="Detail").pack(side="left")
        self.detail_var = tk.StringVar(value="Standard")
        ttk.Combobox(
            solid, textvariable=self.detail_var, values=tuple(DETAIL_RESOLUTION),
            state="readonly", width=10,
        ).pack(side="left", padx=4)
        log_frame = ttk.LabelFrame(self, text="Progress and COLMAP commands")
        log_frame.pack(fill="both", padx=10, pady=8)
        self.log_text = tk.Text(log_frame, height=9, wrap="word", state="disabled")
        self.log_text.pack(fill="both", expand=True)

    def _settings(self) -> Config:
        root = self.config_path.parent
        output = Path(self.output_var.get().strip()).expanduser()
        if not output.is_absolute():
            output = root / output
        config = Config(
            video_path=Path(self.video_var.get()) if self.video_var.get() else None,
            background_image=Path(self.background_var.get()) if self.background_var.get() else None,
            frame_sampling_rate=float(self.fps_var.get()),
            crop=tuple(int(value.get()) for value in self.crop_vars),  # type: ignore[arg-type]
            max_image_dimension=int(self.max_var.get()),
            colmap_executable=self.colmap_var.get().strip(),
            output_folder=output,
            config_root=root.resolve(),
        )
        config.validate()
        return config

    def _choose_video(self) -> None:
        if self.busy:
            return
        path = filedialog.askopenfilename(title="Choose a turntable video", filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("All files", "*.*")])
        if path:
            self.video_var.set(path)
            self.selected_video = True
            self.frames = []
            self.masks = []
            self.workspace = None
            self.prepared_config = None
            self.run_started = False
            self.fused_path = None
            self.mesh_path = None
            self.direct_stl_path = None
            self.stl_path = None
            self.stl_var.set("STL: use the current mesh, or choose a saved PLY")
            self.current_image = None
            self.current_mask = None
            self.reviewed_var.set(False)
            self.result_var.set("Fused cloud and surface mesh: waiting for mask preparation")
            self._render()
            self._update_run_button()
            self._log(f"Selected video: {path}")

    def _choose_output(self) -> None:
        path = filedialog.askdirectory(title="Choose output folder")
        if path:
            self.output_var.set(path)

    def _choose_background(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose an empty turntable/background image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")],
        )
        if path:
            self.background_var.set(path)

    def _choose_crop(self) -> None:
        if self.busy:
            return
        video_text = self.video_var.get().strip()
        if not video_text:
            messagebox.showinfo("Choose video", "Choose a video before selecting its crop.")
            return
        video_path = Path(video_text)
        if not video_path.is_file():
            messagebox.showerror("Crop", f"Video not found: {video_path}")
            return
        try:
            crop = tuple(int(value.get()) for value in self.crop_vars)
        except ValueError:
            messagebox.showerror("Crop", "Crop values must be whole numbers.")
            return
        capture = cv2.VideoCapture(str(video_path))
        try:
            ok, image = capture.read()
        finally:
            capture.release()
        if not ok or image is None:
            messagebox.showerror("Crop", "Could not read the first video frame.")
            return
        dialog = CropSelector(self, image, crop)  # type: ignore[arg-type]
        self.wait_window(dialog)
        if dialog.result is not None:
            for variable, value in zip(self.crop_vars, dialog.result, strict=True):
                variable.set(str(value))
            self._log(f"Crop selected: x={dialog.result[0]}, y={dialog.result[1]}, "
                      f"width={dialog.result[2]}, height={dialog.result[3]}")

    def _save_settings(self) -> None:
        try:
            config = self._settings()
            save_config(self.config_path, config)
            self.config = config
            self._log(f"Saved settings: {self.config_path}")
        except (OSError, ValueError) as error:
            messagebox.showerror("Settings", str(error))

    def _start_worker(self, work: object) -> None:
        self.busy = True
        self.prepare_button.configure(state="disabled")
        self._update_run_button()
        threading.Thread(target=work, daemon=True).start()

    def _prepare(self) -> None:
        if not self.selected_video or self.busy:
            messagebox.showinfo("Choose video", "Choose a video before preparing frames.")
            return
        try:
            config = self._settings()
            if config.video_path is None or not config.video_path.is_file():
                raise FileNotFoundError("Choose an existing video.")
            if config.background_image is not None and not config.background_image.is_file():
                raise FileNotFoundError(f"Empty-background image not found: {config.background_image}")
        except (OSError, ValueError) as error:
            messagebox.showerror("Settings", str(error))
            return
        self.config = config
        self.prepared_config = config
        self.frames = []
        self.masks = []
        self.run_started = False
        self.fused_path = None
        self.mesh_path = None
        self.direct_stl_path = None
        self.stl_path = None
        self.stl_var.set("STL: waiting for reconstruction")
        self.reviewed_var.set(False)
        self._log("Preparing frames and initial masks...")

        def work() -> None:
            try:
                workspace = new_workspace(config)
                frames = extract_frames(config, workspace, self._log_from_worker)
                masks = prepare_object_masks(
                    frames,
                    workspace,
                    self._log_from_worker,
                    config.background_image,
                    config.crop,
                    config.max_image_dimension,
                )
                self.events.put(("prepared", (workspace, frames, masks)))
            except Exception as error:
                self.events.put(("error", error))

        self._start_worker(work)

    def _run(self) -> None:
        if self.busy or self.run_started or not self.reviewed_var.get() or not self.frames or self.workspace is None:
            return
        try:
            if self._settings() != self.prepared_config:
                raise ValueError("Settings changed since frame preparation. Generate frames and masks again.")
        except ValueError as error:
            messagebox.showerror("Settings", str(error))
            return
        if not self._save_mask():
            return
        self.run_started = True
        workspace, frames, masks, config = self.workspace, self.frames[:], self.masks[:], self.prepared_config
        assert config is not None
        self._log("Starting COLMAP reconstruction...")

        def work() -> None:
            try:
                mesh = run_colmap(frames, masks, config, workspace, self._log_from_worker)
                self.events.put(("finished", collect_mesh_output(mesh, self._log_from_worker)))
            except Exception as error:
                self.events.put(("error", error))

        self._start_worker(work)

    def _solid_options(self) -> SolidOptions | None:
        """Read the solid STL settings, or show an error and return None."""
        text = self.height_var.get().strip()
        height = None
        if text:
            try:
                height = float(text)
            except ValueError:
                height = math.nan
            if not math.isfinite(height) or height <= 0:
                messagebox.showerror("Solid STL", "Real height must be a positive number of millimetres, or blank.")
                return None
        return SolidOptions(
            resolution=DETAIL_RESOLUTION.get(self.detail_var.get(), SolidOptions.resolution),
            flat_base=self.flat_base_var.get(),
            height_mm=height,
        )

    def _export_stl(self) -> None:
        if self.busy:
            return
        options = self._solid_options()
        if options is None:
            return
        mesh = self.mesh_path
        if mesh is None:
            selected = filedialog.askopenfilename(
                title="Choose a reconstructed PLY mesh to clean",
                filetypes=[("PLY meshes", "*.ply")],
            )
            if not selected:
                return
            mesh = Path(selected)
        if self.cleanup_var.get():
            self._log(f"Exporting direct STL and watertight solid STL: {mesh}")
        else:
            self._log(f"Exporting direct STL only: {mesh}")
        self.stl_path = None
        self.direct_stl_path = None
        self.stl_var.set("STL: exporting...")
        run_cleanup = self.cleanup_var.get()

        def work() -> None:
            try:
                exports = export_solidworks_stl(
                    mesh, self._log_from_worker, run_cleanup=run_cleanup, options=options
                )
                self.events.put(("exported", exports))
            except Exception as error:
                self.events.put(("export_error", error))

        self._start_worker(work)

    def _export_fused_stl(self) -> None:
        if self.busy:
            return
        options = self._solid_options()
        if options is None:
            return
        point_cloud = self.fused_path
        if point_cloud is None:
            selected = filedialog.askopenfilename(
                title="Choose COLMAP's fused point cloud",
                filetypes=[("PLY point clouds", "*.ply")],
            )
            if not selected:
                return
            point_cloud = Path(selected)
        self._log(f"Reconstructing an STL surface from the fused point cloud: {point_cloud}")
        self.stl_path = None
        self.direct_stl_path = None
        self.stl_var.set("Fused STL: reconstructing surface...")
        run_cleanup = self.cleanup_var.get()

        def work() -> None:
            try:
                exports = export_fused_point_cloud_stl(
                    point_cloud, self._log_from_worker, run_cleanup=run_cleanup, options=options
                )
                self.events.put(("fused_exported", exports))
            except Exception as error:
                self.events.put(("export_error", error))

        self._start_worker(work)

    def _update_run_button(self) -> None:
        ready = not self.busy and not self.run_started and bool(self.frames) and self.reviewed_var.get()
        self.run_button.configure(state="normal" if ready else "disabled")
        self.export_button.configure(state="disabled" if self.busy else "normal")
        self.fused_export_button.configure(state="disabled" if self.busy else "normal")

    def _show_frame(self, index: int) -> None:
        if not 0 <= index < len(self.frames):
            return
        if not self._save_mask():
            return
        self.frame_index = index
        image = cv2.imread(str(self.frames[index]))
        mask = cv2.imread(str(self.masks[index]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            messagebox.showerror("Mask editor", "Could not read a frame or mask.")
            return
        self.current_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.current_mask = mask
        self.frame_label.configure(text=f"Frame {index + 1} of {len(self.frames)}")
        self._render()

    def _render(self) -> None:
        self.canvas.delete("all")
        if self.current_image is None or self.current_mask is None:
            return
        display = self.current_image.copy()
        background = self.current_mask == 0
        display[background] = (display[background] * 0.35).astype(np.uint8)
        height, width = display.shape[:2]
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        self.preview_scale = min(canvas_width / width, canvas_height / height, 1.0)
        shown_width = max(1, round(width * self.preview_scale))
        shown_height = max(1, round(height * self.preview_scale))
        resized = Image.fromarray(display).resize((shown_width, shown_height), Image.Resampling.BILINEAR)
        self.preview = ImageTk.PhotoImage(resized)
        self.preview_origin = ((canvas_width - shown_width) // 2, (canvas_height - shown_height) // 2)
        self.canvas.create_image(*self.preview_origin, image=self.preview, anchor="nw")

    def _paint(self, event: tk.Event, mode: str) -> None:
        if self.current_mask is None or self.busy:
            return
        origin_x, origin_y = self.preview_origin
        x = int((event.x - origin_x) / self.preview_scale)
        y = int((event.y - origin_y) / self.preview_scale)
        height, width = self.current_mask.shape
        if not 0 <= x < width or not 0 <= y < height:
            return
        cv2.circle(self.current_mask, (x, y), max(1, self.brush_size.get()), 255 if mode == "keep" else 0, -1)
        self.mask_dirty = True
        self.reviewed_var.set(False)
        self._update_run_button()
        self._render()

    def _save_mask(self) -> bool:
        if self.mask_dirty and self.current_mask is not None and self.masks:
            if not cv2.imwrite(str(self.masks[self.frame_index]), self.current_mask):
                messagebox.showerror("Mask editor", "Could not save the edited mask.")
                return False
            else:
                self.mask_dirty = False
        return True

    def _log(self, message: str) -> None:
        try:
            if sys.stdout is not None:
                print(message, flush=True)
        except (OSError, ValueError):
            # A windowed/frozen build or a closed terminal may not have usable stdout.
            pass
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _log_from_worker(self, message: str) -> None:
        self.events.put(("log", message))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self._log(str(payload))
                elif kind == "prepared":
                    self.workspace, self.frames, self.masks = payload  # type: ignore[misc]
                    self.busy = False
                    self.prepare_button.configure(state="normal")
                    self._show_frame(0)
                    self._update_run_button()
                    self._log("Review and edit each mask, then check the review box.")
                elif kind == "finished":
                    self.mesh_path = payload  # type: ignore[assignment]
                    self.fused_path = self.mesh_path.parent / "object_fused.ply"
                    self.busy = False
                    self.prepare_button.configure(state="normal")
                    self.result_var.set(
                        f"Fused point cloud: {self.fused_path}\nSurface mesh: {self.mesh_path}"
                    )
                    self._update_run_button()
                elif kind in ("exported", "fused_exported"):
                    exports = payload  # type: ignore[assignment]
                    assert isinstance(exports, StlExports)
                    self.direct_stl_path = exports.direct
                    self.stl_path = exports.cleaned or exports.direct
                    self.busy = False
                    self.prepare_button.configure(state="normal")
                    if exports.cleaned:
                        self.stl_var.set(
                            f"Direct STL: {exports.direct}\nSolid STL (SOLIDWORKS): {exports.cleaned}"
                        )
                    else:
                        self.stl_var.set(f"Direct STL: {exports.direct}\nSolid STL: not created (see log)")
                    if exports.report is not None:
                        try:
                            for line in exports.report.read_text(encoding="utf-8").splitlines():
                                if line.strip() and not line.startswith("="):
                                    self._log(line)
                        except OSError:
                            pass
                    self._update_run_button()
                elif kind in ("error", "export_error"):
                    if kind == "export_error":
                        self.stl_var.set("STL: export failed; see the log and retry")
                    self.busy = False
                    self.prepare_button.configure(state="normal")
                    self._update_run_button()
                    self._log(f"ERROR: {payload}")
                    messagebox.showerror("Processing stopped", str(payload))
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _open_output(self) -> None:
        folder = self.stl_path.parent if self.stl_path else (
            self.workspace if self.workspace else self.config.output_folder
        )
        if folder.is_dir():
            os.startfile(folder)
        else:
            messagebox.showinfo("Output", "No output folder exists yet.")


def launch(config_path: Path) -> None:
    MeshApp(config_path).mainloop()


