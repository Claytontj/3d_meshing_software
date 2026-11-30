"""Frame, mask, and COLMAP processing for one selected video."""

import subprocess
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
import struct

import cv2
import numpy as np

from .config import Config

Log = Callable[[str], None]


def _count_ply_elements(path: Path) -> dict[str, int] | None:
    """Read vertex/face counts from an ASCII or binary PLY header."""
    if not path.is_file():
        return None
    try:
        header = path.read_bytes()[:1_000_000]
    except OSError:
        return None
    if not header.startswith(b"ply\n") and not header.startswith(b"ply\r\n"):
        return None
    counts: dict[str, int] = {}
    for raw_line in header.splitlines():
        fields = raw_line.decode("ascii", errors="ignore").split()
        if len(fields) == 3 and fields[0] == "element":
            try:
                counts[fields[1]] = int(fields[2])
            except ValueError:
                continue
        if fields and fields[0] == "end_header":
            return counts
    return None


def _count_colmap_points(model: Path | None) -> int | None:
    """Read the number of reconstructed sparse points from a COLMAP model."""
    if model is None:
        return None
    binary = model / "points3D.bin"
    if binary.is_file():
        try:
            with binary.open("rb") as source:
                value = source.read(8)
            return struct.unpack("<Q", value)[0] if len(value) == 8 else None
        except (OSError, struct.error):
            return None
    text = model / "points3D.txt"
    if text.is_file():
        try:
            return sum(
                1
                for line in text.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
        except OSError:
            return None
    return None


def _mask_coverage(masks: list[Path]) -> tuple[float, float, float, int] | None:
    """Return minimum, average, maximum foreground coverage and bad-mask count."""
    coverages: list[float] = []
    bad_masks = 0
    for path in masks:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.size == 0:
            bad_masks += 1
            continue
        coverage = float(np.count_nonzero(mask)) / float(mask.size)
        coverages.append(coverage)
        if coverage <= 0.001 or coverage >= 0.99:
            bad_masks += 1
    if not coverages:
        return None
    return min(coverages), sum(coverages) / len(coverages), max(coverages), bad_masks


def write_diagnostics_report(
    workspace: Path,
    frames: list[Path],
    masks: list[Path],
    status: str,
    sparse_model: Path | None = None,
    fused: Path | None = None,
    mesh: Path | None = None,
) -> Path:
    """Write a human-readable report for mask and reconstruction health."""
    coverage = _mask_coverage(masks)
    sparse_points = _count_colmap_points(sparse_model)
    fused_counts = _count_ply_elements(fused) if fused else None
    mesh_counts = _count_ply_elements(mesh) if mesh else None
    lines = [
        "TurntableMesh diagnostics",
        "=========================",
        f"Status: {status}",
        f"Frames: {len(frames)}",
        f"Masks: {len(masks)}",
    ]
    if coverage is None:
        lines.append("Mask foreground coverage: unavailable")
    else:
        minimum, average, maximum, bad_masks = coverage
        lines.extend([
            f"Mask foreground coverage: min={minimum:.2%}, average={average:.2%}, max={maximum:.2%}",
            f"Masks with near-empty or near-full coverage: {bad_masks}",
        ])
    lines.extend([
        f"Sparse model: {sparse_model if sparse_model else 'not created'}",
        f"Sparse 3D points: {sparse_points if sparse_points is not None else 'unavailable'}",
        f"Fused point cloud: {fused if fused else 'not created'}",
        f"Fused vertices: {fused_counts.get('vertex', 'unavailable') if fused_counts else 'unavailable'}",
        f"Fused faces: {fused_counts.get('face', 'unavailable') if fused_counts else 'unavailable'}",
        f"Final mesh: {mesh if mesh else 'not created'}",
        f"Final mesh vertices: {mesh_counts.get('vertex', 'unavailable') if mesh_counts else 'unavailable'}",
        f"Final mesh faces: {mesh_counts.get('face', 'unavailable') if mesh_counts else 'unavailable'}",
        "",
        "Interpretation:",
        "- Very low mask coverage means the object was probably erased by masking.",
        "- Zero sparse points usually means the object lacks trackable visual features or frame overlap.",
        "- Sparse points but zero fused vertices usually indicates a dense stereo, mask alignment, or GPU-stage problem.",
        "- Fused vertices but zero final faces indicates the meshing stage could not create a surface.",
    ])
    destination = workspace / "diagnostics_report.txt"
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def _crop_and_resize(
    image: np.ndarray,
    crop: tuple[int, int, int, int],
    max_image_dimension: int,
    source_name: str,
) -> np.ndarray:
    """Apply the configured crop and maximum dimension to one image."""
    source_height, source_width = image.shape[:2]
    x, y, width, height = crop
    if width == height == 0:
        x, y, width, height = 0, 0, source_width, source_height
    if x + width > source_width or y + height > source_height:
        raise ValueError(f"Crop extends outside {source_name}.")
    image = image[y:y + height, x:x + width]
    scale = min(1.0, max_image_dimension / max(image.shape[:2]))
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def new_workspace(config: Config) -> Path:
    config.output_folder.mkdir(parents=True, exist_ok=True)
    workspace = config.output_folder / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    workspace.mkdir()
    return workspace


def extract_frames(config: Config, workspace: Path, log: Log) -> list[Path]:
    """Sample at the configured FPS and apply a fixed crop and size limit."""
    config.validate()
    if config.video_path is None or not config.video_path.is_file():
        raise FileNotFoundError("Choose an existing video file first.")
    capture = cv2.VideoCapture(str(config.video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {config.video_path}")
    frame_dir = workspace / "images"
    frame_dir.mkdir()
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(source_fps) or source_fps <= 0:
        capture.release()
        raise RuntimeError("The video does not report a usable frame rate.")
    selected: list[Path] = []
    next_sample = 0.0
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            seconds = index / source_fps
            index += 1
            if seconds + 1e-8 < next_sample:
                continue
            next_sample += 1.0 / config.frame_sampling_rate
            frame = _crop_and_resize(
                frame, config.crop, config.max_image_dimension, "the video frame"
            )
            destination = frame_dir / f"frame_{len(selected) + 1:06d}.png"
            if not cv2.imwrite(str(destination), frame):
                raise OSError(f"Could not write {destination}")
            selected.append(destination)
    finally:
        capture.release()
    if len(selected) < 2:
        raise RuntimeError("Fewer than two frames were extracted. Increase FPS or use a longer video.")
    log(f"Extracted {len(selected)} frames to {frame_dir}")
    return selected


def _load_background_reference(
    path: Path,
    shape: tuple[int, int],
    crop: tuple[int, int, int, int],
    max_image_dimension: int,
) -> np.ndarray:
    """Apply the video crop and resize to an empty-background reference image."""
    reference = cv2.imread(str(path))
    if reference is None:
        raise RuntimeError(f"Cannot read empty-background image: {path}")
    reference = _crop_and_resize(
        reference, crop, max_image_dimension, "the empty-background image"
    )
    height, width = shape
    reference_height, reference_width = reference.shape[:2]
    if abs(width / height - reference_width / reference_height) > 0.01:
        raise ValueError(
            "Empty-background image must have the same aspect ratio as the extracted video frames. "
            "Use an image taken with the same framing and crop."
        )
    if (reference_height, reference_width) != (height, width):
        reference = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
    return reference


def _reference_grabcut_mask(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Build a GrabCut mask from pixels that differ from an empty background."""
    difference = cv2.absdiff(image, reference)
    difference = cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)
    difference = cv2.GaussianBlur(difference, (5, 5), 0)
    threshold, changed = cv2.threshold(
        difference, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Suppress small lighting/compression changes while retaining the Otsu result
    # when the scene has a stronger foreground/background separation.
    changed = np.where(difference >= max(15.0, threshold), 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, kernel)

    grabcut = np.full(image.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
    grabcut[changed == 0] = cv2.GC_BGD
    grabcut[changed > 0] = cv2.GC_PR_FGD
    sure_foreground = cv2.erode(changed, kernel, iterations=1)
    grabcut[sure_foreground > 0] = cv2.GC_FGD
    grabcut[0, :] = cv2.GC_BGD
    grabcut[-1, :] = cv2.GC_BGD
    grabcut[:, 0] = cv2.GC_BGD
    grabcut[:, -1] = cv2.GC_BGD
    return grabcut


def prepare_object_masks(
    frames: list[Path],
    workspace: Path,
    log: Log,
    background_image: Path | None = None,
    crop: tuple[int, int, int, int] = (0, 0, 0, 0),
    max_image_dimension: int = 1600,
) -> list[Path]:
    """Create editable initial foreground masks with optional background subtraction."""
    mask_dir = workspace / "masks"
    mask_dir.mkdir()
    masks: list[Path] = []
    reference: np.ndarray | None = None
    for number, frame_path in enumerate(frames, 1):
        image = cv2.imread(str(frame_path))
        if image is None:
            raise RuntimeError(f"Cannot read extracted frame: {frame_path}")
        height, width = image.shape[:2]
        margin_x, margin_y = max(1, width // 20), max(1, height // 20)
        if width <= 2 * margin_x or height <= 2 * margin_y:
            raise ValueError("Frame is too small for mask generation.")
        if background_image is not None and reference is None:
            if not background_image.is_file():
                raise FileNotFoundError(f"Empty-background image not found: {background_image}")
            reference = _load_background_reference(
                background_image, (height, width), crop, max_image_dimension
            )
            log(f"Using empty-background reference: {background_image}")
        grabcut = np.zeros((height, width), dtype=np.uint8)
        rectangle = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)
        try:
            if reference is not None:
                grabcut = _reference_grabcut_mask(image, reference)
                cv2.grabCut(image, grabcut, None, None, None, 5, cv2.GC_INIT_WITH_MASK)
            else:
                cv2.grabCut(image, grabcut, rectangle, None, None, 5, cv2.GC_INIT_WITH_RECT)
            mask = np.where((grabcut == cv2.GC_FGD) | (grabcut == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.rectangle(mask, (margin_x, margin_y), (width - margin_x, height - margin_y), 255, -1)
            if reference is not None:
                log(f"Background-assisted GrabCut could not segment frame {number}; edit its starter mask.")
            else:
                log(f"GrabCut could not segment frame {number}; edit its rectangular starter mask.")
        if not np.any(mask):
            cv2.rectangle(mask, (margin_x, margin_y), (width - margin_x, height - margin_y), 255, -1)
            log(f"GrabCut returned an empty mask for frame {number}; edit its starter mask.")
        destination = mask_dir / f"{frame_path.name}.png"
        if not cv2.imwrite(str(destination), mask):
            raise OSError(f"Could not write {destination}")
        masks.append(destination)
        if number % 10 == 0 or number == len(frames):
            log(f"Generated {number}/{len(frames)} initial masks")
    return masks


def _colmap(config: Config, workspace: Path, log: Log, *args: str) -> None:
    executable = Path(config.colmap_executable)
    if not executable.is_absolute() and config.config_root is not None:
        executable = config.config_root / executable
    if not executable.is_file():
        raise FileNotFoundError(f"COLMAP launcher not found: {executable}")
    command = [str(executable), *args]
    line = subprocess.list2cmdline(command)
    with (workspace / "colmap_commands.log").open("a", encoding="utf-8") as command_log:
        command_log.write(line + "\n")
    log(f"COLMAP command: {line}")
    process = subprocess.Popen(
        command, cwd=workspace, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert process.stdout is not None
    with (workspace / "colmap_output.log").open("a", encoding="utf-8") as output_log:
        for output_line in process.stdout:
            output_log.write(output_line)
            log(output_line.rstrip())
    if process.wait() != 0:
        raise RuntimeError(f"COLMAP command failed: {line}. See colmap_output.log in {workspace}.")


def _prepare_dense_masks(frames: list[Path], masks: list[Path], dense: Path) -> Path:
    """Match mask filenames and sizes to the undistorted dense images."""
    mask_dir = dense / "object_masks"
    mask_dir.mkdir()
    source_masks = {frame.name: mask for frame, mask in zip(frames, masks, strict=True)}
    dense_images = list((dense / "images").rglob("*.png"))
    if not dense_images:
        raise RuntimeError("COLMAP did not produce undistorted images.")
    for image_path in dense_images:
        source = source_masks.get(image_path.name)
        if source is None:
            raise RuntimeError(f"No object mask for dense image {image_path.name}")
        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise RuntimeError(f"Cannot read dense image or mask: {image_path.name}")
        height, width = image.shape[:2]
        mask_height, mask_width = mask.shape[:2]
        if abs(width / height - mask_width / mask_height) > 0.01:
            raise RuntimeError("Undistorted image shape changed; mask alignment needs review.")
        if (height, width) != (mask_height, mask_width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        destination = mask_dir / image_path.relative_to(dense / "images")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination) + ".png", mask):
            raise OSError(f"Could not write dense mask for {image_path.name}")
    return mask_dir


def run_colmap(frames: list[Path], masks: list[Path], config: Config, workspace: Path, log: Log) -> Path:
    """Run sparse mapping, dense stereo, masked fusion, and Poisson meshing."""
    if len(frames) != len(masks) or not frames:
        raise ValueError("Every frame needs an object mask.")
    for mask in masks:
        if not mask.is_file():
            raise FileNotFoundError(f"Missing object mask: {mask}")
    database = workspace / "database.db"
    image_dir = workspace / "images"
    sparse = workspace / "sparse"
    dense = workspace / "dense"
    model: Path | None = None
    fused: Path | None = None
    mesh: Path | None = None
    report = write_diagnostics_report(workspace, frames, masks, "Masks prepared; COLMAP not started")
    try:
        sparse.mkdir()
        dense.mkdir()
        _colmap(config, workspace, log, "feature_extractor", "--database_path", str(database),
                "--image_path", str(image_dir), "--ImageReader.mask_path", str(workspace / "masks"),
                "--ImageReader.camera_model", "SIMPLE_PINHOLE", "--ImageReader.single_camera", "1")
        _colmap(config, workspace, log, "exhaustive_matcher", "--database_path", str(database))
        _colmap(config, workspace, log, "mapper", "--database_path", str(database),
                "--image_path", str(image_dir), "--output_path", str(sparse))
        models = sorted((path for path in sparse.iterdir() if path.is_dir()), key=lambda item: int(item.name) if item.name.isdigit() else -1)
        if not models:
            raise RuntimeError("COLMAP did not create a sparse model; check the masks and video overlap.")
        model = models[0]
        report = write_diagnostics_report(
            workspace, frames, masks, "Sparse model created", model, fused, mesh
        )
        _colmap(config, workspace, log, "image_undistorter", "--image_path", str(image_dir),
                "--input_path", str(model), "--output_path", str(dense), "--output_type", "COLMAP")
        dense_masks = _prepare_dense_masks(frames, masks, dense)
        _colmap(config, workspace, log, "patch_match_stereo", "--workspace_path", str(dense),
                "--workspace_format", "COLMAP")
        fused = workspace / "object_fused.ply"
        _colmap(config, workspace, log, "stereo_fusion", "--workspace_path", str(dense),
                "--workspace_format", "COLMAP", "--input_type", "geometric",
                "--StereoFusion.mask_path", str(dense_masks), "--output_path", str(fused))
        report = write_diagnostics_report(
            workspace, frames, masks, "Fused point cloud created", model, fused, mesh
        )
        mesh = workspace / "object_mesh.ply"
        _colmap(config, workspace, log, "poisson_mesher", "--input_path", str(fused),
                "--output_path", str(mesh))
        mesh_counts = _count_ply_elements(mesh)
        if mesh_counts is not None and (
            mesh_counts.get("vertex", 0) <= 0 or mesh_counts.get("face", 0) <= 0
        ):
            raise RuntimeError(
                "COLMAP created an empty final mesh; see diagnostics_report.txt and colmap_output.log."
            )
        report = write_diagnostics_report(
            workspace, frames, masks, "Completed", model, fused, mesh
        )
        log(f"Diagnostics report saved: {report}")
        return mesh
    except Exception as error:
        report = write_diagnostics_report(
            workspace, frames, masks, f"FAILED: {error}", model, fused, mesh
        )
        log(f"Diagnostics report saved: {report}")
        raise


def collect_mesh_output(mesh: Path, log: Log) -> Path:
    """Report the object-masked mesh produced by COLMAP."""
    if not mesh.is_file() or mesh.stat().st_size == 0:
        raise RuntimeError("COLMAP did not create a mesh file.")
    log(f"Object mesh saved: {mesh}")
    return mesh
