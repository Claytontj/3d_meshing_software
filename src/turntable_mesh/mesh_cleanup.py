"""Export a direct STL and a watertight solid STL in an isolated process."""

import argparse
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

try:
    from .solidify import SolidOptions, SolidResult, make_solid, read_mesh, write_binary_stl
except ImportError:  # run as a plain script by the cleanup subprocess
    from solidify import SolidOptions, SolidResult, make_solid, read_mesh, write_binary_stl


@dataclass(frozen=True)
class StlExports:
    """STL files produced from one source PLY."""

    direct: Path
    cleaned: Path | None  # watertight solid for SOLIDWORKS "Import as: Solid Body"
    report: Path | None = None


def _load_mesh(mesh: Path):
    try:
        import pymeshlab
    except ImportError as error:
        raise RuntimeError(
            "PyMeshLab is required for surface reconstruction from the fused cloud. Install it in "
            "the app's Python environment with: python -m pip install pymeshlab"
        ) from error

    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(mesh))
    return ms


def _export_direct_stl(mesh: Path, destination: Path, log: Callable[[str], None]) -> Path:
    log(f"Direct conversion: loading mesh: {mesh}")
    data = read_mesh(mesh)
    log(f"Loaded! Vertices: {len(data.vertices):,}, Faces: {len(data.faces):,}")
    if len(data.faces) == 0:
        raise ValueError("The selected mesh has no triangle faces to export.")
    log("Direct conversion: exporting binary STL without cleanup...")
    # Publish only a complete export, preserving any previous STL on failure.
    with tempfile.TemporaryDirectory(prefix="mesh_export_", dir=destination.parent) as staging:
        temporary = Path(staging) / destination.name
        write_binary_stl(temporary, data.vertices, data.faces, "direct conversion")
        if not temporary.is_file() or temporary.stat().st_size <= 84:
            raise RuntimeError("Could not create a nonempty binary STL.")
        temporary.replace(destination)
    log(f"Direct STL saved: {destination}")
    return destination


def clean_mesh(
    mesh: Path,
    destination: Path,
    log: Callable[[str], None],
    options: SolidOptions | None = None,
    colmap_folder: Path | None = None,
) -> SolidResult:
    """Rebuild the mesh as one watertight solid; the source PLY is not changed."""
    return make_solid(mesh, destination, log, options or SolidOptions(), colmap_folder)


def export_stl_versions(
    mesh: Path,
    log: Callable[[str], None],
    run_cleanup: bool = True,
    output_stem: str = "solidworks",
    output_folder: Path | None = None,
    options: SolidOptions | None = None,
    colmap_folder: Path | None = None,
) -> StlExports:
    """Create a direct STL and optionally a separate watertight solid STL."""
    mesh = mesh.resolve()
    if not mesh.is_file():
        raise FileNotFoundError(f"Mesh not found: {mesh}")
    destination_folder = (output_folder or mesh.parent).resolve()
    destination_folder.mkdir(parents=True, exist_ok=True)
    direct = destination_folder / f"{output_stem}_direct.stl"
    cleaned = destination_folder / f"{output_stem}_ready.stl"
    _export_direct_stl(mesh, direct, log)
    if not run_cleanup:
        log("Solid rebuild skipped; the direct STL is an open mesh (graphics or surface body only).")
        return StlExports(direct=direct, cleaned=None)
    try:
        result = clean_mesh(mesh, cleaned, log, options, colmap_folder)
    except Exception as error:
        log(f"WARNING: solid STL was not created: {error}")
        log(f"Direct STL remains available: {direct}")
        return StlExports(direct=direct, cleaned=None)
    return StlExports(direct=direct, cleaned=cleaned, report=result.report)


def _ply_has_normals(path: Path) -> bool:
    with path.open("rb") as source:
        header = source.read(65536)
    end = header.find(b"end_header")
    names = {line.split()[-1] for line in header[:end].decode("ascii", "ignore").splitlines()
             if line.startswith("property")}
    return {"nx", "ny", "nz"} <= names


def export_fused_point_cloud_stl(
    point_cloud: Path,
    log: Callable[[str], None],
    run_cleanup: bool = True,
    options: SolidOptions | None = None,
) -> StlExports:
    """Reconstruct a surface from COLMAP's fused point cloud and export STL files.

    ``object_fused.ply`` is intentionally a point cloud, so it has no triangle
    faces and cannot be written directly as STL.  This creates a temporary
    screened-Poisson surface from that cloud, then exports the two SolidWorks
    variants beside the original fused PLY.
    """
    point_cloud = point_cloud.resolve()
    if not point_cloud.is_file():
        raise FileNotFoundError(f"Fused point cloud not found: {point_cloud}")

    log(f"Fused STL: loading point cloud: {point_cloud}")
    ms = _load_mesh(point_cloud)
    current = ms.current_mesh()
    log(f"Fused cloud loaded! Vertices: {current.vertex_number():,}, Faces: {current.face_number():,}")
    if current.vertex_number() == 0:
        raise ValueError("The fused point cloud has no vertices.")
    if current.face_number() > 0:
        raise ValueError(
            "The selected fused file already has faces; use the regular mesh STL export instead."
        )

    if _ply_has_normals(point_cloud):
        # COLMAP stores a normal per fused point that faces the camera; re-estimating
        # them loses that outward direction and gives Poisson inside-out patches.
        log("Fused STL: using COLMAP's point normals")
    else:
        log("Fused STL: estimating point-cloud normals...")
        ms.compute_normal_for_point_clouds(k=16, smoothiter=2)
    threads = max(1, min(os.cpu_count() or 1, 8))
    log(f"Fused STL: reconstructing a surface with screened Poisson ({threads} threads)...")
    ms.generate_surface_reconstruction_screened_poisson(
        depth=9,
        samplespernode=1.5,
        preclean=True,
        threads=threads,
    )
    surface = ms.current_mesh()
    log(f"Fused surface created! Vertices: {surface.vertex_number():,}, Faces: {surface.face_number():,}")
    if surface.face_number() == 0:
        raise ValueError("Surface reconstruction from the fused point cloud produced no faces.")

    with tempfile.TemporaryDirectory(prefix="fused_surface_", dir=point_cloud.parent) as staging:
        temporary_surface = Path(staging) / "fused_surface.ply"
        ms.save_current_mesh(str(temporary_surface))
        return export_stl_versions(
            temporary_surface,
            log,
            run_cleanup=run_cleanup,
            output_stem="solidworks_fused",
            output_folder=point_cloud.parent,
            options=options,
            colmap_folder=point_cloud.parent,
        )


def _cleanup_command(mesh: Path, run_cleanup: bool, options: SolidOptions | None = None) -> list[str]:
    """Build the child-process command for source and packaged execution."""
    command = [sys.executable]
    if getattr(sys, "frozen", False):
        command.append("--cleanup")
    else:
        command.extend(["-u", str(Path(__file__).resolve())])
    command.append(str(mesh))
    if not run_cleanup:
        command.append("--skip-cleanup")
    options = options or SolidOptions()
    if options.height_mm:
        command += ["--height-mm", repr(float(options.height_mm))]
    if not options.flat_base:
        command.append("--no-flat-base")
    command += ["--resolution", str(options.resolution), "--target-faces", str(options.target_faces)]
    return command


def _fresh(path: Path, before: int | None) -> bool:
    """True when ``path`` is a nonempty STL written after ``before`` (an mtime)."""
    if not path.is_file() or path.stat().st_size <= 84:
        return False
    return before is None or path.stat().st_mtime_ns != before


def export_solidworks_stl(
    mesh: Path,
    log: Callable[[str], None],
    run_cleanup: bool = True,
    options: SolidOptions | None = None,
) -> StlExports:
    """Stream export progress while keeping native library failures out of Tk."""
    mesh = mesh.resolve()
    if not mesh.is_file():
        raise FileNotFoundError(f"Mesh not found: {mesh}")
    log_path = mesh.parent / "mesh_cleanup.log"
    command = _cleanup_command(mesh, run_cleanup, options)
    direct = mesh.parent / "solidworks_direct.stl"
    cleaned = mesh.parent / "solidworks_ready.stl"
    report = cleaned.with_name(cleaned.stem + "_report.txt")
    stamps = {path: path.stat().st_mtime_ns if path.exists() else None for path in (direct, cleaned)}
    last_line = "No error details were returned."
    with log_path.open("a", encoding="utf-8") as output_log:
        output_log.write(f"\nExporting STL from mesh: {mesh}\n")
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                output_log.write(line)
                output_log.flush()
                if line.strip():
                    last_line = line.rstrip()
                    log(last_line)
            returncode = process.wait()
    solid_ok = run_cleanup and _fresh(cleaned, stamps[cleaned])
    if returncode != 0:
        if _fresh(direct, stamps[direct]):
            log(f"WARNING: solid export process failed; direct STL remains available: {direct}")
            return StlExports(direct=direct, cleaned=cleaned if solid_ok else None)
        raise RuntimeError(
            f"STL export failed (exit code {returncode}). {last_line} "
            f"See {log_path} for details."
        )
    if not _fresh(direct, stamps[direct]):
        raise RuntimeError("Direct STL export did not produce a nonempty STL file.")
    return StlExports(
        direct=direct,
        cleaned=cleaned if solid_ok else None,
        report=report if solid_ok and report.is_file() else None,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a direct STL and a watertight solid STL")
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--skip-cleanup", action="store_true")
    parser.add_argument("--height-mm", type=float, default=None)
    parser.add_argument("--no-flat-base", action="store_true")
    parser.add_argument("--resolution", type=int, default=SolidOptions.resolution)
    parser.add_argument("--target-faces", type=int, default=SolidOptions.target_faces)
    args = parser.parse_args()
    # Use the same encoding as the parent process, including for non-ASCII paths.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    options = SolidOptions(
        resolution=args.resolution,
        target_faces=args.target_faces,
        flat_base=not args.no_flat_base,
        height_mm=args.height_mm,
    )
    try:
        export_stl_versions(
            args.mesh,
            lambda message: print(message, flush=True),
            run_cleanup=not args.skip_cleanup,
            options=options,
        )
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


