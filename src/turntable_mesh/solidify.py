"""Turn a reconstructed scan into one closed solid that CAD software can edit.

COLMAP's Poisson mesh usually looks right but is not a valid solid: the unseen
bottom is open, trimming leaves smaller holes, and loose "floater" pieces sit
around it.  SOLIDWORKS only builds a solid body from a closed (watertight)
mesh, so an open mesh comes in as surface or graphics bodies instead.

Rather than patching holes one by one, this module rebuilds the surface:

1. Read the mesh (or a point cloud) and drop small loose pieces.
2. Stand it upright using the COLMAP camera path, which circles the turntable
   axis, so +Y is up and the SOLIDWORKS front view matches the first frame.
3. Voxelize the surface, cap every open hole, fill the inside, and close the
   unseen bottom with a flat base just above the lowest point.
4. Extract the boundary with marching tetrahedra (always a closed 2-manifold),
   smooth it, and decimate it with collapses that keep it closed.
5. Verify the result is closed, manifold, consistently oriented and one body,
   then write a binary STL and a short report.

Only numpy and OpenCV are needed; the app already depends on both.
"""

import argparse
import itertools
import math
import struct
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

Log = Callable[[str], None]


@dataclass(frozen=True)
class SolidOptions:
    """Settings for :func:`make_solid`."""

    resolution: int = 300  # voxels along the longest side of the object
    target_faces: int = 50_000  # triangle budget; SOLIDWORKS makes one face per triangle
    flat_base: bool = True  # close the unseen bottom with a flat face
    base_trim: float = 0.015  # fraction of the height cut off above the lowest point
    height_mm: float | None = None  # real object height; None keeps COLMAP units
    up: str = "auto"  # auto, none, or +x/-x/+y/-y/+z/-z in the COLMAP frame
    max_hole_radius: int = 8  # largest hole-sealing radius tried, in voxels
    smooth_iterations: int = 8
    min_body_fraction: float = 0.05  # drop separate bodies smaller than this share of the largest


@dataclass(frozen=True)
class SolidResult:
    stl: Path
    report: Path
    faces: int
    vertices: int
    size: tuple[float, float, float]
    volume: float
    units: str
    transform: np.ndarray  # 4x4 matrix from the input (COLMAP) frame to the STL frame
    warnings: tuple[str, ...] = field(default=())


# --------------------------------------------------------------------------
# PLY input
# --------------------------------------------------------------------------

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


@dataclass(frozen=True)
class MeshData:
    vertices: np.ndarray  # (n, 3) float64
    faces: np.ndarray  # (m, 3) int64; empty for a point cloud


def read_ply(path: Path) -> MeshData:
    """Read vertices and faces from an ASCII or binary PLY file."""
    raw = Path(path).read_bytes()
    marker = raw.find(b"end_header")
    if not raw.startswith(b"ply") or marker < 0:
        raise ValueError(f"Not a PLY file: {path}")
    body_start = raw.find(b"\n", marker) + 1
    if body_start == 0:
        raise ValueError(f"Truncated PLY header: {path}")
    fmt = ""
    elements: list[tuple[str, int, list[tuple[str, object]]]] = []
    for line in raw[:marker].decode("ascii", "replace").splitlines()[1:]:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            elements.append((parts[1], int(parts[2]), []))
        elif parts[0] == "property" and elements:
            if parts[1] == "list":
                elements[-1][2].append((parts[4], (parts[2], parts[3])))
            else:
                elements[-1][2].append((parts[2], parts[1]))
    if fmt == "ascii":
        tables = _ply_ascii(raw[body_start:], elements)
    elif fmt in ("binary_little_endian", "binary_big_endian"):
        tables = _ply_binary(raw, body_start, elements, "<" if "little" in fmt else ">")
    else:
        raise ValueError(f"Unsupported PLY format {fmt!r}: {path}")

    vertex = tables.get("vertex", {})
    if not all(axis in vertex for axis in "xyz"):
        raise ValueError(f"PLY has no vertex positions: {path}")
    vertices = np.column_stack([np.asarray(vertex[axis], np.float64) for axis in "xyz"])
    faces = np.zeros((0, 3), np.int64)
    face = tables.get("face", {})
    polygons = face.get("vertex_indices", face.get("vertex_index"))
    if polygons is not None:
        faces = _triangulate(polygons)
    if faces.size:
        inside = np.all((faces >= 0) & (faces < len(vertices)), axis=1)
        distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
        faces = faces[inside & distinct]
    return MeshData(vertices, faces)


def _ply_dtype(order: str, name: str) -> np.dtype:
    return np.dtype(order + _PLY_TYPES[name])


def _ply_binary(raw: bytes, offset: int, elements, order: str) -> dict:
    tables = {}
    for name, count, props in elements:
        if not any(isinstance(kind, tuple) for _, kind in props):
            dtype = np.dtype([(prop, _ply_dtype(order, kind)) for prop, kind in props])
            array = np.frombuffer(raw, dtype, count, offset)
            offset += count * dtype.itemsize
            tables[name] = {prop: array[prop] for prop, _ in props}
            continue
        tables[name], offset = _ply_binary_lists(raw, offset, count, props, order)
    return tables


def _ply_binary_lists(raw: bytes, offset: int, count: int, props, order: str):
    """Read an element with list properties, using a fast path for uniform lists."""
    if count == 0:
        return {prop: np.zeros((0, 3), np.int64) for prop, _ in props}, offset
    fields = []
    probe = offset
    for prop, kind in props:
        if isinstance(kind, tuple):
            count_type, item_type = (_ply_dtype(order, value) for value in kind)
            length = int(np.frombuffer(raw, count_type, 1, probe)[0])
            fields += [(prop + "#count", count_type), (prop, item_type, (length,))]
            probe += count_type.itemsize + length * item_type.itemsize
        else:
            dtype = _ply_dtype(order, kind)
            fields.append((prop, dtype))
            probe += dtype.itemsize
    record = np.dtype(fields)
    if offset + count * record.itemsize <= len(raw):
        array = np.frombuffer(raw, record, count, offset)
        uniform = all(
            np.all(array[prop + "#count"] == record[prop].shape[0])
            for prop, kind in props
            if isinstance(kind, tuple)
        )
        if uniform:
            return {prop: array[prop] for prop, _ in props}, offset + count * record.itemsize

    # Mixed polygon sizes: walk the records one at a time.
    readers = []
    for prop, kind in props:
        if isinstance(kind, tuple):
            readers.append((prop, tuple(_ply_dtype(order, value) for value in kind)))
        else:
            readers.append((prop, _ply_dtype(order, kind)))
    values: dict[str, list] = {prop: [] for prop, _ in props}
    for _ in range(count):
        for prop, kind in readers:
            if isinstance(kind, tuple):
                count_type, item_type = kind
                length = int(np.frombuffer(raw, count_type, 1, offset)[0])
                offset += count_type.itemsize
                values[prop].append(np.frombuffer(raw, item_type, length, offset).astype(np.int64))
                offset += length * item_type.itemsize
            else:
                values[prop].append(np.frombuffer(raw, kind, 1, offset)[0])
                offset += kind.itemsize
    return {
        prop: values[prop] if isinstance(kind, tuple) else np.asarray(values[prop])
        for prop, kind in props
    }, offset


def _ply_ascii(body: bytes, elements) -> dict:
    tokens = body.split()
    position = 0
    tables = {}
    for name, count, props in elements:
        if not any(isinstance(kind, tuple) for _, kind in props):
            width = len(props)
            block = np.array(tokens[position:position + count * width]).astype(np.float64)
            block = block.reshape(count, width)
            position += count * width
            tables[name] = {prop: block[:, index] for index, (prop, _) in enumerate(props)}
            continue
        values: dict[str, list] = {prop: [] for prop, _ in props}
        for _ in range(count):
            for prop, kind in props:
                if isinstance(kind, tuple):
                    length = int(tokens[position])
                    position += 1
                    values[prop].append(np.array(tokens[position:position + length]).astype(np.int64))
                    position += length
                else:
                    values[prop].append(float(tokens[position]))
                    position += 1
        tables[name] = {
            prop: values[prop] if isinstance(kind, tuple) else np.asarray(values[prop])
            for prop, kind in props
        }
    return tables


def _triangulate(polygons) -> np.ndarray:
    """Fan-triangulate uniform or mixed polygon lists."""
    if isinstance(polygons, np.ndarray) and polygons.ndim == 2:
        groups = [polygons.astype(np.int64)]
    else:
        by_length: dict[int, list] = {}
        for polygon in polygons:
            by_length.setdefault(len(polygon), []).append(polygon)
        groups = [np.array(group, np.int64) for length, group in by_length.items() if length >= 3]
    triangles = []
    for group in groups:
        for corner in range(1, group.shape[1] - 1):
            triangles.append(group[:, [0, corner, corner + 1]])
    return np.concatenate(triangles) if triangles else np.zeros((0, 3), np.int64)


def read_mesh(path: Path) -> MeshData:
    """Read a PLY directly; other formats fall back to PyMeshLab when installed."""
    try:
        return read_ply(path)
    except (ValueError, KeyError, IndexError, OSError) as error:
        try:
            import pymeshlab
        except ImportError:
            raise error from None
        mesh_set = pymeshlab.MeshSet()
        mesh_set.load_new_mesh(str(path))
        mesh = mesh_set.current_mesh()
        return MeshData(
            np.asarray(mesh.vertex_matrix(), np.float64),
            np.asarray(mesh.face_matrix(), np.int64).reshape(-1, 3),
        )


# --------------------------------------------------------------------------
# COLMAP cameras and upright alignment
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Alignment:
    rotation: np.ndarray  # rows are the new X, Y (up), Z axes in source coordinates
    center: np.ndarray  # source point that maps to the working origin
    method: str
    upright: bool  # True when the up direction is known


def _quaternion_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
    ])


def read_colmap_images(model: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return (image name, world-to-camera rotation, translation) for each image."""
    cameras = []
    binary = model / "images.bin"
    text = model / "images.txt"
    if binary.is_file():
        data = binary.read_bytes()
        (count,) = struct.unpack_from("<Q", data, 0)
        offset = 8
        for _ in range(count):
            values = struct.unpack_from("<idddddddi", data, offset)
            offset += 64
            end = data.index(b"\x00", offset)
            name = data[offset:end].decode("utf-8", "replace")
            offset = end + 1
            (points,) = struct.unpack_from("<Q", data, offset)
            offset += 8 + 24 * points
            cameras.append((name, _quaternion_matrix(*values[1:5]), np.array(values[5:8])))
    elif text.is_file():
        lines = [line for line in text.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
        for line in lines[0::2]:
            parts = line.split()
            if len(parts) >= 10:
                numbers = [float(value) for value in parts[1:8]]
                cameras.append((parts[9], _quaternion_matrix(*numbers[:4]), np.array(numbers[4:7])))
    return cameras


def find_colmap_model(folder: Path) -> Path | None:
    """Find the COLMAP model in a workspace folder (it shares the mesh's frame)."""
    folder = Path(folder).resolve()
    candidates = [folder / "dense" / "sparse"]
    sparse = folder / "sparse"
    if sparse.is_dir():
        numbered = sorted(
            (path for path in sparse.iterdir() if path.is_dir() and path.name.isdigit()),
            key=lambda path: int(path.name),
        )
        candidates += numbered + [sparse]
    for candidate in candidates:
        if (candidate / "images.bin").is_file() or (candidate / "images.txt").is_file():
            return candidate
    return None


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-300)


def _frame_from_front(up: np.ndarray, toward_viewer: np.ndarray) -> np.ndarray | None:
    up = _unit(up)
    z_axis = toward_viewer - up * float(np.dot(toward_viewer, up))
    if np.linalg.norm(z_axis) < 1e-6:
        return None
    z_axis = _unit(z_axis)
    x_axis = _unit(np.cross(up, z_axis))
    return np.stack([x_axis, up, np.cross(x_axis, up)])


def _frame_from_spread(up: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Upright frame whose X axis follows the widest horizontal direction."""
    up = _unit(up)
    centered = points - points.mean(0)
    flat = centered - np.outer(centered @ up, up)
    _, vectors = np.linalg.eigh(np.cov(flat[:: max(1, len(flat) // 200_000)].T))
    x_axis = vectors[:, 2] - up * float(np.dot(vectors[:, 2], up))
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(up, [1.0, 0.0, 0.0])
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.cross(up, [0.0, 0.0, 1.0])
    x_axis = _unit(x_axis)
    return np.stack([x_axis, up, np.cross(x_axis, up)])


def _camera_alignment(model: Path, center: np.ndarray) -> tuple[np.ndarray | None, str]:
    images = sorted(read_colmap_images(model), key=lambda item: item[0])
    if len(images) < 3:
        return None, "too few registered cameras"
    rotations = np.stack([rotation for _, rotation, _ in images])
    translations = np.stack([translation for _, _, translation in images])
    centers = -np.einsum("nji,nj->ni", rotations, translations)
    spread, vectors = np.linalg.eigh(np.cov((centers - centers.mean(0)).T))
    if spread[2] <= 0 or spread[1] < 1e-3 * spread[2]:
        return None, "camera path is a line, not an orbit"
    if spread[0] > 0.25 * spread[1]:
        return None, "camera path is not a turntable orbit"
    up = vectors[:, 0]
    image_up = -rotations[:, 1, :]  # world direction of "up" in each frame
    vote = float(np.mean(image_up @ up))
    if abs(vote) >= 0.2:
        up = up * math.copysign(1.0, vote)
    elif np.dot(centers.mean(0) - center, up) < 0:
        up = -up  # assume the camera looked down at the turntable
    # Face the first video frame: SOLIDWORKS' front view looks down -Z.
    frame = _frame_from_front(up, -rotations[0, 2, :])
    if frame is None:  # first camera looked straight down; use its image "up" instead
        frame = _frame_from_front(up, -rotations[0, 1, :])
    return frame, f"COLMAP camera orbit ({len(images)} cameras)"


def _largest_hole_up(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray | None:
    """Up direction pointing away from the biggest open hole (the unseen base)."""
    if faces.size == 0:
        return None
    count = len(vertices)
    start, end = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    keys, uses = np.unique(np.minimum(start, end) * count + np.maximum(start, end), return_counts=True)
    border = keys[uses == 1]
    if border.size < 3:
        return None
    a, b = border // count, border % count
    labels = _union_find(count, a, b)
    _, loop_index = np.unique(labels[a], return_inverse=True)
    lengths = np.bincount(loop_index, weights=np.linalg.norm(vertices[a] - vertices[b], axis=1))
    best = int(np.argmax(lengths))
    diagonal = float(np.linalg.norm(vertices.max(0) - vertices.min(0)))
    if lengths[best] < 0.3 * diagonal:
        return None
    members = np.unique(np.concatenate([a[loop_index == best], b[loop_index == best]]))
    loop = vertices[members]
    _, vectors = np.linalg.eigh(np.cov((loop - loop.mean(0)).T))
    normal = vectors[:, 0]
    if np.dot(vertices.mean(0) - loop.mean(0), normal) < 0:
        normal = -normal
    return normal


def choose_alignment(folder: Path, vertices: np.ndarray, faces: np.ndarray, up: str) -> Alignment:
    center = 0.5 * (vertices.min(0) + vertices.max(0))
    choice = up.strip().lower()
    if choice == "none":
        return Alignment(np.eye(3), center, "kept COLMAP orientation", False)
    if choice != "auto":
        axes = {"x": 0, "y": 1, "z": 2}
        if len(choice) != 2 or choice[0] not in "+-" or choice[1] not in axes:
            raise ValueError("up must be auto, none, or one of +x, -x, +y, -y, +z, -z")
        vector = np.zeros(3)
        vector[axes[choice[1]]] = 1.0 if choice[0] == "+" else -1.0
        return Alignment(_frame_from_spread(vector, vertices), center, f"up set to {choice}", True)
    model = find_colmap_model(folder)
    reason = "no COLMAP model next to the mesh"
    if model is not None:
        try:
            frame, reason = _camera_alignment(model, center)
        except (OSError, ValueError, struct.error) as error:
            frame, reason = None, f"could not read cameras ({error})"
        if frame is not None:
            return Alignment(frame, center, reason, True)
    hole_up = _largest_hole_up(vertices, faces)
    if hole_up is not None:
        return Alignment(
            _frame_from_spread(hole_up, vertices), center, f"largest open hole ({reason})", True
        )
    return Alignment(np.eye(3), center, f"kept COLMAP orientation ({reason})", False)


# --------------------------------------------------------------------------
# Mesh topology helpers
# --------------------------------------------------------------------------

def _union_find(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected-component root for each of ``count`` items joined by pairs (a, b)."""
    parent = np.arange(count, dtype=np.int64)
    a = np.asarray(a, np.int64)
    b = np.asarray(b, np.int64)
    while True:
        root_a, root_b = parent[a], parent[b]
        differ = root_a != root_b
        if not differ.any():
            return parent
        low = np.minimum(root_a[differ], root_b[differ])
        high = np.maximum(root_a[differ], root_b[differ])
        np.minimum.at(parent, high, low)
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped


def _face_components(faces: np.ndarray, count: int) -> np.ndarray:
    """Component index (0..k-1) of every face."""
    roots = _union_find(count, faces[:, [0, 1]].ravel(), faces[:, [1, 2]].ravel())
    return np.unique(roots[faces[:, 0]], return_inverse=True)[1]


def _compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used = np.zeros(len(vertices), bool)
    used[faces.ravel()] = True
    new_index = np.cumsum(used) - 1
    return vertices[used], new_index[faces]


def _face_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def keep_large_pieces(vertices, faces, fraction: float):
    """Drop connected pieces whose area is below ``fraction`` of the largest piece."""
    labels = _face_components(faces, len(vertices))
    area = np.bincount(labels, weights=_face_areas(vertices, faces))
    keep = area >= fraction * area.max()
    vertices, faces = _compact(vertices, faces[keep[labels]])
    return vertices, faces, int((~keep).sum())


def check_solid(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Topology report; ``closed`` means the mesh can be imported as a solid."""
    count, face_count = len(vertices), len(faces)
    start, end = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    _, uses = np.unique(np.minimum(start, end) * count + np.maximum(start, end), return_counts=True)
    directed = start * count + end
    report = {
        "faces": face_count,
        "vertices": count,
        "boundary_edges": int((uses == 1).sum()),
        "nonmanifold_edges": int((uses > 2).sum()),
        "misoriented_edges": int(len(directed) - len(np.unique(directed))),
    }
    used = np.bincount(faces.ravel(), minlength=count) > 0
    report["unreferenced_vertices"] = int((~used).sum())
    if report["boundary_edges"] == report["nonmanifold_edges"] == report["misoriented_edges"] == 0:
        # A vertex is manifold when its corners form one fan joined across shared edges.
        order = np.argsort(directed)
        twin = order[np.searchsorted(directed[order], end * count + start)]
        half = np.arange(3 * face_count)
        corners = _union_find(3 * face_count, half, 3 * (twin // 3) + (twin % 3 + 1) % 3)
        fans = np.unique(start * (3 * face_count) + corners) // (3 * face_count)
        report["nonmanifold_vertices"] = int((np.bincount(fans, minlength=count)[used] > 1).sum())
    else:
        report["nonmanifold_vertices"] = -1
    report["bodies"] = int(_face_components(faces, count).max() + 1) if face_count else 0
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    report["volume"] = float(np.einsum("ij,ij->i", tri[:, 0], cross).sum() / 6.0)
    diagonal = float(np.linalg.norm(vertices.max(0) - vertices.min(0))) if count else 0.0
    report["degenerate_faces"] = int((np.linalg.norm(cross, axis=1) <= 1e-12 * diagonal ** 2).sum())
    report["closed"] = bool(
        face_count >= 4
        and report["boundary_edges"] == 0
        and report["nonmanifold_edges"] == 0
        and report["misoriented_edges"] == 0
        and report["nonmanifold_vertices"] == 0
        and report["degenerate_faces"] == 0
        and report["volume"] > 0
    )
    return report


# --------------------------------------------------------------------------
# Voxel solid
# --------------------------------------------------------------------------

def _mark_points(grid: np.ndarray, points: np.ndarray, origin: np.ndarray, pitch: float) -> None:
    index = np.rint((points - origin) / pitch).astype(np.int64)
    inside = np.all((index >= 0) & (index < np.array(grid.shape)), axis=1)
    index = index[inside]
    grid[index[:, 0], index[:, 1], index[:, 2]] = True


def _barycentric_grid(steps: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(steps + 1), np.arange(steps + 1), indexing="ij")
    keep = i + j <= steps
    return np.column_stack([i[keep], j[keep], steps - i[keep] - j[keep]]) / steps


def _mark_surface(grid, vertices, faces, origin, pitch) -> None:
    """Mark every voxel the surface passes through (samples at <= half a voxel)."""
    _mark_points(grid, vertices, origin, pitch)
    for begin in range(0, len(faces), 500_000):
        tri = vertices[faces[begin:begin + 500_000]]
        _mark_points(grid, tri.mean(1), origin, pitch)
        longest = np.max(np.linalg.norm(tri - tri[:, [1, 2, 0]], axis=2), axis=1)
        steps = np.minimum(np.ceil(longest / (0.5 * pitch)), 1024).astype(np.int64)
        for step in np.unique(steps[steps >= 2]):
            weights = _barycentric_grid(int(step))
            chunk = max(1, 2_000_000 // len(weights))
            chosen = np.nonzero(steps == step)[0]
            for first in range(0, len(chosen), chunk):
                points = np.einsum("qc,tcd->tqd", weights, tri[chosen[first:first + chunk]])
                _mark_points(grid, points.reshape(-1, 3), origin, pitch)


def hole_caps(vertices: np.ndarray, faces: np.ndarray, skip_below: float | None = None):
    """Triangle fans across every open boundary loop, used only as fill barriers.

    Each boundary edge is joined to one point over its loop's centre, so any
    loop shape (even tangled ones) is sealed without ordering its edges.  That
    point is raised or lowered to follow the curvature around the hole.  Loops
    centred below ``skip_below`` (the unseen base) are left to the flat-base wall.
    """
    count = len(vertices)
    start, end = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    keys, uses = np.unique(np.minimum(start, end) * count + np.maximum(start, end), return_counts=True)
    border = keys[uses == 1]
    if border.size == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), 0
    a, b = border // count, border % count
    loop = np.unique(_union_find(count, a, b)[a], return_inverse=True)[1]
    loops = int(loop.max()) + 1
    length = np.linalg.norm(vertices[a] - vertices[b], axis=1) + 1e-300
    middle = 0.5 * (vertices[a] + vertices[b])
    weight = np.bincount(loop, length, loops)
    centre = np.column_stack([np.bincount(loop, middle[:, k] * length, loops) / weight for k in range(3)])

    # Bulge each cap like the surface around it: the rim faces' normals give the
    # cap direction, and how much they lean away from the hole gives the curvature.
    half_keys = np.minimum(start, end) * count + np.maximum(start, end)
    rim_half = np.nonzero(np.isin(half_keys, border))[0]
    rim_face = rim_half[np.argsort(half_keys[rim_half])] // 3  # aligned with sorted ``border``
    tri = vertices[faces[rim_face]]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    outward = np.column_stack([np.bincount(loop, normal[:, k], loops) for k in range(3)])
    offset = middle - centre[loop]
    spread = np.zeros((loops, 3, 3))
    for i in range(3):
        for j in range(3):
            spread[:, i, j] = np.bincount(loop, length * offset[:, i] * offset[:, j], loops)
    axis = np.linalg.eigh(spread)[1][:, :, 0]  # normal of the loop's best-fit plane
    axis *= np.where(np.einsum("ij,ij->i", axis, outward) < 0, -1.0, 1.0)[:, None]
    radial = offset - axis[loop] * np.einsum("ij,ij->i", offset, axis[loop])[:, None]
    span = np.linalg.norm(radial, axis=1)
    radial /= np.maximum(span, 1e-300)[:, None]
    unit_normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    # Rim faces meeting the cap at a sharp angle are edges of the part, not curvature.
    smooth = np.einsum("ij,ij->i", unit_normal, axis[loop]) > 0.7
    tilt = np.where(smooth, np.einsum("ij,ij->i", unit_normal, radial), 0.0)
    lean = np.bincount(loop, tilt * length, loops) / weight
    radius = np.bincount(loop, span * length, loops) / weight
    angle = np.arcsin(np.clip(lean, -0.9, 0.9))
    rise = np.clip(radius * np.tan(angle / 2), -0.5 * radius, 0.5 * radius)
    apex = centre + axis * rise[:, None]

    use = np.ones(loops, bool) if skip_below is None else centre[:, 1] >= skip_below
    edge = use[loop]
    soup = np.stack([apex[loop[edge]], vertices[a[edge]], vertices[b[edge]]], axis=1).reshape(-1, 3)
    return soup, np.arange(len(soup)).reshape(-1, 3), int(use.sum())


def _vote_inside(blocked: np.ndarray, needed: int = 12) -> np.ndarray:
    """Voxels whose rays hit ``blocked`` in at least ``needed`` of 14 directions."""
    votes = np.zeros(blocked.shape, np.uint8)
    for axis in range(3):
        votes += np.logical_or.accumulate(blocked, axis=axis)
        votes += np.flip(np.logical_or.accumulate(np.flip(blocked, axis), axis=axis), axis)
    nx, ny, nz = blocked.shape
    for sx, sy, sz in itertools.product((1, -1), repeat=3):
        hit = blocked.copy()
        target_y = slice(0, ny - 1) if sy > 0 else slice(1, ny)
        source_y = slice(1, ny) if sy > 0 else slice(0, ny - 1)
        target_z = slice(0, nz - 1) if sz > 0 else slice(1, nz)
        source_z = slice(1, nz) if sz > 0 else slice(0, nz - 1)
        for x in (range(nx - 2, -1, -1) if sx > 0 else range(1, nx)):
            hit[x, target_y, target_z] |= hit[x + sx, source_y, source_z]
        votes += hit
    return votes >= needed


def _box_morphology(volume: np.ndarray, radius: int, operation) -> np.ndarray:
    """3D box dilation or erosion built from separable OpenCV passes."""
    if radius <= 0:
        return volume.copy()
    size = 2 * radius + 1
    work = volume.astype(np.uint8)
    square = np.ones((size, size), np.uint8)
    for index in range(work.shape[0]):
        work[index] = operation(work[index], square)
    flat = operation(work.reshape(work.shape[0], -1), np.ones((size, 1), np.uint8))
    return flat.reshape(volume.shape).astype(bool)


def _outside_region(blocked: np.ndarray) -> np.ndarray:
    """Free voxels 6-connected to the grid border, via repeated 2D labeling sweeps."""
    free = ~blocked
    outside = np.zeros(blocked.shape, bool)
    for axis in range(3):
        view_free = np.moveaxis(free, axis, 0)
        view_out = np.moveaxis(outside, axis, 0)
        view_out[0] |= view_free[0]
        view_out[-1] |= view_free[-1]
    for _ in range(100):
        changed = False
        for axis in range(3):
            view_free = np.moveaxis(free, axis, 0)
            view_out = np.moveaxis(outside, axis, 0)
            for index in range(view_free.shape[0]):
                known = view_out[index]
                pending = view_free[index] & ~known
                if not pending.any() or not known.any():
                    continue
                count, labels = cv2.connectedComponents(
                    np.ascontiguousarray(view_free[index], np.uint8), connectivity=4
                )
                reached = np.zeros(count, bool)
                reached[labels[known]] = True
                reached[0] = False
                grown = reached[labels]
                if (grown & pending).any():
                    view_out[index] = known | grown
                    changed = True
        if not changed:
            break
    return outside


def _blur(volume: np.ndarray, sigma: float) -> np.ndarray:
    size = 2 * int(math.ceil(3 * sigma)) + 1
    out = np.empty(volume.shape, np.float32)
    for index in range(volume.shape[0]):
        out[index] = cv2.GaussianBlur(volume[index], (size, size), sigma, borderType=cv2.BORDER_REPLICATE)
    kernel = cv2.getGaussianKernel(size, sigma).astype(np.float32)
    flat = cv2.sepFilter2D(
        out.reshape(out.shape[0], -1), -1, np.ones((1, 1), np.float32), kernel,
        borderType=cv2.BORDER_REPLICATE,
    )
    return flat.reshape(volume.shape)


# --------------------------------------------------------------------------
# Marching tetrahedra
# --------------------------------------------------------------------------

_CUBE = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)])  # corner = x + 2y + 4z


def _cube_tetrahedra() -> np.ndarray:
    """Six positively oriented tetrahedra sharing the cube diagonal (consistent across cubes)."""
    tets = []
    for order in itertools.permutations(range(3)):
        corner = np.zeros(3, int)
        path = [corner.copy()]
        for axis in order:
            corner[axis] = 1
            path.append(corner.copy())
        ids = [int(p[0] + 2 * p[1] + 4 * p[2]) for p in path]
        a, b, c, d = (_CUBE[i] for i in ids)
        if np.linalg.det(np.stack([b - a, c - a, d - a])) < 0:
            ids[1], ids[2] = ids[2], ids[1]
        tets.append(ids)
    return np.array(tets)


def _tetrahedron_cases() -> list[list[tuple[tuple[int, int], ...]]]:
    """Triangles (as tet edges) per inside-corner mask, oriented to face outward."""
    lone = {0: (1, 2, 3), 1: (0, 3, 2), 2: (0, 1, 3), 3: (0, 2, 1)}  # (i, j, k, l) is even
    pairs = {
        (0, 1): (0, 1, 2, 3), (0, 2): (0, 2, 3, 1), (0, 3): (0, 3, 1, 2),
        (1, 2): (1, 2, 0, 3), (1, 3): (1, 3, 2, 0), (2, 3): (2, 3, 0, 1),
    }
    cases = []
    for mask in range(16):
        inside = [corner for corner in range(4) if mask >> corner & 1]
        if len(inside) == 1:
            i = inside[0]
            j, k, l = lone[i]
            cases.append([((i, j), (i, k), (i, l))])
        elif len(inside) == 3:
            i = next(corner for corner in range(4) if corner not in inside)
            j, k, l = lone[i]
            cases.append([((i, j), (i, l), (i, k))])
        elif len(inside) == 2:
            a, b, c, d = pairs[tuple(inside)]
            cases.append([((a, c), (a, d), (b, d)), ((a, c), (b, d), (b, c))])
        else:
            cases.append([])
    return cases


_TETS = _cube_tetrahedra()
_CASES = _tetrahedron_cases()


def marching_tetrahedra(values: np.ndarray, iso: float, origin: np.ndarray, pitch: float):
    """Closed, consistently oriented iso-surface of a sampled field (inside = value > iso)."""
    nx, ny, nz = values.shape
    total = nx * ny * nz
    inside = values > iso
    any_inside = np.zeros((nx - 1, ny - 1, nz - 1), bool)
    all_inside = np.ones((nx - 1, ny - 1, nz - 1), bool)
    for x, y, z in _CUBE:
        corner = inside[x:nx - 1 + x, y:ny - 1 + y, z:nz - 1 + z]
        any_inside |= corner
        all_inside &= corner
    active = np.flatnonzero(any_inside & ~all_inside)
    del any_inside, all_inside
    ci, cj, ck = np.unravel_index(active, (nx - 1, ny - 1, nz - 1))
    base = (ci * ny + cj) * nz + ck
    offsets = np.array([(x * ny + y) * nz + z for x, y, z in _CUBE])
    flat = values.ravel()
    bits = np.array([1, 2, 4, 8])
    triangles = []
    for begin in range(0, len(base), 200_000):
        corners = base[begin:begin + 200_000, None] + offsets[None, :]
        tet_ids = corners[:, _TETS]  # (cubes, 6, 4)
        case = ((flat[corners] > iso)[:, _TETS] * bits).sum(-1)
        for mask in range(1, 15):
            cube_index, tet_index = np.nonzero(case == mask)
            if cube_index.size == 0:
                continue
            ids = tet_ids[cube_index, tet_index]
            for triangle in _CASES[mask]:
                keys = []
                for p, q in triangle:
                    low = np.minimum(ids[:, p], ids[:, q])
                    high = np.maximum(ids[:, p], ids[:, q])
                    keys.append(low * total + high)
                triangles.append(np.column_stack(keys))
    if not triangles:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    keys, faces = np.unique(np.concatenate(triangles).ravel(), return_inverse=True)
    faces = faces.reshape(-1, 3)
    low, high = keys // total, keys % total
    low_value = flat[low].astype(np.float64)
    high_value = flat[high].astype(np.float64)
    # Keep crossings slightly away from grid corners so no triangle collapses to zero area.
    t = np.clip((iso - low_value) / (high_value - low_value), 0.04, 0.96)
    low_xyz = np.column_stack(np.unravel_index(low, values.shape)).astype(np.float64)
    high_xyz = np.column_stack(np.unravel_index(high, values.shape)).astype(np.float64)
    vertices = origin + pitch * (low_xyz + t[:, None] * (high_xyz - low_xyz))
    return vertices, faces


# --------------------------------------------------------------------------
# Smoothing and decimation
# --------------------------------------------------------------------------

def _unique_edges(faces: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    start, end = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    keys = np.unique(np.minimum(start, end) * count + np.maximum(start, end))
    return keys // count, keys % count


def taubin_smooth(vertices, faces, iterations: int, lock_y: np.ndarray | None = None):
    """Volume-preserving smoothing; ``lock_y`` vertices keep their height (flat base)."""
    count = len(vertices)
    a, b = _unique_edges(faces, count)
    degree = np.maximum(np.bincount(a, minlength=count) + np.bincount(b, minlength=count), 1)
    smoothed = vertices.copy()
    for _ in range(iterations):
        for factor in (0.5, -0.53):
            step = np.empty_like(smoothed)
            for axis in range(3):
                total = np.bincount(a, smoothed[b, axis], count) + np.bincount(b, smoothed[a, axis], count)
                step[:, axis] = total / degree - smoothed[:, axis]
            if lock_y is not None:
                step[lock_y, 1] = 0.0
            smoothed += factor * step
    return smoothed


_Q_PAIRS = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]


def _vertex_quadrics(vertices, faces) -> np.ndarray:
    """Area-weighted plane quadrics per vertex, stored as 10 unique 4x4 entries."""
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(normal, axis=1)
    unit = normal / np.maximum(double_area, 1e-300)[:, None]
    plane = np.column_stack([unit, -np.einsum("ij,ij->i", unit, tri[:, 0])])
    quadrics = np.zeros((len(vertices), 10))
    for slot, (i, j) in enumerate(_Q_PAIRS):
        weight = 0.5 * double_area * plane[:, i] * plane[:, j]
        for corner in range(3):
            quadrics[:, slot] += np.bincount(faces[:, corner], weight, len(vertices))
    return quadrics


def _quadric_error(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    return (
        q[:, 0] * x * x + 2 * q[:, 1] * x * y + 2 * q[:, 2] * x * z + 2 * q[:, 3] * x
        + q[:, 4] * y * y + 2 * q[:, 5] * y * z + 2 * q[:, 6] * y
        + q[:, 7] * z * z + 2 * q[:, 8] * z + q[:, 9]
    )


def _collapse_options(q: np.ndarray, first: np.ndarray, second: np.ndarray):
    """Candidate positions per edge: optimal point (or midpoint), then either end.

    Returns the first candidate's position and the quadric error of all three.
    """
    a, b, c, d, e, f, g, h, i, _ = q.T
    det = a * (e * h - f * f) - b * (b * h - f * c) + c * (b * f - e * c)
    c00, c01, c02 = e * h - f * f, c * f - b * h, b * f - c * e
    c11, c12, c22 = a * h - c * c, b * c - a * f, a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        optimal = -np.column_stack([
            c00 * d + c01 * g + c02 * i,
            c01 * d + c11 * g + c12 * i,
            c02 * d + c12 * g + c22 * i,
        ]) / det[:, None]
    middle = 0.5 * (first + second)
    length = np.linalg.norm(second - first, axis=1)
    scale = np.maximum((a + e + h) / 3.0, 1e-300)
    usable = (
        np.isfinite(optimal).all(1)
        & (np.abs(det) > 1e-9 * scale ** 3)
        & (np.linalg.norm(optimal - middle, axis=1) <= length)
    )
    best = np.where(usable[:, None], optimal, middle)
    errors = np.column_stack([_quadric_error(q, best), _quadric_error(q, first), _quadric_error(q, second)])
    return best, np.maximum(errors, 0.0)


def _option_positions(mesh, edges: np.ndarray, option: np.ndarray) -> np.ndarray:
    vertices = mesh["vertices"]
    positions = mesh["best"][edges].copy()
    positions[option == 1] = vertices[mesh["first"][edges[option == 1]]]
    positions[option == 2] = vertices[mesh["second"][edges[option == 2]]]
    return positions


def _pick_collapses(mesh, cost, candidate, need, limit, rounds=12):
    """Pick cheap, safe edges whose endpoints are pairwise non-adjacent.

    Non-adjacent endpoints mean no two collapses in a pass touch the same
    triangle, so every safety check made on the current mesh stays valid.  A
    collapse that would fold a triangle is retried at its other candidate
    positions; edges that still fail are dropped so their neighbours can win.
    """
    first, second, opposite_a, opposite_b = mesh["first"], mesh["second"], mesh["opp_a"], mesh["opp_b"]
    count, errors = mesh["count"], mesh["errors"]
    tie_break = (mesh["edge_keys"] * 2654435761) % 4294967296
    rank = np.empty(len(cost), np.int64)
    rank[np.lexsort((tie_break, cost))] = np.arange(len(cost))
    never = np.int64(len(cost))
    candidate = candidate.copy()
    blocked = np.zeros(count, bool)
    losses = np.zeros(count, np.int64)
    accepted: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    total = 0
    for _ in range(rounds):
        live = candidate & ~blocked[first] & ~blocked[second]
        if not live.any() or total >= need:
            break
        live_rank = np.where(live, rank, never)
        ring1 = np.full(count, never)
        np.minimum.at(ring1, first, live_rank)
        np.minimum.at(ring1, second, live_rank)
        ring2 = ring1.copy()
        np.minimum.at(ring2, first, ring1[second])
        np.minimum.at(ring2, second, ring1[first])
        win = np.nonzero(live & (live_rank == ring2[first]) & (live_rank == ring2[second]))[0]
        if win.size == 0:
            break
        win = win[np.argsort(cost[win], kind="stable")][: need - total]
        preference = np.argsort(errors[win], axis=1, kind="stable")
        pending = np.arange(len(win))
        good_round = []
        for attempt in range(3):
            option = preference[pending, attempt]
            allowed = errors[win[pending], option] <= limit
            pending = pending[allowed]
            option = option[allowed]
            if pending.size == 0:
                break
            target = _option_positions(mesh, win[pending], option)
            ok, topology_ok = _collapse_is_safe(mesh, win[pending], target, losses)
            if ok.any():
                done = win[pending[ok]]
                good_round.append(done)
                positions.append(target[ok])
                losses += np.bincount(opposite_a[done], minlength=count)
                losses += np.bincount(opposite_b[done], minlength=count)
            pending = pending[~ok & topology_ok]
        candidate[win] = False
        if not good_round:
            continue
        good = np.concatenate(good_round)
        accepted.append(good)
        total += good.size
        ends = np.zeros(count, bool)
        ends[first[good]] = True
        ends[second[good]] = True
        near = ends.copy()
        near[second[ends[first]]] = True
        near[first[ends[second]]] = True
        blocked |= near
    if not accepted:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    return np.concatenate(accepted), np.concatenate(positions)


def decimate(vertices, faces, target_faces: int, log: Log | None = None, check_each_pass=False):
    """Quadric edge-collapse decimation that keeps a closed manifold closed.

    Each pass collapses a batch of cheap, mutually independent edges.  A
    collapse is accepted only if it passes the link condition (no pinched
    topology), keeps opposite vertices at degree >= 3, and does not flip or
    badly distort any surrounding triangle.  Edge costs are cached between
    passes and only recomputed around vertices that moved.
    """
    vertices = np.asarray(vertices, np.float64).copy()
    faces = np.asarray(faces, np.int64).copy()
    quadrics = _vertex_quadrics(vertices, faces)
    diagonal = float(np.linalg.norm(vertices.max(0) - vertices.min(0)))
    tiny = 1e-14 * diagonal ** 2
    share = 0.3
    passes = 0
    cache = None
    while len(faces) > target_faces and passes < 1000:
        passes += 1
        count = len(vertices)
        start, end, apex = faces.ravel(), faces[:, [1, 2, 0]].ravel(), faces[:, [2, 0, 1]].ravel()
        keys = np.minimum(start, end) * count + np.maximum(start, end)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        edge_keys = sorted_keys[0::2]
        if len(keys) % 2 or not np.array_equal(edge_keys, sorted_keys[1::2]) or np.any(np.diff(edge_keys) <= 0):
            raise RuntimeError("Decimation needs a closed manifold mesh.")
        first, second = edge_keys // count, edge_keys % count
        opposite_a, opposite_b = apex[order[0::2]], apex[order[1::2]]
        degree = np.bincount(first, minlength=count) + np.bincount(second, minlength=count)

        best = np.empty((len(edge_keys), 3))
        errors = np.empty((len(edge_keys), 3))
        fresh = np.ones(len(edge_keys), bool)
        if cache is not None and len(cache[0]):
            cached_keys, cached_best, cached_errors, dirty = cache
            slot = np.minimum(np.searchsorted(cached_keys, edge_keys), len(cached_keys) - 1)
            reuse = (cached_keys[slot] == edge_keys) & ~dirty[first] & ~dirty[second]
            best[reuse] = cached_best[slot[reuse]]
            errors[reuse] = cached_errors[slot[reuse]]
            fresh = ~reuse
        if fresh.any():
            best[fresh], errors[fresh] = _collapse_options(
                quadrics[first[fresh]] + quadrics[second[fresh]], vertices[first[fresh]], vertices[second[fresh]]
            )
        cost = errors.min(1)
        valid = (degree[opposite_a] >= 4) & (degree[opposite_b] >= 4) & (degree[first] + degree[second] >= 7)
        if not valid.any():
            break
        mesh = {
            "vertices": vertices, "faces": faces, "count": count, "first": first, "second": second,
            "opp_a": opposite_a, "opp_b": opposite_b, "degree": degree, "edge_keys": edge_keys,
            "best": best, "errors": errors, "tiny": tiny,
        }
        threshold = float(np.quantile(cost[valid], share))
        need = (len(faces) - target_faces + 1) // 2
        chosen, target = _pick_collapses(mesh, cost, valid & (cost <= threshold), need, threshold)
        if chosen.size == 0:
            if share >= 1.0:
                break
            share = min(1.0, share * 2)
            cache = (edge_keys, best, errors, np.zeros(count, bool))
            continue
        share = 0.3
        keep, drop = first[chosen], second[chosen]
        vertices[keep] = target
        quadrics[keep] += quadrics[drop]
        moved = np.zeros(count, bool)
        moved[keep] = True
        remap = np.arange(count)
        remap[drop] = keep
        faces = remap[faces]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
        used = np.zeros(count, bool)
        used[faces.ravel()] = True
        new_index = np.cumsum(used) - 1
        vertices, quadrics, faces = vertices[used], quadrics[used], new_index[faces]
        # Renumbering keeps the vertex order, so cached edge keys stay sorted.
        alive = used[first] & used[second]
        new_count = len(vertices)
        cache = (
            new_index[first[alive]] * new_count + new_index[second[alive]],
            best[alive], errors[alive], moved[used],
        )
        if check_each_pass and not check_solid(vertices, faces)["closed"]:
            raise RuntimeError(f"Decimation pass {passes} broke the mesh.")
        if log is not None and passes % 10 == 0:
            log(f"  decimating: {len(faces):,} faces")
    return vertices, faces


def _collapse_is_safe(mesh, chosen, target, prior_losses):
    """Return (safe, topology_ok) for collapsing each chosen edge to ``target``."""
    vertices, faces, count = mesh["vertices"], mesh["faces"], mesh["count"]
    first, second, opposite_a, opposite_b = mesh["first"], mesh["second"], mesh["opp_a"], mesh["opp_b"]
    degree, edge_keys, tiny = mesh["degree"], mesh["edge_keys"], mesh["tiny"]
    keep, drop = first[chosen], second[chosen]
    topology_ok = np.ones(len(chosen), bool)

    # Opposite vertices shared by several collapses lose one neighbour per collapse.
    losses = prior_losses + np.bincount(opposite_a[chosen], minlength=count)
    losses += np.bincount(opposite_b[chosen], minlength=count)
    topology_ok &= degree[opposite_a[chosen]] - losses[opposite_a[chosen]] >= 3
    topology_ok &= degree[opposite_b[chosen]] - losses[opposite_b[chosen]] >= 3

    # Link condition: the endpoints may share exactly the two opposite vertices.
    if "neighbours" not in mesh:
        src = np.concatenate([first, second])
        dst = np.concatenate([second, first])
        mesh["neighbours"] = dst[np.argsort(src, kind="stable")]
        mesh["pointer"] = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=count))])
        corner_order = np.argsort(faces.ravel(), kind="stable")
        mesh["corner_faces"] = corner_order // 3
        mesh["face_pointer"] = np.concatenate([[0], np.cumsum(np.bincount(faces.ravel(), minlength=count))])
    neighbours, pointer = mesh["neighbours"], mesh["pointer"]
    around, owner = _gather(pointer, neighbours, keep)
    other = drop[owner]
    probe = np.minimum(around, other) * count + np.maximum(around, other)
    slot = np.minimum(np.searchsorted(edge_keys, probe), len(edge_keys) - 1)
    hits = ((edge_keys[slot] == probe) & (around != other)).astype(np.float64)
    topology_ok &= np.bincount(owner, hits, len(chosen)) == 2

    # Triangles that move must not flip, vanish, or become needle-thin.
    nearby, _ = _gather(mesh["face_pointer"], mesh["corner_faces"], np.concatenate([keep, drop]))
    nearby = np.unique(nearby)
    slot_of = np.full(count, -1)
    slot_of[keep] = np.arange(len(chosen))
    slot_of[drop] = np.arange(len(chosen))
    touched = slot_of[faces[nearby]]
    single = (touched >= 0).sum(1) == 1
    moving = nearby[single]
    which = touched[single].max(1)
    column = np.argmax(touched[single] >= 0, axis=1)
    before = vertices[faces[moving]]
    after = before.copy()
    after[np.arange(len(moving)), column] = target[which]

    def normal_and_quality(tri):
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        double_area = np.linalg.norm(normal, axis=1)
        squares = np.sum((tri - tri[:, [1, 2, 0]]) ** 2, axis=(1, 2))
        return normal, double_area, 2 * math.sqrt(3) * double_area / np.maximum(squares, 1e-300)

    n_before, a_before, q_before = normal_and_quality(before)
    n_after, a_after, q_after = normal_and_quality(after)
    turn = np.einsum("ij,ij->i", n_before, n_after)
    bad = (a_after <= tiny) | ((a_before > tiny) & (turn <= 0.2 * a_before * a_after))
    bad |= (q_after < 0.02) & (q_after < q_before)
    geometry_ok = np.ones(len(chosen), bool)
    geometry_ok[np.unique(which[bad])] = False
    return topology_ok & geometry_ok, topology_ok


def _gather(pointer: np.ndarray, values: np.ndarray, rows: np.ndarray):
    """Concatenate CSR rows ``values[pointer[r]:pointer[r+1]]``; also return each item's row slot."""
    lengths = pointer[rows + 1] - pointer[rows]
    owner = np.repeat(np.arange(len(rows)), lengths)
    offsets = np.repeat(pointer[rows] - (np.cumsum(lengths) - lengths), lengths)
    return values[np.arange(lengths.sum()) + offsets], owner


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def write_binary_stl(path: Path, vertices: np.ndarray, faces: np.ndarray, title: str = "") -> None:
    tri = vertices[faces].astype(np.float32)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = normal / np.where(length > 0, length, 1)
    record = np.zeros(len(faces), dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attr", "<u2")])
    record["normal"] = normal
    record["corners"] = tri
    # A binary STL header must not start with "solid", or some readers parse it as ASCII.
    header = ("Closed mesh " + title).encode("ascii", "replace")[:80].ljust(80, b" ")
    with open(path, "wb") as stream:
        stream.write(header)
        stream.write(struct.pack("<I", len(faces)))
        record.tofile(stream)


def _fused_cloud_low(folder: Path, mesh_path: Path, alignment: Alignment) -> float | None:
    """Low height of the real fused points, which Poisson bulges cannot extend."""
    fused = Path(folder).resolve() / "object_fused.ply"
    if not fused.is_file() or fused.resolve() == mesh_path.resolve():
        return None
    try:
        points = read_ply(fused).vertices
    except (OSError, ValueError, KeyError, IndexError):
        return None
    if len(points) < 1000:
        return None
    heights = (points - alignment.center) @ alignment.rotation[1]
    return float(np.percentile(heights, 0.5))


def make_solid(mesh_path: Path, destination: Path, log: Log = print,
               options: SolidOptions = SolidOptions(), colmap_folder: Path | None = None) -> SolidResult:
    """Build a closed STL solid for CAD from a scan mesh or point cloud.

    ``colmap_folder`` is the reconstruction workspace holding ``dense/sparse``
    (cameras) and ``object_fused.ply``; it defaults to the mesh's folder.
    """
    started = time.perf_counter()
    mesh_path = Path(mesh_path)
    destination = Path(destination)
    folder = Path(colmap_folder) if colmap_folder is not None else mesh_path.resolve().parent
    warnings: list[str] = []
    log(f"Solid: reading {mesh_path.name}")
    data = read_mesh(mesh_path)
    vertices, faces = data.vertices, data.faces
    log(f"  {len(vertices):,} vertices, {len(faces):,} faces")
    if len(vertices) < 4:
        raise ValueError("The input has too few points to build a solid.")
    if faces.size:
        vertices, faces, dropped = keep_large_pieces(vertices, faces, 0.05)
        if dropped:
            log(f"  removed {dropped:,} small loose pieces")

    alignment = choose_alignment(folder, vertices, faces, options.up)
    log(f"  orientation: {alignment.method}")
    points = (vertices - alignment.center) @ alignment.rotation.T
    flat_base = options.flat_base and alignment.upright
    if options.flat_base and not alignment.upright:
        warnings.append("Up direction unknown, so no flat base was cut.")
        log("  WARNING: up direction unknown; skipping the flat base")

    heights = points[:, 1]
    low, top = np.percentile(heights, [0.5, 99.5])
    cut = None
    if flat_base:
        fused_low = _fused_cloud_low(folder, mesh_path, alignment)
        if fused_low is not None and fused_low > low:
            low = fused_low
        cut = float(low + options.base_trim * (top - low))

    # Working grid: the object's box, padded for hole sealing and blur.
    sigma = 0.9
    pad = options.max_hole_radius + int(math.ceil(3 * sigma)) + 3
    above = points if cut is None else points[heights >= cut - 1e-9]
    box_low, box_high = above.min(0), above.max(0)
    if cut is not None:
        box_low[1] = cut
    resolution = max(32, int(options.resolution))
    pitch = float((box_high - box_low).max()) / resolution
    while True:
        dims = np.ceil((box_high - box_low) / pitch).astype(np.int64) + 2 * pad + 2
        if dims.prod() <= 160_000_000:
            break
        pitch *= 1.15
    origin = box_low - pad * pitch
    wall_row = None
    if cut is not None:
        wall_row = pad
        origin[1] = cut - (wall_row + 0.5) * pitch  # the cut lies halfway between two rows
    dims = tuple(int(value) for value in dims)
    log(f"  voxel grid {dims[0]} x {dims[1]} x {dims[2]} (voxel {pitch:.4g} units)")

    shell = np.zeros(dims, bool)
    if faces.size:
        _mark_surface(shell, points, faces, origin, pitch)
        skip = None if cut is None else cut + 0.1 * (top - cut)
        cap_points, cap_faces, capped = hole_caps(points, faces, skip)
        if capped:
            _mark_surface(shell, cap_points, cap_faces, origin, pitch)
            log(f"  capped {capped} open hole{'s' if capped != 1 else ''} for filling")
    else:
        _mark_points(shell, points, origin, pitch)
    if wall_row is not None:
        shell[:, wall_row, :] = True  # seal the unseen bottom just below the cut

    # Seal holes with the smallest radius that leaves a real enclosed inside.
    measure = slice(None) if wall_row is None else slice(wall_row + options.max_hole_radius + 1, None)
    radii = [r for r in (1, 2, 3, 4, 6, 8, 11, 15) if r <= options.max_hole_radius] or [1]
    chosen_radius, filled, first_try = None, None, None
    for radius in radii:
        thick = _box_morphology(shell, radius, cv2.dilate)
        enclosed = ~_outside_region(thick)
        interior = int((enclosed & ~thick)[:, measure].sum())
        del thick
        if interior >= 0.05 * max(1, int(enclosed[:, measure].sum())) and interior > 200:
            chosen_radius, filled = radius, enclosed
            break
        if first_try is None:
            first_try = enclosed
        log(f"  hole sealing radius {radius} left the inside open; trying wider")
    if chosen_radius is None:
        # Last resort: call a voxel inside when rays hit the surface in most directions.
        chosen_radius = radii[0]
        thick = _box_morphology(shell, chosen_radius, cv2.dilate)
        voted = _vote_inside(thick) | thick
        filled = ~_outside_region(voted)
        interior = int((filled & ~thick)[:, measure].sum())
        del thick, voted
        if interior > 200:
            warnings.append("Large openings were closed by direction voting; check those areas.")
            log("  WARNING: large openings closed by direction voting; check the result")
        else:
            filled = first_try
            warnings.append(
                "No closed interior found; the scan may have a large hole. "
                "The STL is a thin closed shell around the scanned surface."
            )
            log("  WARNING: could not find a closed interior; output is a thin shell")
    else:
        log(f"  sealed holes up to ~{2 * chosen_radius} voxels wide")
    del first_try
    solid = _box_morphology(filled, chosen_radius, cv2.erode)
    del filled

    # The scanned surface runs through the surface voxels, so give them 0.5: the 0.5
    # level then passes through their middle.  Parts too thin to have any inside
    # voxels keep 1.0 so they are not lost.
    occupancy = solid.astype(np.float32)
    deep = _box_morphology(solid & ~shell, 1, cv2.dilate)
    occupancy[shell & solid & deep] = 0.5
    del solid, shell, deep
    if wall_row is not None:
        occupancy[:, : wall_row + 1, :] = occupancy[:, wall_row + 1: wall_row + 2, :]
    field_values = _blur(occupancy, sigma)
    del occupancy
    if wall_row is not None:
        rows = np.arange(dims[1], dtype=np.float32)
        ramp = 0.5 + 0.5 * (rows - wall_row - 0.5)
        np.minimum(field_values, ramp[None, :, None], out=field_values)
    field_values[[0, -1], :, :] = 0
    field_values[:, [0, -1], :] = 0
    field_values[:, :, [0, -1]] = 0

    log("  extracting the closed surface...")
    vertices, faces = marching_tetrahedra(field_values, 0.5, origin, pitch)
    del field_values
    if len(faces) == 0:
        raise RuntimeError("No solid volume was found; check the mesh and the base cut height.")
    labels = _face_components(faces, len(vertices))
    sizes = np.bincount(labels)
    keep = sizes >= options.min_body_fraction * sizes.max()
    if (~keep).any():
        log(f"  dropped {int((~keep).sum())} small separate bodies")
    if keep.sum() > 1:
        warnings.append(
            f"The scan contains {int(keep.sum())} separate solid bodies (pieces that do not touch)."
        )
        log(f"  WARNING: {int(keep.sum())} separate bodies kept; they import as separate solids")
    vertices, faces = _compact(vertices, faces[keep[labels]])
    log(f"  surface: {len(faces):,} triangles")

    lock = None if cut is None else np.abs(vertices[:, 1] - cut) < 1e-6 * pitch
    vertices = taubin_smooth(vertices, faces, options.smooth_iterations, lock)
    if len(faces) > options.target_faces:
        log(f"  decimating to about {options.target_faces:,} faces...")
        vertices, faces = decimate(vertices, faces, options.target_faces, log)

    # Final placement: base centred on the origin, +Y up, optional real scale.
    floor = cut if cut is not None else float(vertices[:, 1].min())
    middle = 0.5 * (vertices.min(0) + vertices.max(0))
    shift = np.array([middle[0], floor, middle[2]])
    vertices = vertices - shift
    units, scale = "COLMAP units", 1.0
    if options.height_mm:
        scale = float(options.height_mm) / float(vertices[:, 1].max() - vertices[:, 1].min())
        vertices *= scale
        units = "mm"
    transform = np.eye(4)
    transform[:3, :3] = scale * alignment.rotation
    transform[:3, 3] = -scale * (alignment.rotation @ alignment.center + shift)

    report = check_solid(vertices, faces)
    rounded = np.unique(vertices.astype(np.float32), axis=0)
    if len(rounded) != len(vertices):
        warnings.append("Some vertices coincide after float32 rounding; scale the model up.")
        log("  WARNING: some vertices coincide after float32 rounding; scale the model up")
    if not report["closed"]:
        raise RuntimeError(f"Internal error: the rebuilt mesh is not closed ({report}).")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="solid_", dir=destination.parent) as staging:
        temporary = Path(staging) / destination.name
        write_binary_stl(temporary, vertices, faces, mesh_path.stem)
        temporary.replace(destination)

    size = tuple(float(v) for v in vertices.max(0) - vertices.min(0))
    elapsed = time.perf_counter() - started
    report_path = destination.with_name(destination.stem + "_report.txt")
    lines = [
        "Watertight solid report",
        "=======================",
        f"Source: {mesh_path}",
        f"STL: {destination}",
        f"Result: closed single-shell solid ({report['bodies']} body)" if report["bodies"] == 1
        else f"Result: closed solid with {report['bodies']} bodies",
        f"Triangles: {report['faces']:,}   Vertices: {report['vertices']:,}",
        f"Size (X x Y x Z): {size[0]:.4g} x {size[1]:.4g} x {size[2]:.4g} {units}",
        f"Volume: {report['volume']:.6g} cubic {units}",
        f"Orientation: {alignment.method}; +Y is up" if alignment.upright
        else f"Orientation: {alignment.method}",
        "Base: flat cut at Y = 0" if cut is not None else "Base: not cut",
        f"Voxel size: {pitch * scale:.4g} {units}; holes sealed up to ~{2 * chosen_radius} voxels",
        f"Checks: boundary edges {report['boundary_edges']}, non-manifold edges "
        f"{report['nonmanifold_edges']}, non-manifold vertices {report['nonmanifold_vertices']}, "
        f"flipped edges {report['misoriented_edges']}, degenerate faces {report['degenerate_faces']}",
        f"Time: {elapsed:.1f} s",
    ]
    if units != "mm":
        lines.append("Scale: COLMAP units are arbitrary; set a real height to get millimetres.")
    lines += [f"WARNING: {text}" for text in warnings]
    lines += [
        "",
        "SOLIDWORKS: File > Open, Files of type 'Mesh Files', click Options, set",
        "'Import as' to Solid Body, pick the unit, then open this STL.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Solid STL saved: {destination} ({report['faces']:,} faces, {elapsed:.0f} s)")
    return SolidResult(
        stl=destination,
        report=report_path,
        faces=report["faces"],
        vertices=report["vertices"],
        size=size,
        volume=report["volume"],
        units=units,
        transform=transform,
        warnings=tuple(warnings),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a watertight solid STL from a scan mesh")
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--height-mm", type=float, default=None)
    parser.add_argument("--resolution", type=int, default=SolidOptions.resolution)
    parser.add_argument("--target-faces", type=int, default=SolidOptions.target_faces)
    parser.add_argument("--no-flat-base", action="store_true")
    parser.add_argument("--base-trim", type=float, default=SolidOptions.base_trim)
    parser.add_argument("--up", default="auto")
    parser.add_argument("--max-hole-radius", type=int, default=SolidOptions.max_hole_radius)
    parser.add_argument("--single-body", action="store_true", help="keep only the largest body")
    args = parser.parse_args(argv)
    options = SolidOptions(
        resolution=args.resolution,
        target_faces=args.target_faces,
        flat_base=not args.no_flat_base,
        base_trim=args.base_trim,
        height_mm=args.height_mm,
        up=args.up,
        max_hole_radius=args.max_hole_radius,
        min_body_fraction=1.0 if args.single_body else SolidOptions.min_body_fraction,
    )
    output = args.output or args.mesh.with_name(args.mesh.stem + "_solid.stl")
    make_solid(args.mesh, output, lambda message: print(message, flush=True), options)
    return 0


if __name__ == "__main__":
    sys.exit(main())


