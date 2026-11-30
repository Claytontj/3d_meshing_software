import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from turntable_mesh.pipeline import (
    _count_ply_elements,
    _crop_and_resize,
    prepare_object_masks,
    write_diagnostics_report,
)


class BackgroundMaskTests(unittest.TestCase):
    def test_diagnostics_report_contains_mask_and_ply_counts(self):
        with tempfile.TemporaryDirectory(prefix="test_diagnostics_", dir=Path.cwd()) as folder:
            root = Path(folder)
            workspace = root / "workspace"
            workspace.mkdir()
            frame = root / "frame.png"
            mask = root / "frame.png.png"
            cv2.imwrite(str(frame), np.zeros((10, 10, 3), dtype=np.uint8))
            cv2.imwrite(str(mask), np.full((10, 10), 255, dtype=np.uint8))
            fused = root / "fused.ply"
            fused.write_text(
                "ply\nformat ascii 1.0\nelement vertex 12\nelement face 8\nend_header\n",
                encoding="ascii",
            )

            report = write_diagnostics_report(
                workspace, [frame], [mask], "Fused point cloud created", fused=fused
            )

            self.assertEqual(_count_ply_elements(fused), {"vertex": 12, "face": 8})
            contents = report.read_text(encoding="utf-8")
            self.assertIn("Mask foreground coverage: min=100.00%", contents)
            self.assertIn("Fused vertices: 12", contents)
            self.assertIn("Fused faces: 8", contents)

    def test_crop_and_resize_is_reusable_for_video_and_reference_images(self):
        image = np.zeros((100, 160, 3), dtype=np.uint8)
        image[20:80, 30:130] = 200

        result = _crop_and_resize(image, (30, 20, 100, 60), 50, "test image")

        self.assertEqual(result.shape, (30, 50, 3))
        self.assertEqual(int(result[15, 25, 0]), 200)

    def test_empty_background_reference_removes_static_background(self):
        with tempfile.TemporaryDirectory(prefix="test_masks_", dir=Path.cwd()) as folder:
            root = Path(folder)
            background = np.full((120, 160, 3), 30, dtype=np.uint8)
            frame = background.copy()
            cv2.rectangle(frame, (45, 25), (115, 95), (210, 210, 210), -1)
            background_path = root / "empty.png"
            frame_path = root / "frame_000001.png"
            cv2.imwrite(str(background_path), background)
            cv2.imwrite(str(frame_path), frame)
            workspace = root / "workspace"
            workspace.mkdir()
            logs: list[str] = []

            masks = prepare_object_masks(
                [frame_path], workspace, logs.append, background_path
            )

            mask = cv2.imread(str(masks[0]), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(mask)
            assert mask is not None
            self.assertGreater(np.mean(mask[35:85, 55:105]), 200)
            self.assertLess(np.mean(mask[0:20, 0:20]), 25)
            self.assertTrue(any("empty-background reference" in line for line in logs))

    def test_background_reference_rejects_different_aspect_ratio(self):
        with tempfile.TemporaryDirectory(prefix="test_masks_", dir=Path.cwd()) as folder:
            root = Path(folder)
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            background = np.zeros((100, 100, 3), dtype=np.uint8)
            frame_path = root / "frame_000001.png"
            background_path = root / "empty.png"
            cv2.imwrite(str(frame_path), frame)
            cv2.imwrite(str(background_path), background)
            workspace = root / "workspace"
            workspace.mkdir()

            with self.assertRaisesRegex(ValueError, "same aspect ratio"):
                prepare_object_masks(
                    [frame_path], workspace, lambda _message: None, background_path
                )


if __name__ == "__main__":
    unittest.main()
