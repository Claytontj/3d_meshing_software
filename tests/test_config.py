import tempfile
import unittest
from pathlib import Path

from turntable_mesh.config import load_config


class PortableConfigTests(unittest.TestCase):
    def test_release_defaults_resolve_relative_to_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.toml"
            config_path.write_text(
                """[input]
video_path = ""
background_image = ""
frame_sampling_rate = 3.0
crop = [0, 0, 0, 0]
max_image_dimension = 1600

[colmap]
executable = "colmap/COLMAP.bat"

[output]
folder = "outputs"
""",
                encoding="utf-8",
            )

            config = load_config(config_path)

        self.assertIsNone(config.video_path)
        self.assertIsNone(config.background_image)
        self.assertEqual(config.colmap_executable, "colmap/COLMAP.bat")
        self.assertEqual(config.output_folder, root / "outputs")


if __name__ == "__main__":
    unittest.main()
