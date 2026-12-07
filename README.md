# turntable-mesh

A small Windows desktop prototype that extracts frames from a turntable video, creates editable object masks, and uses COLMAP for sparse and dense reconstruction. The final PLY is built from points fused through the reviewed object masks; the turntable base should be erased from every mask. A separate cleanup step uses PyMeshLab to export a simplified binary STL for viewing in SolidWorks. Base tracking is a possible later feature, not part of the mesh.

## Setup

For development from source, use Python 3.11 or newer. The source install includes the Python dependencies and the local package; COLMAP can be selected in the app's settings or placed at `colmap\\COLMAP.bat`.

```powershell
conda activate 3d_mesh_app
python -m pip install -r requirements.txt
turntable-mesh --config config.toml
```

For an end-user installation, download the latest `TurntableMesh-Windows-x64.zip` from the [GitHub Releases page](https://github.com/Claytontj/3d_meshing_software/releases). Extract it and run `run_turntable_mesh.bat` to keep live progress visible in the terminal, or run `TurntableMesh.exe` directly. The release package contains the Python application, its Python dependencies, and a pinned official Windows COLMAP binary; Python, pip, and Git are not required.

The Windows package is built by `.github/workflows/build-windows.yml`. To publish one, push a version tag such as `v0.1.0`:

```powershell
git tag v0.1.0
git push origin v0.1.0
```

The packaged COLMAP build uses CUDA for dense reconstruction, so the end user's computer needs a compatible NVIDIA driver and GPU. COLMAP's Windows binaries are not officially code-signed, so Windows Defender may show a warning the first time they are run.

For a direct launch without installing the package, run from this folder:

```powershell
$env:PYTHONPATH = "src"
python -m turntable_mesh --config config.toml
```

`config.toml` holds the video path, optional empty-turntable/background image, frames per second, fixed crop `[x, y, width, height]`, maximum frame dimension, COLMAP launcher, and output folder. The repository and release configuration uses portable defaults: no video or background is selected, COLMAP is expected at `colmap/COLMAP.bat`, and output is written to `outputs` beside the application. A crop width and height of zero use the whole frame. The optional background image should show the same camera, turntable, lighting, and framing with the object removed. When a crop is selected, the background image must be large enough for that same crop; the program applies the crop and resize to both images before masking. The desktop form lets you edit and save these settings. Relative paths are resolved from the config file's folder.

## Workflow

1. Choose a video in the app. No reconstruction begins on launch or video selection.
2. Optionally choose an **Empty background** image. Click **Choose crop...** and drag the red borders on the first video frame, then click **Apply crop**. That crop is applied to every extracted frame and to the background image before comparison. Click **Extract frames + generate masks**. The reference image is compared with each frame and the result is refined with OpenCV GrabCut. Without a reference image, the original rectangle-based GrabCut behavior is used.
3. Use **Previous** and **Next** to inspect every mask. Left drag paints the selected **Keep object** or **Erase base/background** mode; right drag always erases. Dark areas are excluded. Changes save when you release the brush or change frames.
4. Check **I reviewed the masks and removed the base**, then click **Run COLMAP**. This runs feature extraction with masks, exhaustive matching, sparse mapping, image undistortion, dense PatchMatch stereo, stereo fusion with masks, and Poisson meshing.
5. The app displays both `object_fused.ply` and `object_mesh.ply`. The fused file is the dense point cloud and is normally the better-looking reconstruction, but it has no triangle faces. Each timestamped output folder also holds frames, masks, COLMAP data, `colmap_commands.log`, `colmap_output.log`, and `diagnostics_report.txt`. The diagnostic report records mask coverage, sparse 3D points, fused vertices/faces, and final mesh vertices/faces. All COLMAP commands and their output appear in both the app log and the terminal when launched through `run_turntable_mesh.bat`.
6. Use **STL from surface mesh** to export `solidworks_direct.stl` and, when enabled, `solidworks_ready.stl` from `object_mesh.ply`. If the fused cloud looks better, use **STL from fused cloud** instead. That button estimates or reuses point normals, reconstructs a triangle surface from `object_fused.ply`, and writes `solidworks_fused_direct.stl` plus the optional `solidworks_fused_ready.stl`. The original fused PLY and mesh PLY are preserved. The optional **watertight solid STL** rebuild closes holes, removes small loose pieces, can close the unseen bottom with a flat base, validates the result, and writes a `_report.txt` file. You can enter a real object height in millimetres and choose Draft, Standard, or Fine detail. If no current reconstruction exists, either button opens a file picker for a saved PLY. Progress appears in the app and in `mesh_cleanup.log` beside the source output. The direct STL remains available if the solid rebuild is not usable.

Open the STL in SolidWorks using **File > Open** and select the STL mesh file type. This export is a triangle mesh for viewing and mesh workflows; it does not create a native parametric SolidWorks part or guarantee a watertight solid. No scale conversion is applied: reconstruction has no calibrated physical units, so verify the scale and import units in SolidWorks. See the [SolidWorks mesh import documentation](https://help.solidworks.com/2025/english/SolidWorks/sldworks/c_stl_files.htm?id=18.15.29).

Mask accuracy determines whether the mesh excludes the base. GrabCut is only an initial suggestion; review and correct each frame before reconstruction. Dense reconstruction can require substantial GPU memory and time. If COLMAP cannot find enough matching object features, the app reports the failed stage and leaves the working files and logs in the output folder.
