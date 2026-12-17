# SWOT STAIR

This repository contains the official implementation of STAIR, a topology-aware framework for identifying and correcting phase ambiguity errors in SWOT inland water observations.

The associated paper has been accepted for publication in **Geophysical Research Letters (GRL)**.

## Citation
Xu, Y., Tang, G., Liu, B., Ye, T., Frappart, F., & Yang, H. (in press). Topology-Aware Correction of Phase Ambiguity Errors in SWOT Inland Water Elevations: Insights from the Three Gorges Reservoir. Geophysical Research Letters.

## Setup

Use Python >=3.10 with the dependencies in `pyproject.toml`:

```powershell
python -m pip install '.[visualization]'
```

`requirements-demo.txt` records tested correction-package versions, not a full
Conda environment. Activate your Python environment before installing and running.
`run_demo.ps1` uses `python` from that environment by default. To choose an
interpreter explicitly:

```powershell
.\run_demo.ps1 -Python 'C:\path\to\your\environment\python.exe'
```

Use the same interpreter to install dependencies and select its kernel in the notebook.

## Demo input download
The demo uses one **2023-10-22 / 100R** granule.

Download the [original Demo NC file](https://archive.swot.podaac.earthdata.nasa.gov/podaac-swot-ops-cumulus-protected/SWOT_L2_HR_PIXC_D/SWOT_L2_HR_PIXC_005_284_100R_20231022T193007_20231022T193019_PGD0_01.nc)
from NASA PO.DAAC (about 500 MB). A free NASA Earthdata account and login are
required. See the [Version D dataset page](https://podaac.jpl.nasa.gov/dataset/SWOT_L2_HR_PIXC_D)
for product information.

Create `inputs/demo_20231022/` under the repository root and save the file there
without renaming it:

```text
SWOT_STAIR/
  inputs/
    demo_20231022/
      SWOT_L2_HR_PIXC_005_284_100R_20231022T193007_20231022T193019_PGD0_01.nc
```

For a checkout at `D:\github\SWOT_STAIR`, this is
`D:\github\SWOT_STAIR\inputs\demo_20231022\`.
`run_demo.ps1` finds this file automatically through `demo_inputs.json`.
The NC file is downloaded separately and is not included in Git.

## Run

Run these commands from the repository root:

```powershell
# Inspect default input paths, date and size; no correction runs yet.
.\run_demo.ps1

# After confirming the inputs, create the default demo output.
.\run_demo.ps1 -ConfirmInputs
```

If `outputs/demo_20231022/` already exists, pass a new `-Output` directory
and set the notebook's `INPUT_CLOUD` to its `corrected_pixel_cloud.nc`.

For another input, use `-InputPixc`, `-Date` and `-Output`. No code edit is needed.
`-InputPixc` accepts one file or an array of files. Edit `demo_inputs.json` only
to change the default demo. The Python interface is:

```powershell
python -m stair.cli --date 2023-10-22 --input 'inputs/demo_20231022/SWOT_L2_HR_PIXC_005_284_100R_20231022T193007_20231022T193019_PGD0_01.nc' --output outputs/my_case
# Add --confirm-inputs after inspecting the printed inputs.
```

## Running rules

- Supply original PIXC NetCDF files with a `pixel_cloud` group and official
  filenames. All inputs must start on the specified UTC date. Duplicates are rejected.
- Preserve input order when reproducing a run: region IDs and global fallback
  references depend on the input collection. Confirm inputs before computation.
- The output directory must not exist. Original inputs are never modified.
- Correction requires only raw PIXC. It keeps the V7.2 Three Gorges bbox,
  inclusive 140–180 m reference interval and >5 m correction trigger.
  Review these regional settings in `stair/core.py` before using another region.
- Required variables must exist and a valid reference region must be available.
  Invalid inputs raise errors rather than using earlier correction products.
- Raw PIXC and generated outputs are excluded from Git; the small visualization CSV is included.

## Files and outputs

`stair/core.py` contains the correction algorithm; `stair/cli.py` handles input
checks, orchestration and output writing. `run_demo.ps1` is the Windows entry point.

Results in `outputs/demo_20231022/` include corrected point clouds (`.nc`, `.pkl`),
`segmentation.csv`, `region_corrections.csv` and `summary.json`.
NetCDF `longitude/latitude/height` are corrected values. In the compatible pickle,
`height` remains original and `height_after` is corrected. Original coordinates,
WSE and source indices are retained. The output is a selected point cloud, not
a full rewrite of every official product group or raw pixel.

## Visualization

Open `Visualization_results.ipynb`, select the intended Python kernel and run
from the top. Set `INPUT_CLOUD`, `NODE_DATE`, `SCENE_LABEL` and the RiverSP CSV
paths when switching datasets. For the default demo, no path changes are needed:
`RIVER_NODES_CSV` uses `ROOT / "inputs/visualization/riversp_nodes_20231022.csv"`,
and `PROFILE_RIVERSP_CSV` reuses that path. The notebook reads `summary.json`
for overpass times.

1. Native Pixel Cloud Before/After maps, with a shared color scale and separate
   2.5 km river-node buffers. `MAP_BBOX = None` covers both full buffered populations.
2. Longitudinal profiles: original RiverSP, original PIXC and corrected PIXC.
   Each PIXC stage uses its own coordinates and a 100 m node radius, taking the
   median with at least 10 valid pixels. RiverSP is matched to the granule overpass.
   Missing values are not interpolated; line alpha settings are configurable.

The bundled `inputs/visualization/riversp_nodes_20231022.csv` supplies the RiverSP
reference for both plots. It contains the demo date's observations within 5 km
of either saved PIXC stage, with fixed node coordinates averaged over valid
source dates. `reference_distance_km` and `reference_index` preserve the full
reference sequence for longitudinal profiles. Pixel-map buffer membership is
unchanged by this subset. When switching scenes, supply a matching RiverSP CSV.

RiverSP is needed only for visualization, not correction. The notebook displays
figures inline without exporting files or changing the corrected cloud.

## License

STAIR code is available under the [MIT License](LICENSE).
The license covers this code; upstream SWOT/RiverSP data retain their original
provider terms.
