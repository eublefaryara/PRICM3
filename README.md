# PRICM3

**PRICM3 (Polarization Ratio Integrated CME Mapper in 3D)** is a Python framework for reconstructing, visualizing, and comparing three-dimensional coronal mass ejection (CME) point clouds derived from Polarization Ratio Technique (PRT) topographical maps.

PRICM3 converts PRT-derived distances from each observer's plane of the sky (POS) into 3D point clouds in a common Heliocentric Earth Equatorial (HEEQ) frame. This enables multi-viewpoint comparisons and comparisons with Graduated Cylindrical Shell (GCS) forward-model reconstructions.

## Publication

The method and the included 28 October 2021 CME case study are described in:

**De Leo et al.**, *“PRICM3: A novel Polarization Ratio framework for three-dimensional CME reconstruction.”* Manuscript under revision for **The Astrophysical Journal Supplement Series (ApJS)**.

A journal reference and DOI will be added when available. Please also cite the archived software release once its Zenodo DOI has been assigned.

## Included case study

The example notebook, `PRICM3_case_study_20211028.ipynb`, uses PRT maps and total-brightness (tB) FITS observations from **SOHO/LASCO C2**, **STEREO-A/COR2**, and **Solar Orbiter/Metis** for the CME of 28 October 2021. The notebook demonstrates the observer-dependent POS geometry, interactive CME region-of-interest (ROI) selection, conversion to HEEQ point clouds, filtering, GCS comparisons, uncertainty analyses, and optional figure and point-cloud exports.

## Repository layout

```text
PRICM3/
├── PRICM3_case_study_20211028.ipynb  # Main interactive case study
├── pricm3.py                         # Reusable PRICM3 functions
├── input_data/                       # Example FITS observations
│   ├── LASCO_C2/{tB,z}/
│   ├── Metis/{tB,z}/
│   └── STA_COR2/{tB,z}/
├── output/                           # Generated figures and point clouds
│   ├── figures/
│   └── point_clouds/{npz,json}/
├── pyGCS_gehme/                      # Bundled GCS-related utilities
├── requirements.txt
├── environment.yml
├── LICENSE.txt
└── README.md
```

## Installation

Use **Python 3.12** and preferably **JupyterLab** (the classic Jupyter Notebook is also supported if the interactive Matplotlib backend is available).

### Option A: Conda (recommended)

From the repository root:

```bash
conda env create -f environment.yml
conda activate pricm3
jupyter lab
```

### Option B: pip

Create and activate a Python virtual environment, then run:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

> **Interactive plotting:** The case-study notebook starts with `%matplotlib widget`. This requires `ipympl` and a compatible Jupyter frontend. The polygon ROI selection must be performed interactively; it is not a fully unattended notebook.

## Running the notebook

1. Start JupyterLab **from the `PRICM3` repository root**, so the notebook's `Path.cwd()` resolves to this directory.
2. Open `PRICM3_case_study_20211028.ipynb` and select the `pricm3` Conda kernel (or the Python environment where dependencies were installed).
3. Run the cells in order. Review the listed input FITS files and the file-selection indices before loading the observations.
4. At each interactive ROI-selection step, draw a polygon around the CME and click **Save mask** before proceeding. Use **Clear** to restart a selection.
5. Optional export cells write figures to `output/figures/` and point clouds to `output/point_clouds/npz/` or `output/point_clouds/json/`. Some exports are controlled by Boolean flags; the LASCO C2 example writes its NPZ and JSON files when those cells are executed.

To reload edits made to the backend in a running notebook:

```python
import importlib
import pricm3 as pr
importlib.reload(pr)
```

## Data and output formats

The input `tB` and `z` maps are stored as FITS files under instrument-specific subdirectories. PRICM3 point clouds are represented in **HEEQ coordinates**, with positions in solar radii. The example notebook can export NumPy `.npz` files for analysis and `.json` files for use with compatible visualization workflows, including JHelioviewer-based tools.

The PRT maps and total-brightness images are supplied as **case-study inputs**; the notebook does not derive the PRT topographical maps from raw polarized images.

## Reproducibility notes

- The notebook includes **interactive** ROI choices; rerunning it may require reproducing the selected polygons.
- The example file-selection indices assume the supplied input directory contents and ordering; verify them if you add or replace files.
- The bundled `pyGCS_gehme` directory contains GCS-related utilities and platform-specific components. Check their upstream provenance, redistribution permissions, and platform requirements before public release; the MIT license below applies to original PRICM3 code and does not automatically relicense third-party components.

## License

The original PRICM3 software is distributed under the **MIT License**; see [`LICENSE.txt`](LICENSE.txt). Third-party components and observational data may be subject to separate terms.

## Citation

Please cite the **De Leo et al. PRICM3 methodology paper** (see [Publication](#publication)). After the repository is archived on Zenodo, please also cite the **version-specific software DOI**. The final bibliographic information will be added here when available.

## Contact

For scientific questions or issues, please use the repository's issue tracker once the public GitHub repository is available.
