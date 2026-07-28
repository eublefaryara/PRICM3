
# PRICM3

**PRICM3 (Polarization Ratio Integrated CME 3D Mapping)** is an open-source Python framework developed for the three-dimensional reconstruction, visualization, and quantitative analysis of Coronal Mass Ejections (CMEs) using the Polarization Ratio Technique (PRT).

Unlike traditional PRT workflows, which produce topographical maps encoding the distance of scattering plasma from the observer's Plane of the Sky (POS), PRICM3 transforms these maps into fully three-dimensional point clouds expressed in a common heliocentric reference frame. This representation enables direct comparison between independent reconstructions obtained from different coronagraphs and viewing geometries and provides a natural interface with forward-modeling techniques such as the Graduated Cylindrical Shell (GCS) model.

The framework has been developed within the context of the Metis instrument onboard Solar Orbiter and has been designed to be easily adaptable to other white-light coronagraphs exploiting Thomson scattering observations.

---

## Scientific background

The Polarization Ratio Technique (PRT) exploits the polarization properties of Thomson-scattered white-light emission to infer the location of scattering plasma along the observer's line of sight.

PRICM3 extends the classical PRT approach by converting conventional topographical maps into explicit three-dimensional point clouds. These point clouds can then be directly compared, combined, and analysed in a common heliocentric coordinate system, providing a flexible framework for multi-viewpoint CME studies.

The methodology implemented in this repository is described in

De Leo et al.,
"PRICM3: A novel Polarization Ratio framework for three-dimensional CME reconstruction"
(submitted).

---

## Main capabilities

PRICM3 provides tools for

• reading and displaying PRT topographical maps;

• extracting CME regions of interest;

• converting PRT reconstructions into three-dimensional point clouds;

• transforming point clouds into a common heliocentric coordinate system (HEEQ);

• visualizing spacecraft observing geometries and reconstructed clouds;

• comparing independent reconstructions obtained from different coronagraphs;

• computing centroid propagation directions;

• comparing reconstructed propagation directions with GCS forward-model results;

• estimating reconstruction uncertainties;

• generating publication-quality figures.

---

## Repository structure

PRICM3/

│

├── pricm3.py
Main backend containing all framework functions.

├── PRICM3_case_study_20211028.ipynb
Example notebook reproducing the case study presented in the accompanying publication.

├── input_data/
Example input data.

├── point_clouds/
Generated point clouds.

├── outputs/
Output figures and analysis products.

├── pyGCS_gehme/
Utilities required for GCS visualisation. GCS Python implementation by C. Kay (private communication)

├── README.md

├── requirements.txt

├── environment.yml

├── LICENSE

└── CITATION.cff

---

## Installation

Clone the repository

git clone https://github.com/eublefaryara/PRICM3.git

cd PRICM3

Install the required Python packages

pip install -r requirements.txt

Alternatively, create the Conda environment

conda env create -f environment.yml

conda activate pricm3

---

## Quick start

Import the backend

import pricm3 as pr

The notebook

PRICM3_case_study_20211028.ipynb

provides a complete example reproducing the workflow presented in the accompanying publication.

If modifications are made to the backend while working in the notebook, reload the module before re-running the examples

import importlib

importlib.reload(pr)

---

## Coordinate systems

PRICM3 internally represents reconstructed point clouds in a common Heliocentric Earth Equatorial (HEEQ) reference frame.

Observer-dependent Plane-of-Sky (POS) coordinates are transformed into HEEQ coordinates using spacecraft ephemerides stored in the image metadata.

This common reference frame enables direct comparison between observations acquired from different spacecraft.

---

## Example dataset

The repository includes the data required to reproduce the case study discussed in the accompanying publication.

Additional datasets can be processed by supplying the corresponding PRT topographical maps and image metadata.

---

## Citation

If you use PRICM3 in published work, please cite

De Leo et al.,
"PRICM3: A novel Polarization Ratio framework for three-dimensional CME reconstruction"

Once the paper is accepted, the DOI and ADS entry will be added here.

---

## License

The original PRICM3 framework developed by Yara De Leo is distributed under the
MIT License (see the `LICENSE` file).

This repository also includes the `pyGCS` software, originally developed by
C. Kay. The original authorship of `pyGCS` is fully acknowledged.

---

## Acknowledgements

If PRICM3 contributes to your scientific work, we would appreciate citation of both the accompanying publication and this software repository.
