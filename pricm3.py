"""
===============================================================================
PRICM3: Polarization Ratio Integrated CME Mapper in 3D (Version 1.0-beta)
===============================================================================

Author
------
Yara De Leo

Description
-----------
PRICM3 is a Python framework developed to visualize and compare three-dimensional
reconstructions obtained with the Polarization Ratio Technique (PRT).

The framework converts conventional PRT topographical maps (distance from the
Plane Of the Sky, POS) into explicit three-dimensional point clouds, allowing
the simultaneous visualization of multiple coronagraph observations acquired
from different vantage points.

The software was originally developed for the analysis of the slow limb CME
observed on 28 October 2021 using observations from:

    • Solar Orbiter / Metis
    • SOHO / LASCO C2
    • STEREO-A / COR2

Main capabilities
-----------------
• Read calibrated FITS observations from multiple coronagraphs.
• Build the local Plane-Of-Sky reference frame for each observer.
• Convert PRT topographical maps into 3D point clouds.
• Visualize multiple reconstructions in a common heliocentric reference frame.
• Display the coronagraph Fields of View.
• Overlay Graduated Cylindrical Shell (GCS) reconstructions.
• Produce publication-quality 2D and 3D figures.
• Generate animated rotations of the reconstructed scene.

Notes
-----
This module contains only reusable functions.

Interactive operations (ROI selection, execution workflow, case studies,
parameter tuning, etc.) are intentionally kept in the companion Jupyter
notebooks.

Reference
---------
If you use PRICM3 in scientific work, please cite:

De Leo et al. (2026), "PRICM3: A novel Polarization Ratio framework for three-dimensional CME reconstruction", ApJL (submitted).

===============================================================================
"""
# =============================================================================
# Version
# =============================================================================

__version__ = "1.0-beta"

__author__ = "Yara De Leo"

__license__ = "MIT"
# =============================================================================
# Necessary Library
# =============================================================================
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
import astropy.units as u
import re
import sunpy.map
from sunpy.coordinates import get_horizons_coord
from sunpy.coordinates import HeliographicStonyhurst
import os
import sys
from pathlib import Path
from matplotlib.path import Path as MplPath
from scipy.ndimage import rotate
from matplotlib.colors import BoundaryNorm
from matplotlib.widgets import PolygonSelector
from pyGCS_gehme import pyGCS
from datetime import datetime, timezone
from scipy.spatial import Delaunay
import pandas as pd
from matplotlib.patches import Circle, Rectangle
import json
# =============================================================================
# Add pyGCS to the Python search path
# =============================================================================
THIS_DIR = Path(__file__).resolve().parent
PYGCS_DIR = THIS_DIR / "pyGCS_gehme"

if str(PYGCS_DIR) not in sys.path:
    sys.path.insert(0, str(PYGCS_DIR))

from pyGCS import getGCS
# =============================================================================
# =============================================================================
# PRICM3 UTILITIES
# =============================================================================
# =============================================================================
# FITS / I/O utilities
# =============================================================================

def list_all_fits_files(folder, patterns=("*.fts", "*.fits"), show=True):
    """
    List FITS files in a folder.

    Parameters
    ----------
    folder : str or pathlib.Path
        Input folder.
    patterns : tuple of str
        File extensions to search.
    show : bool
        If True, print index and filename.

    Returns
    -------
    files : list of pathlib.Path
        Sorted list of FITS files.
    """

    folder = Path(folder)

    files = []
    for pattern in patterns:
        files.extend(folder.glob(pattern))

    files = sorted(files)

    if show:
        print(f"Folder: {folder}")
        print(f"Number of files found: {len(files)}")
        print("-" * 70)
        print(f"{'ID':<5} {'Filename'}")
        print("-" * 70)

        for i, f in enumerate(files):
            print(f"{i:<5} {f.name}")

    return files


def list_fits_pairs(tb_folder, z_folder, pattern="*.fts", show=False):
    """
    Match tB and PRT topographical-map FITS files using a timestamp-like key
    extracted from the filenames.

    Parameters
    ----------
    tb_folder : str or pathlib.Path
        Folder containing tB FITS files.
    z_folder : str or pathlib.Path
        Folder containing PRT topographical-map FITS files.
    pattern : str
        File pattern to search.
    show : bool
        If True, print matched file pairs.

    Returns
    -------
    pairs : list of dict
        List of matched file pairs.
    """

    tb_folder = Path(tb_folder)
    z_folder = Path(z_folder)

    tb_files = list(tb_folder.glob(pattern))
    z_files = list(z_folder.glob(pattern))

    def extract_key(f):
        nums = re.findall(r"\d+", f.stem)
        return nums[-1] if nums else f.stem

    tb_dict = {extract_key(f): f for f in tb_files}
    z_dict = {extract_key(f): f for f in z_files}

    common_keys = sorted(set(tb_dict.keys()) & set(z_dict.keys()))

    pairs = []

    for i, key in enumerate(common_keys):
        pairs.append(
            {
                "index": i,
                "key": key,
                "tb": tb_dict[key],
                "z": z_dict[key],
            }
        )

    if show:
        print(f"{'ID':<5} {'KEY':<10} {'TB file':<35} {'Z file'}")
        print("-" * 90)

        for p in pairs:
            print(
                f"{p['index']:<5} "
                f"{p['key']:<10} "
                f"{p['tb'].name:<35} "
                f"{p['z'].name}"
            )

    return pairs


def read_fits_2d(filepath, data_hdu=0):
    """
    Read 2D data and header from a FITS file.

    Parameters
    ----------
    filepath : str or pathlib.Path
        Input FITS file.
    data_hdu : int
        HDU index containing the data.

    Returns
    -------
    data : 2D numpy.ndarray
        FITS image data.
    header : astropy.io.fits.Header
        FITS header.
    meta : dict
        Empty metadata dictionary kept for compatibility with the notebook.
    """

    with fits.open(filepath) as hdul:
        data = hdul[data_hdu].data
        header = hdul[data_hdu].header

    data = np.asarray(data, dtype=float)
    data = np.squeeze(data)

    if data.ndim > 2:
        print(f"Warning: data has shape {data.shape}, taking first slice")
        data = data[0]

    if data.ndim != 2:
        raise ValueError(f"Data is not 2D. Final shape is {data.shape}")

    return data, header, {}
# =============================================================================
# Observer / Plane-of-Sky geometry
# =============================================================================

def get_observer_from_fits(fits_file):
    """
    Read the observer position from a FITS file using SunPy.

    Parameters
    ----------
    fits_file : str or pathlib.Path
        Path to the FITS file.

    Returns
    -------
    observer : astropy.coordinates.SkyCoord
        Observer position in Heliographic Stonyhurst coordinates.
    smap : sunpy.map.Map
        SunPy map created from the FITS file.
    """

    smap = sunpy.map.Map(fits_file)

    observer = smap.observer_coordinate.transform_to(
        HeliographicStonyhurst(obstime=smap.date)
    )

    return observer, smap


def get_soho_observer_from_lasco_map(lasco_map):
    """
    Get SOHO observer coordinates for a LASCO map using JPL Horizons.

    Parameters
    ----------
    lasco_map : sunpy.map.Map
        LASCO SunPy map.

    Returns
    -------
    soho_hgs : astropy.coordinates.SkyCoord
        SOHO observer position in Heliographic Stonyhurst coordinates.
    """

    soho = get_horizons_coord("SOHO", lasco_map.date)

    soho_hgs = soho.transform_to(
        HeliographicStonyhurst(obstime=lasco_map.date)
    )

    return soho_hgs


def make_plane_of_sky(observer, fov_rsun=10.0, ngrid=50):
    """
    Construct the Plane-of-Sky mesh for a given observer.

    The POS:
    - passes through Sun center;
    - is perpendicular to the Sun-observer direction;
    - extends from -fov_rsun to +fov_rsun in both directions.

    Parameters
    ----------
    observer : astropy.coordinates.SkyCoord
        Observer coordinate, preferably in Heliographic Stonyhurst.
    fov_rsun : float
        Half-size of the plane in solar radii.
    ngrid : int
        Number of grid points per direction.

    Returns
    -------
    X, Y, Z : 2D numpy.ndarray
        Mesh coordinates of the POS plane in solar radii.
    normal : 1D numpy.ndarray
        Unit vector normal to the POS plane.
    e1, e2 : 1D numpy.ndarray
        Unit vectors spanning the POS plane.
    """

    r_obs = observer.cartesian.xyz.to(u.R_sun).value
    r_obs = np.array(r_obs, dtype=float)

    normal = r_obs / np.linalg.norm(r_obs)

    tmp = np.array([0.0, 0.0, 1.0])

    if np.abs(np.dot(tmp, normal)) > 0.99:
        tmp = np.array([0.0, 1.0, 0.0])

    e1 = np.cross(normal, tmp)
    e1 /= np.linalg.norm(e1)

    e2 = np.cross(normal, e1)
    e2 /= np.linalg.norm(e2)

    ugrid, vgrid = np.meshgrid(
        np.linspace(-fov_rsun, fov_rsun, ngrid),
        np.linspace(-fov_rsun, fov_rsun, ngrid),
    )

    X = ugrid * e1[0] + vgrid * e2[0]
    Y = ugrid * e1[1] + vgrid * e2[1]
    Z = ugrid * e1[2] + vgrid * e2[2]

    return X, Y, Z, normal, e1, e2


def get_rsun_arcsec_from_horizons(observer_name, obstime):
    """
    Compute the apparent solar angular radius from an observer distance.

    The observer position is obtained from JPL Horizons through SunPy.

    Parameters
    ----------
    observer_name : str
        Observer name recognized by JPL Horizons, e.g. "SOHO".
    obstime : str or astropy.time.Time
        Observation time.

    Returns
    -------
    rsun_arcsec : float
        Apparent solar radius in arcsec.
    """

    coord = get_horizons_coord(observer_name, obstime)

    distance = coord.radius.to(u.m)

    r_sun = 695700e3 * u.m

    rsun_rad = np.arcsin((r_sun / distance).value)
    rsun_arcsec = rsun_rad * (180.0 / np.pi) * 3600.0

    return rsun_arcsec


def get_rsun_pix_from_horizons(header, observer_name):
    """
    Compute the apparent solar radius in pixels using Horizons and CDELT1.

    Parameters
    ----------
    header : astropy.io.fits.Header
        FITS header containing DATE-OBS and CDELT1.
    observer_name : str
        Observer name recognized by JPL Horizons.

    Returns
    -------
    rsun_pix : float
        Apparent solar radius in pixels.
    """

    obstime = header["DATE-OBS"]

    rsun_arcsec = get_rsun_arcsec_from_horizons(
        observer_name,
        obstime,
    )

    cdelt = abs(header["CDELT1"])

    rsun_pix = rsun_arcsec / cdelt

    return rsun_pix
# =============================================================================
# Header / instrument utilities
# =============================================================================

def get_header_value_flexible(header, keys, default=None):
    """
    Return the first available value from a list of possible FITS header keys.
    """

    for key in keys:
        if key in header:
            return header[key]

    return default

def get_sun_center_from_header(header, instrument):
    """
    Return Sun center in pixel coordinates.

    Metis:
        DR2 -> SUN_XCEN, SUN_YCEN
        DR1 -> SUNPIX1, SUNPIX2

    Other coronagraphs:
        CRPIX1, CRPIX2
    """

    instrument = instrument.lower()

    if instrument == "metis":

        x0 = get_header_value_flexible(header, ["SUN_XCEN"])
        y0 = get_header_value_flexible(header, ["SUN_YCEN"])

        if x0 is not None and y0 is not None:
            return float(x0), float(y0)

        x0 = get_header_value_flexible(header, ["SUNPIX1"])
        y0 = get_header_value_flexible(header, ["SUNPIX2"])

        if x0 is not None and y0 is not None:
            return float(x0), float(y0)

        raise KeyError(
            "Metis: no SUN_XCEN/SUN_YCEN or SUNPIX1/SUNPIX2 in header."
        )

    x0 = get_header_value_flexible(header, ["CRPIX1"])
    y0 = get_header_value_flexible(header, ["CRPIX2"])

    if x0 is None or y0 is None:
        raise KeyError(f"{instrument}: CRPIX1/CRPIX2 not found in header.")

    return float(x0), float(y0)

def get_rsun_pix_from_header(header):
    """
    Return solar radius in pixels from FITS header.
    """

    rsun_pix = get_header_value_flexible(
        header,
        ["RSUN_PIX", "RSUN", "R_SUN"],
    )

    if rsun_pix is None:
        raise KeyError("Solar radius in pixels not found in header.")

    return float(rsun_pix)

def get_crpix_sun_center_from_header(header, instrument="unknown"):
    """
    Get Sun center for non-Metis coronagraphs using CRPIX1/CRPIX2.
    """

    x0 = header.get("CRPIX1")
    y0 = header.get("CRPIX2")

    if x0 is None or y0 is None:
        raise KeyError(f"{instrument}: CRPIX1/CRPIX2 not found in header.")

    return float(x0), float(y0)


def get_rsun_pix_from_cdelt(header):
    """
    Compute solar radius in pixels using RSUN_OBS and CDELT1.
    """

    if "RSUN_OBS" not in header:
        raise KeyError("RSUN_OBS not found in header.")

    if "CDELT1" not in header:
        raise KeyError("CDELT1 not found in header.")

    return float(header["RSUN_OBS"]) / abs(float(header["CDELT1"]))

def get_metis_sun_center_from_tb_header(tb_header, image_shape=None):
    """
    Return the Metis Sun center in pixel coordinates.

    Priority:
    1. SUN_XCEN / SUN_YCEN  (Metis DR2)
    2. SUNPIX1 / SUNPIX2    (Metis DR1)
    3. CRPIX1 / CRPIX2      (fallback)
    4. image center         (last fallback, if image_shape is provided)
    """

    # Metis DR2
    x0 = tb_header.get("SUN_XCEN")
    y0 = tb_header.get("SUN_YCEN")

    if x0 is not None and y0 is not None:
        return float(x0), float(y0)

    # Metis DR1
    x0 = tb_header.get("SUNPIX1")
    y0 = tb_header.get("SUNPIX2")

    if x0 is not None and y0 is not None:
        return float(x0), float(y0)

    # Generic FITS fallback
    x0 = tb_header.get("CRPIX1")
    y0 = tb_header.get("CRPIX2")

    if x0 is not None and y0 is not None:
        return float(x0), float(y0)

    # Last fallback
    if image_shape is not None:
        ny, nx = image_shape
        return nx / 2.0, ny / 2.0

    raise KeyError(
        "Could not determine Metis Sun center. "
        "Expected SUN_XCEN/SUN_YCEN, SUNPIX1/SUNPIX2, or CRPIX1/CRPIX2."
    )
  
def get_metis_binning_factor_from_shape(image_shape, full_resolution=2048):
    """
    Estimate the Metis binning factor from the image shape.
    """

    ny, nx = image_shape

    binning_x = full_resolution / nx
    binning_y = full_resolution / ny

    if not np.isclose(binning_x, binning_y):
        raise ValueError(
            f"Non-square binning inferred: "
            f"binning_x={binning_x}, binning_y={binning_y}"
        )

    return float(binning_x)
    
def get_metis_rsun_pix(
    header,
    data_shape,
    full_resolution=2048,
    fullres_pixelscale_arcsec=10.7
):
    """
    Compute solar radius in pixels for a Metis image.

    Formula
    -------
    rsun_pix = RSUN_ARC / (fullres_pixelscale_arcsec * binning)

    where:
    - RSUN_ARC is solar angular radius in arcsec
    - fullres_pixelscale_arcsec = 10.7 arcsec/pixel at 2048 x 2048
    - binning = 1 for 2048, 2 for 1024, 4 for 512
    """

    rsun_arc = header.get("RSUN_ARC")

    if rsun_arc is None:
        raise KeyError("RSUN_ARC not found in Metis header.")

    binning = get_metis_binning_factor_from_shape(
        data_shape,
        full_resolution=full_resolution  #original
    )

    pixel_scale = fullres_pixelscale_arcsec * binning

    rsun_pix = float(rsun_arc) / pixel_scale

    return rsun_pix

def rsun_to_pix(r_rsun, rsun_pix):
    """
    Convert distance in solar radii to pixels.
    """

    return np.asarray(r_rsun) * rsun_pix
# =============================================================================
# Image preparation
# =============================================================================

def rotate_metis_with_crota(data, header, order=1, mode="constant", cval=np.nan):
    """
    Rotate a Metis image using the CROTA keyword in the FITS header.

    Parameters
    ----------
    data : 2D numpy.ndarray
        Input image.
    header : astropy.io.fits.Header
        FITS header containing CROTA or CROTA2.
    order : int
        Interpolation order passed to scipy.ndimage.rotate.
    mode : str
        Boundary mode passed to scipy.ndimage.rotate.
    cval : float
        Constant value used outside the image boundaries.

    Returns
    -------
    rotated_data : 2D numpy.ndarray
        Rotated image.
    angle : float
        Rotation angle in degrees.
    """

    angle = get_header_value_flexible(
        header,
        ["CROTA", "CROTA2"],
        default=0.0,
    )

    angle = -float(angle)
    
    rotated_data = rotate(
        data,
        angle=float(angle),
        reshape=False,
        order=order,
        mode=mode,
        cval=cval,
    )

    return rotated_data, float(angle)


def rotate_point_about_image_center(x, y, image_shape, angle_deg):
    """
    Rotate a point around the image center.

    Parameters
    ----------
    x, y : float
        Input point coordinates in pixels.
    image_shape : tuple
        Image shape as (ny, nx).
    angle_deg : float
        Rotation angle in degrees.

    Returns
    -------
    xr, yr : float
        Rotated point coordinates.
    """

    ny, nx = image_shape

    cx = (nx - 1) / 2.0
    cy = (ny - 1) / 2.0

    theta = np.deg2rad(angle_deg)

    dx = x - cx
    dy = y - cy

    xr = cx + dx * np.cos(theta) - dy * np.sin(theta)
    yr = cy + dx * np.sin(theta) + dy * np.cos(theta)

    return xr, yr    

def prepare_prt_images_for_display(
    z_data,
    tb_data,
    z_header,
    tb_header,
    instrument
):
    """
    Prepare tB and PRT topographical-map images for 2D display.
    """

    instrument = instrument.lower()

    if instrument == "metis":
        x0, y0 = get_metis_sun_center_from_tb_header(
            tb_header,
            image_shape=tb_data.shape
        )

        crota = tb_header.get("CROTA", tb_header.get("CROTA2", 0.0))
        crota = float(crota)

        tb_plot, _ = rotate_metis_with_crota(
            tb_data,
            tb_header,
            order=1
        )

        z_plot, _ = rotate_metis_with_crota(
            z_data,
            tb_header,
            order=0
        )

        x0_plot, y0_plot = rotate_point_about_image_center(
            x0,
            y0,
            tb_data.shape,
            -crota
        )

        return {
            "tb": tb_plot,
            "z": z_plot,
            "x0_tb": x0_plot,
            "y0_tb": y0_plot,
            "x0_z": x0_plot,
            "y0_z": y0_plot,
            "crota": crota,
        }

    else:
        x0_tb, y0_tb = get_crpix_sun_center_from_header(tb_header)
        x0_z, y0_z = get_crpix_sun_center_from_header(z_header)

        return {
            "tb": tb_data.copy(),
            "z": z_data.copy(),
            "x0_tb": x0_tb,
            "y0_tb": y0_tb,
            "x0_z": x0_z,
            "y0_z": y0_z,
            "crota": 0.0,
        }


def mask_inner_occulter_from_center(data, x0, y0, r_inner_pix, fill_value=np.nan):
    """
    Mask the inner occulter region using a circular mask.

    Parameters
    ----------
    data : 2D numpy.ndarray
        Input image.
    x0, y0 : float
        Occulter/Sun-center coordinates in pixels.
    r_inner_pix : float
        Inner occulter radius in pixels.
    fill_value : float
        Value assigned inside the occulter.

    Returns
    -------
    masked_data : 2D numpy.ndarray
        Image with masked inner occulter.
    mask : 2D bool numpy.ndarray
        True inside the masked circular region.
    """

    masked_data = np.array(data, copy=True)

    ny, nx = masked_data.shape
    yy, xx = np.indices((ny, nx))

    mask = (xx - x0) ** 2 + (yy - y0) ** 2 <= r_inner_pix**2

    masked_data[mask] = fill_value

    return masked_data, mask

# =============================================================================
# ROI / mask selection
# =============================================================================
def select_polygon_mask(
    image,
    cmap="turbo",
    vmin=None,
    vmax=None,
    title="Select CME region",
    color="fuchsia",
    linewidth=2,
    alpha_fill=0.25
):
    """
    Interactively select a polygon mask on an image.

    Parameters
    ----------
    image : 2D numpy.ndarray
        Image on which the ROI is selected.
    cmap : str
        Colormap for image display.
    vmin, vmax : float, optional
        Display limits.
    title : str
        Figure title.
    color : str
        Color of the selected polygon. Default is "fuchsia".
    linewidth : float
        Polygon boundary linewidth.
    alpha_fill : float
        Transparency of the filled selected region.

    Returns
    -------
    selector : matplotlib.widgets.PolygonSelector
        Polygon selector object.
    mask_container : dict
        Dictionary containing mask, vertices, and saving status.
    save_button : ipywidgets.Button
        Button used to save the mask.
    clear_button : ipywidgets.Button
        Button used to clear the selection.
    fig : matplotlib.figure.Figure
        Figure object.
    """

    import ipywidgets as widgets
    from IPython.display import display

    fig, ax = plt.subplots(figsize=(7, 7))

    im = ax.imshow(
        image,
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(title + " — click vertices, then press Save mask")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    mask_container = {
        "mask": None,
        "vertices": None,
        "is_saved": False
    }

    polygon_line = {"line": None}
    polygon_fill = {"patch": None}

    selector = PolygonSelector(
        ax,
        lambda verts: None,
        useblit=False,
        props=dict(color=color, linewidth=linewidth, alpha=0.9),
        handle_props=dict(marker="o", markersize=5, mec=color, mfc=color)
    )

    save_button = widgets.Button(
        description="Save mask",
        button_style="success",
        icon="check"
    )

    clear_button = widgets.Button(
        description="Clear",
        button_style="warning",
        icon="trash"
    )

    output = widgets.Output()

    def compute_mask(vertices):
        vertices = np.asarray(vertices)

        with output:
            output.clear_output()

            if len(vertices) < 3:
                print("⚠️ At least 3 points are needed.")
                return

            polygon_path = MplPath(vertices)

            ny, nx = image.shape
            yy, xx = np.indices((ny, nx))
            points = np.column_stack((xx.ravel(), yy.ravel()))

            mask = polygon_path.contains_points(points).reshape((ny, nx))

            mask_container["mask"] = mask
            mask_container["vertices"] = vertices
            mask_container["is_saved"] = True

            if polygon_line["line"] is not None:
                polygon_line["line"].remove()

            if polygon_fill["patch"] is not None:
                polygon_fill["patch"].remove()

            closed_vertices = np.vstack([vertices, vertices[0]])

            polygon_line["line"], = ax.plot(
                closed_vertices[:, 0],
                closed_vertices[:, 1],
                color=color,
                linewidth=linewidth
            )

            polygon_fill["patch"] = ax.fill(
                closed_vertices[:, 0],
                closed_vertices[:, 1],
                color=color,
                alpha=alpha_fill
            )[0]

            fig.canvas.draw_idle()

            print("✅ Mask saved correctly.")
            print(f"Number of vertices: {len(vertices)}")
            print(f"Number of selected pixels: {np.count_nonzero(mask)}")

    def on_save_clicked(button):
        compute_mask(selector.verts)

    def on_clear_clicked(button):
        selector.clear()

        mask_container["mask"] = None
        mask_container["vertices"] = None
        mask_container["is_saved"] = False

        if polygon_line["line"] is not None:
            polygon_line["line"].remove()
            polygon_line["line"] = None

        if polygon_fill["patch"] is not None:
            polygon_fill["patch"].remove()
            polygon_fill["patch"] = None

        fig.canvas.draw_idle()

        with output:
            output.clear_output()
            print("Selection cleared.")

    save_button.on_click(on_save_clicked)
    clear_button.on_click(on_clear_clicked)

    display(widgets.HBox([save_button, clear_button]))
    display(output)

    plt.show()

    return selector, mask_container, save_button, clear_button, fig
# =============================================================================
# PRT map -> point cloud
# =============================================================================

def zmap_to_3d_points(
    z_map,
    x0,
    y0,
    rsun_pix,
    normal,
    e1,
    e2,
    z_min=None,
    z_max=None,
    include_front=True,
    include_back=True,
    mask=None,
    step=5
):
    """
    Convert a PRT topographical map into a 3D point cloud.

    Parameters
    ----------
    z_map : 2D numpy.ndarray
        Distance-from-POS map in solar radii.
    x0, y0 : float
        Sun-center coordinates in pixels.
    rsun_pix : float
        Solar radius in pixels.
    normal : array-like, shape (3,)
        Unit vector normal to the observer Plane of Sky.
    e1, e2 : array-like, shape (3,)
        Unit vectors spanning the observer Plane of Sky.
    z_min, z_max : float, optional
        Optional limits on the accepted z values.
    include_front, include_back : bool
        If True, include the front/back solution with respect to the POS.
    mask : 2D bool numpy.ndarray, optional
        Optional ROI mask.
    step : int
        Subsampling step.

    Returns
    -------
    points : 2D numpy.ndarray
        3D point cloud with shape (N, 3), in solar radii.
    """

    ny, nx = z_map.shape

    yy, xx = np.indices((ny, nx))

    # Coordinates in the observer Plane of Sky, in solar radii.
    x_pos = (xx - x0) / rsun_pix
    y_pos = (yy - y0) / rsun_pix

    z_vals = z_map.copy()

    # Valid pixels.
    valid = np.isfinite(z_vals)

    if z_min is not None:
        valid &= (z_vals >= z_min)

    if z_max is not None:
        valid &= (z_vals <= z_max)

    if mask is not None:
        valid &= mask

    # Subsampling.
    valid[::step, ::step] &= True
    valid[~valid] = False

    x_pos = x_pos[valid]
    y_pos = y_pos[valid]
    z_vals = z_vals[valid]

    # Position in the POS.
    pos_points = (
        x_pos[:, None] * e1 +
        y_pos[:, None] * e2
    )

    points = []

    # Front solution.
    if include_front:
        pts_front = pos_points + z_vals[:, None] * normal
        points.append(pts_front)

    # Back solution.
    if include_back:
        pts_back = pos_points - z_vals[:, None] * normal
        points.append(pts_back)

    if len(points) == 0:
        raise ValueError("Both include_front and include_back are False")

    points = np.vstack(points)

    return points


def selected_mask_to_pos_coordinates(
    z_map,
    mask,
    x0,
    y0,
    rsun_pix,
    step=5,
    flip_x=False,
    flip_y=False
):
    """
    Convert selected mask pixels to POS coordinates in solar radii.

    Parameters
    ----------
    z_map : 2D numpy.ndarray
        PRT topographical map containing the distance from the POS in R_sun.
    mask : 2D bool numpy.ndarray
        ROI mask. True values identify selected pixels.
    x0, y0 : float
        Sun-center coordinates in pixels.
    rsun_pix : float
        Solar radius in pixels.
    step : int
        Subsampling step.
    flip_x, flip_y : bool
        If True, flip the sign of the corresponding POS coordinate.

    Returns
    -------
    x_pos, y_pos : 1D numpy.ndarray
        POS coordinates in R_sun.
    z_vals : 1D numpy.ndarray
        Distance from the POS in R_sun.
    """

    yy, xx = np.indices(z_map.shape)

    valid = np.isfinite(z_map) & mask

    subsample = np.zeros_like(valid, dtype=bool)
    subsample[::step, ::step] = True
    valid &= subsample

    x_pos = (xx[valid] - x0) / rsun_pix
    y_pos = (yy[valid] - y0) / rsun_pix

    if flip_x:
        x_pos = -x_pos

    if flip_y:
        y_pos = -y_pos

    z_vals = z_map[valid]

    return x_pos, y_pos, z_vals


def pos_to_3d_cloud(
    x_pos,
    y_pos,
    z_vals,
    e1,
    e2,
    normal,
    side="front"
):
    """
    Convert POS coordinates and PRT distances into a 3D point cloud.

    Parameters
    ----------
    x_pos, y_pos : 1D numpy.ndarray
        Coordinates in the observer POS, in R_sun.
    z_vals : 1D numpy.ndarray
        Distance from POS, in R_sun.
    e1, e2 : array-like, shape (3,)
        Unit vectors spanning the observer POS.
    normal : array-like, shape (3,)
        Unit vector normal to the observer POS.
    side : {"front", "back", "both"}
        Select which PRT solution to return.

    Returns
    -------
    points : 2D numpy.ndarray
        3D coordinates in the common heliocentric frame.
    colors : 1D numpy.ndarray
        z values associated with the points, useful for color coding.
    """

    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)

    pos_points = (
        x_pos[:, None] * e1 +
        y_pos[:, None] * e2
    )

    points = []
    colors = []

    if side in ["front", "both"]:
        points.append(pos_points + z_vals[:, None] * normal)
        colors.append(z_vals)

    if side in ["back", "both"]:
        points.append(pos_points - z_vals[:, None] * normal)
        colors.append(z_vals)

    if len(points) == 0:
        raise ValueError("side must be 'front', 'back', or 'both'.")

    points = np.vstack(points)
    colors = np.concatenate(colors)

    return points, colors
# =============================================================================
# Plotting / 3D visualization
# =============================================================================

def draw_sun_3d(ax, radius=1.0, ngrid=80, alpha=0.4, grid=True, color="gold"):
    """
    Draw the Sun as a 3D sphere with optional light grid.
    """

    theta = np.linspace(0, 2 * np.pi, ngrid)
    phi = np.linspace(0, np.pi, ngrid)

    theta, phi = np.meshgrid(theta, phi)

    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)

    ax.plot_surface(
        x, y, z,
        alpha=alpha,
        linewidth=0,
        antialiased=True,
        color=color
    )

    if grid:
        ax.plot_wireframe(
            x, y, z,
            linewidth=0.2,
            alpha=0.2,
            color="k"
        )


def set_3d_axes(ax, lim=2):
    """
    Set symmetric 3D limits and equal aspect ratio.
    """

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)

    ax.set_box_aspect([1, 1, 1])

    ax.set_xlabel("X [Rsun]")
    ax.set_ylabel("Y [Rsun]")
    ax.set_zlabel("Z [Rsun]")


def draw_pos_boundary(
    ax,
    e1,
    e2,
    normal,
    fov_rsun=10.0,
    epsilon=0.02,
    color="k",
    linewidth=2,
    label=None
):
    """
    Draw circular boundary of the POS slightly above the plane.
    """

    ang = np.linspace(0, 2 * np.pi, 300)

    circle = fov_rsun * (
        np.cos(ang)[:, None] * e1 +
        np.sin(ang)[:, None] * e2
    )

    circle = circle + epsilon * normal

    ax.plot(
        circle[:, 0],
        circle[:, 1],
        circle[:, 2],
        linewidth=linewidth,
        color=color,
        label=label
    )


def draw_occulter_3d(
    ax,
    e1,
    e2,
    radius_rsun,
    n_points=200,
    color="black",
    linewidth=1.5,
    alpha=1.0
):
    """
    Draw inner occulter circle in the POS plane.
    """

    theta = np.linspace(0, 2 * np.pi, n_points)

    circle = (
        np.cos(theta)[:, None] * e1 +
        np.sin(theta)[:, None] * e2
    ) * radius_rsun

    ax.plot(
        circle[:, 0],
        circle[:, 1],
        circle[:, 2],
        color=color,
        linewidth=linewidth,
        alpha=alpha
    )


def draw_solar_limb_2d(
    ax,
    x0,
    y0,
    radius_pix,
    color="black",
    linewidth=1.5,
    linestyle="-"
):
    """
    Draw solar limb using explicit center coordinates.
    """

    limb = Circle(
        (x0, y0),
        radius_pix,
        edgecolor=color,
        facecolor="none",
        linewidth=linewidth,
        linestyle=linestyle
    )

    ax.add_patch(limb)

    return limb

def plot_prt_two_panels(
    z_data,
    tb_data,
    z_header,
    tb_header,
    instrument,
    z_min=0.0,
    z_max=10.0,
    n_levels=50,
    tb_vmin=None,
    tb_vmax=None,
    tb_percentiles=(10, 99.5),
    z_cmap="turbo",
    tb_cmap="gray",
    occulter_radius_pix=None,
    solar_radius_pix=None,
    limb_color="black",
    limb_linewidth=1.5,
    figsize=(8.8, 4),
    wspace=0.02,
    display_timestamp=None
):
    """
    Plot tB image and PRT topographical map in two panels.

    Parameters
    ----------
    display_timestamp : str or None
        If None, use the timestamp from the FITS header.
        If a string is provided, use it in the figure title.
    """

    instrument = instrument.lower()

    prepared = prepare_prt_images_for_display(
        z_data=z_data,
        tb_data=tb_data,
        z_header=z_header,
        tb_header=tb_header,
        instrument=instrument
    )

    tb_plot = prepared["tb"]
    z_plot = prepared["z"]

    x0_tb = prepared["x0_tb"]
    y0_tb = prepared["y0_tb"]
    x0_z = prepared["x0_z"]
    y0_z = prepared["y0_z"]

    if occulter_radius_pix is not None:
        tb_plot, _ = mask_inner_occulter_from_center(
            tb_plot,
            x0_tb,
            y0_tb,
            occulter_radius_pix
        )

        z_plot, _ = mask_inner_occulter_from_center(
            z_plot,
            x0_z,
            y0_z,
            occulter_radius_pix
        )

    if tb_vmin is None or tb_vmax is None:
        finite_tb = tb_plot[np.isfinite(tb_plot)]

        if finite_tb.size == 0:
            raise ValueError(
                "tB image has no finite values after masking. "
                "Check occulter_radius_pix or input data."
            )

        pmin, pmax = tb_percentiles
        auto_vmin = np.nanpercentile(finite_tb, pmin)
        auto_vmax = np.nanpercentile(finite_tb, pmax)

        if tb_vmin is None:
            tb_vmin = auto_vmin

        if tb_vmax is None:
            tb_vmax = auto_vmax

    levels = np.linspace(z_min, z_max, n_levels + 1)
    cmap = plt.get_cmap(z_cmap, n_levels)
    norm = BoundaryNorm(levels, cmap.N)

    # Timestamp from header
    date_obs = tb_header.get(
        "DATE-OBS",
        tb_header.get(
            "DATE_OBS",
            z_header.get(
                "DATE-OBS",
                z_header.get("DATE_OBS", "unknown")
            )
        )
    )

    # Optional manual override
    if display_timestamp is not None:
        date_obs = display_timestamp

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.subplots_adjust(wspace=wspace)

    im0 = axes[0].imshow(
        tb_plot,
        origin="lower",
        cmap=tb_cmap,
        vmin=tb_vmin,
        vmax=tb_vmax
    )

    axes[0].set_title("tB")

    plt.colorbar(
        im0,
        ax=axes[0],
        fraction=0.046,
        pad=0.02
    )

    im1 = axes[1].imshow(
        z_plot,
        origin="lower",
        cmap=cmap,
        norm=norm
    )

    axes[1].set_title("|z| map")

    cbar1 = plt.colorbar(
        im1,
        ax=axes[1],
        fraction=0.046,
        pad=0.02
    )

    cbar1.set_label(
        r"Distance from POS [$R_\odot$]",
        fontsize=12
    )

    if solar_radius_pix is not None:
        draw_solar_limb_2d(
            axes[0],
            x0_tb,
            y0_tb,
            solar_radius_pix,
            color=limb_color,
            linewidth=limb_linewidth
        )

        draw_solar_limb_2d(
            axes[1],
            x0_z,
            y0_z,
            solar_radius_pix,
            color=limb_color,
            linewidth=limb_linewidth
        )

    for ax_i in axes:
        ax_i.set_xlabel("X [pix]")
        ax_i.set_ylabel("Y [pix]")

    fig.suptitle(
        f"{instrument.upper()} | {date_obs}",
        fontsize=13
    )

    plt.show()

    return fig, axes

    
def save_rotation_around_z(
    fig,
    ax,
    outdir="frames_z_rotation",
    prefix="zrot",
    elev=20,
    azim_start=0,
    azim_stop=360,
    step=20,
    dpi=200
):
    """
    Save PNG frames rotating the 3D view around the z-axis.
    """

    os.makedirs(outdir, exist_ok=True)

    angles = np.arange(azim_start, azim_stop, step)

    for i, azim in enumerate(angles):
        ax.view_init(elev=elev, azim=azim)

        outfile = os.path.join(
            outdir,
            f"{prefix}_{i:03d}_azim_{azim:03.0f}.png"
        )

        fig.savefig(outfile, dpi=dpi, bbox_inches="tight")

    plt.close(fig)


def save_rotation_around_y(
    fig,
    ax,
    outdir="frames_y_rotation",
    prefix="yrot",
    azim=0,
    elev_start=-80,
    elev_stop=81,
    step=20,
    dpi=200
):
    """
    Save PNG frames changing the elevation angle.
    """

    os.makedirs(outdir, exist_ok=True)

    angles = np.arange(elev_start, elev_stop, step)

    for i, elev in enumerate(angles):
        ax.view_init(elev=elev, azim=azim)

        outfile = os.path.join(
            outdir,
            f"{prefix}_{i:03d}_elev_{elev:+04.0f}.png"
        )

        fig.savefig(outfile, dpi=dpi, bbox_inches="tight")

    plt.close(fig)
# =============================================================================
# GCS utilities
# =============================================================================
def draw_gcs_direction_arrow(
    ax,
    lon_deg,
    lat_deg,
    length=10.0,
    color="black",
    linewidth=2.5,
    label="GCS direction"
):
    """
    Draw the CME propagation direction inferred from the GCS model.
    """

    lon = np.deg2rad(lon_deg)
    lat = np.deg2rad(lat_deg)

    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)

    direction = np.array([x, y, z])

    ax.quiver(
        0,
        0,
        0,
        length * direction[0],
        length * direction[1],
        length * direction[2],
        color=color,
        linewidth=linewidth,
        arrow_length_ratio=0.08,
        label=label
    )

    return direction

def draw_pygcs_mesh_3d(
    ax,
    CMElon,
    CMElat,
    CMEtilt,
    height,
    k,
    ang,
    satpos=None,
    color="red",
    alpha=0.15,
    s=1,
):
    """
    Draw GCS mesh in 3D using pyGCS.

    Parameters
    ----------
    ax : matplotlib 3D axis
        Axis where the GCS mesh is plotted.
    CMElon, CMElat : float
        CME longitude and latitude [deg].
    CMEtilt : float
        Tilt angle [deg].
    height : float
        GCS apex height [Rsun].
    k : float
        Aspect ratio.
    ang : float
        Half-angle [deg].
    satpos : None
        Set to None for a pure 3D heliocentric frame.
    color : str
        Mesh color.
    alpha : float
        Mesh transparency.
    s : float
        Marker size.
    """

    clouds = getGCS(
        CMElon,
        CMElat,
        CMEtilt,
        height,
        k,
        ang,
        satpos,
    )

    if clouds.ndim == 3:
        clouds = clouds[0]

    ax.scatter(
        clouds[:, 0],
        clouds[:, 1],
        clouds[:, 2],
        color=color,
        s=s,
        alpha=alpha,
        label="GCS grid",
    )

    return ax
# =============================================================================
# Point-cloud filtering (added on 21/07/2026)
# =============================================================================
def filter_point_cloud_z(
    x_pos,
    y_pos,
    z_vals,
    confidence_level=0.95,
    z_min_cut=None,
    z_max_cut=None,
    show_summary=True,
    label="Point cloud"
):
    """
    Filter POS coordinates using a central percentile interval of the |z|
    distribution, with optional additional lower and upper cutoffs.

    Parameters
    ----------
    x_pos, y_pos : array-like
        Plane-of-sky coordinates in solar radii.

    z_vals : array-like
        Absolute distances from the plane of the sky, in solar radii.

    confidence_level : float, optional
        Fraction of the central distribution to retain.

        For example, ``confidence_level=0.95`` retains values between the
        2.5th and 97.5th percentiles. Default is 0.95.

    z_min_cut : float or None, optional
        Additional lower cutoff applied after computing the percentile
        interval. Points with ``z_vals < z_min_cut`` are rejected.

    z_max_cut : float or None, optional
        Additional upper cutoff applied after computing the percentile
        interval. Points with ``z_vals > z_max_cut`` are rejected.

    show_summary : bool, optional
        If True, print the filtering results. Default is True.

    label : str, optional
        Label used in the printed summary.

    Returns
    -------
    x_filtered, y_filtered, z_filtered : numpy.ndarray
        Filtered POS coordinates and |z| values.

    valid_mask : numpy.ndarray
        Boolean mask identifying retained points in the original arrays.

    info : dict
        Dictionary containing the percentile limits, applied cutoffs,
        point counts, and retained fraction.

    Notes
    -----
    This function computes a central percentile interval of the observed
    |z| distribution. It should not be interpreted as a confidence interval
    on an estimated population parameter.
    """

    x_pos = np.asarray(x_pos, dtype=float)
    y_pos = np.asarray(y_pos, dtype=float)
    z_vals = np.asarray(z_vals, dtype=float)

    if x_pos.ndim != 1 or y_pos.ndim != 1 or z_vals.ndim != 1:
        raise ValueError(
            "x_pos, y_pos, and z_vals must be one-dimensional arrays."
        )

    if not (len(x_pos) == len(y_pos) == len(z_vals)):
        raise ValueError(
            "x_pos, y_pos, and z_vals must have the same length."
        )

    if not 0.0 < confidence_level <= 1.0:
        raise ValueError(
            "confidence_level must be greater than 0 and less than or "
            "equal to 1."
        )

    if z_min_cut is not None and z_max_cut is not None:
        if z_min_cut > z_max_cut:
            raise ValueError(
                "z_min_cut cannot be greater than z_max_cut."
            )

    finite_mask = (
        np.isfinite(x_pos)
        & np.isfinite(y_pos)
        & np.isfinite(z_vals)
    )

    if not np.any(finite_mask):
        raise ValueError(
            "No finite points are available for filtering."
        )

    # Compute the central percentile interval using finite |z| values.
    alpha = 1.0 - confidence_level
    lower_percentile = 100.0 * alpha / 2.0
    upper_percentile = 100.0 * (1.0 - alpha / 2.0)

    z_low, z_high = np.nanpercentile(
        z_vals[finite_mask],
        [lower_percentile, upper_percentile]
    )

    valid_mask = (
        finite_mask
        & (z_vals >= z_low)
        & (z_vals <= z_high)
    )

    if z_min_cut is not None:
        valid_mask &= z_vals >= z_min_cut

    if z_max_cut is not None:
        valid_mask &= z_vals <= z_max_cut

    x_filtered = x_pos[valid_mask]
    y_filtered = y_pos[valid_mask]
    z_filtered = z_vals[valid_mask]

    n_original = len(z_vals)
    n_finite = int(np.count_nonzero(finite_mask))
    n_retained = int(np.count_nonzero(valid_mask))
    n_rejected = n_original - n_retained

    retained_fraction = (
        n_retained / n_original
        if n_original > 0
        else np.nan
    )

    info = {
        "confidence_level": float(confidence_level),
        "lower_percentile": float(lower_percentile),
        "upper_percentile": float(upper_percentile),
        "z_low": float(z_low),
        "z_high": float(z_high),
        "z_min_cut": (
            None if z_min_cut is None else float(z_min_cut)
        ),
        "z_max_cut": (
            None if z_max_cut is None else float(z_max_cut)
        ),
        "n_original": int(n_original),
        "n_finite": int(n_finite),
        "n_retained": int(n_retained),
        "n_rejected": int(n_rejected),
        "retained_fraction": float(retained_fraction),
    }

    if show_summary:
        confidence_percent = 100.0 * confidence_level

        print(
            f"{label} — central {confidence_percent:.1f}% interval on |z|: "
            f"[{z_low:.3f}, {z_high:.3f}] R_sun"
        )

        if z_min_cut is not None:
            print(
                f"Additional low-|z| cutoff : "
                f"|z| >= {z_min_cut:.3f} R_sun"
            )

        if z_max_cut is not None:
            print(
                f"Additional high-|z| cutoff: "
                f"|z| <= {z_max_cut:.3f} R_sun"
            )

        print(f"Original points            : {n_original}")
        print(f"Finite points              : {n_finite}")
        print(f"Retained points            : {n_retained}")
        print(f"Rejected points            : {n_rejected}")
        print(
            f"Retained fraction          : "
            f"{100.0 * retained_fraction:.2f}%"
        )

    return (
        x_filtered,
        y_filtered,
        z_filtered,
        valid_mask,
        info,
    )
def plot_z_filtering_diagnostics(
    x_pos,
    y_pos,
    z_vals,
    x_filtered,
    y_filtered,
    z_filtered,
    filter_info,
    z_max_cut=None,
    z_min_cut=None,
    instrument_label="Point cloud",
    timestamp=None,
    bins=40,
    cmap="turbo",
    vmin=None,
    vmax=None,
    point_size=12,
    figsize=(13, 4.8),
):
    """
    Plot diagnostics for |z|-based point-cloud filtering.

    The figure contains:
    1. the original |z| distribution;
    2. the original POS projection;
    3. the filtered POS projection.

    Parameters
    ----------
    x_pos, y_pos, z_vals : array-like
        Original plane-of-sky coordinates and |z| values.

    x_filtered, y_filtered, z_filtered : array-like
        Filtered plane-of-sky coordinates and |z| values.

    filter_info : dict
        Dictionary returned by ``filter_point_cloud_by_z_distribution``.

    z_max_cut, z_min_cut : float or None, optional
        Additional physical cutoffs used during filtering.

    instrument_label : str, optional
        Instrument name displayed in the figure title.

    timestamp : str or None, optional
        Timestamp displayed in the figure title.

    bins : int, optional
        Number of histogram bins.

    cmap : str, optional
        Colormap used for the POS projections.

    vmin, vmax : float or None, optional
        Color scale limits. If omitted, they are inferred from the original
        finite |z| values.

    point_size : float, optional
        Scatter-point size.

    figsize : tuple, optional
        Figure size.

    Returns
    -------
    fig, axes
        Matplotlib figure and axes.
    """

    x_pos = np.asarray(x_pos, dtype=float)
    y_pos = np.asarray(y_pos, dtype=float)
    z_vals = np.asarray(z_vals, dtype=float)

    x_filtered = np.asarray(x_filtered, dtype=float)
    y_filtered = np.asarray(y_filtered, dtype=float)
    z_filtered = np.asarray(z_filtered, dtype=float)

    finite_z = z_vals[np.isfinite(z_vals)]

    if finite_z.size == 0:
        raise ValueError("z_vals does not contain finite values.")

    z_low = filter_info["z_low"]
    z_high = filter_info["z_high"]
    confidence_level = filter_info["confidence_level"]

    if vmin is None:
        vmin = float(np.nanmin(finite_z))

    if vmax is None:
        vmax = float(np.nanmax(finite_z))

    fig, axes = plt.subplots(
        1,
        3,
        figsize=figsize,
        constrained_layout=True,
    )

    title = instrument_label

    if timestamp is not None:
        title += f" — {timestamp}"

    title += (
        f"\nCentral {100.0 * confidence_level:.1f}% "
        r"interval of the $|z|$ distribution"
    )

    if z_min_cut is not None or z_max_cut is not None:
        title += " and additional physical cutoff"

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    # ---------------------------------------------------------------------
    # Histogram
    # ---------------------------------------------------------------------

    counts, bin_edges, patches = axes[0].hist(
        finite_z,
        bins=bins,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.3,
        label=r"Original $|z|$ distribution",
    )

    axes[0].axvline(
        z_low,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"{100.0 * confidence_level:.1f}% interval",
    )

    axes[0].axvline(
        z_high,
        color="black",
        linestyle="--",
        linewidth=1.2,
    )

    if z_min_cut is not None:
        for left, right, patch in zip(
            bin_edges[:-1],
            bin_edges[1:],
            patches,
        ):
            if right <= z_min_cut:
                patch.set_alpha(0.85)

        axes[0].axvline(
            z_min_cut,
            linewidth=2.5,
            label=rf"Cutoff: $|z|\geq {z_min_cut:.2f}\,R_\odot$",
        )

    if z_max_cut is not None:
        for left, right, patch in zip(
            bin_edges[:-1],
            bin_edges[1:],
            patches,
        ):
            if left >= z_max_cut:
                patch.set_facecolor("crimson")
                patch.set_alpha(0.85)

        axes[0].axvline(
            z_max_cut,
            color="crimson",
            linewidth=2.5,
            label=rf"Cutoff: $|z|\leq {z_max_cut:.2f}\,R_\odot$",
    )

    # ---------------------------------------------------------------------
    # Original POS cloud
    # ---------------------------------------------------------------------

    scatter_original = axes[1].scatter(
        x_pos,
        y_pos,
        c=z_vals,
        s=point_size,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolors="none",
    )

    axes[1].axhline(0, color="k", linewidth=0.7)
    axes[1].axvline(0, color="k", linewidth=0.7)
    axes[1].set_aspect("equal")
    axes[1].set_xlabel(r"POS x [$R_\odot$]")
    axes[1].set_ylabel(r"POS y [$R_\odot$]")
    axes[1].set_title("Original selected cloud")

    # ---------------------------------------------------------------------
    # Filtered POS cloud
    # ---------------------------------------------------------------------

    scatter_filtered = axes[2].scatter(
        x_filtered,
        y_filtered,
        c=z_filtered,
        s=point_size,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolors="none",
    )

    axes[2].axhline(0, color="k", linewidth=0.7)
    axes[2].axvline(0, color="k", linewidth=0.7)
    axes[2].set_aspect("equal")
    axes[2].set_xlabel(r"POS x [$R_\odot$]")
    axes[2].set_ylabel(r"POS y [$R_\odot$]")
    axes[2].set_title("Filtered cloud")

    # Use the same limits in both POS panels.
    x_all = np.concatenate((x_pos, x_filtered))
    y_all = np.concatenate((y_pos, y_filtered))

    finite_xy = np.isfinite(x_all) & np.isfinite(y_all)

    if np.any(finite_xy):
        x_min = np.nanmin(x_all[finite_xy])
        x_max = np.nanmax(x_all[finite_xy])
        y_min = np.nanmin(y_all[finite_xy])
        y_max = np.nanmax(y_all[finite_xy])

        x_range = x_max - x_min
        y_range = y_max - y_min

        margin_fraction = 0.08

        x_margin = margin_fraction * x_range
        y_margin = margin_fraction * y_range

        x_limits = (
            x_min - x_margin,
            x_max + x_margin,
        )

        y_limits = (
            y_min - y_margin,
            y_max + y_margin,
        )

        axes[1].set_xlim(x_limits)
        axes[2].set_xlim(x_limits)

        axes[1].set_ylim(y_limits)
        axes[2].set_ylim(y_limits)

    cbar = fig.colorbar(
        scatter_filtered,
        ax=[axes[1], axes[2]],
        fraction=0.03,
        pad=0.03,
        shrink=0.70,
    )

    cbar.set_label(r"Distance from POS [$R_\odot$]")

    return fig, axes
def plot_3d_cloud_filtering_comparison(
    points,
    z_vals,
    points_filtered,
    z_filtered,
    instrument_label="Point cloud",
    timestamp=None,
    confidence_level=0.95,
    cutoff_label=None,
    cmap="turbo",
    vmin=None,
    vmax=None,
    point_size=4,
    alpha=0.7,
    xlim=None,
    ylim=None,
    zlim=None,
    elev=20,
    azim=-60,
    figsize=(12, 7),
):
    """
    Compare a 3D point cloud before and after |z|-distribution filtering.

    Parameters
    ----------
    points, points_filtered : array-like, shape (N, 3)
        Original and filtered 3D point clouds.

    z_vals, z_filtered : array-like
        |z| values associated with the original and filtered clouds.

    instrument_label : str, optional
        Instrument name displayed in the title.

    timestamp : str or None, optional
        Timestamp displayed in the title.

    confidence_level : float, optional
        Central fraction of the |z| distribution retained.

    cutoff_label : str or None, optional
        Description of an additional physical cutoff.

    cmap : str, optional
        Colormap used for the point clouds.

    vmin, vmax : float or None, optional
        Shared color limits.

    point_size : float, optional
        Scatter-point size.

    alpha : float, optional
        Scatter transparency.

    xlim, ylim, zlim : tuple or None, optional
        Shared axis limits.

    elev, azim : float, optional
        Shared 3D viewing angles.

    figsize : tuple, optional
        Figure size.

    Returns
    -------
    fig, axes
        Matplotlib figure and the two 3D axes.
    """

    points = np.asarray(points, dtype=float)
    points_filtered = np.asarray(points_filtered, dtype=float)

    z_vals = np.asarray(z_vals, dtype=float)
    z_filtered = np.asarray(z_filtered, dtype=float)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3).")

    if points_filtered.ndim != 2 or points_filtered.shape[1] != 3:
        raise ValueError("points_filtered must have shape (N, 3).")

    if len(points) != len(z_vals):
        raise ValueError(
            "points and z_vals must contain the same number of entries."
        )

    if len(points_filtered) != len(z_filtered):
        raise ValueError(
            "points_filtered and z_filtered must contain the same "
            "number of entries."
        )

    finite_z = z_vals[np.isfinite(z_vals)]

    if finite_z.size == 0:
        raise ValueError("z_vals does not contain finite values.")

    if vmin is None:
        vmin = float(np.nanmin(finite_z))

    if vmax is None:
        vmax = float(np.nanmax(finite_z))

    fig = plt.figure(figsize=figsize)

    ax_original = fig.add_subplot(121, projection="3d")
    ax_filtered = fig.add_subplot(122, projection="3d")

    scatter_original = ax_original.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=z_vals,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=point_size,
        alpha=alpha,
    )

    ax_original.set_title("Original 3D point cloud")

    scatter_filtered = ax_filtered.scatter(
        points_filtered[:, 0],
        points_filtered[:, 1],
        points_filtered[:, 2],
        c=z_filtered,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=point_size,
        alpha=alpha,
    )

    filtered_title = (
        "Filtered 3D point cloud\n"
        f"central {100.0 * confidence_level:.1f}% of "
        r"$|z|$"
    )

    if cutoff_label is not None:
        filtered_title += f" + {cutoff_label}"

    ax_filtered.set_title(filtered_title)

    for ax in (ax_original, ax_filtered):
        ax.set_xlabel(r"X [$R_\odot$]")
        ax.set_ylabel(r"Y [$R_\odot$]")
        ax.set_zlabel(r"Z [$R_\odot$]")

        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=elev, azim=azim)

        if xlim is not None:
            ax.set_xlim(xlim)

        if ylim is not None:
            ax.set_ylim(ylim)

        if zlim is not None:
            ax.set_zlim(zlim)

    title = instrument_label

    if timestamp is not None:
        title += f" — {timestamp}"

    title += "\n3D point cloud before and after filtering"

    fig.suptitle(
        title,
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    cbar = fig.colorbar(
        scatter_filtered,
        ax=[ax_original, ax_filtered],
        fraction=0.035,
        pad=0.08,
        shrink=0.75,
    )

    cbar.set_label(r"Distance from POS [$R_\odot$]")

    return fig, (ax_original, ax_filtered)
'''
def save_point_cloud_npz(
    output_dir,
    filename,
    points,
    x_pos,
    y_pos,
    z_vals,
    colors=None,
    mask=None,
    valid_mask=None,
    filter_info=None,
    metadata=None,
    overwrite=True,
):
    """
    Save a PRICM3 point cloud and associated data to a compressed NPZ file.

    The file is saved inside a ``point_clouds`` subdirectory, which is
    created automatically within the specified output directory.

    Parameters
    ----------
    output_dir : str or pathlib.Path
        Base output directory. A ``point_clouds`` subdirectory is created
        automatically if it does not already exist.

    filename : str or pathlib.Path
        Name of the output file. The ``.npz`` extension is added
        automatically when omitted.

    points : array-like, shape (N, 3)
        Three-dimensional coordinates of the filtered point cloud.

    x_pos, y_pos, z_vals : array-like, shape (N,)
        Plane-of-sky coordinates and LOS distances associated with the
        saved point cloud.

    colors : array-like, optional
        Color values associated with the saved points. Its first dimension
        must match the number of points.

    mask : array-like, optional
        Original two-dimensional ROI mask.

    valid_mask : array-like of bool, optional
        Boolean mask identifying the retained points in the original,
        unfiltered coordinate arrays. Its length may therefore differ from
        the number of points in the saved filtered cloud.

    filter_info : dict, optional
        Filtering information returned by
        ``filter_point_cloud_by_z_distribution``.

    metadata : dict, optional
        Additional metadata, such as instrument, timestamp, reconstruction
        side, and confidence level. PRICM3 version, author, license, and
        creation time are added automatically.

    overwrite : bool, default=True
        If False, raise a FileExistsError when the destination file already
        exists.

    Returns
    -------
    pathlib.Path
        Complete path of the saved NPZ file.
    """

    # ------------------------------------------------------------------
    # Prepare output path
    # ------------------------------------------------------------------

    output_dir = Path(output_dir)
    point_cloud_dir = output_dir / "point_clouds"
    point_cloud_dir.mkdir(parents=True, exist_ok=True)

    filename = Path(filename)

    if filename.suffix == "":
        filename = filename.with_suffix(".npz")
    elif filename.suffix.lower() != ".npz":
        raise ValueError(
            "filename must have no extension or use the '.npz' extension."
        )

    output_file = point_cloud_dir / filename.name

    if output_file.exists() and not overwrite:
        raise FileExistsError(
            f"The output file already exists:\n{output_file}"
        )

    # ------------------------------------------------------------------
    # Convert required inputs to NumPy arrays
    # ------------------------------------------------------------------

    points = np.asarray(points)
    x_pos = np.asarray(x_pos)
    y_pos = np.asarray(y_pos)
    z_vals = np.asarray(z_vals)

    # ------------------------------------------------------------------
    # Validate required arrays
    # ------------------------------------------------------------------

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            "points must be a two-dimensional array with shape (N, 3)."
        )

    if x_pos.ndim != 1:
        raise ValueError("x_pos must be a one-dimensional array.")

    if y_pos.ndim != 1:
        raise ValueError("y_pos must be a one-dimensional array.")

    if z_vals.ndim != 1:
        raise ValueError("z_vals must be a one-dimensional array.")

    n_points = len(points)

    if not (
        len(x_pos) == n_points
        and len(y_pos) == n_points
        and len(z_vals) == n_points
    ):
        raise ValueError(
            "points, x_pos, y_pos, and z_vals must contain the same "
            "number of points."
        )

    # ------------------------------------------------------------------
    # Prepare data dictionary
    # ------------------------------------------------------------------

    save_data = {
        "points": points,
        "x_pos": x_pos,
        "y_pos": y_pos,
        "z_vals": z_vals,
    }

    # ------------------------------------------------------------------
    # Add optional arrays
    # ------------------------------------------------------------------

    if colors is not None:
        colors = np.asarray(colors)

        if colors.ndim == 0 or colors.shape[0] != n_points:
            raise ValueError(
                "The first dimension of colors must match the number "
                "of saved points."
            )

        save_data["colors"] = colors

    if mask is not None:
        save_data["roi_mask"] = np.asarray(mask)

    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)

        if valid_mask.ndim != 1:
            raise ValueError(
                "valid_mask must be a one-dimensional boolean array."
            )

        save_data["valid_mask"] = valid_mask

    if filter_info is not None:
        if not isinstance(filter_info, dict):
            raise TypeError("filter_info must be a dictionary or None.")

        save_data["filter_info"] = np.asarray(
            filter_info.copy(),
            dtype=object,
        )

    # ------------------------------------------------------------------
    # Add user-defined and automatic metadata
    # ------------------------------------------------------------------

    if metadata is None:
        metadata_to_save = {}
    elif isinstance(metadata, dict):
        metadata_to_save = metadata.copy()
    else:
        raise TypeError("metadata must be a dictionary or None.")

    metadata_to_save["pricm3_version"] = __version__
    metadata_to_save["author"] = __author__
    metadata_to_save["license"] = __license__
    metadata_to_save["creation_date_utc"] = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    save_data["metadata"] = np.asarray(
        metadata_to_save,
        dtype=object,
    )

    # ------------------------------------------------------------------
    # Save compressed NPZ file
    # ------------------------------------------------------------------

    np.savez_compressed(
        output_file,
        **save_data,
    )

    return output_file
'''
def save_point_cloud_npz(
    filename,
    points,
    x_pos,
    y_pos,
    z_vals,
    colors=None,
    mask=None,
    valid_mask=None,
    filter_info=None,
    metadata=None,
    overwrite=True,
):
    """
    Save a PRICM3 point cloud and associated data to a compressed NPZ file.

    The file is automatically saved inside the ``point_clouds`` directory
    located next to the PRICM3 backend module.

    Parameters
    ----------
    filename : str or pathlib.Path
        Name of the output file. The ``.npz`` extension is added
        automatically when omitted.

    points : array-like, shape (N, 3)
        Three-dimensional coordinates of the filtered point cloud.

    x_pos, y_pos, z_vals : array-like, shape (N,)
        Plane-of-sky coordinates and LOS distances associated with the
        saved point cloud.

    colors : array-like, optional
        Color values associated with the saved points.

    mask : array-like, optional
        Original ROI mask.

    valid_mask : array-like of bool, optional
        Boolean mask identifying the retained points in the original
        point cloud.

    filter_info : dict, optional
        Dictionary returned by
        ``filter_point_cloud_by_z_distribution``.

    metadata : dict, optional
        Additional metadata (instrument, timestamp, etc.).
        PRICM3 version, author, license and creation time are added
        automatically.

    overwrite : bool, default=True
        If False, raise an exception when the file already exists.

    Returns
    -------
    pathlib.Path
        Path of the saved file.
    """

    # ------------------------------------------------------------------
    # Prepare output file and directory
    # ------------------------------------------------------------------

    output_file = Path(filename).expanduser()

    if output_file.suffix == "":
        output_file = output_file.with_suffix(".npz")
    elif output_file.suffix.lower() != ".npz":
        raise ValueError(
            "filename must have no extension or use '.npz'."
        )

    # Create the destination directory if necessary
    output_file.parent.mkdir(parents=True, exist_ok=True)


    if output_file.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists:\n{output_file}"
        )

    # ------------------------------------------------------------------
    # Convert to NumPy arrays
    # ------------------------------------------------------------------

    points = np.asarray(points)
    x_pos = np.asarray(x_pos)
    y_pos = np.asarray(y_pos)
    z_vals = np.asarray(z_vals)

    # ------------------------------------------------------------------
    # Validate inputs
    # ------------------------------------------------------------------

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            "points must have shape (N, 3)."
        )

    if not (
        len(points)
        == len(x_pos)
        == len(y_pos)
        == len(z_vals)
    ):
        raise ValueError(
            "points, x_pos, y_pos and z_vals must have the same length."
        )

    save_data = {
        "points": points,
        "x_pos": x_pos,
        "y_pos": y_pos,
        "z_vals": z_vals,
    }

    # ------------------------------------------------------------------
    # Optional arrays
    # ------------------------------------------------------------------

    if colors is not None:
        colors = np.asarray(colors)

        if colors.shape[0] != len(points):
            raise ValueError(
                "colors must contain one value per point."
            )

        save_data["colors"] = colors

    if mask is not None:
        save_data["roi_mask"] = np.asarray(mask)

    if valid_mask is not None:
        save_data["valid_mask"] = np.asarray(
            valid_mask,
            dtype=bool,
        )

    if filter_info is not None:
        save_data["filter_info"] = np.asarray(
            filter_info.copy(),
            dtype=object,
        )

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    if metadata is None:
        metadata = {}
    else:
        metadata = metadata.copy()

    metadata["pricm3_version"] = __version__
    metadata["author"] = __author__
    metadata["license"] = __license__
    metadata["creation_date_utc"] = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    save_data["metadata"] = np.asarray(
        metadata,
        dtype=object,
    )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    np.savez_compressed(
        output_file,
        **save_data,
    )

    return output_file

def save_point_cloud_jhv_json(
    filename,
    points,
    instrument,
    time,
    header=None,
    values=None,
    value_name=None,
    value_unit=None,
    name=None,
    frame="HEEQ",
    units="Rsun",
    overwrite=True,
):
    """
    Save a PRICM3 point cloud as a JSON file compatible with the
    JHelioviewer point-cloud layer.

    Parameters
    ----------
    filename : str or pathlib.Path
        Output filename. The '.json' extension is added automatically.

    points : array-like, shape (N, 3)
        Point-cloud Cartesian coordinates.

    instrument : str
        Source instrument, e.g. 'Metis', 'COR2-A', or 'LASCO C2'.

    time : str
        Observation time in UTC ISO-8601 format, e.g.
        '2021-10-28T16:08:00'.

    header : astropy.io.fits.Header or mapping, optional
        FITS header from which observer provenance is extracted.
        Only HGLN_OBS, HGLT_OBS, and DSUN_OBS are exported.

    values : array-like, optional
        One scalar value associated with each point.

    value_name : str, optional
        Name of the scalar quantity.

    value_unit : str, optional
        Unit of the scalar quantity.

    name : str, optional
        Human-readable cloud name shown in JHelioviewer.

    frame : str, default="HEEQ"
        Coordinate frame of the point cloud.

    units : str, default="Rsun"
        Units of the Cartesian coordinates.

    overwrite : bool, default=True
        If False, raise FileExistsError when the destination exists.

    Returns
    -------
    pathlib.Path
        Path of the saved JSON file.
    """

    # ------------------------------------------------------------------
    # Output file and directory
    # ------------------------------------------------------------------

    output_file = Path(filename).expanduser()

    if output_file.suffix == "":
        output_file = output_file.with_suffix(".json")
    elif output_file.suffix.lower() != ".json":
        raise ValueError(
            "filename must have no extension or use '.json'."
        )

    # Create the destination directory if necessary
    output_file.parent.mkdir(parents=True, exist_ok=True)


    # ------------------------------------------------------------------
    # Validate point cloud
    # ------------------------------------------------------------------

    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            "points must be a two-dimensional array with shape (N, 3)."
        )

    finite_mask = np.isfinite(points).all(axis=1)

    if not np.all(finite_mask):
        raise ValueError(
            "points contains NaN or infinite coordinates."
        )

    if len(points) == 0:
        raise ValueError("The point cloud is empty.")

    # ------------------------------------------------------------------
    # Required JHV fields
    # ------------------------------------------------------------------

    cloud_data = {
        "instrument": str(instrument),
        "time": str(time),
        "frame": str(frame),
        "units": str(units),
    }

    if name is not None:
        cloud_data["name"] = str(name)

    cloud_data["points"] = points.tolist()

    # ------------------------------------------------------------------
    # Optional scalar values
    # ------------------------------------------------------------------

    if values is not None:

        values = np.asarray(values, dtype=float)

        if values.ndim != 1:
            raise ValueError(
                "values must be a one-dimensional array."
            )

        if len(values) != len(points):
            raise ValueError(
                "values must contain exactly one value per point."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "values contains NaN or infinite values."
            )

        cloud_data["values"] = values.tolist()

        if value_name is not None:
            cloud_data["value_name"] = str(value_name)

        if value_unit is not None:
            cloud_data["value_unit"] = str(value_unit)

    # ------------------------------------------------------------------
    # Optional observer provenance
    # ------------------------------------------------------------------

    if header is not None:

        observer = {}

        hglon = header.get("HGLN_OBS")
        hglat = header.get("HGLT_OBS")
        dsun = header.get("DSUN_OBS")

        if hglon is not None:
            observer["HGLN_OBS_deg"] = float(hglon)

        if hglat is not None:
            observer["HGLT_OBS_deg"] = float(hglat)

        if dsun is not None:
            observer["DSUN_OBS_m"] = float(dsun)

        if observer:
            cloud_data["observer"] = observer

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            cloud_data,
            f,
            indent=2,
            allow_nan=False,
        )

    return output_file

# =============================================================================
# Uncertainty assessment (added on 21/07/2026)
# =============================================================================
def clean_points(points_xyz):
    """
    Remove NaN/inf rows from a 3D point cloud.
    """
    points_xyz = np.asarray(points_xyz, dtype=float)

    mask = np.isfinite(points_xyz).all(axis=1)
    return points_xyz[mask]


def unit_vector_from_lonlat(lon_deg, lat_deg):
    """
    Convert Stonyhurst-like longitude/latitude into a 3D unit vector.
    Angles in degrees.
    """

    lon = np.deg2rad(lon_deg)
    lat = np.deg2rad(lat_deg)

    return np.array([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat)
    ])

def lonlat_from_vector(vec):
    """
    Convert a 3D vector into longitude and latitude in degrees.
    """

    vec = np.asarray(vec, dtype=float)
    x, y, z = vec

    r = np.linalg.norm(vec)

    lon = np.rad2deg(np.arctan2(y, x))
    lat = np.rad2deg(np.arcsin(z / r))

    return lon, lat

def centroid_direction_metrics(
    points_xyz,
    gcs_lon,
    gcs_lat,
    centroid_method="median",
):
    """
    Compare the direction of a 3D point-cloud centroid with the GCS
    propagation direction.

    Parameters
    ----------
    points_xyz : array-like, shape (N, 3)
        Point-cloud Cartesian coordinates in the common heliocentric
        reference frame, expressed in solar radii.

    gcs_lon : float
        Stonyhurst longitude of the GCS propagation direction, in degrees.

    gcs_lat : float
        Stonyhurst latitude of the GCS propagation direction, in degrees.

    centroid_method : {"median", "mean"}, optional
        Method used to estimate the point-cloud centroid.
        The default is ``"median"``, which is more robust against outliers.

    Returns
    -------
    metrics : dict
        Dictionary containing the centroid Cartesian coordinates, radial
        distance, Stonyhurst longitude and latitude, angular differences
        from the GCS direction, perpendicular distance from the GCS axis,
        projected distance along the GCS axis, and number of valid points.
    """

    points_xyz = clean_points(points_xyz)

    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError(
            "`points_xyz` must be a two-dimensional array with shape (N, 3)."
        )

    if len(points_xyz) == 0:
        raise ValueError("The point cloud contains no valid finite points.")

    centroid_method = centroid_method.lower()

    if centroid_method == "median":
        centroid = np.nanmedian(points_xyz, axis=0)
    elif centroid_method == "mean":
        centroid = np.nanmean(points_xyz, axis=0)
    else:
        raise ValueError(
            "`centroid_method` must be either 'median' or 'mean'."
        )

    centroid_norm = np.linalg.norm(centroid)

    if not np.isfinite(centroid_norm) or centroid_norm == 0:
        raise ValueError(
            "The centroid has zero or non-finite radial distance."
        )

    centroid_unit = centroid / centroid_norm

    gcs_unit = unit_vector_from_lonlat(
        lon_deg=gcs_lon,
        lat_deg=gcs_lat,
    )

    cosang = np.clip(
        np.dot(centroid_unit, gcs_unit),
        -1.0,
        1.0,
    )

    angular_offset_deg = np.rad2deg(
        np.arccos(cosang)
    )

    centroid_lon, centroid_lat = lonlat_from_vector(
        centroid
    )

    delta_lon = centroid_lon - gcs_lon
    delta_lon = (delta_lon + 180.0) % 360.0 - 180.0

    delta_lat = centroid_lat - gcs_lat

    projection_length = np.dot(
        centroid,
        gcs_unit,
    )

    projected_point = projection_length * gcs_unit

    d_perp = np.linalg.norm(
        centroid - projected_point
    )

    return {
        "centroid_x": float(centroid[0]),
        "centroid_y": float(centroid[1]),
        "centroid_z": float(centroid[2]),
        "centroid_r": float(centroid_norm),
        "centroid_lon_deg": float(centroid_lon),
        "centroid_lat_deg": float(centroid_lat),
        "gcs_lon_deg": float(gcs_lon),
        "gcs_lat_deg": float(gcs_lat),
        "delta_lon_deg": float(delta_lon),
        "delta_lat_deg": float(delta_lat),
        "angular_offset_deg": float(angular_offset_deg),
        "d_perp_Rsun": float(d_perp),
        "projection_length_Rsun": float(projection_length),
        "n_points": int(len(points_xyz)),
        "centroid_method": centroid_method,
    }

def plot_centroid_lonlat_offsets(
    df_centroids,
    gcs_lon=106.0,
    gcs_lat=25.0,
    lon_error=22.0,
    lat_error=4.0,
    figsize=(6, 5)
):
    """
    Plot centroid longitude/latitude compared to GCS direction.
    """

    fig, ax = plt.subplots(figsize=figsize)

    # GCS uncertainty box
    ax.fill_between(
        [gcs_lon - lon_error, gcs_lon + lon_error],
        gcs_lat - lat_error,
        gcs_lat + lat_error,
        alpha=0.15,
        label="GCS uncertainty box"
    )

    # GCS direction
    ax.scatter(
        gcs_lon,
        gcs_lat,
        marker="*",
        s=180,
        label="GCS direction"
    )

    # Centroids
    for _, row in df_centroids.iterrows():
        ax.scatter(
            row["centroid_lon_deg"],
            row["centroid_lat_deg"],
            s=80,
            label=(
                f'{row["cloud"]}: '
                f'Δlon={row["delta_lon_deg"]:.1f}°, '
                f'Δlat={row["delta_lat_deg"]:.1f}°'
            )
        )

        ax.plot(
            [gcs_lon, row["centroid_lon_deg"]],
            [gcs_lat, row["centroid_lat_deg"]],
            linestyle="--",
            linewidth=1
        )

    ax.set_xlabel("Longitude [deg]")
    ax.set_ylabel("Latitude [deg]")
    ax.set_title("Centroid directions vs GCS propagation direction")

    ax.axhline(gcs_lat, linewidth=0.8)
    ax.axvline(gcs_lon, linewidth=0.8)

    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=8)

    plt.tight_layout()
    return fig, ax

def get_pygcs_cloud(
    CMElon,
    CMElat,
    CMEtilt,
    height,
    k,
    ang,
    satpos=None,
    nleg=5,
    ncirc=20,
    ncross=30
):
    """
    Generate GCS shell point cloud without plotting.
    """

    clouds = getGCS(
        CMElon,
        CMElat,
        CMEtilt,
        height,
        k,
        ang,
        satpos,
        nleg=nleg,
        ncirc=ncirc,
        ncross=ncross
    )

    if clouds.ndim == 3:
        clouds = clouds[0]

    return clean_points(clouds)

def build_gcs_volume_mask_func(
    CMElon,
    CMElat,
    CMEtilt,
    height,
    k,
    ang,
    satpos=None,
    nleg=5,
    ncirc=20,
    ncross=60
):
    """
    Build a GCS volume mask using the convex hull of the GCS shell.

    A point is classified as inside if it lies inside the convex envelope
    of the pyGCS shell.
    """

    gcs_cloud = get_pygcs_cloud(
        CMElon=CMElon,
        CMElat=CMElat,
        CMEtilt=CMEtilt,
        height=height,
        k=k,
        ang=ang,
        satpos=satpos,
        nleg=nleg,
        ncirc=ncirc,
        ncross=ncross
    )

    hull = Delaunay(gcs_cloud)

    def gcs_volume_mask(points_xyz):
        points_xyz = clean_points(points_xyz)
        inside_mask = hull.find_simplex(points_xyz) >= 0
        return inside_mask

    return gcs_volume_mask, gcs_cloud

def gcs_inside_outside_metrics(points_xyz, gcs_volume_mask_func, cloud_name="cloud"):
    """
    Compute how many points are inside/outside the GCS convex volume.
    """

    points_xyz = clean_points(points_xyz)

    inside_mask = gcs_volume_mask_func(points_xyz)

    n_total = len(points_xyz)
    n_inside = int(np.sum(inside_mask))
    n_outside = int(n_total - n_inside)

    f_inside = n_inside / n_total if n_total > 0 else np.nan
    f_outside = n_outside / n_total if n_total > 0 else np.nan

    return {
        "cloud": cloud_name,
        "n_total": n_total,
        "n_inside": n_inside,
        "n_outside": n_outside,
        "fraction_inside": f_inside,
        "fraction_outside": f_outside
    }

def perturb_cloud_z(points_xyz, dz_rel):
    """
    Perturb only the z coordinate of a point cloud.

    dz_rel = -0.03, 0.0, +0.03
    """
    points_xyz = clean_points(points_xyz)
    points_new = points_xyz.copy()
    points_new[:, 2] = points_new[:, 2] * (1.0 + dz_rel)
    return points_new

def run_inside_test_height_and_z(
    points_metis,
    points_cor2,
    gcs_params,
    height_scale_values=[1.0, 1.05],
    z_scale_values=[0.97, 1.0, 1.03],
    nleg=5,
    ncirc=20,
    ncross=60
):
    """
    Test inside/outside fraction varying:
    - GCS height
    - PRT z coordinate
    """

    rows = []

    for hscale in height_scale_values:

        gcs_volume_mask_func, gcs_cloud = build_gcs_volume_mask_func(
            CMElon=gcs_params["CMElon"],
            CMElat=gcs_params["CMElat"],
            CMEtilt=gcs_params["CMEtilt"],
            height=gcs_params["height"] * hscale,
            k=gcs_params["k"],
            ang=gcs_params["ang"],
            satpos=None,
            nleg=nleg,
            ncirc=ncirc,
            ncross=ncross
        )

        for zscale in z_scale_values:

            metis_pert = perturb_cloud_z(points_metis, zscale - 1.0)
            cor2_pert = perturb_cloud_z(points_cor2, zscale - 1.0)

            for cloud_name, points_pert in [
                ("Metis", metis_pert),
                ("COR2-A", cor2_pert)
            ]:

                result = gcs_inside_outside_metrics(
                    points_pert,
                    gcs_volume_mask_func,
                    cloud_name=cloud_name
                )

                result["gcs_height_scale"] = hscale
                result["gcs_height"] = gcs_params["height"] * hscale
                result["prt_z_scale"] = zscale
                result["prt_z_variation_percent"] = (zscale - 1.0) * 100

                rows.append(result)

    return pd.DataFrame(rows)

# =============================================================================
# GCS inside/outside test for one cloud
# GCS height uncertainty + PRT z uncertainty
# =============================================================================

def run_inside_test_one_cloud_height_and_z(
    points_xyz,
    gcs_params,
    cloud_name="Metis",
    time_label="15:35",
    height_values=None,
    z_scale_values=[0.97, 1.00, 1.03],
    nleg=5,
    ncirc=20,
    ncross=60
):
    rows = []

    if height_values is None:
        height_values = [gcs_params["height"]]

    for height in height_values:

        gcs_volume_mask_func, gcs_cloud = build_gcs_volume_mask_func(
            CMElon=gcs_params["CMElon"],
            CMElat=gcs_params["CMElat"],
            CMEtilt=gcs_params["CMEtilt"],
            height=height,
            k=gcs_params["k"],
            ang=gcs_params["ang"],
            satpos=None,
            nleg=nleg,
            ncirc=ncirc,
            ncross=ncross
        )

        for zscale in z_scale_values:

            points_pert = perturb_cloud_z(
                points_xyz,
                dz_rel=zscale - 1.0
            )

            result = gcs_inside_outside_metrics(
                points_pert,
                gcs_volume_mask_func,
                cloud_name=cloud_name
            )

            result["time"] = time_label
            result["gcs_height"] = height
            result["gcs_height_delta"] = height - gcs_params["height"]
            result["prt_z_scale"] = zscale
            result["prt_z_variation_percent"] = (zscale - 1.0) * 100

            rows.append(result)

    df = pd.DataFrame(rows)

    # nominal reference
    nominal = df[
        (df["gcs_height"] == gcs_params["height"]) &
        (df["prt_z_scale"] == 1.0)
    ]["fraction_inside"].iloc[0]

    df["fraction_inside_nominal"] = nominal
    df["delta_fraction_inside"] = df["fraction_inside"] - nominal

    return df

def build_centroid_comparison_dataframe(centroid_entries):
    """
    Assemble centroid-direction results into a single dataframe suitable
    for comparison with one or more GCS propagation directions.

    Parameters
    ----------
    centroid_entries : list of dict
        List describing the centroid dataframes to combine.

        Each dictionary must contain:

        - ``dataframe`` : pandas.DataFrame
            Dataframe containing the centroid metrics.

        The following fields are optional:

        - ``timestamp`` : str or None
            Display timestamp assigned to the centroid reconstruction.

        - ``gcs_id`` : str or None
            Identifier of the associated GCS reconstruction.

        - ``centroid_lon_err_deg`` : float or None
            Symmetric longitude uncertainty in degrees.

        - ``centroid_lat_err_deg`` : float or None
            Symmetric latitude uncertainty in degrees.

        - ``cloud`` : str or None
            Optional cloud or instrument label. When supplied, it
            overwrites the existing ``cloud`` column.

        Example
        -------
        centroid_entries = [
            {
                "dataframe": df_centroid_lasco,
                "timestamp": "14:58",
                "gcs_id": "GCS_early",
            },
            {
                "dataframe": df_centroid_cor2,
                "timestamp": "15:07",
                "gcs_id": "GCS_early",
                "centroid_lat_err_deg": 0.61,
                "centroid_lon_err_deg": 0.0,
            },
        ]

    Returns
    -------
    pandas.DataFrame
        Combined centroid dataframe.

    Notes
    -----
    No fixed number of centroid reconstructions is required. The input list
    may contain one or more entries.

    The input dataframes are copied and are therefore not modified in place.
    """

    if not isinstance(centroid_entries, (list, tuple)):
        raise TypeError(
            "centroid_entries must be a list or tuple of dictionaries."
        )

    if len(centroid_entries) == 0:
        raise ValueError(
            "centroid_entries must contain at least one entry."
        )

    dataframes_to_combine = []

    for index, entry in enumerate(centroid_entries):

        if not isinstance(entry, dict):
            raise TypeError(
                f"Entry {index} must be a dictionary."
            )

        if "dataframe" not in entry:
            raise ValueError(
                f"Entry {index} does not contain the required "
                "'dataframe' field."
            )

        dataframe = entry["dataframe"]

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                f"Entry {index}: 'dataframe' must be a pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                f"Entry {index}: the supplied dataframe is empty."
            )

        df_plot = dataframe.copy()

        # --------------------------------------------------------------
        # Optional timestamp
        # --------------------------------------------------------------

        timestamp = entry.get("timestamp")

        if timestamp is not None:
            df_plot["timestamp"] = str(timestamp)
        elif "timestamp" not in df_plot.columns:
            df_plot["timestamp"] = None

        # --------------------------------------------------------------
        # Optional associated GCS reconstruction
        # --------------------------------------------------------------

        gcs_id = entry.get("gcs_id")

        if gcs_id is not None:
            df_plot["gcs_id"] = str(gcs_id)
        elif "gcs_id" not in df_plot.columns:
            df_plot["gcs_id"] = None

        # --------------------------------------------------------------
        # Optional cloud/instrument label
        # --------------------------------------------------------------

        cloud = entry.get("cloud")

        if cloud is not None:
            df_plot["cloud"] = str(cloud)

        # --------------------------------------------------------------
        # Optional symmetric centroid uncertainties
        # --------------------------------------------------------------

        lon_error = entry.get("centroid_lon_err_deg")

        if lon_error is not None:
            df_plot["centroid_lon_err_deg"] = float(lon_error)

        lat_error = entry.get("centroid_lat_err_deg")

        if lat_error is not None:
            df_plot["centroid_lat_err_deg"] = float(lat_error)

        # --------------------------------------------------------------
        # Optional asymmetric centroid uncertainties
        # --------------------------------------------------------------

        optional_error_columns = [
            "centroid_lon_err_low_deg",
            "centroid_lon_err_high_deg",
            "centroid_lat_err_low_deg",
            "centroid_lat_err_high_deg",
        ]

        for column in optional_error_columns:
            value = entry.get(column)

            if value is not None:
                df_plot[column] = float(value)

        dataframes_to_combine.append(df_plot)

    df_all_centroids = pd.concat(
        dataframes_to_combine,
        ignore_index=True,
        sort=False,
    )

    return df_all_centroids

def wrap_longitude_delta(lon_deg, reference_lon_deg):
    """
    Compute the signed longitude difference in the interval [-180, 180].

    Parameters
    ----------
    lon_deg : float or array-like
        Longitude value or values, in degrees.

    reference_lon_deg : float
        Reference longitude, in degrees.

    Returns
    -------
    float or numpy.ndarray
        Signed longitude difference in degrees.
    """

    return (
        np.asarray(lon_deg) - reference_lon_deg + 180.0
    ) % 360.0 - 180.0


def plot_all_centroid_lonlat_offsets(
    df_centroids,
    gcs_directions,
    lon_error=22.0,
    lat_error=4.0,
    figsize=(18, 10),
    draw_connectors=True,
    annotate_offsets=False,
    annotate_timestamps=True,
    show_cor2_errorbar=True,
    cor2_errorbar_timestamp=None,
    xlim=(0.0, 180.0),
    ylim=(0.0, 45.0),
    title="PRT centroid directions compared with GCS reconstructions",
):
    """
    Plot the Stonyhurst longitude and latitude of multiple PRT point-cloud
    centroids and compare them with one or more GCS propagation directions.

    Parameters
    ----------
    df_centroids : pandas.DataFrame
        Dataframe containing the centroid results.

        Required columns are:

        - ``cloud``
        - ``timestamp``
        - ``centroid_lon_deg``
        - ``centroid_lat_deg``

        When more than one GCS reconstruction is supplied, the dataframe
        must also contain a ``gcs_id`` column whose values correspond to
        keys in ``gcs_directions``.

        Symmetric centroid uncertainties can optionally be supplied through:

        - ``centroid_lon_err_deg``
        - ``centroid_lat_err_deg``

        Alternatively, asymmetric uncertainties can be supplied through:

        - ``centroid_lon_err_low_deg``
        - ``centroid_lon_err_high_deg``
        - ``centroid_lat_err_low_deg``
        - ``centroid_lat_err_high_deg``

    gcs_directions : dict
        Dictionary describing the GCS propagation directions.

        Each entry must contain ``lon`` and ``lat`` and may optionally
        contain ``label`` and ``color``.

        Example::

            gcs_directions = {
                "GCS_early": {
                    "lon": 105.86,
                    "lat": 30.00,
                    "label": "GCS 14:46 UT",
                    "color": "darkorange",
                },
                "GCS_late": {
                    "lon": 106.08,
                    "lat": 24.60,
                    "label": "GCS 15:36 UT",
                    "color": "red",
                },
            }

    lon_error : float, optional
        GCS longitude uncertainty in degrees.

    lat_error : float, optional
        GCS latitude uncertainty in degrees.

    figsize : tuple, optional
        Matplotlib figure size.

    draw_connectors : bool, optional
        If True, connect each centroid to the associated GCS direction.

    annotate_offsets : bool, optional
        If True, annotate each connector with the spherical angular
        separation between the centroid and GCS direction.

    annotate_timestamps : bool, optional
        If True, display the timestamp next to each centroid.

    show_cor2_errorbar : bool, optional
        If True, draw the centroid uncertainty for a selected COR2-A
        reconstruction when the required uncertainty columns are available.

    cor2_errorbar_timestamp : str or None, optional
        Timestamp identifying the COR2-A centroid for which the uncertainty
        should be drawn. If None, the first COR2-A entry is used.

    xlim : tuple or None, optional
        Longitude-axis limits in degrees. If None, limits are determined
        automatically from the plotted data and GCS uncertainty regions.

    ylim : tuple or None, optional
        Latitude-axis limits in degrees. If None, limits are determined
        automatically from the plotted data and GCS uncertainty regions.

    title : str, optional
        Figure title.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Matplotlib figure.

    ax : matplotlib.axes.Axes
        Matplotlib axis.

    Notes
    -----
    The GCS uncertainty is represented as a rectangular region defined by
    ``lon_error`` and ``lat_error`` around each nominal propagation
    direction.

    The connecting lines are visual guides in the longitude-latitude plane.
    When requested, the annotated angular offset is instead calculated as
    the great-circle angular separation on a unit sphere.
    """

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------

    if not isinstance(df_centroids, pd.DataFrame):
        raise TypeError(
            "df_centroids must be a pandas DataFrame."
        )

    if df_centroids.empty:
        raise ValueError(
            "df_centroids is empty."
        )

    if not isinstance(gcs_directions, dict) or not gcs_directions:
        raise ValueError(
            "gcs_directions must be a non-empty dictionary."
        )

    required_columns = {
        "cloud",
        "timestamp",
        "centroid_lon_deg",
        "centroid_lat_deg",
    }

    missing_columns = required_columns - set(df_centroids.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns in df_centroids: "
            f"{sorted(missing_columns)}"
        )

    if len(gcs_directions) > 1 and "gcs_id" not in df_centroids.columns:
        raise ValueError(
            "df_centroids must contain a 'gcs_id' column when multiple "
            "GCS directions are provided."
        )

    for gcs_id, gcs_info in gcs_directions.items():
        if not isinstance(gcs_info, dict):
            raise TypeError(
                f"gcs_directions['{gcs_id}'] must be a dictionary."
            )

        missing_gcs_keys = {
            "lon",
            "lat",
        } - set(gcs_info.keys())

        if missing_gcs_keys:
            raise ValueError(
                f"GCS entry '{gcs_id}' is missing the keys "
                f"{sorted(missing_gcs_keys)}."
            )

    df_plot = df_centroids.copy()

    # Remove an optional centroid calculated from a combined point cloud.
    df_plot = df_plot[
        df_plot["cloud"].astype(str).str.lower() != "combined"
    ].copy()

    if df_plot.empty:
        raise ValueError(
            "No individual point-cloud centroids are available to plot."
        )

    # ------------------------------------------------------------------
    # Instrument styles
    # ------------------------------------------------------------------

    instrument_colors = {
        "COR2-A": "forestgreen",
        "COR2": "forestgreen",
        "Metis": "purple",
        "METIS": "purple",
        "LASCO C2": "navy",
        "LASCO": "navy",
    }

    instrument_markers = {
        "COR2-A": "^",
        "COR2": "^",
        "Metis": "o",
        "METIS": "o",
        "LASCO C2": "s",
        "LASCO": "s",
    }

    fig, ax = plt.subplots(figsize=figsize)

    # ------------------------------------------------------------------
    # GCS directions and uncertainty regions
    # ------------------------------------------------------------------

    for gcs_id, gcs_info in gcs_directions.items():

        gcs_lon = float(gcs_info["lon"])
        gcs_lat = float(gcs_info["lat"])

        gcs_color = gcs_info.get("color", "red")
        gcs_label = gcs_info.get("label", gcs_id)

        uncertainty_box = Rectangle(
            (
                gcs_lon - lon_error,
                gcs_lat - lat_error,
            ),
            width=2.0 * lon_error,
            height=2.0 * lat_error,
            facecolor=gcs_color,
            edgecolor=gcs_color,
            alpha=0.12,
            linewidth=1.5,
            zorder=1,
        )

        ax.add_patch(uncertainty_box)

        ax.scatter(
            gcs_lon,
            gcs_lat,
            marker="*",
            s=320,
            color=gcs_color,
            edgecolor="black",
            linewidth=0.8,
            zorder=7,
            label=(
                f"{gcs_label}: "
                fr"({gcs_lon:.1f}$^\circ$, "
                fr"{gcs_lat:.1f}$^\circ$)"
            ),
        )

    # ------------------------------------------------------------------
    # PRT point-cloud centroids
    # ------------------------------------------------------------------

    instrument_labels_already_used = set()

    for _, row in df_plot.iterrows():

        cloud = str(row["cloud"])
        timestamp = str(row["timestamp"])

        lon = float(row["centroid_lon_deg"])
        lat = float(row["centroid_lat_deg"])

        if not np.isfinite(lon) or not np.isfinite(lat):
            continue

        color = instrument_colors.get(cloud, "black")
        marker = instrument_markers.get(cloud, "D")

        if cloud not in instrument_labels_already_used:
            centroid_label = cloud
            instrument_labels_already_used.add(cloud)
        else:
            centroid_label = None

        ax.scatter(
            lon,
            lat,
            marker=marker,
            s=105,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            zorder=6,
            label=centroid_label,
        )

        if annotate_timestamps:
            ax.annotate(
                timestamp,
                xy=(lon, lat),
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=8.5,
                color=color,
                fontweight="semibold",
                zorder=8,
            )

        # --------------------------------------------------------------
        # Associated GCS reconstruction
        # --------------------------------------------------------------

        if "gcs_id" in df_plot.columns:
            gcs_id = row["gcs_id"]
        else:
            gcs_id = next(iter(gcs_directions))

        if pd.isna(gcs_id):
            raise ValueError(
                f"Missing gcs_id for {cloud} at {timestamp}."
            )

        gcs_id = str(gcs_id)

        if gcs_id not in gcs_directions:
            raise ValueError(
                f"Unknown gcs_id '{gcs_id}' for {cloud} at {timestamp}."
            )

        gcs_lon = float(gcs_directions[gcs_id]["lon"])
        gcs_lat = float(gcs_directions[gcs_id]["lat"])

        delta_lon = wrap_longitude_delta(
            lon_deg=lon,
            reference_lon_deg=gcs_lon,
        )

        delta_lat = lat - gcs_lat

        # Great-circle angular separation.
        lon_centroid_rad = np.deg2rad(lon)
        lat_centroid_rad = np.deg2rad(lat)

        lon_gcs_rad = np.deg2rad(gcs_lon)
        lat_gcs_rad = np.deg2rad(gcs_lat)

        cos_angle = (
            np.sin(lat_centroid_rad) * np.sin(lat_gcs_rad)
            + np.cos(lat_centroid_rad)
            * np.cos(lat_gcs_rad)
            * np.cos(lon_centroid_rad - lon_gcs_rad)
        )

        angular_offset = np.rad2deg(
            np.arccos(
                np.clip(cos_angle, -1.0, 1.0)
            )
        )

        if draw_connectors:
            ax.plot(
                [gcs_lon, lon],
                [gcs_lat, lat],
                linestyle="--",
                linewidth=0.9,
                color=color,
                alpha=0.65,
                zorder=3,
            )

        if annotate_offsets:
            midpoint_lon = 0.5 * (gcs_lon + lon)
            midpoint_lat = 0.5 * (gcs_lat + lat)

            ax.annotate(
                fr"$\Delta\theta={angular_offset:.1f}^\circ$",
                xy=(midpoint_lon, midpoint_lat),
                xytext=(3, -10),
                textcoords="offset points",
                fontsize=7.5,
                color=color,
                zorder=8,
            )

    # ------------------------------------------------------------------
    # Optional COR2-A centroid uncertainty
    # ------------------------------------------------------------------

    if show_cor2_errorbar:

        cor2_mask = df_plot["cloud"].isin(
            ["COR2-A", "COR2"]
        )

        if cor2_errorbar_timestamp is not None:
            cor2_mask &= (
                df_plot["timestamp"].astype(str)
                == str(cor2_errorbar_timestamp)
            )

        df_cor2_error = df_plot[cor2_mask]

        if len(df_cor2_error) > 0:

            row = df_cor2_error.iloc[0]

            lon = float(row["centroid_lon_deg"])
            lat = float(row["centroid_lat_deg"])

            xerr = None
            yerr = None

            asymmetric_columns = {
                "centroid_lon_err_low_deg",
                "centroid_lon_err_high_deg",
                "centroid_lat_err_low_deg",
                "centroid_lat_err_high_deg",
            }

            symmetric_columns = {
                "centroid_lon_err_deg",
                "centroid_lat_err_deg",
            }

            if asymmetric_columns.issubset(df_plot.columns):

                xerr = np.array(
                    [[
                        float(row["centroid_lon_err_low_deg"]),
                        float(row["centroid_lon_err_high_deg"]),
                    ]]
                ).T

                yerr = np.array(
                    [[
                        float(row["centroid_lat_err_low_deg"]),
                        float(row["centroid_lat_err_high_deg"]),
                    ]]
                ).T

            elif symmetric_columns.issubset(df_plot.columns):

                xerr = float(row["centroid_lon_err_deg"])
                yerr = float(row["centroid_lat_err_deg"])

            if xerr is not None and yerr is not None:
                ax.errorbar(
                    lon,
                    lat,
                    xerr=xerr,
                    yerr=yerr,
                    fmt="none",
                    ecolor="forestgreen",
                    elinewidth=1.6,
                    capsize=4,
                    capthick=1.3,
                    zorder=5,
                )
            else:
                print(
                    "COR2-A error bar not drawn: uncertainty columns "
                    "are not present in df_centroids."
                )

    # ------------------------------------------------------------------
    # Axes
    # ------------------------------------------------------------------

    ax.axvline(
        0.0,
        color="0.75",
        linewidth=0.7,
        linestyle=":",
        zorder=0,
    )

    ax.axhline(
        0.0,
        color="0.75",
        linewidth=0.7,
        linestyle=":",
        zorder=0,
    )

    ax.set_xlabel(
        "Stonyhurst longitude [deg]",
        fontsize=13,
    )

    ax.set_ylabel(
        "Latitude [deg]",
        fontsize=13,
    )

    ax.set_title(
        title,
        fontsize=15,
    )

    ax.tick_params(
        axis="both",
        labelsize=11,
    )

    ax.grid(
        alpha=0.22,
    )

    ax.set_axisbelow(True)

    # ------------------------------------------------------------------
    # Axis limits
    # ------------------------------------------------------------------

    if xlim is not None:
        ax.set_xlim(xlim)
    else:
        all_lons = list(
            df_plot["centroid_lon_deg"].astype(float)
        )

        for gcs_info in gcs_directions.values():
            gcs_lon = float(gcs_info["lon"])
            all_lons.extend(
                [
                    gcs_lon - lon_error,
                    gcs_lon + lon_error,
                ]
            )

        ax.set_xlim(
            np.nanmin(all_lons) - 4.0,
            np.nanmax(all_lons) + 4.0,
        )

    if ylim is not None:
        ax.set_ylim(ylim)
    else:
        all_lats = list(
            df_plot["centroid_lat_deg"].astype(float)
        )

        for gcs_info in gcs_directions.values():
            gcs_lat = float(gcs_info["lat"])
            all_lats.extend(
                [
                    gcs_lat - lat_error,
                    gcs_lat + lat_error,
                ]
            )

        ax.set_ylim(
            np.nanmin(all_lats) - 3.0,
            np.nanmax(all_lats) + 3.0,
        )

    ax.legend(
        loc="best",
        fontsize=10,
        frameon=True,
    )

    fig.tight_layout()

    return fig, ax
