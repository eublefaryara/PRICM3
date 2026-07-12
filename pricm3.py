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
from matplotlib.patches import Circle
from matplotlib.widgets import PolygonSelector
from pyGCS_raytrace import pyGCS
# =============================================================================
# Add pyGCS to the Python search path
# =============================================================================
THIS_DIR = Path(__file__).resolve().parent
PYGCS_DIR = THIS_DIR / "pyGCS_raytrace"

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

'''
def get_sun_center_from_header(header):
    """
    Return the Sun center in pixel coordinates from FITS header keywords.
    """

    x0 = get_header_value_flexible(
        header,
        ["X0", "XCEN", "CRPIX1"],
    )

    y0 = get_header_value_flexible(
        header,
        ["Y0", "YCEN", "CRPIX2"],
    )

    if x0 is None or y0 is None:
        raise KeyError("Could not determine Sun center from header.")

    return float(x0), float(y0)


def get_crpix_sun_center_from_header(header):
    """
    Return Sun center using CRPIX1 and CRPIX2.
    """

    if "CRPIX1" not in header or "CRPIX2" not in header:
        raise KeyError("CRPIX1/CRPIX2 not found in header.")

    return float(header["CRPIX1"]), float(header["CRPIX2"])
'''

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

'''
def get_metis_sun_center_from_tb_header(tb_header, image_shape=None):
    """
    Return the Metis Sun center in pixel coordinates.

    The function first tries CRPIX1/CRPIX2. If unavailable, it falls back to
    the image center when image_shape is provided.
    """

    try:
        return get_crpix_sun_center_from_header(tb_header)

    except KeyError:
        if image_shape is None:
            raise KeyError(
                "Could not determine Metis Sun center. "
                "Provide image_shape as fallback."
            )

        ny, nx = image_shape
        return nx / 2.0, ny / 2.0
'''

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


'''
def get_metis_binning_factor_from_shape(image_shape):
    """
    Estimate the Metis binning factor from the image shape.

    Assumes 2048 x 2048 as reference full-resolution detector size.
    """

    ny, nx = image_shape

    reference_size = 2048

    binning_x = reference_size / nx
    binning_y = reference_size / ny

    if not np.isclose(binning_x, binning_y):
        raise ValueError(
            f"Non-square binning inferred: "
            f"binning_x={binning_x}, binning_y={binning_y}"
        )

    return float(binning_x)
'''    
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

'''
def prepare_prt_images_for_display(tb_data, z_data, tb_header=None):
    """
    Prepare tB and PRT topographical-map images for display.

    If a Metis rotation angle is available in the tB header, both images are
    rotated consistently. Otherwise, the input arrays are returned unchanged.

    Parameters
    ----------
    tb_data : 2D numpy.ndarray
        Total brightness image.
    z_data : 2D numpy.ndarray
        PRT topographical map.
    tb_header : astropy.io.fits.Header, optional
        Header associated with the tB image.

    Returns
    -------
    tb_display : 2D numpy.ndarray
        Prepared tB image.
    z_display : 2D numpy.ndarray
        Prepared topographical map.
    angle : float
        Applied rotation angle in degrees.
    """

    if tb_header is None:
        return tb_data, z_data, 0.0

    angle = get_header_value_flexible(
        tb_header,
        ["CROTA", "CROTA2"],
        default=0.0,
    )

    if angle is None:
        angle = 0.0

    angle = float(angle)

    if np.isclose(angle, 0.0):
        return tb_data, z_data, angle

    tb_display = rotate(
        tb_data,
        angle=angle,
        reshape=False,
        order=1,
        mode="constant",
        cval=np.nan,
    )

    z_display = rotate(
        z_data,
        angle=angle,
        reshape=False,
        order=0,
        mode="constant",
        cval=np.nan,
    )

    return tb_display, z_display, angle
'''

'''
def prepare_prt_images_for_display(
    z_data,
    tb_data,
    z_header,
    tb_header,
    instrument
):
    """
    Prepare tB and PRT topographical-map images for 2D display.

    For Metis:
    - the Sun center is read from the tB header;
    - both the tB image and the PRT map are rotated using the CROTA/CROTA2
      keyword from the tB header;
    - the Sun-center coordinates are rotated consistently.

    For other coronagraphs:
    - no rotation is applied;
    - the Sun-center coordinates are read from CRPIX1/CRPIX2.

    Returns
    -------
    prepared : dict
        Dictionary containing prepared images, Sun-center coordinates, and
        applied rotation angle.
    """

    instrument = instrument.lower()

    if instrument == "metis":
        x0, y0 = get_metis_sun_center_from_tb_header(tb_header)

        crota = tb_header.get("CROTA", tb_header.get("CROTA2", 0.0))

        tb_plot = rotate_metis_with_crota(
            tb_data,
            tb_header,
            order=1
        )

        z_plot = rotate_metis_with_crota(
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
'''     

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

'''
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
    wspace=0.02
):
    """
    Plot tB image and PRT topographical map in two panels.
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

    crota = prepared["crota"]

    if occulter_radius_pix is not None:
        tb_plot = mask_inner_occulter_from_center(
            tb_plot,
            x0_tb,
            y0_tb,
            occulter_radius_pix
        )

        z_plot = mask_inner_occulter_from_center(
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

    date_obs = tb_header.get("DATE-OBS", z_header.get("DATE-OBS", "unknown"))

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

    im1 = axes[1].imshow(
        z_plot,
        origin="lower",
        cmap=cmap,
        norm=norm
    )

    axes[1].set_title("|z| map")
    cbar1 = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.02)
    cbar1.set_label(r"Distance from POS [$R_\odot$]", fontsize=12)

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

    fig.suptitle(
        f"{instrument.upper()} | {date_obs} ",
        fontsize=13
    )

    plt.show()

    return fig, axes
'''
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
    wspace=0.02
):
    """
    Plot tB image and PRT topographical map in two panels.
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

    date_obs = tb_header.get("DATE-OBS", z_header.get("DATE-OBS", "unknown"))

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

    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.02)

    im1 = axes[1].imshow(
        z_plot,
        origin="lower",
        cmap=cmap,
        norm=norm
    )

    axes[1].set_title("|z| map")

    cbar1 = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.02)
    cbar1.set_label(r"Distance from POS [$R_\odot$]", fontsize=12)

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
    prefix="pos_zrot",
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
    prefix="pos_yrot",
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

'''
def draw_pygcs_mesh_3d(
    ax,
    gcs_mesh,
    color="black",
    linewidth=0.8,
    alpha=0.7,
    label=None
):
    """
    Draw a GCS mesh in a 3D matplotlib axis.

    Parameters
    ----------
    ax : matplotlib 3D axis
        Axis where the GCS mesh is plotted.
    gcs_mesh : array-like
        GCS mesh returned by pyGCS/getGCS.
    color : str
        Mesh color.
    linewidth : float
        Mesh line width.
    alpha : float
        Mesh transparency.
    label : str, optional
        Optional label for legend.

    Returns
    -------
    ax : matplotlib 3D axis
        Updated axis.
    """

    gcs_mesh = np.asarray(gcs_mesh)

    # Expected shape: (n_lon, n_lat, 3) or equivalent.
    if gcs_mesh.ndim != 3 or gcs_mesh.shape[-1] != 3:
        raise ValueError(
            "gcs_mesh must have shape (N, M, 3). "
            f"Received shape {gcs_mesh.shape}."
        )

    # Draw mesh lines along first direction.
    for i in range(gcs_mesh.shape[0]):
        ax.plot(
            gcs_mesh[i, :, 0],
            gcs_mesh[i, :, 1],
            gcs_mesh[i, :, 2],
            color=color,
            linewidth=linewidth,
            alpha=alpha
        )

    # Draw mesh lines along second direction.
    for j in range(gcs_mesh.shape[1]):
        ax.plot(
            gcs_mesh[:, j, 0],
            gcs_mesh[:, j, 1],
            gcs_mesh[:, j, 2],
            color=color,
            linewidth=linewidth,
            alpha=alpha
        )

    if label is not None:
        ax.plot([], [], [], color=color, linewidth=linewidth, label=label)

    return ax
'''    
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

