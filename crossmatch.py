"""
WDS component-level crossmatch to Gaia DR3 or DR4 (GAIA_RELEASE).

The calculation uses the following algorithm:

1. Propagate WDS component coordinates from epoch 2000.0 to the Gaia reference
   epoch (2016.0 for DR3, 2017.5 for DR4; see GAIA_RELEASE)
   on the celestial sphere using the WDS proper-motion vector.
2. Query Gaia for a 15-arcsec RAW sample and a 15-arcsec 2-arcmin
   displaced control sample.
3. Construct an empirical Bayesian H1-versus-H0 association model following
   the framework and released implementation of Medan et al. (2021), with
   WDS-specific conditioning and the documented adaptations below.
4. Score Gaia candidates within 5 arcsec.
5. Resolve competing component matches with a global one-to-one bipartite
   assignment using pairwise posterior log-odds as edge utilities, following
   the assignment formalism of Budavari & Basu (2016).

Methodological details
----------------------
- WDS is the reference catalog. The quasi-color is

      q = G_Gaia - m_WDS

  and the empirical model is stratified by WDS reference magnitude and WDS
  absolute Galactic latitude.
- MODEL_RADIUS_ARCSEC = 15 arcsec is used only for empirical model calibration;
  ASSIGNMENT_RADIUS_ARCSEC = 5 arcsec defines final candidate eligibility.
- The production quasi-color grid is fixed to [-19, 22] mag with 0.25-mag bins.
  A run aborts if finite modeled quasi-colors fall outside this frozen support.
- The displaced H0 angular marginal is linear, excluding the outer 1 arcsec of
  the 15-arcsec cone to reduce search-boundary distortion.
- The displaced H0 quasi-color marginal is a 2--10 component Gaussian mixture.
  As in Medan's released source, fitting uses (data-model)/sqrt(data) on nonzero
  bins and BIC = N ln(RSS/N) + 3*n_components*ln(N). Gaussian means are
  constrained to the occupied displaced-q interval of each stratum. These bounds
  constrain the Gaussian centers; tails can extend outside that interval.
- The independent angular x quasi-color H0 surface receives a scalar C fitted
  to occupied 2-D displaced cells. Medan's scale S, percentile smoothing,
  H1 subtraction, empirical priors, and Bayes grid are then constructed.
- Percentile smoothing is scipy.ndimage.percentile_filter(..., percentile=60,
  size=5), matching the supplied Medan implementation.
- WDS records whose notes contain B, R or K give summary-line magnitudes in
  a blue, red/I or infrared band rather than a V-like band. Their m_WDS is
  not used: they are excluded from the training samples of every
  magnitude-conditioned model and are scored with the |b|-only angular model
  (bayes_model = 1D_b_nonV_WDS_mag). The original magnitude is retained in
  the output, together with the boolean wds_mag_nonV.
- If WDS magnitude is known but Gaia G is missing, a separately calibrated
  theta-only model is used for the same (m_WDS, |b|) stratum. These theta-only
  models are trained on all RAW/DISPLACED candidates in the stratum, regardless
  of whether Gaia G is available, so the fallback does not inherit conditioning
  on finite Gaia photometry. If WDS magnitude is missing, a |b|-only model is
  formed by combining all six calibrated theta-only WDS-magnitude strata in
  count space; it is disabled unless all six source strata are available.
- The 2-arcmin displaced control is shifted toward the celestial equator, using
  a spherical meridional offset.
- The final global assignment is not the analytic likelihood of Budavari &
  Basu (2016). Their one-to-one assignment formalism is applied to empirical
  Medan-style pairwise posterior log-odds.
- Negative-utility edges (posterior < 0.5) are excluded from the assignment
  graph because a zero-utility orphan option is always available; this does not
  change the maximum-weight solution.
- The reported pairwise posterior is an empirical association probability under
  H1 versus random-field H0. It is not a marginal posterior over all possible
  global catalog assignments.
- Shared sources. After the assignment, an unassigned record inherits the
  Gaia source assigned to another record of its own assignment group when
  that source is its locally preferred candidate and either
    (tie)        its posterior for that source equals the winner's within
                 1e-12, so the solver's choice between them was arbitrary, or
    (same_label) it has the same WDS identifier and component label as the
                 winner, i.e. the same component is listed twice.
  The inherited source is reported in shared_source_id; assigned_source_id is
  left unchanged as the result of the one-to-one optimization.
  effective_source_id is the assigned source or, failing that, the shared
  one. The pair-level partner rule needs reconstructed pairs and is applied
  by the summary generator.

Gaia retrieval
--------------
Two TAP_UPLOAD backends are retained:
- ESA Gaia Archive (default, DEFAULT_GAIA_BACKEND)
- ARI Heidelberg

The 15-arcsec model queries retrieve only source_id, position and Gaia G; the
5-arcsec catalog query retains the full Gaia source row.

Outputs
-------
- One final row per WDS component, containing both the globally assigned Gaia
  source (if any) and the highest-posterior individual eligible candidate,
  plus shared_source_id, shared_source_reason, shared_with_upload_id and
  effective_source_id.
- A scored-candidate table containing every final candidate edge within 5 arcsec.
- Scalar model diagnostics and compressed model arrays for reproducibility.
- Per-start Gaussian fit-audit CSV at <model-summary>.fit_audit.csv.

Deterministic Gaussian initialization
-------------------------------------
For every Gaussian-component count n=2..10, seven fixed initial conditions are
tried: the original Medan-style coincident start, midpoint weighted-quantile and
uniform starts, and deterministic half-/double-width variants. No random-number
generator or seed is used. Within each n, the converged fit with minimum weighted
least-squares cost is retained; Medan's unweighted RSS-based BIC then selects n.
The optimizer budget is max_nfev=10000. Per-start fit diagnostics are saved at
<model-summary>.fit_audit.csv.

Assignment margins are computed for every retained connected component.
assigned_edge_margin is the objective loss on forbidding that selected real edge.
assignment_group_margin is the best different real mapping gap within the retained
nonnegative-utility graph, including orphan alternatives. Dummy permutations do
not count. Neither margin is a probability. Group sizes and objectives are
repeated per target. A missing group margin indicates a target outside the retained
graph; a missing edge margin indicates that no real edge was assigned.

Input selection and validation
-----------------------------
The module-level test switch selects the example-data path when True and the
production WDS path when False. --components can override either default.
The parser accepts fixed-format HHMMSS.ss and signed DDMMSS.s coordinates, fails
on malformed/out-of-range records, and permits the valid direction (0, 0).
Both retrieval services use the same downstream calibration and assignment.
"""

import argparse
import os
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd
import time
import threading
import sys
import contextlib
import warnings
import re
import hashlib
import concurrent.futures

from astroquery.gaia import Gaia
from astroquery.utils.tap.core import TapPlus
from astropy.table import Table, vstack
from astropy.coordinates import SkyCoord
import astropy.units as u

from scipy.ndimage import percentile_filter
from scipy.optimize import curve_fit, linear_sum_assignment, least_squares, OptimizeWarning


# -----------------------------------------------------------------------------
# Production configuration
# -----------------------------------------------------------------------------
DEFAULT_GAIA_BACKEND = "esa" # "ari" or "esa"

# Log in to the ESA archive (used only with the "esa" backend). Anonymous ESA
# queries are limited in returned rows and execution time, which can silently
# truncate the batches, so logging in is strongly recommended. The credentials
# are read from a .env file in the folder of this script, with the lines
#     GAIA_USER=your_user
#     GAIA_PASSWORD=your_password
# Environment variables with the same names take precedence over the file.
# Keep the .env file out of version control.
ESA_LOGIN = True
ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")

FIT_MAX_NFEV = 10000
# Seven fixed Gaussian starts; no random-number generator is used.
DETERMINISTIC_START_SPECS = [
    ("original", "original", None),
    ("quantile_mid_w1", "quantile_mid", 1.0),
    ("uniform_mid_w1", "uniform_mid", 1.0),
    ("quantile_mid_w0p5", "quantile_mid", 0.5),
    ("quantile_mid_w2", "quantile_mid", 2.0),
    ("uniform_mid_w0p5", "uniform_mid", 0.5),
    ("uniform_mid_w2", "uniform_mid", 2.0),
]
ARI_TAP_URL = "https://gaia.ari.uni-heidelberg.de/tap"

# Multithreading and TAP Limits Optimized
# Largest number of uploaded rows per TAP query: cone searches of the
# cross-match (ARI, ESA), DR3 identifier lookups (dr3_neighbourhood), DR3
# cone fallback.
ARI_BATCH_SIZE = 30000 #30000
ESA_BATCH_SIZE = 30000 #30000
DR3_MAP_BATCH_SIZE = 60000 #60000
DR3_CONE_BATCH_SIZE = 15000 #15000
MAX_TAP_THREADS = 5
# True: the batches of every TAP query are split into a multiple of
# MAX_TAP_THREADS batches of nearly equal size, at most the batch size of each
# query (see _batch_bounds), so that every round of parallel uploads is full.
# False: fixed batches of exactly that size (the last one smaller). The results
# are the same either way; only the number and size of the uploads change.
BALANCE_BATCHES = True

# Each TAP batch is attempted up to TAP_MAX_ATTEMPTS times, TAP_RETRY_WAIT_S apart.
TAP_MAX_ATTEMPTS = 10
TAP_RETRY_WAIT_S = 120

# ESA jobs: polling interval and the longest wait for one job (queue + the
# archive's 2 h execution limit). Poll errors do not resubmit the job.
ESA_POLL_INTERVAL_S = 30
# Delete each ESA job from the archive once its results are read. False keeps
# the jobs (query, phase, results) listed in the account; a job abandoned after
# ESA_JOB_MAX_WAIT_S is aborted either way, so it does not keep running.
ESA_DELETE_JOBS = False
# ESA cone join through source_id ranges. The archive's planner does not use the
# spatial index when the cone is joined to an uploaded table (a 3-row upload took
# over 10 min against all_source_astrometry, while a single literal cone takes
# seconds). source_id encodes the HEALPix level-12 pixel (nested) of the source,
# so each target is uploaded once per pixel that its cone, widened by
# SOURCE_ID_MARGIN_ARCSEC, touches, and the join uses the source_id index
# (BETWEEN) before the exact CONTAINS test. The margin covers sources whose
# position has moved from the pixel encoded at creation (high proper motion).
ESA_SOURCE_ID_RANGE_JOIN = True
SOURCE_ID_MARGIN_ARCSEC = 60.0
ESA_JOB_MAX_WAIT_S = 4 * 3600
# Download of a completed ESA job: attempts and wait between them.
ESA_DOWNLOAD_ATTEMPTS = 5
ESA_DOWNLOAD_WAIT_S = 60
# After an HTTP 401, at most one new ESA login per this interval.
ESA_RELOGIN_MIN_INTERVAL_S = 60

# -----------------------------------------------------------------------------
# Gaia data release. Only GAIA_RELEASE needs to be changed; everything else is
# derived from the table below. For DR4 the homogeneous astrometry of
# all_source_astrometry is used (AGIS, single-star model for every source), which
# is the equivalent of the DR3 gaia_source table. The photometry, the NSS flag and
# the radial velocity are joined with their DR3 column names, so the rest of this
# script and summary.py are unchanged. Table names may differ between TAP
# services and should be checked for each one. The propagated WDS positions
# (ra_wds_propagated, dec_wds_propagated) are at the epoch of the selected
# release (gaia_epoch).
# -----------------------------------------------------------------------------
GAIA_RELEASE = "dr4"     # "dr3" or "dr4"

# Enable testing mode
test = False

DEFAULT_COMPONENTS_FILE = "./data/wds_components.summ.txt"
DEFAULT_OUTPUT_FILE = "./outputs/" + GAIA_RELEASE.upper() + "/components_crossmatch_bayesian.csv"
DEFAULT_CANDIDATE_OUTPUT_FILE = "./outputs/" + GAIA_RELEASE.upper() + "/components_crossmatch_candidates_scored.csv"
DEFAULT_MODEL_SUMMARY_FILE = "./outputs/" + GAIA_RELEASE.upper() + "/components_crossmatch_model_summary.csv"
DEFAULT_MODEL_ARRAYS_FILE = "./outputs/" + GAIA_RELEASE.upper() + "/components_crossmatch_model_arrays.npz"
# On-disk cache of the Gaia queries. Test-mode files go to the same folder,
# with CACHE_NAME_TAG in their names.
CACHE_DIR = "./cache"
CACHE_NAME_TAG = ""

if test:
    DEFAULT_COMPONENTS_FILE = "./example_data/wds_components.summ.extended.txt"
    DEFAULT_OUTPUT_FILE = "./example_outputs/" + GAIA_RELEASE.upper() + "/components_crossmatch_bayesian.csv"
    DEFAULT_CANDIDATE_OUTPUT_FILE = "./example_outputs/" + GAIA_RELEASE.upper() + "/components_crossmatch_candidates_scored.csv"
    DEFAULT_MODEL_SUMMARY_FILE = "./example_outputs/" + GAIA_RELEASE.upper() + "/components_crossmatch_model_summary.csv"
    DEFAULT_MODEL_ARRAYS_FILE = "./example_outputs/" + GAIA_RELEASE.upper() + "/components_crossmatch_model_arrays.npz"
    CACHE_NAME_TAG = "_test"

_DR4_PHOT = "LEFT OUTER JOIN gaiadr4.all_source_photometry AS p ON p.source_id = g.source_id"
GAIA_RELEASES = {
    "dr3": {
        "epoch": 2016.0,
        "esa_table": "gaiadr3.gaia_source",
        "ari_table": "gaiadr3.gaia_source",
        "ari_model_table": "gaiadr3.gaia_source_lite",
        "model_select": "g.source_id, g.ra, g.dec, g.phot_g_mean_mag",
        "model_joins": "",
        "full_select": "g.*",
        "full_joins": "",
        "dr3_neighbourhood": None,
        "where": "",
        "cache_tag": "",
    },
    "dr4": {
        "epoch": 2017.5,
        "esa_table": "gaiadr4.all_source_astrometry",
        "ari_table": "gaiadr4.all_source_astrometry",
        "ari_model_table": "gaiadr4.all_source_astrometry",
        "model_select": "g.source_id, g.ra, g.dec, p.phot_g_mean_mag, g.raw_g_mean_mag, p.unreliable_g",
        "model_joins": _DR4_PHOT,
        "full_select": (
            "g.*, p.phot_g_mean_mag, p.unreliable_g, p.phot_bp_mean_mag, p.phot_rp_mean_mag, p.bp_rp, "
            "f.non_single_star, r.radial_velocity_single AS radial_velocity, "
            "r.radial_velocity_single_error AS radial_velocity_error"
        ),
        "full_joins": (
            _DR4_PHOT
            + " LEFT OUTER JOIN gaiadr4.all_source_flags AS f ON f.source_id = g.source_id"
            + " LEFT OUTER JOIN gaiadr4.all_source_rvs AS r ON r.source_id = g.source_id"
        ),
        "dr3_neighbourhood": "gaiadr4.dr3_neighbourhood",
        # Resolved-pair products (Dsilva et al. 2026), looked up by source_id.
        "nss_resolved_pair": "gaiadr4.nss_resolved_pair",
        "optical_pair": "gaiadr4.optical_pair",
        "nss_multiplicity": "gaiadr4.nss_multiplicity",
        # Single-source NSS solutions: table -> extra columns (besides
        # solution_type). A source can have solutions in several tables.
        "nss_solution_tables": {
            "gaiadr4.nss_two_body_orbit": ["period"],
            "gaiadr4.nss_multiple_orbits": ["period", "period2"],
            "gaiadr4.nss_acceleration_astro": [],
            "gaiadr4.nss_non_linear_spectro": [],
            "gaiadr4.nss_vim_fl": [],
            # Supplementary tables (DR4 known issue, 2 Dec 2026): solutions,
            # mainly of bright sources, published late and not counted in the
            # non_single_star flag (Arenou et al. 2026, Table 1).
            "gaiadr4.nss_two_body_orbit_supp": ["period"],
            "gaiadr4.nss_acceleration_astro_supp": [],
            "gaiadr4.nss_multiple_orbits_supp": ["period", "period2"],
        },
        # Supplementary resolved pairs: they complement or supersede
        # nss_resolved_pair (DR4 known issue); a pair in both takes the
        # solution of the supplementary table.
        "nss_resolved_pair_supp": "gaiadr4.nss_resolved_pair_supp",
        # Values looked up by source_id after the assignment (attach_adopted_values):
        # the astrometry and radial velocity that gaia_source consolidates for
        # each source (astrometry_origin, radial_velocity_origin; e.g. the
        # barycentric solution of an NSS orbit), the RV-variability statistics
        # of all_source_rvs, and the FLAME masses of ap_xp. gaia_source columns
        # are stored as <prefix>_gs_<column>, the others as <prefix>_<column>.
        "adopted_tables": {
            "gaiadr4.gaia_source": ["astrometry_origin", "parallax", "parallax_error", "pmra", "pmra_error",
                                    "pmdec", "pmdec_error", "tentative_parallax_bias", "radial_velocity",
                                    "radial_velocity_error", "radial_velocity_origin",
                                    "external_apparent_grvs"],
            "gaiadr4.all_source_rvs": ["rv_chisq_pvalue", "rv_renormalised_gof", "rv_nb_stat_transits_robust"],
            "gaiadr4.ap_xp": ["mass_flame", "mass_flame_lower", "mass_flame_upper", "gravredshift_flame",
                              "flags_flame"],
        },
        # Gaia DR4 known issue (2 Dec 2026): gaia_source has no parallax nor
        # proper motion for all JerkColour, OrbitalPoorlyConstrained and
        # AstroSpectroSB2 solutions; they are taken from the NSS tables
        # (recover_nss_astrometry). astrometry_origin -> (table, solution types).
        "nss_missing_astrometry": {
            "nss_acceleration_astro": ("gaiadr4.nss_acceleration_astro", ("JerkColour",)),
            "nss_two_body_orbit": ("gaiadr4.nss_two_body_orbit",
                                   ("OrbitalPoorlyConstrained", "AstroSpectroSB2")),
        },
        # all_source_astrometry also holds sources flagged as potentially
        # spurious (e.g. diffraction spikes around bright stars); keep only
        # spurious_class = 0, in both the true and the displaced queries.
        "where": "WHERE g.spurious_class = 0",
        # Bump this tag whenever the query (filter or columns) changes, so old
        # cache files are never reused.
        "cache_tag": "_nospur_gstar",
    },
}
GAIA = GAIA_RELEASES[GAIA_RELEASE]

# DR4 only: DR3 identifiers of the DR4 sources (attach_dr3_source_ids).
# dr3_neighbourhood.probable_match needs a separation below 60 mas AND
# -0.25 <= G(DR4) - G(DR3) <= 0.35. The photometric part fails for components of
# close pairs (DR3 G blended), for sources without DR4 phot_g_mean_mag (null
# difference) and for saturated stars. With the fallback, a source without a
# probable match takes its closest DR3 neighbour within DR3_POSITION_MATCH_MAS,
# whatever the magnitude difference, if no other source of the catalog already
# took that DR3 source. Column <prefix>_dr3_match says which rule was used.
DR3_MAP_POSITION_FALLBACK = True
DR3_POSITION_MATCH_MAS = 60.0
# Sources still without a DR3 identifier (for instance, absent from
# dr3_neighbourhood because they are not in gaiadr4.gaia_source) are matched by
# position to gaiadr3.gaia_source: DR4 position propagated to J2016.0 with the
# DR4 proper motion, closest DR3 source within DR3_POSITION_MATCH_MAS.
DR3_MAP_CONE_FALLBACK = True

gaia_epoch = GAIA["epoch"]
wds_epoch = 2000.0

# WDS summary note codes indicating that the listed magnitudes are not V-like:
# B = blue (Johnson U or B, blue photographic), R = red (Johnson R or I, red
# photographic), K = K-band or other infrared (> 1 micron). Note "I" is NOT a
# band: it flags an uncertain identification and is not used here.
NON_V_MAG_NOTE_CODES = ("B", "R", "K")

# Posterior tolerance defining an exact tie with the winning record when
# resolving shared sources after the global assignment.
SHARED_SOURCE_PROB_TIE = 1e-12

# Medan's released code stores all candidate associations out to 15 arcsec for
# constructing the empirical distributions, while a 5-arcsec condition is used
# for the best-match/candidate stage. Keep those roles separate here.
MODEL_RADIUS_ARCSEC = 15.0
ASSIGNMENT_RADIUS_ARCSEC = 5.0
# The posteriors are read from a grid, so two candidates of the same record can
# have exactly the same log-odds (same cell, or both at the clip). The
# assignment solver then picks by index order. A cost of ASSIGNMENT_TIE_EPS per
# arcsec of distance breaks those ties in favour of the closer candidate; it is
# far below any real log-odds difference. Margins below 1e-6 are therefore
# ties broken by distance.
ASSIGNMENT_TIE_EPS = 1e-7
# DR4: all_source_astrometry keeps both sources of a duplication (sources
# within 0.12 arcsec merged by the processing). The loser has
# astrometric_duplicate_source_id != source_id (quality_flag bit 3). Drop it
# where that column was retrieved (the catalog query, g.*).
DROP_DUPLICATE_LOSERS = True
model_radius_deg = MODEL_RADIUS_ARCSEC / 3600.0
assignment_radius_deg = ASSIGNMENT_RADIUS_ARCSEC / 3600.0

displacement_deg = 2.0 / 60.0  # 2 arcmin, as in Medan et al. (2021)

# Empirical Bayesian conditioning.
# The |b| cuts are retained from Medan et al. (2021). WDS is the reference
# catalog here, so the magnitude strata are defined using m_WDS rather than
# candidate Gaia G. The boundaries below are rounded approximately equal-count
# quantiles from the WDS reference-magnitude population.
b_bins = [(0.0, 19.5), (19.5, 41.8), (41.8, 90.1)]
wds_mag_strata = [
    (-np.inf, 10.0),
    (10.0, 11.0),
    (11.0, 12.0),
    (12.0, 13.0),
    (13.0, 15.5),
    (15.5, np.inf),
]

# Angular grid for the 15-arcsec MODEL sample. A fixed width makes the
# smoothing scale explicit and avoids silently changing resolution when radii
# are changed. 0.2 arcsec is also the scale used throughout diagnostic plotting
# in the released Medan implementation.
DIST_BIN_WIDTH = 0.20
dist_bins = np.arange(
    0.0,
    MODEL_RADIUS_ARCSEC + DIST_BIN_WIDTH * 0.5,
    DIST_BIN_WIDTH
)

# Medan excludes the high-separation edge of the displaced angular histogram
# before fitting its linear marginal because the search boundary can distort
# the edge. Their exact source uses a grid-specific hard-coded trimming rule.
# Our TAP cone search has a different edge geometry, so we retain the same
# principle but exclude only the outer 1 arcsec. THIS IS AN EXPLICIT ADAPTATION.
ANGULAR_H0_EDGE_TRIM_ARCSEC = 1.0

# Quasi-color q = G_Gaia - m_WDS. The production support was frozen after the
# full-catalog RAW+DISPLACED distribution was inspected.
DMAG_MIN = -19.0
DMAG_MAX = 22.0
DMAG_BIN_WIDTH = 0.25
_N_DMAG_BINS = int(round((DMAG_MAX - DMAG_MIN) / DMAG_BIN_WIDTH))
dmag_bins = DMAG_MIN + np.arange(_N_DMAG_BINS + 1, dtype=float) * DMAG_BIN_WIDTH

# -----------------------------------------------------------------------------
# Module state (filled during the run; not configuration)
# -----------------------------------------------------------------------------
FIT_AUDIT = []
_ESA_LOGGED_IN = False
_ESA_LOGIN_LOCK = threading.Lock()
_ESA_LAST_RELOGIN = 0.0

# -----------------------------------------------------------------------------
# Medan et al. (2021) smoothing
# -----------------------------------------------------------------------------
def medan_smooth(data):
    """Apply the percentile smoothing used in the supplied Medan code."""
    return percentile_filter(
        data,
        percentile=60,
        size=5
    )


# -----------------------------------------------------------------------------
# WDS parsing
# -----------------------------------------------------------------------------
def parse_wds_components(components_file):
    """Parse the WDS component file into a vectorized pandas DataFrame."""
    print("Parsing WDS file (Vectorized)...")

    with open(components_file, "r", encoding="latin-1") as f:
        lines = [line.rstrip("\n\r") for line in f]
    if not lines:
        raise ValueError("WDS input is empty.")
    for number, line in enumerate(lines, 1):
        # The WDS coordinate fields are fixed-width, but their printed decimal
        # precision can vary and trailing component-type columns may be blank.
        # Require the coordinate fields themselves, then validate their numeric
        # structure and ranges without imposing a particular number of decimals.
        if len(line) < 130:
            raise ValueError(
                f"Malformed WDS record at input line {number}: expected at least 130 characters, got {len(line)}."
            )

        ra = line[112:121].strip()
        dec = line[121:130].strip()
        if (re.fullmatch(r"\d{6}(?:\.\d*)?", ra) is None
                or re.fullmatch(r"[+-]\d{6}(?:\.\d*)?", dec) is None):
            raise ValueError(
                f"Malformed WDS coordinate at input line {number}: RA={ra!r}, Dec={dec!r}"
            )

        hh, mm, ss = int(ra[:2]), int(ra[2:4]), float(ra[4:])
        dd, dm, ds = int(dec[1:3]), int(dec[3:5]), float(dec[5:])

        # WDS fixed-width coordinates can contain a rounded seconds field of
        # exactly 60.0 (e.g. -03 56 60.0). Treat that as the normal sexagesimal
        # carry into the next minute rather than rejecting an otherwise valid
        # coordinate. The arithmetic conversion below already performs that carry.
        if not (0 <= hh < 24 and 0 <= mm < 60 and 0 <= ss <= 60
                and 0 <= dd <= 90 and 0 <= dm < 60 and 0 <= ds <= 60):
            raise ValueError(
                f"Out-of-range WDS coordinate at input line {number}: RA={ra!r}, Dec={dec!r}"
            )

        ra_deg_check = (hh + mm / 60.0 + ss / 3600.0) * 15.0
        dec_abs_check = dd + dm / 60.0 + ds / 3600.0
        if not (ra_deg_check <= 360.0 and dec_abs_check <= 90.0):
            raise ValueError(
                f"Out-of-range WDS coordinate at input line {number}: RA={ra!r}, Dec={dec!r}"
            )

    df = pd.DataFrame({"raw": lines})
    df = df[df["raw"].str.len() >= 130].copy()

    # 1. Identifiers
    df["wds_id"] = df["raw"].str.slice(0, 10).str.strip()
    # WDS fixed columns: discoverer 11-17, components 18-22. A blank component
    # field is the primary, A.
    df["discoverer"] = df["raw"].str.slice(10, 17).str.strip()
    comp = df["raw"].str.slice(17, 22).str.strip()
    df["component"] = comp.where(comp != "", "A")

    # 2. Observations & relative parameters
    df["first_obs"] = pd.to_numeric(df["raw"].str.slice(23, 27), errors="coerce")
    df["last_obs"] = pd.to_numeric(df["raw"].str.slice(28, 32), errors="coerce")
    df["observations"] = pd.to_numeric(df["raw"].str.slice(32, 37), errors="coerce").fillna(0).astype(int)
    df["position_angle"] = pd.to_numeric(df["raw"].str.slice(37, 44), errors="coerce")
    df["separation"] = pd.to_numeric(df["raw"].str.slice(44, 53), errors="coerce")

    # 3. Magnitudes & spectra
    df["mag_primary"] = pd.to_numeric(df["raw"].str.slice(53, 63), errors="coerce").fillna(1234.0)
    df["mag_secondary"] = pd.to_numeric(df["raw"].str.slice(63, 70), errors="coerce").fillna(1234.0)
    df["spectral_type"] = df["raw"].str.slice(70, 80).str.strip()

    # 4. Proper motions. Blank fields stay NaN (unknown); a printed +000+000
    # is a measured value and is kept as zero.
    df["pmra_primary"] = pd.to_numeric(df["raw"].str.slice(80, 84), errors="coerce")
    df["pmdec_primary"] = pd.to_numeric(df["raw"].str.slice(84, 88), errors="coerce")
    df["pmra_secondary"] = pd.to_numeric(df["raw"].str.slice(89, 93), errors="coerce")
    df["pmdec_secondary"] = pd.to_numeric(df["raw"].str.slice(93, 97), errors="coerce")

    # 5. Notes
    df["notes"] = df["raw"].str.slice(106, 112).str.strip()

    # 6. RA components and full string
    df["ra_hh"] = pd.to_numeric(df["raw"].str.slice(112, 114), errors="coerce").fillna(0).astype(int)
    df["ra_mm"] = pd.to_numeric(df["raw"].str.slice(114, 116), errors="coerce").fillna(0).astype(int)
    df["ra_ss"] = pd.to_numeric(df["raw"].str.slice(116, 121), errors="coerce").fillna(0.0)
    df["ra"] = df["raw"].str.slice(112, 121).str.strip()

    # 7. Dec components and full string
    df["dec_sign"] = np.where(df["raw"].str.slice(121, 122) == "-", -1, 1)
    df["dec_deg"] = pd.to_numeric(df["raw"].str.slice(122, 124), errors="coerce").fillna(0).astype(int)
    df["dec_mm"] = pd.to_numeric(df["raw"].str.slice(124, 126), errors="coerce").fillna(0).astype(int)
    df["dec_ss"] = pd.to_numeric(df["raw"].str.slice(126, 130), errors="coerce").fillna(0.0)
    df["dec"] = df["raw"].str.slice(121, 130).str.strip()

    # 8. Component type
    df["component_type"] = df["raw"].str.slice(131, 134).str.strip()

    # Coordinate calculation before spherical propagation.
    df["ra_deg_calc"] = ((
        df["ra_hh"] + df["ra_mm"] / 60.0 + df["ra_ss"] / 3600.0
    ) * 15.0) % 360.0
    df["dec_deg_calc"] = df["dec_sign"] * (
        df["dec_deg"] + df["dec_mm"] / 60.0 + df["dec_ss"] / 3600.0
    )

    # Coordinates were validated before conversion. (0, 0) is a valid direction.

    # Unique ID for tracking.
    df["upload_id"] = np.arange(len(df))
    df = df.drop(columns=["raw"])

    return df


def flag_non_v_magnitudes(wds_df):
    """Flag records whose WDS magnitudes are given in a non-V-like band."""
    pattern = "[" + "".join(NON_V_MAG_NOTE_CODES) + "]"
    wds_df["wds_mag_nonV"] = (
        wds_df["notes"].fillna("").astype(str)
        .str.contains(pattern, regex=True)
        .to_numpy(bool)
    )
    return wds_df


def attach_non_v_flag(table, wds_df):
    """Copy wds_mag_nonV onto a Gaia query table through upload_id.

    Applied after retrieval (and after reading the on-disk cache), so the
    TAP queries and their cache files are unchanged.
    """
    flags = pd.Series(
        wds_df["wds_mag_nonV"].to_numpy(bool),
        index=wds_df["upload_id"].to_numpy(np.int64),
    )
    upload_ids = np.asarray(table["upload_id"], dtype=np.int64)
    table["wds_mag_nonV"] = flags.reindex(upload_ids).fillna(False).to_numpy(bool)
    return table


def refresh_wds_labels(table, wds_df):
    """Copy wds_id and component onto a Gaia query table through upload_id, so
    tables read from the cache carry the labels of the current parsing."""
    ids = np.asarray(table["upload_id"], dtype=np.int64)
    for col in ("wds_id", "component"):
        if col in table.colnames:
            lab = pd.Series(wds_df[col].astype(str).to_numpy(), index=wds_df["upload_id"].to_numpy(np.int64))
            table[col] = lab.reindex(ids).to_numpy(str)
    return table


def drop_duplicate_losers(table, label):
    """DR4: remove the losers of a duplication (astrometric_duplicate_source_id
    set and different from source_id). Tables without that column (the model
    samples, which select few columns) are returned unchanged."""
    col = "astrometric_duplicate_source_id"
    if not DROP_DUPLICATE_LOSERS or col not in table.colnames:
        if DROP_DUPLICATE_LOSERS and GAIA_RELEASE != "dr3":
            print(f"Duplicate losers: column {col} not in the {label} table; kept.")
        return table
    dup = np.ma.asarray(table[col])
    src = np.asarray(table["source_id"], dtype=np.int64)
    has = ~np.ma.getmaskarray(dup)
    loser = has & (np.ma.filled(dup, 0).astype(np.int64) != src)
    print(f"Duplicate losers removed from the {label} table: {int(loser.sum())} of {len(table)} rows.")
    return table[~loser]


def apply_g_star(table):
    """Replace missing or unreliable G by the raw IDU magnitude (G*, DR4).

    About 43 million DR4 sources have no calibrated G (phot_g_mean_mag is
    null) and only raw_g_mean_mag. Following the Gaia DR4 recommendation, G*
    is phot_g_mean_mag unless it is null or unreliable_g is true, in which
    case raw_g_mean_mag is used; an unreliable G without raw_g_mean_mag leaves
    G* null. phot_g_mean_mag is overwritten with G*, so the
    rest of the script is unchanged; the calibrated value is kept in
    phot_g_mean_mag_calibrated and the substitution is flagged in g_from_raw.
    Applied after retrieval (and after reading the cache). No effect on DR3.
    """
    if "raw_g_mean_mag" not in table.colnames:
        return table

    def _float(col):
        return np.ma.filled(np.ma.asarray(table[col], dtype=float), np.nan)

    g_cal = _float("phot_g_mean_mag")
    g_raw = _float("raw_g_mean_mag")
    if "unreliable_g" in table.colnames:
        flag = np.ma.asarray(table["unreliable_g"])
        if flag.dtype.kind in "OSU":
            flag = np.ma.asarray(np.char.lower(np.ma.filled(flag, "").astype(str)) == "true")
        unreliable = np.ma.filled(flag.astype(bool), False)
    else:
        unreliable = np.zeros(len(table), dtype=bool)

    use_raw = (~np.isfinite(g_cal) | unreliable) & np.isfinite(g_raw)
    no_g = unreliable & ~np.isfinite(g_raw)
    table["phot_g_mean_mag_calibrated"] = g_cal
    table["phot_g_mean_mag"] = np.where(use_raw, g_raw, np.where(no_g, np.nan, g_cal))
    table["g_from_raw"] = use_raw
    print(f"G*: raw_g_mean_mag used for {int(use_raw.sum())} of {len(table)} rows; "
          f"{int(no_g.sum())} rows with unreliable G and no raw G left without G*.")
    return table


def _non_v_mask(df):
    """Boolean array: True where the WDS magnitude is not V-like."""
    if "wds_mag_nonV" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return (
        pd.Series(df["wds_mag_nonV"]).astype("boolean").fillna(False)
        .to_numpy(dtype=bool)
    )


# -----------------------------------------------------------------------------
# Spherical propagation
# -----------------------------------------------------------------------------
def propagate_coordinates(wds_df):
    """
    Propagate WDS directions from J2000 to the Gaia reference epoch on the
    celestial sphere.

    This is an explicit adaptation of Medan et al. (2021), who use first-order
    spherical-coordinate propagation equations. Here the same proper-motion
    information is applied as a tangent-plane vector to a unit direction vector,
    then renormalized. This avoids choosing a particular declination in the
    cos(delta) factor and avoids manual pole clipping.

    No distance, parallax, or radial velocity is introduced.
    """
    print("Propagating coordinates on the celestial sphere...")

    dt_years = gaia_epoch - wds_epoch

    # 1. PM inheritance logic: each component uses its own PM when the WDS
    # gives one (including a printed +000+000); otherwise it uses the PM of the
    # other component. A PM that neither component has is taken as zero for the
    # propagation.
    is_sec = (wds_df["component_type"] == "**s").to_numpy()
    pri_ra = wds_df["pmra_primary"].to_numpy(float)
    pri_de = wds_df["pmdec_primary"].to_numpy(float)
    sec_ra = wds_df["pmra_secondary"].to_numpy(float)
    sec_de = wds_df["pmdec_secondary"].to_numpy(float)
    has_pri_pm = np.isfinite(pri_ra) | np.isfinite(pri_de)
    has_sec_pm = np.isfinite(sec_ra) | np.isfinite(sec_de)
    use_sec_pm = np.where(is_sec, has_sec_pm, ~has_pri_pm & has_sec_pm)

    pm_ra_cosdec = np.nan_to_num(np.where(use_sec_pm, sec_ra, pri_ra))
    pm_dec = np.nan_to_num(np.where(use_sec_pm, sec_de, pri_de))

    # 2. WDS 'P' note: arcsec per 100 years -> mas/yr.
    mask_p = wds_df["notes"].str.contains("P", na=False).to_numpy()
    pm_ra_cosdec[mask_p] *= 10.0
    pm_dec[mask_p] *= 10.0

    # 3. Target magnitude used for the Medan-style quasi-color.
    wds_df["wds_mag"] = np.where(
        is_sec,
        wds_df["mag_secondary"],
        wds_df["mag_primary"]
    )

    # 4. Initial direction vector at the WDS epoch.
    alpha = np.radians(wds_df["ra_deg_calc"].to_numpy(float))
    delta = np.radians(wds_df["dec_deg_calc"].to_numpy(float))

    r0 = np.column_stack([
        np.cos(delta) * np.cos(alpha),
        np.cos(delta) * np.sin(alpha),
        np.sin(delta)
    ])

    # Tangent basis vectors.
    e_alpha = np.column_stack([
        -np.sin(alpha),
         np.cos(alpha),
         np.zeros_like(alpha)
    ])

    e_delta = np.column_stack([
        -np.sin(delta) * np.cos(alpha),
        -np.sin(delta) * np.sin(alpha),
         np.cos(delta)
    ])

    # mas -> rad.
    mas_to_rad = np.deg2rad(1.0 / 3_600_000.0)

    tangent_velocity = (
        pm_ra_cosdec[:, None] * e_alpha +
        pm_dec[:, None] * e_delta
    ) * mas_to_rad

    # First-order propagation and renormalization to the unit sphere.
    r1 = r0 + dt_years * tangent_velocity
    r1 /= np.linalg.norm(r1, axis=1)[:, None]

    ra_t = np.degrees(np.arctan2(r1[:, 1], r1[:, 0])) % 360.0
    dec_t = np.degrees(np.arcsin(np.clip(r1[:, 2], -1.0, 1.0)))

    wds_df["ra_wds_propagated"] = ra_t
    wds_df["dec_wds_propagated"] = dec_t

    c_epoch = SkyCoord(
        ra=ra_t * u.deg,
        dec=dec_t * u.deg,
        frame="icrs"
    )
    wds_df["gal_b"] = c_epoch.galactic.b.deg

    wds_df.drop(columns=["ra_deg_calc", "dec_deg_calc"], inplace=True)


# -----------------------------------------------------------------------------
# Gaia candidate retrieval
# -----------------------------------------------------------------------------
def get_displaced_coordinates(ra_deg, dec_deg):
    """
    Apply the Medan et al. (2021) 2-arcmin displaced-control offset.
    """
    ra_deg = np.asarray(ra_deg, dtype=float)
    dec_deg = np.asarray(dec_deg, dtype=float)

    coords = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")

    position_angle = np.where(dec_deg >= 0.0, 180.0, 0.0) * u.deg
    displaced = coords.directional_offset_by(
        position_angle,
        displacement_deg * u.deg
    )

    return displaced.ra.deg, displaced.dec.deg

def _short_error(exc, max_len=300):
    """One-line summary of a TAP error. The archive answers server errors with a
    full HTML page and Java stack trace; keep only the root-cause message."""
    import html as _html
    import re as _re
    text = _html.unescape(str(exc))
    found = _re.findall(r"(?:ERROR|Exception|Error):?\s[^<\n\[]{5,}", text)
    msg = found[-1] if found else text.splitlines()[0] if text else type(exc).__name__
    msg = " ".join(msg.split())
    return msg if len(msg) <= max_len else msg[:max_len] + "..."


def _with_retries(label, batch_num, n_batches, query_fn):
    """Run one batch query, retrying it up to TAP_MAX_ATTEMPTS times."""
    for attempt in range(1, TAP_MAX_ATTEMPTS + 1):
        try:
            result = query_fn()
        except Exception as exc:
            if attempt == TAP_MAX_ATTEMPTS:
                raise RuntimeError(
                    f"{label} Gaia TAP failed on batch {batch_num} after {attempt} attempts."
                ) from exc
            print(f"  {label} error on Batch {batch_num}: {_short_error(exc)}. "
                  f"Retrying {attempt}/{TAP_MAX_ATTEMPTS - 1}...")
            time.sleep(TAP_RETRY_WAIT_S)
            continue
        print(f"  [{label}] Batch {batch_num} / {n_batches} matched {len(result)} sources.")
        return result


def _spread_bits(v):
    """Put the bits of v (< 2**16) in the even bit positions."""
    v = v.astype(np.int64)
    out = np.zeros_like(v)
    for b in range(16):
        out |= ((v >> b) & 1) << (2 * b)
    return out

def healpix_nest_level12(ra_deg, dec_deg):
    """HEALPix nested pixel index at Nside = 4096 (level 12), pure numpy."""
    nside = 4096
    z = np.sin(np.radians(dec_deg))
    za = np.abs(z)
    tt = np.mod(np.radians(ra_deg) / (np.pi / 2), 4.0)
    face = np.empty(z.shape, np.int64); ix = np.empty(z.shape, np.int64); iy = np.empty(z.shape, np.int64)
    eq = za <= 2.0 / 3.0
    # equatorial region
    t1 = nside * (0.5 + tt[eq]); t2 = nside * z[eq] * 0.75
    jp = (t1 - t2).astype(np.int64); jm = (t1 + t2).astype(np.int64)
    ifp = jp // nside; ifm = jm // nside
    face[eq] = np.where(ifp == ifm, ifp | 4, np.where(ifp < ifm, ifp, ifm + 8))
    ix[eq] = jm & (nside - 1); iy[eq] = nside - (jp & (nside - 1)) - 1
    # polar caps
    po = ~eq
    ntt = np.minimum(tt[po].astype(np.int64), 3); tp = tt[po] - ntt
    tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
    jp = np.minimum((tp * tmp).astype(np.int64), nside - 1)
    jm = np.minimum(((1.0 - tp) * tmp).astype(np.int64), nside - 1)
    north = z[po] >= 0
    face[po] = np.where(north, ntt, ntt + 8)
    ix[po] = np.where(north, nside - jm - 1, jp)
    iy[po] = np.where(north, nside - jp - 1, jm)
    return face * nside * nside + _spread_bits(ix) + (_spread_bits(iy) << 1)

def cone_pixels_level12(ra_deg, dec_deg, radius_arcsec, step_arcsec=8.0):
    """Level-12 nested pixels touched by a cone, by sampling the disc on a grid
    (spacing step_arcsec, far below the ~50" pixel size) plus its rim.
    Returns (row index into the inputs, pixel) pairs, unique per row."""
    ra0 = np.radians(np.asarray(ra_deg, float)); d0 = np.radians(np.asarray(dec_deg, float))
    r = radius_arcsec
    g = np.arange(-r, r + 1e-9, step_arcsec)
    gx, gy = np.meshgrid(g, g)
    inside = gx**2 + gy**2 <= r * r
    ang = np.linspace(0, 2 * np.pi, max(16, int(2 * np.pi * r / step_arcsec)), endpoint=False)
    xi = np.radians(np.concatenate([gx[inside], r * np.cos(ang)]) / 3600.0)
    eta = np.radians(np.concatenate([gy[inside], r * np.sin(ang)]) / 3600.0)
    rho = np.hypot(xi, eta); c = np.arctan(rho)
    sinc, cosc = np.sin(c), np.cos(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(rho > 0, eta / rho, 0.0)
    sd, cd = np.sin(d0)[:, None], np.cos(d0)[:, None]
    dec = np.arcsin(np.clip(cosc * sd + ratio * sinc * cd, -1, 1))
    ra = ra0[:, None] + np.arctan2(xi * sinc, rho * cd * cosc - eta * sd * sinc)
    pix = healpix_nest_level12(np.degrees(ra).ravel(), np.degrees(dec).ravel()).reshape(dec.shape)
    rows = np.repeat(np.arange(len(ra0)), pix.shape[1])
    pairs = np.unique(np.stack([rows, pix.ravel()], axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1]


def _expand_by_source_id_ranges(batch_table, radius_deg):
    """One row per (target, HEALPix level-12 pixel touched by its widened cone),
    with the source_id range [id_lo, id_hi] of that pixel. The disc is sampled
    one grid step beyond radius + margin, so the margin is a lower bound."""
    step = 8.0
    rows, pix = cone_pixels_level12(
        np.asarray(batch_table["ra_target"], float),
        np.asarray(batch_table["dec_target"], float),
        radius_deg * 3600.0 + SOURCE_ID_MARGIN_ARCSEC + step, step_arcsec=step)
    out = batch_table[rows]
    out["id_lo"] = pix << 35
    out["id_hi"] = ((pix + 1) << 35) - 1
    return out


def _worker_esa(batch_table, radius_deg, gaia_select, gaia_table, joins=""):
    """Asynchronous ESA query for one batch."""
    distance = """DISTANCE(
            POINT('ICRS', u.ra_target, u.dec_target),
            POINT('ICRS', g.ra, g.dec)
        ) * 3600.0 AS dist_arcsec"""
    # The Gaia position is the POINT and the uploaded target the CIRCLE.
    cone = f"""1 = CONTAINS(
        POINT('ICRS', g.ra, g.dec),
        CIRCLE('ICRS', u.ra_target, u.dec_target, {radius_deg})
    )"""
    if ESA_SOURCE_ID_RANGE_JOIN:
        batch_table = _expand_by_source_id_ranges(batch_table, radius_deg)
        on = f"g.source_id BETWEEN u.id_lo AND u.id_hi AND {cone}"
    else:
        on = cone
    adql_query = f"""
    SELECT
        u.upload_id, u.wds_id, u.component, u.wds_mag, u.gal_b,
        {gaia_select},
        {distance}
    FROM TAP_UPLOAD.my_table AS u
    JOIN {gaia_table} AS g
    ON {on}
    {joins}
    """
    return _esa_async(adql_query, batch_table)


class _ThreadAwareStdout:
    """sys.stdout wrapper that drops output from threads inside _quiet_stdout().
    contextlib.redirect_stdout replaces sys.stdout for the whole process, so
    with several worker threads it swallows the other threads' messages (and
    can leave stdout redirected for good)."""

    def __init__(self, stream):
        self._stream = stream
        self._local = threading.local()

    def quiet(self):
        return getattr(self._local, "depth", 0) > 0

    def write(self, text):
        return len(text) if self.quiet() else self._stream.write(text)

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextlib.contextmanager
def _quiet_stdout():
    """Silence prints of the current thread only (astroquery prints whole HTML
    error pages when a poll fails)."""
    if not isinstance(sys.stdout, _ThreadAwareStdout):
        sys.stdout = _ThreadAwareStdout(sys.stdout)
    local = sys.stdout._local
    local.depth = getattr(local, "depth", 0) + 1
    try:
        yield
    finally:
        local.depth -= 1


def _esa_async(adql, upload_table):
    """Run one asynchronous ESA job with an uploaded table.

    The job is submitted once and then polled. An error while polling (the
    archive often answers 500 under load while the job keeps running on the
    server) does not resubmit the query: the same job is polled again. Only a
    job that ends in ERROR or ABORTED, or that exceeds ESA_JOB_MAX_WAIT_S,
    counts as a failure (and is retried by _with_retries with a new job).
    With ESA_DELETE_JOBS the job is deleted from the archive at the end;
    otherwise it stays listed in the account. A job given up on is aborted.
    """
    try:
        job = Gaia.launch_job_async(query=adql, upload_resource=upload_table,
                                    upload_table_name="my_table", background=True)
    except Exception as exc:
        if not _is_auth_error(exc):
            raise
        esa_relogin()
        job = Gaia.launch_job_async(query=adql, upload_resource=upload_table,
                                    upload_table_name="my_table", background=True)
    t0 = time.time()
    last_note = 0.0
    finished = False
    try:
        while True:
            try:
                # astroquery prints the whole HTML error page on a failed poll.
                with _quiet_stdout():
                    phase = str(job.get_phase(update=True)).upper()
            except Exception as exc:
                phase = None
                if _is_auth_error(exc):
                    esa_relogin()
                if time.time() - last_note > 600:
                    print(f"    (job {job.jobid}: poll failed, still waiting: {_short_error(exc, 150)})")
                    last_note = time.time()
            if phase == "COMPLETED":
                finished = True
                return _esa_download(job)
            if phase in ("ERROR", "ABORTED"):
                finished = True
                raise RuntimeError(f"ESA job {job.jobid} ended in phase {phase}")
            if time.time() - t0 > ESA_JOB_MAX_WAIT_S:
                raise TimeoutError(f"ESA job {job.jobid} not finished after {ESA_JOB_MAX_WAIT_S} s "
                                   f"(last phase {phase})")
            time.sleep(ESA_POLL_INTERVAL_S)
    finally:
        try:
            with _quiet_stdout():
                if ESA_DELETE_JOBS:
                    Gaia.remove_jobs([job.jobid])     # also stops a job still running
                elif not finished:
                    # UWS allows ABORT only for PENDING jobs; a job already
                    # EXECUTING is left to the archive's own time limit.
                    if str(job.get_phase(update=True)).upper() == "PENDING":
                        job.abort()
        except Exception as exc:
            print(f"Warning: could not delete/abort ESA job {getattr(job, 'jobid', '?')}: "
                  f"{_short_error(exc, 150)}")


def _esa_download(job, attempts=ESA_DOWNLOAD_ATTEMPTS, wait_s=ESA_DOWNLOAD_WAIT_S):
    """Download the results of a COMPLETED job, retrying transient errors."""
    for k in range(1, attempts + 1):
        try:
            with _quiet_stdout():
                return job.get_results()
        except Exception as exc:
            if k == attempts:
                raise
            if _is_auth_error(exc):
                esa_relogin()
            print(f"    (job {job.jobid}: download failed, retrying: {_short_error(exc, 150)})")
            time.sleep(wait_s)


def _batch_bounds(n, max_size):
    """Split n rows into consecutive batches of at most max_size rows, in a
    number of batches that is a multiple of MAX_TAP_THREADS (so that every round
    of parallel queries is full) and of nearly equal size. E.g. 260 000 rows with
    max_size 50 000 and 5 threads: 10 batches of 26 000 (two full rounds) instead
    of 6 batches of 50 000 (a full round plus one batch alone). Returns a list of
    (start, stop) pairs in order."""
    if n <= 0:
        return []
    if not BALANCE_BATCHES:
        return [(i, min(i + max_size, n)) for i in range(0, n, max_size)]
    rounds = int(np.ceil(n / (MAX_TAP_THREADS * max_size)))
    n_batches = min(n, rounds * MAX_TAP_THREADS)
    size = int(np.ceil(n / n_batches))
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def _run_batches(label, upload_table, batch_size, worker):
    """Run all batches in parallel (see _batch_bounds; batch_size is the largest
    batch). The batches are stacked in batch order, not in order of completion,
    so that row_id is the same in every run whatever the batch boundaries."""
    bounds = _batch_bounds(len(upload_table), batch_size)
    n_batches = len(bounds)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_TAP_THREADS) as executor:
        futures = {}
        for batch_num, (i, j) in enumerate(bounds, start=1):
            batch_table = upload_table[i:j]
            query_fn = (lambda bt=batch_table: worker(bt))
            futures[executor.submit(_with_retries, label, batch_num, n_batches, query_fn)] = batch_num
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()

    if not results:
        return Table()
    stacked_table = vstack([results[k] for k in sorted(results)], metadata_conflicts="silent")
    stacked_table["row_id"] = np.arange(len(stacked_table))
    return stacked_table


def read_env_file(path=ENV_FILE):
    """Read KEY=VALUE lines from a .env file. Blank lines and lines starting with
    '#' are ignored, and matching quotes around a value are removed. Returns an
    empty dictionary if the file does not exist."""
    values = {}
    if not os.path.isfile(path):
        return values
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key] = value
    return values


def _is_auth_error(exc):
    """True for an HTTP 401 (the archive session expired or was dropped)."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status == 401 or "401" in str(exc).split(":")[0] or str(exc).strip() == "401"


def esa_relogin():
    """Log in again after a 401: the archive drops sessions when it restarts or
    is overloaded, and every later request of the run would fail. At most one
    new login per ESA_RELOGIN_MIN_INTERVAL_S, shared by all worker threads."""
    global _ESA_LOGGED_IN, _ESA_LAST_RELOGIN
    with _ESA_LOGIN_LOCK:
        if time.time() - _ESA_LAST_RELOGIN < ESA_RELOGIN_MIN_INTERVAL_S:
            return
        _ESA_LAST_RELOGIN = time.time()
        _ESA_LOGGED_IN = False
    print("ESA session rejected (401): logging in again.")
    esa_login()


def esa_login():
    """Log in to the ESA Gaia archive once per run, with the credentials of the
    .env file (ENV_FILE) or of the environment. Does nothing if ESA_LOGIN is
    False, apart from a warning about the anonymous limits."""
    global _ESA_LOGGED_IN
    if _ESA_LOGGED_IN:
        return
    if not ESA_LOGIN:
        print("Warning: querying the ESA Gaia archive anonymously (ESA_LOGIN = False); "
              "the anonymous limits may truncate the batches.")
        _ESA_LOGGED_IN = True
        return
    env = read_env_file()
    user = os.environ.get("GAIA_USER") or env.get("GAIA_USER")
    password = os.environ.get("GAIA_PASSWORD") or env.get("GAIA_PASSWORD")
    if not (user and password):
        raise RuntimeError(
            "The ESA backend requires a Gaia archive account: add GAIA_USER and "
            f"GAIA_PASSWORD to {ENV_FILE}."
        )
    # Log in to the TAP server only. Gaia.login() also logs in to the archive's
    # data server (DataLink downloads), which this script never uses, and a
    # failure there would stop the run. Connection errors are retried.
    for attempt in range(1, TAP_MAX_ATTEMPTS + 1):
        try:
            TapPlus.login(Gaia, user=user, password=password)
            break
        except Exception as exc:
            if attempt == TAP_MAX_ATTEMPTS:
                raise
            print(f"ESA login failed ({type(exc).__name__}: {exc}); "
                  f"retrying in {TAP_RETRY_WAIT_S} s ({attempt}/{TAP_MAX_ATTEMPTS - 1})")
            time.sleep(TAP_RETRY_WAIT_S)
    _ESA_LOGGED_IN = True
    print(f"Logged in to the ESA Gaia archive as {user}.")


def query_gaia_batches_esa(wds_df, is_displaced=False, model_sample=False):
    """Multithreaded ESA Gaia Archive Query (logs in first; see ESA_LOGIN)."""
    esa_login()
    df_upload = wds_df[
        ["upload_id", "wds_id", "component", "ra_wds_propagated", "dec_wds_propagated", "wds_mag", "gal_b"]
    ].copy()
    df_upload.rename(
        columns={"ra_wds_propagated": "ra_target", "dec_wds_propagated": "dec_target"},
        inplace=True
    )

    if is_displaced:
        ra_disp, dec_disp = get_displaced_coordinates(
            df_upload["ra_target"].to_numpy(float),
            df_upload["dec_target"].to_numpy(float)
        )
        df_upload["ra_target"] = ra_disp
        df_upload["dec_target"] = dec_disp

    upload_table = Table.from_pandas(df_upload)

    if is_displaced:
        radius_deg = model_radius_deg
        full_gaia_columns = False
        mode_str = f"DISPLACED MODEL ({radius_deg * 3600:g} arcsec, Background)"
    elif model_sample:
        radius_deg = model_radius_deg
        full_gaia_columns = False
        mode_str = f"RAW MODEL ({radius_deg * 3600:g} arcsec, True+Background)"
    else:
        radius_deg = assignment_radius_deg
        full_gaia_columns = True
        mode_str = f"RAW CATALOG ({radius_deg * 3600:g} arcsec, full Gaia output)"

    batch_size = ESA_BATCH_SIZE
    print(f"\n--- Starting Parallel Gaia TAP Queries from ESA: {mode_str} ---")

    gaia_table = GAIA["esa_table"]
    gaia_select = GAIA["full_select"] if full_gaia_columns else GAIA["model_select"]
    joins = (GAIA["full_joins"] if full_gaia_columns else GAIA["model_joins"]) + " " + GAIA["where"]

    print(f"Gaia {GAIA_RELEASE.upper()}: {gaia_table}")
    if not full_gaia_columns:
        print("Model query: requesting minimal Gaia columns only.")

    return _run_batches(
        "ESA", upload_table, batch_size,
        lambda bt: _worker_esa(bt, radius_deg, gaia_select, gaia_table, joins),
    )


def _worker_ari(batch_table, radius_deg, gaia_select, gaia_table, joins=""):
    """Asynchronous ARI Heidelberg query for one batch."""
    tap = TapPlus(url=ARI_TAP_URL)
    adql_query = f"""
    SELECT
        u.upload_id, u.wds_id, u.component, u.wds_mag, u.gal_b,
        {gaia_select},
        DISTANCE(
            POINT('', g.ra, g.dec),
            POINT('', u.ra_target, u.dec_target)
        ) * 3600.0 AS dist_arcsec
    FROM TAP_UPLOAD.my_table AS u
    JOIN {gaia_table} AS g
    ON CONTAINS(
        POINT('', g.ra, g.dec),
        CIRCLE('', u.ra_target, u.dec_target, {radius_deg:.12f})
    ) = 1
    {joins}
    """
    job = tap.launch_job_async(
        query=adql_query,
        upload_resource=batch_table,
        upload_table_name="my_table"
    )
    return job.get_results()


def query_gaia_batches_ari(wds_df, is_displaced=False, model_sample=False):
    """Multithreaded ARI Heidelberg Gaia TAP Query."""
    df_upload = wds_df[
        ["upload_id", "wds_id", "component", "ra_wds_propagated", "dec_wds_propagated", "wds_mag", "gal_b"]
    ].copy()
    df_upload.rename(
        columns={"ra_wds_propagated": "ra_target", "dec_wds_propagated": "dec_target"},
        inplace=True
    )

    if is_displaced:
        ra_disp, dec_disp = get_displaced_coordinates(
            df_upload["ra_target"].to_numpy(float),
            df_upload["dec_target"].to_numpy(float)
        )
        df_upload["ra_target"] = ra_disp
        df_upload["dec_target"] = dec_disp

    upload_table = Table.from_pandas(df_upload)

    if is_displaced:
        radius_deg = model_radius_deg
        full_gaia_columns = False
        mode_str = f"DISPLACED MODEL ({radius_deg * 3600:g} arcsec, Background)"
    elif model_sample:
        radius_deg = model_radius_deg
        full_gaia_columns = False
        mode_str = f"RAW MODEL ({radius_deg * 3600:g} arcsec, True+Background)"
    else:
        radius_deg = assignment_radius_deg
        full_gaia_columns = True
        mode_str = f"RAW CATALOG ({radius_deg * 3600:g} arcsec, full Gaia output)"

    batch_size = ARI_BATCH_SIZE
    
    gaia_table = GAIA["ari_table"] if full_gaia_columns else GAIA["ari_model_table"]
    gaia_select = GAIA["full_select"] if full_gaia_columns else GAIA["model_select"]
    joins = (GAIA["full_joins"] if full_gaia_columns else GAIA["model_joins"]) + " " + GAIA["where"]

    print(f"\n--- Starting Parallel Gaia TAP Queries from ARI Heidelberg: {mode_str} ---")
    print(f"Gaia {GAIA_RELEASE.upper()}; ARI table: {gaia_table}; TAP_UPLOAD batch size: {batch_size}; "
          f"Workers: {MAX_TAP_THREADS}")
    if not full_gaia_columns:
        print("Model query: requesting minimal Gaia columns.")

    return _run_batches(
        "ARI", upload_table, batch_size,
        lambda bt: _worker_ari(bt, radius_deg, gaia_select, gaia_table, joins),
    )


def query_gaia_selected_backend(wds_df, backend, is_displaced=False, model_sample=False):
    """Dispatch one Gaia query stage to ARI Heidelberg or the ESA Gaia Archive."""
    backend = str(backend).strip().lower()

    if backend == "ari":
        return query_gaia_batches_ari(
            wds_df,
            is_displaced=is_displaced,
            model_sample=model_sample,
        )
    if backend == "esa":
        return query_gaia_batches_esa(
            wds_df,
            is_displaced=is_displaced,
            model_sample=model_sample,
        )

    raise ValueError(
        f"Unknown Gaia backend {backend!r}. Choose 'ari' or 'esa'."
    )


# -----------------------------------------------------------------------------
# On-disk cache for Gaia queries
# -----------------------------------------------------------------------------


def _file_fingerprint(path, n_chars=12):
    """Return the first n_chars of the SHA-256 digest of an input file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        # Read in 1 MiB chunks so large WDS files never load fully into memory.
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:n_chars]


def _launch_upload_query(backend, adql, upload_table):
    """Asynchronous query with an uploaded table on the selected backend."""
    if backend == "esa":
        esa_login()
        return _esa_async(adql, upload_table)
    else:
        tap = TapPlus(url=ARI_TAP_URL)
        job = tap.launch_job_async(query=adql, upload_resource=upload_table,
                                   upload_table_name="my_table")
    return job.get_results()


def _dr3_cone_fallback(final_df, backend, mapped_ids, used_dr3):
    """Closest gaiadr3.gaia_source source within DR3_POSITION_MATCH_MAS of the
    DR4 position propagated to J2016.0, for the assigned sources not in
    mapped_ids. DR3 sources in used_dr3 are excluded, and each DR3 source is
    given to one DR4 source only (the closest). Same source_id-range join as
    the cone searches (DR3 and DR4 identifiers share the HEALPix encoding)."""
    cols = {"source_id": "assigned_source_id", "ra": "assigned_ra", "dec": "assigned_dec",
            "pmra": "assigned_pmra", "pmdec": "assigned_pmdec", "g4": "assigned_phot_g_mean_mag"}
    if not all(c in final_df.columns for c in cols.values()):
        print("  [DR3 cone] assigned position columns missing; skipped.")
        return pd.DataFrame()
    pos = pd.DataFrame({k: pd.to_numeric(final_df[c], errors="coerce") for k, c in cols.items()
                        if k != "source_id"})
    pos["source_id"] = pd.to_numeric(final_df[cols["source_id"]], errors="coerce").astype("Int64")
    pos = pos.dropna(subset=["source_id", "ra", "dec"]).drop_duplicates("source_id")
    pos = pos[~pos["source_id"].astype("int64").isin(mapped_ids)]
    if not len(pos):
        return pd.DataFrame()
    dt = 2016.0 - 2017.5
    dec16 = pos["dec"] + pos["pmdec"].fillna(0.0) * dt / 3.6e6
    ra16 = pos["ra"] + pos["pmra"].fillna(0.0) * dt / 3.6e6 / np.cos(np.radians(pos["dec"]))
    radius_deg = DR3_POSITION_MATCH_MAS / 3.6e6
    adql = f"""
    SELECT u.source_id, g.source_id AS dr3_source_id, g.phot_g_mean_mag AS dr3_g,
           DISTANCE(POINT('ICRS', u.ra_target, u.dec_target), POINT('ICRS', g.ra, g.dec))
               * 3600000.0 AS angular_distance
    FROM TAP_UPLOAD.my_table AS u
    JOIN gaiadr3.gaia_source AS g
    ON g.source_id BETWEEN u.id_lo AND u.id_hi
       AND 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', u.ra_target, u.dec_target, {radius_deg}))
    """
    src = pos["source_id"].astype("int64").to_numpy()
    print(f"  [DR3 cone] {len(src)} sources without a DR3 match in {GAIA['dr3_neighbourhood']}; "
          f"cone search of {DR3_POSITION_MATCH_MAS:g} mas in gaiadr3.gaia_source...")
    uploads = []
    for i, j in _batch_bounds(len(src), DR3_CONE_BATCH_SIZE):
        sl = slice(i, j)
        t = Table({"source_id": src[sl], "ra_target": ra16.to_numpy()[sl], "dec_target": dec16.to_numpy()[sl]})
        uploads.append(_expand_by_source_id_ranges(t, radius_deg))
    c = _parallel_upload("DR3 cone", uploads, backend, adql)
    if not len(c):
        return pd.DataFrame()
    c["source_id"] = c["source_id"].astype("int64")
    c["dr3_source_id"] = c["dr3_source_id"].astype("int64")
    c = c.drop_duplicates(["source_id", "dr3_source_id"])     # a target can appear in several pixels
    g4 = pos.set_index(pos["source_id"].astype("int64"))["g4"]
    c["magnitude_difference"] = c["source_id"].map(g4).to_numpy(float) - pd.to_numeric(c["dr3_g"], errors="coerce")
    c = c[~c["dr3_source_id"].isin(used_dr3)]
    c = c.sort_values("angular_distance").drop_duplicates("source_id").drop_duplicates("dr3_source_id")
    return c[["source_id", "dr3_source_id", "angular_distance", "magnitude_difference"]]


def attach_dr3_source_ids(final_df, backend):
    """DR4 only: add the DR3 source_id of every Gaia source in the catalog,
    using dr3_neighbourhood. New columns, for the assigned, best, shared and
    effective sources:
      <prefix>_dr3_source_id   DR3 identifier ('' if none)
      <prefix>_dr3_match       'probable' (probable_match true; if several, the
                               closest), 'position' (closest dr3_neighbourhood
                               row within DR3_POSITION_MATCH_MAS), 'cone' (cone
                               search in gaiadr3.gaia_source, see
                               DR3_MAP_CONE_FALLBACK) or ''
    The cone search needs the DR4 position, so it covers only sources assigned
    to some record (and therefore the shared and effective sources, which are
    assigned to another record). A best source that is not assigned to any
    record gets its DR3 identifier from dr3_neighbourhood only.
      <prefix>_dr3_dist_mas    angular distance to that DR3 source
      <prefix>_dr3_dmag        G(DR4) - G(DR3) for that DR3 source
    They link the catalog to El-Badry et al. (2021) and to the USNO
    associations, which use DR3 identifiers."""
    table_name = GAIA["dr3_neighbourhood"]
    if not table_name:
        return final_df
    prefixes = [c[:-len("_source_id")] for c in ("assigned_source_id", "best_source_id",
                                                 "shared_source_id", "effective_source_id")
                if c in final_df.columns]
    ids = pd.unique(pd.concat([pd.to_numeric(final_df[f"{p}_source_id"], errors="coerce")
                               for p in prefixes]).dropna().astype("int64"))
    ids = np.sort(ids)
    print(f"\nMapping {len(ids)} Gaia {GAIA_RELEASE.upper()} sources to DR3 via {table_name}...")
    adql = f"""
    SELECT u.source_id, n.dr3_source_id, n.angular_distance, n.magnitude_difference,
           n.probable_match
    FROM TAP_UPLOAD.my_table AS u
    JOIN {table_name} AS n ON n.source_id = u.source_id
    """
    cols = ["source_id", "dr3_source_id", "angular_distance", "magnitude_difference", "probable_match"]
    m = _upload_lookup(ids, backend, "DR3 map", adql)
    if not len(m):
        m = pd.DataFrame(columns=cols)
    m["source_id"] = m["source_id"].astype("int64")
    m["dr3_source_id"] = m["dr3_source_id"].astype("int64")
    m["angular_distance"] = pd.to_numeric(m["angular_distance"], errors="coerce")
    m["magnitude_difference"] = pd.to_numeric(m["magnitude_difference"], errors="coerce")
    m["probable_match"] = m["probable_match"].astype(str).str.strip().str.lower().isin(["true", "1", "t"])
    m = m.sort_values(["source_id", "angular_distance"])

    prob = m[m["probable_match"]]
    n_multiple = int(prob.duplicated("source_id").sum())
    best = prob.drop_duplicates("source_id").assign(rule="probable")
    if DR3_MAP_POSITION_FALLBACK:
        # Closest neighbour within the radius of the sources without a probable
        # match; then one DR4 source per DR3 source (probable matches first,
        # then the closest fallback).
        rest = m[~m["source_id"].isin(best["source_id"])
                 & (m["angular_distance"] < DR3_POSITION_MATCH_MAS)].drop_duplicates("source_id")
        rest = rest[~rest["dr3_source_id"].isin(best["dr3_source_id"])]
        rest = rest.sort_values("angular_distance").drop_duplicates("dr3_source_id")
        best = pd.concat([best, rest.assign(rule="position")], ignore_index=True)
    if DR3_MAP_CONE_FALLBACK:
        cone = _dr3_cone_fallback(final_df, backend, set(best["source_id"].astype("int64")),
                                  set(best["dr3_source_id"].astype("int64")))
        if len(cone):
            best = pd.concat([best, cone.assign(rule="cone")], ignore_index=True)
    # Python-int lookup: Series.map would pass the 19-digit identifiers through
    # float64 when the column has missing values, and round them.
    lookup = {int(r.source_id): (int(r.dr3_source_id), r.rule, r.angular_distance, r.magnitude_difference)
              for r in best.itertuples(index=False)}
    for p in prefixes:
        src = pd.to_numeric(final_df[f"{p}_source_id"], errors="coerce").astype("Int64")
        hit = [None if v is pd.NA else lookup.get(int(v)) for v in src]
        final_df[f"{p}_dr3_source_id"] = pd.array([h[0] if h else None for h in hit], dtype="Int64")
        final_df[f"{p}_dr3_match"] = [h[1] if h else "" for h in hit]
        final_df[f"{p}_dr3_dist_mas"] = [h[2] if h else np.nan for h in hit]
        final_df[f"{p}_dr3_dmag"] = [h[3] if h else np.nan for h in hit]
    n_prob = int((best["rule"] == "probable").sum()); n_pos = int((best["rule"] == "position").sum())
    n_cone = int((best["rule"] == "cone").sum())
    n_same = int((best["source_id"].to_numpy(np.int64) == best["dr3_source_id"].to_numpy(np.int64)).sum())
    no_rows = len(ids) - int(m["source_id"].nunique())
    print(f"  probable DR3 match: {n_prob} of {len(ids)}; positional fallback (<{DR3_POSITION_MATCH_MAS:g} mas): "
          f"{n_pos}; cone search in gaiadr3.gaia_source: {n_cone}; without a DR3 identifier: {len(ids) - len(best)}; "
          f"not in dr3_neighbourhood: {no_rows}; same source_id as in DR3: {n_same}; "
          f"sources with several probable matches (closest kept): {n_multiple}")
    return final_df


def _parallel_upload(label, uploads, backend, adql):
    """Run an ADQL query once per uploaded table (TAP_UPLOAD.my_table), up to
    MAX_TAP_THREADS at a time, each with retries. Results are concatenated in
    the order of the uploads; empty results are skipped (an empty batch would
    turn int64 ids into float)."""
    n = len(uploads)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_TAP_THREADS) as executor:
        futures = {executor.submit(_with_retries, label, k + 1, n,
                                   lambda up=up: _launch_upload_query(backend, adql, up)): k
                   for k, up in enumerate(uploads)}
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result().to_pandas()
    parts = [results[k] for k in sorted(results) if len(results[k])]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _lookup_paths(base, version):
    stem = base if version == 0 else f"{base}_upd{version}"
    return stem + ".pkl", stem + ".ids.npy"


def _upload_lookup(ids, backend, label, adql):
    """Run an ADQL query joined to TAP_UPLOAD.my_table (source_id) in batches
    of at most DR3_MAP_BATCH_SIZE identifiers (see _batch_bounds), MAX_TAP_THREADS
    batches at a time, with an on-disk cache by source_id.

    The query must select the uploaded identifier as u.source_id or
    u.source_id AS sid. A Gaia release is a frozen catalog, so the rows of a
    source_id are always the same: the cache keeps the rows and the list of
    identifiers already queried (with or without rows), and only the
    identifiers not yet queried are sent. The cache key combines the ADQL text,
    the release and the backend. When new identifiers are queried, the result
    is written to a new file (_upd1, _upd2, ...) with its identifier list;
    nothing is overwritten or deleted. The rows of the requested identifiers
    are returned."""
    ids = np.unique(np.asarray(ids, dtype=np.int64))
    key = hashlib.sha1(f"{GAIA_RELEASE}|{backend}|{' '.join(adql.split())}".encode()).hexdigest()[:12]
    slug = re.sub(r"\W+", "_", label).strip("_")
    base = os.path.join(CACHE_DIR, f"lookup_{slug}_{GAIA_RELEASE}_{backend}_{key}{CACHE_NAME_TAG}")

    version = -1
    while os.path.exists(_lookup_paths(base, version + 1)[0]):
        version += 1
    if version >= 0:
        rows_path, ids_path = _lookup_paths(base, version)
        cached = pd.read_pickle(rows_path)
        cached_ids = np.load(ids_path)
    else:
        cached, cached_ids = pd.DataFrame(), np.array([], dtype=np.int64)

    missing = np.setdiff1d(ids, cached_ids)
    if len(missing):
        if version >= 0:
            print(f"  [{label}] cache: {len(ids) - len(missing)} of {len(ids)} identifiers; "
                  f"querying {len(missing)}")
        uploads = [Table({"source_id": missing[i:j]})
                   for i, j in _batch_bounds(len(missing), DR3_MAP_BATCH_SIZE)]
        new = _parallel_upload(label, uploads, backend, adql)
        parts = [d for d in (cached, new) if len(d)]
        cached = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        cached_ids = np.union1d(cached_ids, missing)
        os.makedirs(CACHE_DIR, exist_ok=True)
        rows_path, ids_path = _lookup_paths(base, version + 1)
        np.save(ids_path, cached_ids)        # written first: a file set counts only once its .pkl exists
        cached.to_pickle(rows_path)
    else:
        print(f"  [{label}] cache: all {len(ids)} identifiers")

    if not len(cached):
        return cached
    id_col = "sid" if "sid" in cached.columns else "source_id"
    return cached[cached[id_col].astype("int64").isin(ids)].reset_index(drop=True)


def attach_adopted_values(final_df, backend):
    """DR4 only: for the assigned source of every component, the values of the
    tables in GAIA["adopted_tables"], by source_id:
      assigned_gs_<col>   gaia_source: astrometry and radial velocity as
                          consolidated by Gaia, with astrometry_origin and
                          radial_velocity_origin (the table each comes from:
                          all_source_astrometry, nss_two_body_orbit,
                          nss_acceleration_astro, ...; all_source_rvs,
                          nss_two_body_orbit, ...), and external_apparent_grvs
      assigned_<col>      all_source_rvs (RV-variability statistics) and ap_xp
                          (FLAME mass and gravitational redshift)
    Empty where the source is not in that table. summary.py adopts the
    gaia_source values and keeps the single-star ones apart. A table whose
    query fails is skipped with a warning (its columns are then absent)."""
    tables = GAIA.get("adopted_tables")
    if not tables or "assigned_source_id" not in final_df.columns:
        return final_df
    ids = np.sort(pd.unique(pd.to_numeric(final_df["assigned_source_id"], errors="coerce")
                            .dropna().astype("int64")))
    src = pd.to_numeric(final_df["assigned_source_id"], errors="coerce").astype("Int64")
    keys = [None if v is pd.NA else int(v) for v in src]
    print(f"\nLooking up {len(ids)} assigned sources in {', '.join(tables)}...")
    for table, cols in tables.items():
        short = table.split(".")[-1]
        prefix = "gs_" if short == "gaia_source" else ""
        sel = ", ".join(f"t.{c}" for c in cols)
        adql = f"""
        SELECT u.source_id AS sid, {sel}
        FROM TAP_UPLOAD.my_table AS u
        JOIN {table} AS t ON t.source_id = u.source_id
        """
        try:
            df = _upload_lookup(ids, backend, short, adql)
        except Exception as e:
            print(f"  WARNING: lookup in {table} failed ({e}); its columns are not added")
            continue
        if len(df):
            df["sid"] = df["sid"].astype("int64")
            df = df.drop_duplicates("sid").set_index("sid")
        for c in cols:
            out = f"assigned_{prefix}{c}"
            if out in final_df.columns:
                out = f"assigned_{short}_{c}"
            if c not in df.columns:
                final_df[out] = np.nan
                continue
            look = {int(k): v for k, v in df[c].items()}
            final_df[out] = [look.get(k) if k is not None else None for k in keys]
        print(f"  {short}: {len(df)} of {len(ids)} sources")
    return recover_nss_astrometry(final_df, backend)


NSS_RECOVERED_COLS = ("parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error")


def _exact_ids(values):
    """source_id as Python int (or None), exact also when read as text."""
    out = []
    for v in values:
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
            out.append(None)
            continue
        try:
            out.append(int(Decimal(str(v).strip())))
        except (InvalidOperation, ValueError):
            out.append(None)
    return out


def recover_nss_astrometry(final_df, backend):
    """DR4 known issue (2 Dec 2026): gaia_source leaves parallax and proper
    motion empty for the sources whose astrometry comes from a JerkColour,
    OrbitalPoorlyConstrained or AstroSpectroSB2 solution. For the assigned
    sources with such an astrometry_origin and no gaia_source parallax, fill
    assigned_gs_<parallax, pmra, pmdec and their errors> from the NSS table
    of that solution type, as the known issue recommends, and mark them in
    assigned_gs_astrometry_recovered. A source with more than one solution of
    those types is left empty (ambiguous) and reported."""
    spec = GAIA.get("nss_missing_astrometry")
    if (not spec or "assigned_gs_astrometry_origin" not in final_df.columns
            or "assigned_gs_parallax" not in final_df.columns):
        return final_df
    origin = final_df["assigned_gs_astrometry_origin"].fillna("").astype(str).str.strip()
    plx = pd.to_numeric(final_df["assigned_gs_parallax"], errors="coerce")
    keys = _exact_ids(final_df["assigned_source_id"])
    final_df["assigned_gs_astrometry_recovered"] = False
    for c in NSS_RECOVERED_COLS:
        final_df[f"assigned_gs_{c}"] = final_df[f"assigned_gs_{c}"].astype(object)
    print("\nRecovering the NSS astrometry missing from gaia_source (DR4 known issue)...")
    for name, (table, types) in spec.items():
        rows = np.flatnonzero(((origin == name) & plx.isna()).to_numpy())
        ids = np.array(sorted({keys[i] for i in rows if keys[i] is not None}), dtype=np.int64)
        if not len(ids):
            print(f"  {name}: no source to recover")
            continue
        types_sql = ", ".join(f"'{t}'" for t in types)
        adql = f"""
        SELECT u.source_id AS sid, t.solution_type, {", ".join(f"t.{c}" for c in NSS_RECOVERED_COLS)}
        FROM TAP_UPLOAD.my_table AS u
        JOIN {table} AS t ON t.source_id = u.source_id
        WHERE t.solution_type IN ({types_sql})
        """
        df = _upload_lookup(ids, backend, f"{name} (missing gaia_source astrometry)", adql)
        missing = np.setdiff1d(ids, df["sid"].astype("int64").to_numpy() if len(df) else [])
        if len(missing):
            try:
                df_s = _upload_lookup(missing, backend, f"{name}_supp (missing gaia_source astrometry)",
                                      adql.replace(f"JOIN {table} AS t", f"JOIN {table}_supp AS t"))
                df = pd.concat([df, df_s], ignore_index=True) if len(df_s) else df
            except Exception as e:
                print(f"  WARNING: lookup in {table}_supp failed ({e})")
        found = {}
        if len(df):
            df["sid"] = df["sid"].astype("int64")
            dup = df["sid"].duplicated(keep=False)
            if dup.any():
                print(f"  WARNING: {df.loc[dup, 'sid'].nunique()} sources with several {'/'.join(types)} "
                      f"solutions in {table}; left without astrometry")
            found = {int(r["sid"]): r for _, r in df[~dup].iterrows()}
        n_rec = 0
        for i in rows:
            r = found.get(keys[i])
            if r is None:
                continue
            for c in NSS_RECOVERED_COLS:
                v = pd.to_numeric(r.get(c), errors="coerce")
                final_df.iat[i, final_df.columns.get_loc(f"assigned_gs_{c}")] = None if pd.isna(v) else float(v)
            final_df.iat[i, final_df.columns.get_loc("assigned_gs_astrometry_recovered")] = True
            n_rec += 1
        print(f"  {name}: {len(ids)} sources ({len(rows)} records) without gaia_source astrometry; "
              f"recovered for {len(found)} sources ({n_rec} records)")
    return final_df


def attach_nss_links(final_df, backend):
    """DR4 only: link every Gaia source of the catalog to the DR4 non-single-star
    products, by source_id:
      <prefix>_nss_n_pairs            number_of_pairs in nss_multiplicity (0 if absent)
      <prefix>_resolved_partners      ';'-separated partners in nss_resolved_pair
      <prefix>_resolved_solution      solution_type of each of those pairs (same order)
      <prefix>_optical_partners       ';'-separated partners in optical_pair
      <prefix>_nss_solution_types     ';'-separated solution_type of the source's own
                                      NSS solutions (two-body orbits, multiple orbits,
                                      accelerations, non-linear spectroscopic, VIM),
                                      e.g. 'Orbital', 'SB1', 'EclipsingBinary',
                                      'Acceleration7'; '' if none
      <prefix>_nss_period_days        shortest orbital period among those solutions
    for the assigned, shared and effective sources. summary.py uses them to tell
    whether the two sources of a WDS pair form a Gaia resolved or optical pair.
    The non_single_star flag only says that a source is in some resolved pair
    (bit 3); these columns say with which source."""
    tables = {k: GAIA.get(k) for k in ("nss_resolved_pair", "optical_pair", "nss_multiplicity",
                                         "nss_solution_tables")}
    if not all(tables.values()):
        return final_df
    prefixes = [c[:-len("_source_id")] for c in ("assigned_source_id", "shared_source_id",
                                                 "effective_source_id") if c in final_df.columns]
    ids = pd.unique(pd.concat([pd.to_numeric(final_df[f"{p}_source_id"], errors="coerce")
                               for p in prefixes]).dropna().astype("int64"))
    ids = np.sort(ids)
    print(f"\nLinking {len(ids)} Gaia sources to the DR4 non-single-star tables...")

    def run(label, adql):
        return _upload_lookup(ids, backend, label, adql)

    partners = {}      # source_id -> list of (partner, solution_type)
    for side, other in (("source_id", "source_id_secondary"), ("source_id_secondary", "source_id")):
        df = run(f"resolved pairs ({side})", f"""
        SELECT u.source_id AS sid, r.{other} AS partner, r.solution_type
        FROM TAP_UPLOAD.my_table AS u
        JOIN {tables['nss_resolved_pair']} AS r ON r.{side} = u.source_id
        """)
        for sid, partner, sol in zip(df.get("sid", []), df.get("partner", []), df.get("solution_type", [])):
            partners.setdefault(int(sid), []).append((int(partner), str(sol).strip()))
    supp_table = GAIA.get("nss_resolved_pair_supp")
    if supp_table:
        n_new = n_changed = 0
        for side, other in (("source_id", "source_id_secondary"), ("source_id_secondary", "source_id")):
            try:
                df = run(f"supplementary resolved pairs ({side})", f"""
                SELECT u.source_id AS sid, r.{other} AS partner, r.solution_type
                FROM TAP_UPLOAD.my_table AS u
                JOIN {supp_table} AS r ON r.{side} = u.source_id
                """)
            except Exception as e:
                print(f"  WARNING: lookup in {supp_table} failed ({e}); supplementary resolved pairs not used")
                break
            for sid, partner, sol in zip(df.get("sid", []), df.get("partner", []), df.get("solution_type", [])):
                lst = partners.setdefault(int(sid), [])
                old = [i for i, (pp, _) in enumerate(lst) if pp == int(partner)]
                if old:
                    n_changed += lst[old[0]][1] != str(sol).strip()
                    lst[old[0]] = (int(partner), str(sol).strip())
                else:
                    lst.append((int(partner), str(sol).strip()))
                    n_new += 1
        print(f"  {supp_table}: {n_new} new pair links, {n_changed} with a different solution type")
    optical = {}
    for side, other in (("source_id", "source_id_secondary"), ("source_id_secondary", "source_id")):
        df = run(f"optical pairs ({side})", f"""
        SELECT u.source_id AS sid, o.{other} AS partner
        FROM TAP_UPLOAD.my_table AS u
        JOIN {tables['optical_pair']} AS o ON o.{side} = u.source_id
        """)
        for sid, partner in zip(df.get("sid", []), df.get("partner", [])):
            optical.setdefault(int(sid), []).append(int(partner))
    df = run("nss_multiplicity", f"""
    SELECT u.source_id AS sid, m.number_of_pairs
    FROM TAP_UPLOAD.my_table AS u
    JOIN {tables['nss_multiplicity']} AS m ON m.source_id = u.source_id
    """)
    n_pairs = {int(a): int(b) for a, b in zip(df.get("sid", []), df.get("number_of_pairs", []))}

    sol_types, periods = {}, {}
    for table, extra in tables["nss_solution_tables"].items():
        cols = ", ".join(["t.solution_type"] + [f"t.{c}" for c in extra])
        try:
            df = run(table.split(".")[-1], f"""
            SELECT u.source_id AS sid, {cols}
            FROM TAP_UPLOAD.my_table AS u
            JOIN {table} AS t ON t.source_id = u.source_id
            """)
        except Exception as e:
            if not table.endswith("_supp"):
                raise
            print(f"  WARNING: lookup in {table} failed ({e}); its solutions are not listed")
            continue
        for _, r in df.iterrows():
            sid = int(r["sid"])
            st = str(r["solution_type"]).strip()
            if st and st not in sol_types.setdefault(sid, []):
                sol_types[sid].append(st)
            for c in extra:
                v = pd.to_numeric(r.get(c), errors="coerce")
                if pd.notna(v) and v > 0:
                    periods[sid] = min(periods.get(sid, np.inf), float(v))

    for p in prefixes:
        src = pd.to_numeric(final_df[f"{p}_source_id"], errors="coerce").astype("Int64")
        keys = [None if v is pd.NA else int(v) for v in src]
        final_df[f"{p}_nss_n_pairs"] = pd.array([None if k is None else n_pairs.get(k, 0) for k in keys],
                                                dtype="Int64")
        final_df[f"{p}_resolved_partners"] = [";".join(str(a) for a, _ in partners.get(k, [])) if k else ""
                                              for k in keys]
        final_df[f"{p}_resolved_solution"] = [";".join(b for _, b in partners.get(k, [])) if k else ""
                                              for k in keys]
        final_df[f"{p}_optical_partners"] = [";".join(str(a) for a in optical.get(k, [])) if k else ""
                                             for k in keys]
        final_df[f"{p}_nss_solution_types"] = [";".join(sol_types.get(k, [])) if k else "" for k in keys]
        final_df[f"{p}_nss_period_days"] = [periods.get(k, np.nan) if k else np.nan for k in keys]
    print(f"  in nss_resolved_pair: {len(partners)}; in optical_pair: {len(optical)}; "
          f"in nss_multiplicity: {len(n_pairs)}; with own NSS solutions: {len(sol_types)} "
          f"(of {len(ids)} sources)")
    return final_df


def _query_targets(wds_df, is_displaced):
    """Upload positions of a query role: the propagated WDS positions, displaced
    for the control sample."""
    ra = wds_df["ra_wds_propagated"].to_numpy(float)
    dec = wds_df["dec_wds_propagated"].to_numpy(float)
    if is_displaced:
        ra, dec = get_displaced_coordinates(ra, dec)
    return np.asarray(ra, float), np.asarray(dec, float)


def _targets_path(cache_path):
    return cache_path[:-len(".vot")] + ".targets.npz"


def _save_targets(cache_path, wds_df, is_displaced):
    ra, dec = _query_targets(wds_df, is_displaced)
    np.savez(_targets_path(cache_path), upload_id=wds_df["upload_id"].to_numpy(np.int64),
             ra=ra, dec=dec)


def query_gaia_cached(wds_df, backend, components_file,
                      is_displaced=False, model_sample=False):
    """On-disk cache wrapper around query_gaia_selected_backend.

    A Gaia release is a frozen catalog: for the same WDS input file, a given query
    role always returns the same rows. The cache key combines the query role,
    the backend and a fingerprint of the input file.

    On a cache hit, every cached row is checked: its dist_arcsec, computed by
    the archive from the upload position, must equal the distance from the
    current upload position to its Gaia (ra, dec) within 1 mas. Records without
    any row are checked against the sidecar (.targets.npz) with the upload
    position of every record, or queried again if the file has no sidecar. The
    records that fail are queried again and their rows replaced; the result is
    written to a new file (..._upd1.vot, _upd2, ...) with its sidecar, which
    later runs read.

    Limitation: other query parameters (search radii, selected columns, Gaia
    table) are not checked. If they change, bump cache_tag in GAIA_RELEASES or
    move the cache files away manually. Nothing in this script deletes or
    overwrites cache files.
    """
    import glob
    role = ("displaced" if is_displaced else "raw") + ("_model" if model_sample else "_catalog")
    if GAIA_RELEASE != "dr3":
        role += f"_{GAIA_RELEASE}"        # DR3 cache files keep their original names
    role += GAIA["cache_tag"] + CACHE_NAME_TAG
    fingerprint = _file_fingerprint(components_file)
    base = os.path.join(CACHE_DIR, f"gaia_{role}_{backend}_{fingerprint}")
    cache_path = base + ".vot"

    def _version(path):
        m = re.search(r"_upd(\d+)\.vot$", path)
        return int(m.group(1)) if m else 0

    updates = sorted(glob.glob(glob.escape(base) + "_upd*.vot"), key=_version)
    path = updates[-1] if updates else cache_path

    if not os.path.exists(path):
        table = query_gaia_selected_backend(
            wds_df,
            backend=backend,
            is_displaced=is_displaced,
            model_sample=model_sample,
        )
        os.makedirs(CACHE_DIR, exist_ok=True)
        # binary2 preserves masked (missing) values; FITS rejects the variable-length
        # string columns returned by TAP.
        table.write(cache_path, format="votable", tabledata_format="binary2")
        _save_targets(cache_path, wds_df, is_displaced)
        print(f"Cache saved: {cache_path}")
        return table

    print(f"Cache hit: {path}")
    # VOTable is the same format the TAP service returns, so cached reads
    # reproduce the column types of a live query exactly.
    table = Table.read(path, format="votable")
    # row_id must be unique within a table (it numbers the candidate rows).
    if "row_id" in table.colnames:
        table["row_id"] = np.arange(len(table))

    ids = wds_df["upload_id"].to_numpy(np.int64)
    ra, dec = _query_targets(wds_df, is_displaced)

    # Row-level check against the distances computed by the archive.
    pos = pd.Series(np.arange(len(ids)), index=ids)
    k = pos.reindex(np.asarray(table["upload_id"], dtype=np.int64)).to_numpy()
    ok_k = ~np.isnan(k)
    k = k[ok_k].astype(int)
    ra1, de1 = np.radians(ra[k]), np.radians(dec[k])
    ra2 = np.radians(np.asarray(table["ra"], float)[ok_k])
    de2 = np.radians(np.asarray(table["dec"], float)[ok_k])
    hav = (np.sin((de2 - de1) / 2) ** 2
           + np.cos(de1) * np.cos(de2) * np.sin((ra2 - ra1) / 2) ** 2)
    d_now = np.degrees(2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))) * 3600.0
    d_cached = np.asarray(table["dist_arcsec"], float)[ok_k]
    bad_rows = np.abs(d_now - d_cached) > 1e-3
    moved = np.zeros(len(ids), dtype=bool)
    moved[np.unique(k[bad_rows])] = True

    # Records without rows: sidecar, if any.
    no_rows = np.ones(len(ids), dtype=bool)
    no_rows[np.unique(k)] = False
    side = _targets_path(path)
    if os.path.exists(side):
        z = np.load(side)
        ref = pd.DataFrame({"ra": z["ra"], "dec": z["dec"]}, index=z["upload_id"]).reindex(ids)
        tol = 1e-9          # deg (3.6 micro-arcsec)
        same = (np.isclose(ra, ref["ra"].to_numpy(float), rtol=0, atol=tol)
                & np.isclose(dec, ref["dec"].to_numpy(float), rtol=0, atol=tol))
        moved |= no_rows & ~same
    else:
        moved |= no_rows
    if not moved.any():
        return table

    print(f"  {int(moved.sum())} records to query again (rows that do not match the current "
          f"position, or records without rows that cannot be checked)...")
    sub = query_gaia_selected_backend(
        wds_df.loc[moved],
        backend=backend,
        is_displaced=is_displaced,
        model_sample=model_sample,
    )
    keep = ~np.isin(np.asarray(table["upload_id"], dtype=np.int64), ids[moved])
    n_old = int((~keep).sum())
    table = vstack([table[keep], sub], metadata_conflicts="silent") if len(sub) else table[keep]
    if "row_id" in table.colnames:
        table["row_id"] = np.arange(len(table))
    new_path = f"{base}_upd{_version(path) + 1}.vot"
    table.write(new_path, format="votable", tabledata_format="binary2")
    _save_targets(new_path, wds_df, is_displaced)
    print(f"  rows replaced: {n_old} -> {len(sub)}. Cache saved: {new_path} "
          f"(the earlier file is kept).")
    return table


# -----------------------------------------------------------------------------
# Quasi-color grid configuration
# -----------------------------------------------------------------------------
def _finite_quasicolors(table):
    """Return finite q = G_Gaia - m_WDS values from a candidate table."""
    df = table.to_pandas() if isinstance(table, Table) else table

    wds_mag = pd.to_numeric(df["wds_mag"], errors="coerce").to_numpy(float)
    gaia_g = pd.to_numeric(df["phot_g_mean_mag"], errors="coerce").to_numpy(float)

    valid = (
        np.isfinite(wds_mag) &
        (wds_mag != 1234.0) &
        np.isfinite(gaia_g) &
        ~_non_v_mask(df)
    )

    return gaia_g[valid] - wds_mag[valid]


def validate_quasicolor_support(raw_table, disp_table):
    """Verify that all finite modeled quasi-colors lie inside the frozen grid."""
    q_raw = _finite_quasicolors(raw_table)
    q_disp = _finite_quasicolors(disp_table)

    if len(q_raw) == 0 or len(q_disp) == 0:
        raise RuntimeError(
            "RAW and DISPLACED model samples must both contain finite WDS and Gaia G magnitudes."
        )

    q_all = np.concatenate([q_raw, q_disp])
    observed_min = float(np.min(q_all))
    observed_max = float(np.max(q_all))

    if observed_min < DMAG_MIN or observed_max > DMAG_MAX:
        raise RuntimeError(
            "Observed quasi-color values lie outside the frozen production support: "
            f"observed=[{observed_min:.3f}, {observed_max:.3f}], "
            f"fixed=[{DMAG_MIN:.3f}, {DMAG_MAX:.3f}]."
        )

    print("\nValidated frozen quasi-color grid:")
    print("  q = G_Gaia - m_WDS")
    print(f"  RAW finite q values:       {len(q_raw)}")
    print(f"  DISPLACED finite q values: {len(q_disp)}")
    print(f"  Observed q range:          [{observed_min:.3f}, {observed_max:.3f}] mag")
    print(f"  Production q support:      [{DMAG_MIN:.3f}, {DMAG_MAX:.3f}] mag")
    print(f"  Bin width:                 {DMAG_BIN_WIDTH:.3f} mag")
    print(f"  Number of q bins:          {len(dmag_bins) - 1}")


# -----------------------------------------------------------------------------
# Medan scale-factor calculation
# -----------------------------------------------------------------------------
def broken_line_model(x, a, b, c, d):
    """Model used in the Medan et al. scale-factor fit."""
    one = a * x + b
    two = c * x + d
    return np.minimum(one, two)


def find_optimal_scale_factor(Htrue, Hmod):
    """
    Determine Medan's displaced-background scale S from the negative-residual
    elbow and retain the full diagnostic curve for publication/auditing.

    Returns None if the elbow is not identifiable, otherwise a dictionary with
    scale_S, the sampled S grid, negative-residual sums, and fitted broken-line
    parameters.
    """
    scales = np.arange(0.0, 5.0, 0.05)
    sums_neg = np.zeros_like(scales)

    Htrue_smooth = medan_smooth(Htrue)

    for i, scale in enumerate(scales):
        Hsub_smooth = Htrue_smooth - medan_smooth(Hmod * scale)
        sums_neg[i] = np.sum(Hsub_smooth[Hsub_smooth < 0.0])

    if np.allclose(sums_neg, sums_neg[0]):
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(
                broken_line_model,
                scales,
                sums_neg,
                p0=(-1.0, 1.0, -10000.0, 1.0),
                maxfev=20000
            )
    except Exception:
        return None

    denominator = popt[0] - popt[2]
    if not np.isfinite(denominator) or np.isclose(denominator, 0.0):
        return None

    scale = (popt[3] - popt[1]) / denominator
    if not np.isfinite(scale) or scale < 0.0 or scale >= 5.0:
        return None

    return {
        "scale_S": float(scale),
        "scale_grid": scales.copy(),
        "negative_residual_sum": sums_neg.copy(),
        "broken_line_params": np.asarray(popt, dtype=float),
    }


# -----------------------------------------------------------------------------
# Empirical Bayesian model construction
# -----------------------------------------------------------------------------
def _medan_quasicolor_model_from_vector(x, params):
    """Evaluate a flat (A, mu, sigma) Gaussian parameter vector."""
    x = np.asarray(x, dtype=float)
    params = np.asarray(params, dtype=float)
    model = np.zeros_like(x, dtype=float)
    for i in range(0, len(params), 3):
        amplitude, mean, sigma = params[i:i + 3]
        model += amplitude * np.exp(-0.5 * ((x - mean) / sigma) ** 2)
    return model


def _medan_quasicolor_weighted_residual(params, x, data):
    """Residual (data-model)/sqrt(data), as in Medan's n_gauss1d()."""
    return (data - _medan_quasicolor_model_from_vector(x, params)) / np.sqrt(data)


def _medan_quasicolor_weighted_residual_jacobian(params, x, data):
    """Exact Jacobian of the weighted Medan residual."""
    x = np.asarray(x, dtype=float)
    data = np.asarray(data, dtype=float)
    p = np.asarray(params, dtype=float)
    inv_sqrt = 1.0 / np.sqrt(data)
    J = np.empty((len(x), len(p)), dtype=float)
    for j, i in enumerate(range(0, len(p), 3)):
        amplitude, mean, sigma = p[i:i + 3]
        dx = x - mean
        e = np.exp(-0.5 * (dx / sigma) ** 2)
        g = amplitude * e
        J[:, 3 * j] = -e * inv_sqrt
        J[:, 3 * j + 1] = -(g * dx / sigma**2) * inv_sqrt
        J[:, 3 * j + 2] = -(g * dx**2 / sigma**3) * inv_sqrt
    return J


def _weighted_quantile_means(x, y, probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    cdf = (np.cumsum(y) - 0.5 * y) / np.sum(y)
    return np.interp(probabilities, cdf, x)


def _deterministic_gaussian_start(spec, n_components, x_fit, y_fit,
                                  q_fit_min, q_fit_max):
    """Construct one fixed, data-derived initialization vector."""
    name, placement, width_factor = spec
    mode_center = float(x_fit[int(np.argmax(y_fit))])

    if placement == "original":
        return np.tile([1000.0, mode_center, 1.0], n_components)

    probs = (np.arange(n_components, dtype=float) + 0.5) / n_components
    if placement == "quantile_mid":
        means = _weighted_quantile_means(x_fit, y_fit, probs)
    elif placement == "uniform_mid":
        means = q_fit_min + probs * (q_fit_max - q_fit_min)
    else:
        raise ValueError(f"Unknown deterministic placement rule: {placement}")

    nominal_width = max(
        (q_fit_max - q_fit_min) / (2.0 * n_components),
        DMAG_BIN_WIDTH,
    )
    width = max(float(width_factor) * nominal_width, DMAG_BIN_WIDTH)
    sigmas = np.full(n_components, width, dtype=float)
    amplitudes = np.maximum(np.interp(means, x_fit, y_fit), 1.0)
    return np.column_stack([amplitudes, means, sigmas]).ravel()


def fit_medan_quasicolor_model_from_counts(measured, centers):
    """Fit Medan's quasi-color background model deterministically.

    For each component count n=2..10, seven fixed initial configurations are
    tried. The successful solution with minimum weighted least-squares cost is
    retained for that n. The final n is then selected with Medan's unweighted
    RSS-based BIC. This keeps the original fitting/model-selection distinction
    with seven fixed initializations and no random-number generator.
    """
    measured = np.asarray(measured, dtype=float)
    centers = np.asarray(centers, dtype=float)

    positive = np.isfinite(measured) & (measured > 0.0) & np.isfinite(centers)
    x_fit = centers[positive]
    y_fit = measured[positive]
    if len(y_fit) == 0:
        return None

    q_fit_min = float(np.min(x_fit))
    q_fit_max = float(np.max(x_fit))
    if not np.isfinite(q_fit_min) or not np.isfinite(q_fit_max) or q_fit_min >= q_fit_max:
        return None

    best = None
    for n_components in range(2, 11):
        # Require more occupied bins than free Gaussian parameters.
        if len(y_fit) <= 3 * n_components:
            continue

        lower = np.tile([0.0, q_fit_min, 1e-8], n_components)
        upper = np.tile([np.inf, q_fit_max, np.inf], n_components)

        result = None
        winning_name = None
        audit_indices = []
        for spec in DETERMINISTIC_START_SPECS:
            start_name = spec[0]
            start = _deterministic_gaussian_start(
                spec, n_components, x_fit, y_fit, q_fit_min, q_fit_max
            )
            audit = {
                "initialization": "deterministic_7start",
                "n_components": n_components,
                "start_name": start_name,
                "success": False,
            }
            try:
                trial = least_squares(
                    _medan_quasicolor_weighted_residual,
                    start,
                    jac=_medan_quasicolor_weighted_residual_jacobian,
                    args=(x_fit, y_fit),
                    bounds=(lower, upper),
                    x_scale="jac",
                    max_nfev=FIT_MAX_NFEV,
                )
                usable = (
                    trial.success
                    and np.all(np.isfinite(trial.x))
                    and np.isfinite(trial.cost)
                )
                audit.update(
                    success=bool(usable),
                    weighted_cost=float(trial.cost) if np.isfinite(trial.cost) else np.nan,
                    nfev=int(trial.nfev),
                    message=str(trial.message),
                )
                if usable:
                    residual_ss = float(np.sum(
                        (y_fit - _medan_quasicolor_model_from_vector(x_fit, trial.x)) ** 2
                    ))
                    audit["bic"] = float(
                        len(y_fit) * np.log(max(
                            residual_ss / len(y_fit), np.finfo(float).tiny
                        ))
                        + 3 * n_components * np.log(len(y_fit))
                    )
                    if result is None or trial.cost < result.cost:
                        result = trial
                        winning_name = start_name
            except Exception as exc:
                audit["message"] = f"{type(exc).__name__}: {exc}"
            FIT_AUDIT.append(audit)
            audit_indices.append(len(FIT_AUDIT) - 1)

        if result is None:
            continue

        for idx in audit_indices:
            FIT_AUDIT[idx]["selected_for_n"] = (
                FIT_AUDIT[idx].get("start_name") == winning_name
            )

        model_fit = _medan_quasicolor_model_from_vector(x_fit, result.x)
        model_all = _medan_quasicolor_model_from_vector(centers, result.x)
        if not np.all(np.isfinite(model_fit)) or not np.all(np.isfinite(model_all)):
            continue

        residual_ss = float(np.sum((y_fit - model_fit) ** 2))
        n_points = len(y_fit)
        mse = max(residual_ss / n_points, np.finfo(float).tiny)
        bic = n_points * np.log(mse) + (3 * n_components) * np.log(n_points)
        if not np.isfinite(bic):
            continue

        if best is None or bic < best["bic"]:
            model_counts = np.maximum(model_all, 0.0)
            model_total = float(np.sum(model_counts))
            outside_occupied = (centers < q_fit_min) | (centers > q_fit_max)
            mass_outside = (
                float(np.sum(model_counts[outside_occupied]) / model_total)
                if model_total > 0.0 else np.nan
            )
            best = {
                "counts": model_counts,
                "bic": float(bic),
                "n_components": int(n_components),
                "params": np.asarray(result.x, dtype=float),
                "residual_ss": residual_ss,
                "n_positive_bins": int(n_points),
                "optimizer_cost_weighted": float(result.cost),
                "optimizer_nfev": int(result.nfev),
                "selected_start": winning_name,
                "model_mass_outside_occupied_range": mass_outside,
            }

    return best

def fit_linear_scale_through_origin(model_values, data_values):
    """Fit Medan's scalar C with curve_fit(scale, model, observed)."""
    x = np.asarray(model_values, dtype=float)
    y = np.asarray(data_values, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) == 0 or np.allclose(x, 0.0):
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(
                lambda model, C: C * model,
                x,
                y,
                p0=(1.0,),
                maxfev=20000
            )
    except Exception:
        return None

    C = float(popt[0])
    if not np.isfinite(C) or C <= 0.0:
        return None
    return C


def fit_displaced_h0_model(disp_dist, disp_dmag):
    """
    Build the modeled displaced-field frequency surface H0.

    This follows Medan's RELEASED back_mod_2d_gauss() construction:
      1. histogram the displaced sample in (theta, q);
      2. marginalize that measured 2-D histogram into Hang(theta), Hmag(q);
      3. fit a straight line to Hang after removing the outer search-edge bins;
      4. fit 2--10 Gaussian sums to positive Hmag bins with Pearson-like weights
         and select n with BIC = N ln(RSS/N) + 3n ln N;
      5. multiply the two fitted marginals;
      6. fit a scalar C to positive observed Hdis cells.

    Deliberate adaptations relative to Medan's released implementation are:
      * the exact angular edge trim: their source hard-codes a trimming expression
        tied to their query/grid setup, whereas this code excludes the outer
        ANGULAR_H0_EDGE_TRIM_ARCSEC;
      * Gaussian means are constrained to the occupied displaced-q interval of
        the stratum. These bounds constrain the centers, not the tails; Gaussian
        tails can extend outside the occupied interval.
    """
    disp_dist = np.asarray(disp_dist, dtype=float)
    disp_dmag = np.asarray(disp_dmag, dtype=float)

    valid = np.isfinite(disp_dist) & np.isfinite(disp_dmag)
    disp_dist = disp_dist[valid]
    disp_dmag = disp_dmag[valid]
    if len(disp_dist) == 0:
        return None

    Hdis, _, _ = np.histogram2d(
        disp_dist,
        disp_dmag,
        bins=[dist_bins, dmag_bins]
    )
    Hdis = Hdis.astype(float)

    dist_centers = 0.5 * (dist_bins[:-1] + dist_bins[1:])
    dmag_centers = 0.5 * (dmag_bins[:-1] + dmag_bins[1:])

    Hang = np.sum(Hdis, axis=1)
    Hmag = np.sum(Hdis, axis=0)

    # Medan removes the outer angular edge before fitting the line. With an
    # exact TAP cone, only the region near the hard 15-arcsec boundary needs to
    # be excluded. Require at least three bins for the linear fit.
    fit_max = MODEL_RADIUS_ARCSEC - ANGULAR_H0_EDGE_TRIM_ARCSEC
    angular_fit_mask = (
        np.isfinite(Hang) &
        np.isfinite(dist_centers) &
        (dist_centers <= fit_max)
    )
    if np.count_nonzero(angular_fit_mask) < 3:
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt_ang, _ = curve_fit(
                lambda x, m, b: m * x + b,
                dist_centers[angular_fit_mask],
                Hang[angular_fit_mask],
                p0=(100000.0, 0.01),
                maxfev=20000
            )
    except Exception:
        return None

    angular_model = popt_ang[0] * dist_centers + popt_ang[1]
    if not np.all(np.isfinite(angular_model)):
        return None

    # A frequency model cannot be negative. Medan's released fit is unconstrained;
    # with sparse strata its intercept can fluctuate slightly below zero near
    # theta=0. Retain their linear fit but floor only those unphysical predicted
    # counts at zero. Record how many bins required this numerical/physical guard.
    angular_negative_bins = int(np.count_nonzero(angular_model < 0.0))
    angular_model = np.maximum(angular_model, 0.0)
    if np.sum(angular_model) <= 0.0:
        return None

    mag_fit = fit_medan_quasicolor_model_from_counts(Hmag, dmag_centers)
    if mag_fit is None:
        return None
    mag_model = mag_fit["counts"]

    Hbase = np.outer(angular_model, mag_model)

    # Released source fits C using only cells for which the observed displaced
    # histogram is nonzero.
    positive_cells = Hdis > 0.0
    C = fit_linear_scale_through_origin(
        Hbase[positive_cells],
        Hdis[positive_cells]
    )
    if C is None:
        return None

    Hmod = Hbase * C
    if not np.all(np.isfinite(Hmod)) or np.any(Hmod < 0.0):
        return None

    n_displaced_hist = float(np.sum(Hdis))
    if n_displaced_hist <= 0.0:
        return None
    hmod_total_over_ndisplaced = float(np.sum(Hmod) / n_displaced_hist)

    return {
        "Hdis_data": Hdis,
        "Hmod": Hmod,
        "angular_slope": float(popt_ang[0]),
        "angular_intercept": float(popt_ang[1]),
        "angular_fit_max_arcsec": float(fit_max),
        "angular_negative_bins_floored": angular_negative_bins,
        "background_C": float(C),
        "quasicolor_n_components": mag_fit["n_components"],
        "quasicolor_bic": mag_fit["bic"],
        "quasicolor_residual_ss": mag_fit["residual_ss"],
        "quasicolor_n_positive_bins": mag_fit["n_positive_bins"],
        "quasicolor_fit_params": mag_fit["params"],
        "quasicolor_model_mass_outside_occupied_range": mag_fit["model_mass_outside_occupied_range"],
        "Hmod_total_over_Ndisplaced": hmod_total_over_ndisplaced,
    }

def build_bayesian_model_2d(raw_valid, disp_valid):
    """
    Build one Medan-style 2-D posterior model in (theta, G_Gaia - m_WDS).
    """
    raw_dist = np.asarray(raw_valid["dist_arcsec"], dtype=float)
    disp_dist = np.asarray(disp_valid["dist_arcsec"], dtype=float)

    raw_dmag = (
        np.asarray(raw_valid["phot_g_mean_mag"], dtype=float) -
        np.asarray(raw_valid["wds_mag"], dtype=float)
    )
    disp_dmag = (
        np.asarray(disp_valid["phot_g_mean_mag"], dtype=float) -
        np.asarray(disp_valid["wds_mag"], dtype=float)
    )

    h0 = fit_displaced_h0_model(disp_dist, disp_dmag)
    if h0 is None:
        return None

    Htrue, _, _ = np.histogram2d(
        raw_dist,
        raw_dmag,
        bins=[dist_bins, dmag_bins]
    )

    scale_fit = find_optimal_scale_factor(Htrue, h0["Hmod"])
    if scale_fit is None:
        return None
    scale = scale_fit["scale_S"]

    # Same construction as the supplied Medan code.
    Htrue_smooth = medan_smooth(Htrue)
    Hdis_smooth = medan_smooth(h0["Hmod"] * scale)
    Hsub_smooth = Htrue_smooth - Hdis_smooth
    Hsub_smooth[Hsub_smooth < 0.0] = 0.0

    true_total = np.sum(Htrue_smooth)
    signal_total = np.sum(Hsub_smooth)
    background_total = np.sum(Hdis_smooth)

    if true_total <= 0.0 or signal_total <= 0.0 or background_total <= 0.0:
        return None

    P1 = signal_total / true_total
    if not np.isfinite(P1) or P1 < 0.0 or P1 > 1.0:
        return None
    P0 = 1.0 - P1

    f1 = Hsub_smooth / signal_total
    f0 = Hdis_smooth / background_total

    denominator = (f1 * P1) + (f0 * P0)
    # A cell with f1=f0=0 contains no support under either empirical hypothesis.
    # Its posterior is undefined, not zero. Keep it as NaN so scoring leaves any
    # candidate landing there explicitly unmodeled rather than turning 0/0 into
    # an artificial probability that is later clipped to 1e-12.
    bayes_2d = np.full_like(f1, np.nan, dtype=float)
    np.divide(
        f1 * P1,
        denominator,
        out=bayes_2d,
        where=denominator > 0.0
    )

    return {
        "mode": "2D",
        "f1": f1,
        "f0": f0,
        "bayes_2d": bayes_2d,
        "undefined_bayes_cells": int(np.count_nonzero(~np.isfinite(bayes_2d))),
        "prior_H1": float(P1),
        "prior_H0": float(P0),
        "scale_S": scale,
        "dist_bins": dist_bins,
        "mag_bins": dmag_bins,
        "N_true": len(raw_valid),
        "N_displaced": len(disp_valid),
        "N_signal": float(signal_total),
        "quasicolor_n_components": h0["quasicolor_n_components"],
        "quasicolor_bic": h0["quasicolor_bic"],
        "quasicolor_residual_ss": h0["quasicolor_residual_ss"],
        "quasicolor_n_positive_bins": h0["quasicolor_n_positive_bins"],
        "quasicolor_fit_params": h0["quasicolor_fit_params"],
        "quasicolor_model_mass_outside_occupied_range": h0["quasicolor_model_mass_outside_occupied_range"],
        "Hmod_total_over_Ndisplaced": h0["Hmod_total_over_Ndisplaced"],
        "angular_slope": h0["angular_slope"],
        "angular_intercept": h0["angular_intercept"],
        "angular_fit_max_arcsec": h0["angular_fit_max_arcsec"],
        "angular_negative_bins_floored": h0["angular_negative_bins_floored"],
        "background_C": h0["background_C"],
        "scale_fit_grid": scale_fit["scale_grid"],
        "scale_fit_negative_residual_sum": scale_fit["negative_residual_sum"],
        "scale_fit_broken_line_params": scale_fit["broken_line_params"],
        "Hdis_data": h0["Hdis_data"],
        "Hmod_background": h0["Hmod"],
        # Retain count-space arrays so the b-only missing-magnitude model can
        # combine already calibrated 2-D strata without re-fitting a 1-D S.
        "Htrue_smooth": Htrue_smooth,
        "Hdis_smooth": Hdis_smooth,
        "Hsub_smooth": Hsub_smooth,
    }


def build_bayesian_model_theta_only(raw_valid, disp_valid):
    """
    Build a 1-D Medan-style posterior model in angular separation theta.

    This model is calibrated independently of Gaia G. The RAW and DISPLACED
    training samples are selected only by WDS reference-magnitude and |b|
    strata; Gaia photometric availability is not part of the selection. This fallback
    assumes transfer to the missing-G population at fixed theta, m_WDS and |b|;
    its probability calibration depends on that transfer assumption.

    The displaced H0(theta) frequency model is the same edge-trimmed linear
    angular model used inside the 2-D construction. Because it is already fit
    directly to the 1-D displaced counts, no product-normalization constant C is
    required. Medan's scale-S elbow, percentile smoothing, H1 subtraction, and
    empirical-prior construction are then applied directly in one dimension.
    """
    raw_dist = np.asarray(raw_valid["dist_arcsec"], dtype=float)
    disp_dist = np.asarray(disp_valid["dist_arcsec"], dtype=float)

    raw_dist = raw_dist[np.isfinite(raw_dist)]
    disp_dist = disp_dist[np.isfinite(disp_dist)]
    if len(raw_dist) == 0 or len(disp_dist) == 0:
        return None

    Htrue, _ = np.histogram(raw_dist, bins=dist_bins)
    Hdis, _ = np.histogram(disp_dist, bins=dist_bins)
    Htrue = Htrue.astype(float)
    Hdis = Hdis.astype(float)

    dist_centers = 0.5 * (dist_bins[:-1] + dist_bins[1:])
    fit_max = MODEL_RADIUS_ARCSEC - ANGULAR_H0_EDGE_TRIM_ARCSEC
    angular_fit_mask = (
        np.isfinite(Hdis) &
        np.isfinite(dist_centers) &
        (dist_centers <= fit_max)
    )
    if np.count_nonzero(angular_fit_mask) < 3:
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt_ang, _ = curve_fit(
                lambda x, m, b: m * x + b,
                dist_centers[angular_fit_mask],
                Hdis[angular_fit_mask],
                p0=(100000.0, 0.01),
                maxfev=20000,
            )
    except Exception:
        return None

    Hmod = popt_ang[0] * dist_centers + popt_ang[1]
    if not np.all(np.isfinite(Hmod)):
        return None

    angular_negative_bins = int(np.count_nonzero(Hmod < 0.0))
    Hmod = np.maximum(Hmod, 0.0)
    if np.sum(Hmod) <= 0.0:
        return None

    n_displaced_hist = float(np.sum(Hdis))
    if n_displaced_hist <= 0.0:
        return None
    hmod_total_over_ndisplaced = float(np.sum(Hmod) / n_displaced_hist)

    scale_fit = find_optimal_scale_factor(Htrue, Hmod)
    if scale_fit is None:
        return None
    scale = scale_fit["scale_S"]

    Htrue_smooth = medan_smooth(Htrue)
    Hdis_smooth = medan_smooth(Hmod * scale)
    Hsub_smooth = Htrue_smooth - Hdis_smooth
    Hsub_smooth[Hsub_smooth < 0.0] = 0.0

    true_total = float(np.sum(Htrue_smooth))
    signal_total = float(np.sum(Hsub_smooth))
    background_total = float(np.sum(Hdis_smooth))
    if true_total <= 0.0 or signal_total <= 0.0 or background_total <= 0.0:
        return None

    P1 = signal_total / true_total
    if not np.isfinite(P1) or P1 < 0.0 or P1 > 1.0:
        return None
    P0 = 1.0 - P1

    f1 = Hsub_smooth / signal_total
    f0 = Hdis_smooth / background_total
    denominator = (f1 * P1) + (f0 * P0)
    bayes_1d = np.full_like(f1, np.nan, dtype=float)
    np.divide(
        f1 * P1,
        denominator,
        out=bayes_1d,
        where=denominator > 0.0,
    )

    return {
        "mode": "1D_theta_magb_all_G",
        "f1": f1,
        "f0": f0,
        "bayes_1d": bayes_1d,
        "undefined_bayes_cells": int(np.count_nonzero(~np.isfinite(bayes_1d))),
        "prior_H1": float(P1),
        "prior_H0": float(P0),
        "scale_S": float(scale),
        "dist_bins": dist_bins,
        "N_true": int(len(raw_dist)),
        "N_displaced": int(len(disp_dist)),
        "N_signal": float(signal_total),
        "angular_slope": float(popt_ang[0]),
        "angular_intercept": float(popt_ang[1]),
        "angular_fit_max_arcsec": float(fit_max),
        "angular_negative_bins_floored": angular_negative_bins,
        "Hmod_total_over_Ndisplaced": hmod_total_over_ndisplaced,
        "scale_fit_grid": scale_fit["scale_grid"],
        "scale_fit_negative_residual_sum": scale_fit["negative_residual_sum"],
        "scale_fit_broken_line_params": scale_fit["broken_line_params"],
        "Hdis_data": Hdis,
        "Hmod_background": Hmod,
        "Htrue_smooth": Htrue_smooth,
        "Hdis_smooth": Hdis_smooth,
        "Hsub_smooth": Hsub_smooth,
    }

def build_b_only_astrometric_models(models_theta):
    """
    Build one theta-only model per WDS |b| stratum for missing m_WDS.

    Within each latitude bin, combine the six independently calibrated
    theta-only WDS-magnitude strata in count space. Because those source models
    were themselves trained without conditioning on Gaia G availability, this
    mixture also does not inherit a finite-G selection condition.

    The remaining explicit assumption is that, at fixed |b|, the reference-
    magnitude mixture represented by targets with measured m_WDS is applicable
    to targets whose WDS magnitude is missing. The model is disabled unless all
    six calibrated magnitude strata are available.
    """
    models_1d_b = {}

    for b_key in b_bins:
        signal_theta = np.zeros(len(dist_bins) - 1, dtype=float)
        background_theta = np.zeros(len(dist_bins) - 1, dtype=float)
        true_total = 0.0
        source_scales = []
        n_source_strata = 0

        for mag_key in wds_mag_strata:
            model = models_theta.get((*b_key, *mag_key))
            if model is None:
                continue

            signal_theta += model["Hsub_smooth"]
            background_theta += model["Hdis_smooth"]
            true_total += float(np.sum(model["Htrue_smooth"]))
            source_scales.append(model["scale_S"])
            n_source_strata += 1

        signal_total = float(np.sum(signal_theta))
        background_total = float(np.sum(background_theta))

        if n_source_strata != len(wds_mag_strata):
            models_1d_b[b_key] = None
            print(
                f"  Unmodeled astrometry-only latitude stratum: |b|={b_key} "
                f"({n_source_strata}/{len(wds_mag_strata)} calibrated theta-only "
                "magnitude strata; all are required for the missing-m_WDS mixture)"
            )
            continue

        if true_total <= 0.0 or signal_total <= 0.0 or background_total <= 0.0:
            models_1d_b[b_key] = None
            continue

        P1 = signal_total / true_total
        if not np.isfinite(P1) or P1 < 0.0 or P1 > 1.0:
            models_1d_b[b_key] = None
            continue
        P0 = 1.0 - P1

        f1_dist = signal_theta / signal_total
        f0_dist = background_theta / background_total
        denominator = (f1_dist * P1) + (f0_dist * P0)
        bayes_1d = np.full_like(f1_dist, np.nan, dtype=float)
        np.divide(
            f1_dist * P1,
            denominator,
            out=bayes_1d,
            where=denominator > 0.0,
        )

        models_1d_b[b_key] = {
            "mode": "1D_b_theta_mixture",
            "f1": f1_dist,
            "f0": f0_dist,
            "bayes_1d": bayes_1d,
            "undefined_bayes_cells": int(np.count_nonzero(~np.isfinite(bayes_1d))),
            "prior_H1": float(P1),
            "prior_H0": float(P0),
            # No single S exists: this is a count-space mixture of six
            # independently calibrated theta-only magnitude strata.
            "scale_S": np.nan,
            "source_scale_min": float(np.min(source_scales)),
            "source_scale_max": float(np.max(source_scales)),
            "source_scale_median": float(np.median(source_scales)),
            "N_source_strata": int(n_source_strata),
            "dist_bins": dist_bins,
            "N_signal": float(signal_total),
        }

    return models_1d_b

def build_empirical_bayesian_models(raw_table, disp_table):
    """
    Build the empirical Bayesian calibration bundle.

    2-D models (18):
        condition on (WDS magnitude stratum, WDS |b| stratum), require finite
        Gaia G, and evaluate (theta, G_Gaia - m_WDS).

    Theta-only models (18):
        use the same (m_WDS, |b|) strata but do NOT condition on Gaia G being
        finite. They are independently calibrated in theta and are used when
        m_WDS is known but Gaia G is missing.

    |b|-only models (3):
        used when m_WDS itself is unavailable; each is a count-space mixture of
        all six calibrated theta-only magnitude strata at that |b|.
    """
    print("\nBuilding Medan-style empirical Bayesian models...")

    raw_df = raw_table.to_pandas() if isinstance(raw_table, Table) else raw_table.copy()
    disp_df = disp_table.to_pandas() if isinstance(disp_table, Table) else disp_table.copy()

    raw_wds_mag = pd.to_numeric(raw_df["wds_mag"], errors="coerce").to_numpy(float)
    disp_wds_mag = pd.to_numeric(disp_df["wds_mag"], errors="coerce").to_numpy(float)

    # Non-V-like WDS magnitudes (notes B, R, K) are treated as missing: they
    # would place the target in the wrong magnitude stratum and shift q.
    raw_wds_mag = np.where(_non_v_mask(raw_df), np.nan, raw_wds_mag)
    disp_wds_mag = np.where(_non_v_mask(disp_df), np.nan, disp_wds_mag)
    raw_g = pd.to_numeric(raw_df["phot_g_mean_mag"], errors="coerce").to_numpy(float)
    disp_g = pd.to_numeric(disp_df["phot_g_mean_mag"], errors="coerce").to_numpy(float)
    raw_b = np.abs(pd.to_numeric(raw_df["gal_b"], errors="coerce").to_numpy(float))
    disp_b = np.abs(pd.to_numeric(disp_df["gal_b"], errors="coerce").to_numpy(float))

    models_2d = {}
    models_theta = {}

    for b_min, b_max in b_bins:
        for mag_min, mag_max in wds_mag_strata:
            key = (b_min, b_max, mag_min, mag_max)

            # Common WDS conditioning for the 2-D and theta-only models.
            raw_base_mask = (
                (raw_b >= b_min) &
                (raw_b < b_max) &
                np.isfinite(raw_wds_mag) &
                (raw_wds_mag != 1234.0) &
                (raw_wds_mag >= mag_min) &
                (raw_wds_mag < mag_max)
            )
            disp_base_mask = (
                (disp_b >= b_min) &
                (disp_b < b_max) &
                np.isfinite(disp_wds_mag) &
                (disp_wds_mag != 1234.0) &
                (disp_wds_mag >= mag_min) &
                (disp_wds_mag < mag_max)
            )

            # Full 2-D q model necessarily requires finite Gaia G.
            raw_2d = raw_df.loc[raw_base_mask & np.isfinite(raw_g)].copy()
            disp_2d = disp_df.loc[disp_base_mask & np.isfinite(disp_g)].copy()

            model_2d = None
            if len(raw_2d) > 0 and len(disp_2d) > 0:
                audit_start = len(FIT_AUDIT)
                model_2d = build_bayesian_model_2d(raw_2d, disp_2d)
                for audit in FIT_AUDIT[audit_start:]:
                    audit.update(b_min=b_min, b_max=b_max, mag_min=mag_min, mag_max=mag_max)

            if model_2d is None:
                print(
                    "  Unmodeled 2-D stratum: "
                    f"|b|=[{b_min},{b_max}), "
                    f"m_WDS=[{mag_min},{mag_max}) "
                    f"(raw={len(raw_2d)}, disp={len(disp_2d)}; "
                    "Medan scale/background model not identifiable)"
                )
            models_2d[key] = model_2d

            # Independent theta-only calibration. Gaia G availability is not part
            # of the training selection because theta itself does not require G.
            raw_theta = raw_df.loc[raw_base_mask].copy()
            disp_theta = disp_df.loc[disp_base_mask].copy()

            model_theta = None
            if len(raw_theta) > 0 and len(disp_theta) > 0:
                model_theta = build_bayesian_model_theta_only(raw_theta, disp_theta)

            if model_theta is None:
                print(
                    "  Unmodeled theta-only stratum: "
                    f"|b|=[{b_min},{b_max}), "
                    f"m_WDS=[{mag_min},{mag_max}) "
                    f"(raw={len(raw_theta)}, disp={len(disp_theta)}; "
                    "1-D scale/background model not identifiable)"
                )
            models_theta[key] = model_theta

    valid_2d = sum(model is not None for model in models_2d.values())
    valid_theta = sum(model is not None for model in models_theta.values())
    print(f"Generated {valid_2d}/18 valid 2-D probability strata.")
    print(f"Generated {valid_theta}/18 valid theta-only probability strata.")

    models_1d_b = build_b_only_astrometric_models(models_theta)
    valid_1d = sum(model is not None for model in models_1d_b.values())
    print(f"Generated {valid_1d}/3 valid astrometry-only latitude strata.")

    return {
        "models_2d": models_2d,
        "models_theta": models_theta,
        "models_1d_b": models_1d_b,
    }


# -----------------------------------------------------------------------------
# Candidate scoring
# -----------------------------------------------------------------------------
def score_candidates(raw_table, model_bundle):
    """
    Evaluate every RAW candidate with a Medan-style pairwise posterior.
    
    VECTORIZED VERSION:
    Replaces iteration with boolean masking and numpy array mapping for
    drastic performance improvements on the full WDS catalog.
    """
    raw_df = raw_table.to_pandas().copy() if isinstance(raw_table, Table) else raw_table.copy()

    models_2d = model_bundle["models_2d"]
    models_theta = model_bundle["models_theta"]
    models_1d_b = model_bundle["models_1d_b"]

    raw_df["quasi_color"] = np.nan
    raw_df["posterior_prob"] = np.nan
    raw_df["log_odds"] = np.nan
    raw_df["bayes_model"] = "unmodeled"
    raw_df["model_prior_H1"] = np.nan
    raw_df["model_prior_H0"] = np.nan
    raw_df["scale_S"] = np.nan
    raw_df["assignment_eligible"] = (
        pd.to_numeric(raw_df["dist_arcsec"], errors="coerce") <= ASSIGNMENT_RADIUS_ARCSEC
    )

    def vectorize_get_hist_bin(values, bins):
        """Vectorized equivalent of get_hist_bin using np.digitize."""
        idx = np.digitize(values, bins) - 1
        finite_mask = np.isfinite(values)
        
        is_right_edge = np.zeros_like(values, dtype=bool)
        is_right_edge[finite_mask] = np.isclose(values[finite_mask], bins[-1])
        
        idx[is_right_edge] = len(bins) - 2
        idx[(idx < 0) | (idx >= len(bins) - 1) | ~finite_mask] = -1
        return idx

    # Extract columns as fast numpy arrays
    dist_arcsec = pd.to_numeric(raw_df["dist_arcsec"], errors="coerce").to_numpy(float)
    wds_mag = pd.to_numeric(raw_df.get("wds_mag", np.nan), errors="coerce").to_numpy(float)
    g_mag = pd.to_numeric(raw_df.get("phot_g_mean_mag", np.nan), errors="coerce").to_numpy(float)
    b_abs = np.abs(pd.to_numeric(raw_df.get("gal_b", np.nan), errors="coerce").to_numpy(float))

    # Non-V-like WDS magnitudes are not used for modeling; these targets are
    # scored with the |b|-only angular model.
    non_v = _non_v_mask(raw_df)
    wds_mag = np.where(non_v, np.nan, wds_mag)

    has_wds_mag = np.isfinite(wds_mag) & (wds_mag != 1234.0)
    has_gaia_g = np.isfinite(g_mag)

    quasi_color = g_mag - wds_mag
    
    dist_idx_arr = vectorize_get_hist_bin(dist_arcsec, dist_bins)
    mag_idx_arr = vectorize_get_hist_bin(quasi_color, dmag_bins)
    valid_dist_mask = (dist_idx_arr != -1)

    for b_min, b_max in b_bins:
        b_mask = (b_abs >= b_min) & (b_abs < b_max)
        
        # 1. 1D |b|-only models (missing wds_mag)
        mask_1d_b = b_mask & ~has_wds_mag & valid_dist_mask
        if np.any(mask_1d_b):
            b_key = (b_min, b_max)
            model_1d = models_1d_b.get(b_key)
            if model_1d is not None:
                valid_dist_idx = dist_idx_arr[mask_1d_b]
                posteriors = model_1d["bayes_1d"][valid_dist_idx]
                
                finite_mask = np.isfinite(posteriors)
                if np.any(finite_mask):
                    update_mask = mask_1d_b.copy()
                    update_mask[mask_1d_b] = finite_mask
                    
                    raw_df.loc[update_mask, "posterior_prob"] = posteriors[finite_mask]
                    raw_df.loc[update_mask, "model_prior_H1"] = model_1d["prior_H1"]
                    raw_df.loc[update_mask, "model_prior_H0"] = model_1d["prior_H0"]
                    raw_df.loc[update_mask, "scale_S"] = model_1d["scale_S"]
                    raw_df.loc[update_mask, "bayes_model"] = np.select(
                        [non_v[update_mask], has_gaia_g[update_mask]],
                        ["1D_b_nonV_WDS_mag", "1D_b_missing_WDS_mag"],
                        default="1D_b_missing_WDS_and_G",
                    )

        # 2. Iterate over WDS magnitude strata
        for mag_min, mag_max in wds_mag_strata:
            key = (b_min, b_max, mag_min, mag_max)
            base_mask = b_mask & has_wds_mag & (wds_mag >= mag_min) & (wds_mag < mag_max) & valid_dist_mask
            
            # 2A. 2D Models (has wds_mag and has gaia_g)
            mask_2d = base_mask & has_gaia_g
            if np.any(mask_2d):
                model_2d = models_2d.get(key)
                if model_2d is not None:
                    raw_df.loc[mask_2d, "quasi_color"] = quasi_color[mask_2d]

                    invalid_q = mask_2d & (mag_idx_arr == -1)
                    if np.any(invalid_q):
                        q_invalid_val = quasi_color[invalid_q][0]
                        raise RuntimeError(
                            f"Candidate q={q_invalid_val:.6f} lies outside the configured quasi-color "
                            f"support [{dmag_bins[0]}, {dmag_bins[-1]}]."
                        )
                    
                    valid_dist_idx = dist_idx_arr[mask_2d]
                    valid_mag_idx = mag_idx_arr[mask_2d]
                    
                    posteriors = model_2d["bayes_2d"][valid_dist_idx, valid_mag_idx]
                    finite_mask = np.isfinite(posteriors)
                    
                    if np.any(finite_mask):
                        update_mask = mask_2d.copy()
                        update_mask[mask_2d] = finite_mask
                        
                        raw_df.loc[update_mask, "posterior_prob"] = posteriors[finite_mask]
                        raw_df.loc[update_mask, "model_prior_H1"] = model_2d["prior_H1"]
                        raw_df.loc[update_mask, "model_prior_H0"] = model_2d["prior_H0"]
                        raw_df.loc[update_mask, "scale_S"] = model_2d["scale_S"]
                        raw_df.loc[update_mask, "bayes_model"] = "2D_WDSref"

            # 2B. Theta Models (has wds_mag but missing gaia_g)
            mask_theta = base_mask & ~has_gaia_g
            if np.any(mask_theta):
                model_theta = models_theta.get(key)
                if model_theta is not None:
                    valid_dist_idx = dist_idx_arr[mask_theta]
                    posteriors = model_theta["bayes_1d"][valid_dist_idx]
                    
                    finite_mask = np.isfinite(posteriors)
                    if np.any(finite_mask):
                        update_mask = mask_theta.copy()
                        update_mask[mask_theta] = finite_mask
                        
                        raw_df.loc[update_mask, "posterior_prob"] = posteriors[finite_mask]
                        raw_df.loc[update_mask, "model_prior_H1"] = model_theta["prior_H1"]
                        raw_df.loc[update_mask, "model_prior_H0"] = model_theta["prior_H0"]
                        raw_df.loc[update_mask, "scale_S"] = model_theta["scale_S"]
                        raw_df.loc[update_mask, "bayes_model"] = "1D_magb_missing_G_theta_calibrated"

    # 3. Calculate log_odds mathematically using array operations
    valid_posteriors = raw_df["posterior_prob"].notna()
    if valid_posteriors.any():
        post_probs = raw_df.loc[valid_posteriors, "posterior_prob"].to_numpy()
        utility = np.clip(post_probs, 1e-12, 1.0 - 1e-12)
        log_odds = np.log(utility) - np.log1p(-utility)
        raw_df.loc[valid_posteriors, "log_odds"] = log_odds

    return raw_df


# -----------------------------------------------------------------------------
# Global bipartite assignment
# -----------------------------------------------------------------------------
def build_graph_components(scored_df):
    """
    Find connected components of the WDS-component/Gaia candidate graph.

    Only non-negative-utility edges (log_odds >= 0, equivalently posterior >= 0.5)
    are needed for the assignment graph. Negative-utility edges can never improve
    the objective because every WDS component and Gaia source has a zero-cost dummy
    orphan option. Removing them therefore leaves the optimum unchanged while
    preventing irrelevant weak edges from joining otherwise independent components.

    Returns both the connected components and a per-WDS edge lookup so the full
    scored DataFrame never has to be rescanned inside the component loop.
    """
    w_to_g = {}
    g_to_w = {}
    edges_by_w = {}

    for row in scored_df.itertuples(index=False):
        if (
            not np.isfinite(row.posterior_prob)
            or not bool(row.assignment_eligible)
            or not np.isfinite(row.log_odds)
            or float(row.log_odds) < 0.0
        ):
            continue

        w = int(row.upload_id)
        g = int(row.source_id)
        row_id = int(row.row_id)
        log_odds = float(row.log_odds)

        w_to_g.setdefault(w, set()).add(g)
        g_to_w.setdefault(g, set()).add(w)
        dist = float(row.dist_arcsec) if np.isfinite(row.dist_arcsec) else 0.0
        edges_by_w.setdefault(w, []).append((g, log_odds, row_id, dist))

    visited_w = set()
    visited_g = set()
    components = []

    for start_w in sorted(w_to_g):
        if start_w in visited_w:
            continue

        stack = [("w", start_w)]
        component_w = set()
        component_g = set()

        while stack:
            node_type, node = stack.pop()

            if node_type == "w":
                if node in visited_w:
                    continue
                visited_w.add(node)
                component_w.add(node)

                for g in w_to_g.get(node, ()):
                    if g not in visited_g:
                        stack.append(("g", g))
            else:
                if node in visited_g:
                    continue
                visited_g.add(node)
                component_g.add(node)

                for w in g_to_w.get(node, ()):
                    if w not in visited_w:
                        stack.append(("w", w))

        components.append((component_w, component_g))

    return components, edges_by_w


def assignment_margins(cost, M, N, pair_to_row, row_ind, col_ind):
    """Return edge exclusion margins and the runner-up gap on retained real edges.

    Dummy permutations never define a different association. Alternatives may
    orphan a target. Margins use clipped pairwise log-odds, not probabilities.
    The graph excludes negative edges, so these are margins within that retained
    graph, not runner-up gaps over discarded negative-utility associations.
    """
    optimum = -float(cost[row_ind, col_ind].sum())
    selected = {(int(r), int(c)) for r, c in zip(row_ind, col_ind)
                if r < M and c < N and (r, c) in pair_to_row}
    edge_margins = {}
    for r, c in sorted(selected):
        saved = cost[r, c]
        cost[r, c] = np.inf
        try:
            ar, ac = linear_sum_assignment(cost)
            alternative = -float(cost[ar, ac].sum())
        finally:
            cost[r, c] = saved
        gap = optimum - alternative
        if gap < -1e-8 * max(1.0, abs(optimum)):
            raise RuntimeError("Alternative assignment exceeds reported optimum.")
        edge_margins[pair_to_row[(r, c)]] = max(0.0, gap)
    group_gap = min(edge_margins.values(), default=np.inf)
    # A strict superset of the selected real edges can differ only by adding
    # zero-utility edges between currently orphaned nodes. Exclusion alone would
    # miss that kind of tie (including an all-orphan optimum).
    used_w = {r for r, _ in selected}
    used_g = {c for _, c in selected}
    zero_utility = ASSIGNMENT_TIE_EPS * ASSIGNMENT_RADIUS_ARCSEC     # log-odds 0 plus the tie-break term
    if any(r not in used_w and c not in used_g and 0.0 <= cost[r, c] <= zero_utility
           for r, c in pair_to_row):
        group_gap = 0.0
    return optimum, group_gap, edge_margins


def optimize_global_assignments(scored_df, wds_df):
    """
    Solve the global one-to-one WDS-component/Gaia assignment problem.

    Candidate edges are indexed once. Each connected component is solved
    independently with assignment margins, and final output uses vectorized joins.
    """
    print("\nResolving the global assignment (Budavari & Basu 2016)...")
    t0 = time.time()

    scored_df = scored_df.copy()
    wds_df = wds_df.copy()

    # Require integer identifiers for graph construction and output joins.
    for col in ("upload_id", "source_id", "row_id"):
        scored_df[col] = pd.to_numeric(scored_df[col], errors="raise").astype(np.int64)

    if scored_df["assignment_eligible"].dtype != bool:
        scored_df["assignment_eligible"] = (
            scored_df["assignment_eligible"].astype(str).str.lower().eq("true")
        )

    # One O(E) lookup used everywhere below. row_id is unique in the scored file.
    scored_by_row = scored_df.set_index("row_id", drop=False)

    components, edges_by_w = build_graph_components(scored_df)
    if components:
        # Select one actual component by padded matrix size, breaking size ties
        # by edge count. All reported counts belong to that same component.
        largest_id, (largest_w_nodes, largest_g_nodes) = max(
            enumerate(components),
            key=lambda item: (
                len(item[1][0]) + len(item[1][1]),
                sum(len(edges_by_w[w]) for w in item[1][0]),
            ),
        )
        largest_w = len(largest_w_nodes)
        largest_g = len(largest_g_nodes)
        largest_edges = sum(len(edges_by_w[w]) for w in largest_w_nodes)
        print(
            f"Assignment graph: {len(components)} connected components; "
            f"largest by padded matrix size is group {largest_id}: "
            f"{largest_w} WDS / {largest_g} Gaia / {largest_edges} edges "
            f"(padded matrix size {largest_w + largest_g})."
        )
    else:
        print("Assignment graph contains no non-negative-utility candidate edges.")

    assigned_source = {}
    assigned_row = {}
    group_diagnostics = {}
    edge_margin_by_w = {}

    # Highest-posterior individual eligible candidate is retained regardless of
    # whether posterior < 0.5, so it remains useful as a diagnostic suggestion.
    valid_candidates = scored_df[
        np.isfinite(scored_df["posterior_prob"]) &
        scored_df["assignment_eligible"].astype(bool)
    ]

    if not valid_candidates.empty:
        # Exact posterior ties go to the closer candidate, as in the assignment solver.
        best_idx = (valid_candidates
                    .sort_values(["posterior_prob", "dist_arcsec"], ascending=[False, True], kind="mergesort")
                    .groupby("upload_id", sort=False).head(1).index)
        best_summary = valid_candidates.loc[
            best_idx,
            ["upload_id", "source_id", "posterior_prob", "dist_arcsec", "quasi_color", "bayes_model"]
        ].copy()
        best_summary.rename(columns={
            "source_id": "best_source_id",
            "posterior_prob": "best_posterior_prob",
            "dist_arcsec": "best_dist_arcsec",
            "quasi_color": "best_quasi_color",
            "bayes_model": "best_bayes_model",
        }, inplace=True)
        best_summary["best_source_id"] = best_summary["best_source_id"].astype("Int64")
    else:
        best_summary = pd.DataFrame(columns=[
            "upload_id", "best_source_id", "best_posterior_prob", "best_dist_arcsec",
            "best_quasi_color", "best_bayes_model"
        ])
        best_summary["best_source_id"] = best_summary["best_source_id"].astype("Int64")

    # Solve each independent connected component using only pre-indexed edges.
    for group_id, (component_w, component_g) in enumerate(components):
        w_nodes = sorted(component_w)
        g_nodes = sorted(component_g)
        M = len(w_nodes)
        N = len(g_nodes)

        size = M + N
        cost = np.zeros((size, size), dtype=float)
        cost[:M, :N] = 1e6

        w_index = {w: i for i, w in enumerate(w_nodes)}
        g_index = {g: j for j, g in enumerate(g_nodes)}
        pair_to_row = {}

        for w in w_nodes:
            i = w_index[w]
            for g, log_odds, row_id, dist in edges_by_w.get(w, ()):
                j = g_index.get(g)
                if j is None:
                    continue
                # Exact ties (same posterior cell) go to the closer candidate.
                cost[i, j] = -log_odds + ASSIGNMENT_TIE_EPS * dist
                pair_to_row[(i, j)] = row_id

        row_ind, col_ind = linear_sum_assignment(cost)
        optimum, group_gap, edge_gaps = assignment_margins(
            cost, M, N, pair_to_row, row_ind, col_ind)
        for w in w_nodes:
            group_diagnostics[w] = {
                "assignment_group_id": group_id,
                "assignment_group_n_wds": M, "assignment_group_n_gaia": N,
                "assignment_group_n_edges": len(pair_to_row),
                "assignment_group_objective": optimum,
                "assignment_group_margin": group_gap,
            }

        for r, c in zip(row_ind, col_ind):
            if r >= M or c >= N:
                continue
            if cost[r, c] >= 1e5:
                continue

            row_id = pair_to_row[(r, c)]
            row = scored_by_row.loc[row_id]
            w = int(row["upload_id"])
            g = int(row["source_id"])
            assigned_source[w] = g
            assigned_row[w] = row_id
            edge_margin_by_w[w] = edge_gaps.get(row_id, np.nan)

    print(
        f"Assignment stage finished in {time.time() - t0:.1f} s; "
        f"assembling final catalog..."
    )

    # -------------------------------------------------------------------------
    # Build one output row per WDS component with vectorized joins.
    # -------------------------------------------------------------------------
    wds_cols_ordered = [
        "wds_id", "discoverer", "component", "first_obs", "last_obs",
        "observations", "position_angle", "separation", "mag_primary",
        "mag_secondary", "spectral_type", "pmra_primary", "pmdec_primary",
        "pmra_secondary", "pmdec_secondary", "notes", "ra_hh", "ra_mm",
        "ra_ss", "ra", "dec_sign", "dec_deg", "dec_mm", "dec_ss", "dec",
        "component_type", "upload_id", "ra_wds_propagated", "dec_wds_propagated", "wds_mag",
        "wds_mag_nonV", "gal_b"
    ]

    final_df = wds_df[wds_cols_ordered].copy()
    final_df = final_df.merge(best_summary, on="upload_id", how="left", sort=False)
    final_df["best_bayes_model"] = final_df["best_bayes_model"].fillna("none")
    final_df["best_source_id"] = final_df["best_source_id"].astype("Int64")

    wds_side_candidate_columns = {
        "upload_id", "wds_id", "component", "wds_mag", "wds_mag_nonV",
        "gal_b", "row_id"
    }
    gaia_columns = [
        col for col in scored_df.columns
        if col not in wds_side_candidate_columns
    ]

    if assigned_row:
        assigned_ids = list(assigned_row.values())
        assigned_rows_df = scored_by_row.loc[assigned_ids, ["upload_id"] + gaia_columns].copy()

        # IMPORTANT: convert integer-valued Gaia columns to Pandas nullable Int64
        # *before* the left merge.  A left merge from an int64 column onto the full
        # WDS table introduces missing values for unassigned components; Pandas then
        # promotes ordinary int64 to float64.  Gaia source_id values exceed 2**53, so
        # that promotion irreversibly rounds many 19-digit IDs.  Converting only
        # after the merge is too late.  Nullable Int64 preserves exact integers while
        # still allowing <NA> for unassigned rows.
        integer_gaia_columns = []
        for col in gaia_columns:
            if pd.api.types.is_integer_dtype(scored_df[col].dtype):
                assigned_rows_df[col] = assigned_rows_df[col].astype("Int64")
                integer_gaia_columns.append(col)

        assigned_rows_df.rename(
            columns={col: f"assigned_{col}" for col in gaia_columns},
            inplace=True
        )
        final_df = final_df.merge(assigned_rows_df, on="upload_id", how="left", sort=False)

        # Defensive dtype assertion after the merge.  This must never route the
        # values through float64; doing so would destroy exact Gaia identifiers.
        for col in integer_gaia_columns:
            out_col = f"assigned_{col}"
            final_df[out_col] = final_df[out_col].astype("Int64")
    else:
        for col in gaia_columns:
            out_col = f"assigned_{col}"
            if pd.api.types.is_integer_dtype(scored_df[col].dtype):
                final_df[out_col] = pd.Series(pd.array([pd.NA] * len(final_df), dtype="Int64"))
            else:
                final_df[out_col] = np.nan

    assigned_w = set(assigned_row)
    has_best = final_df["best_source_id"].notna()
    is_assigned = final_df["upload_id"].isin(assigned_w)
    final_df["assignment_status"] = np.select(
        [is_assigned, has_best],
        ["assigned_global", "not_assigned_global"],
        default="no_modeled_candidate"
    )
    for col in ("assignment_group_id", "assignment_group_n_wds",
                "assignment_group_n_gaia", "assignment_group_n_edges",
                "assignment_group_objective", "assignment_group_margin"):
        values = {w: d[col] for w, d in group_diagnostics.items()}
        final_df[col] = final_df["upload_id"].map(values)
        if col in ("assignment_group_id", "assignment_group_n_wds",
                   "assignment_group_n_gaia", "assignment_group_n_edges"):
            final_df[col] = final_df[col].astype("Int64")
    final_df["assigned_edge_margin"] = final_df["upload_id"].map(edge_margin_by_w)
    print(f"Final catalog assembly finished in {time.time() - t0:.1f} s total.")
    return final_df


# -----------------------------------------------------------------------------
# Shared sources after the global assignment
# -----------------------------------------------------------------------------
def resolve_shared_sources(final_df):
    """
    Let unassigned records inherit a Gaia source assigned to another record.

    An unassigned record (not_assigned_global) inherits the source S assigned
    to a "winner" record of the same assignment group when S is its own
    locally preferred candidate and either
        tie:        |p(record, S) - p(winner, S)| <= SHARED_SOURCE_PROB_TIE,
                    so the one-to-one solution chose between equal utilities;
        same_label: the two records share wds_id and component label, i.e.
                    the WDS component file lists the same component twice.

    No separation or magnitude threshold is involved. assigned_source_id and
    assignment_status are left unchanged; the new columns are
        shared_source_id, shared_source_reason, shared_with_upload_id,
        effective_source_id.
    The pair-level partner extension requires reconstructed WDS pairs and is
    applied by the summary generator.
    """
    df = final_df.copy()
    status = df["assignment_status"].astype(str)

    winners = df.loc[
        status == "assigned_global",
        ["upload_id", "assignment_group_id", "assigned_source_id",
         "assigned_posterior_prob", "wds_id", "component"],
    ].rename(columns={
        "upload_id": "shared_with_upload_id",
        "assigned_source_id": "shared_source_id",
        "assigned_posterior_prob": "winner_posterior_prob",
        "wds_id": "winner_wds_id",
        "component": "winner_component",
    })

    orphans = df.loc[
        (status == "not_assigned_global")
        & df["best_source_id"].notna()
        & df["assignment_group_id"].notna(),
        ["upload_id", "assignment_group_id", "best_source_id",
         "best_posterior_prob", "wds_id", "component"],
    ]

    m = orphans.merge(
        winners,
        left_on=["assignment_group_id", "best_source_id"],
        right_on=["assignment_group_id", "shared_source_id"],
        how="inner",
    )

    tie = (
        (m["best_posterior_prob"] - m["winner_posterior_prob"]).abs()
        <= SHARED_SOURCE_PROB_TIE
    ).to_numpy(bool)
    same_label = (
        (m["wds_id"].astype(str) == m["winner_wds_id"].astype(str))
        & (m["component"].astype(str) == m["winner_component"].astype(str))
    ).to_numpy(bool)
    reason = np.select(
        [tie & same_label, tie, same_label],
        ["tie+same_label", "tie", "same_label"],
        default="",
    )
    m = m.assign(shared_source_reason=reason)
    m = m[m["shared_source_reason"] != ""]

    if m["upload_id"].duplicated().any():
        raise RuntimeError("A record matched more than one shared-source winner.")

    m = m[["upload_id", "shared_source_id", "shared_source_reason",
           "shared_with_upload_id"]].copy()
    m["shared_source_id"] = m["shared_source_id"].astype("Int64")
    m["shared_with_upload_id"] = m["shared_with_upload_id"].astype("Int64")

    # Merge, not map: keeps the 19-digit identifiers as exact nullable Int64.
    df = df.merge(m, on="upload_id", how="left", sort=False)
    df["shared_source_id"] = df["shared_source_id"].astype("Int64")
    df["shared_with_upload_id"] = df["shared_with_upload_id"].astype("Int64")
    df["shared_source_reason"] = df["shared_source_reason"].fillna("")

    assigned = df["assigned_source_id"].astype("Int64")
    df["effective_source_id"] = assigned.where(
        assigned.notna(), df["shared_source_id"]
    ).astype("Int64")

    counts = df["shared_source_reason"].value_counts()
    print("\nShared sources resolved after the global assignment:")
    for key in ("tie", "same_label", "tie+same_label"):
        print(f"  {key:15s} {int(counts.get(key, 0))}")
    print(f"  total           {int((df['shared_source_reason'] != '').sum())}")
    return df


# -----------------------------------------------------------------------------
# Model diagnostics / reproducibility products
# -----------------------------------------------------------------------------
def save_model_diagnostics(model_bundle, model_summary_path, model_arrays_path):
    """Save per-stratum scalar diagnostics and full model arrays."""
    models_2d = model_bundle["models_2d"]
    models_theta = model_bundle["models_theta"]
    models_1d_b = model_bundle["models_1d_b"]

    summary_rows = []
    arrays = {
        "dist_bins": np.asarray(dist_bins, dtype=float),
        "dmag_bins": np.asarray(dmag_bins, dtype=float),
    }

    for key, model in models_2d.items():
        b_min, b_max, mag_min, mag_max = key
        row = {
            "model_type": "2D",
            "b_min": b_min,
            "b_max": b_max,
            "mag_min": mag_min,
            "mag_max": mag_max,
            "valid": model is not None,
        }

        tag = (
            f"b_{b_min:g}_{b_max:g}__m_"
            f"{str(mag_min).replace('-', 'neg').replace('.', 'p')}_"
            f"{str(mag_max).replace('-', 'neg').replace('.', 'p')}"
        )

        if model is not None:
            row.update({
                "N_true": model["N_true"],
                "N_displaced": model["N_displaced"],
                "N_signal": model["N_signal"],
                "prior_H1": model["prior_H1"],
                "prior_H0": model["prior_H0"],
                "scale_S": model["scale_S"],
                "background_C": model["background_C"],
                "angular_slope": model["angular_slope"],
                "angular_intercept": model["angular_intercept"],
                "angular_fit_max_arcsec": model["angular_fit_max_arcsec"],
                "angular_negative_bins_floored": model["angular_negative_bins_floored"],
                "quasicolor_n_components": model["quasicolor_n_components"],
                "quasicolor_bic": model["quasicolor_bic"],
                "quasicolor_residual_ss": model["quasicolor_residual_ss"],
                "quasicolor_n_positive_bins": model["quasicolor_n_positive_bins"],
                "quasicolor_model_mass_outside_occupied_range": model["quasicolor_model_mass_outside_occupied_range"],
                "Hmod_total_over_Ndisplaced": model["Hmod_total_over_Ndisplaced"],
                "undefined_bayes_cells": model["undefined_bayes_cells"],
            })
            arrays[f"{tag}__bayes_2d"] = model["bayes_2d"]
            arrays[f"{tag}__Htrue_smooth"] = model["Htrue_smooth"]
            arrays[f"{tag}__Hdis_smooth"] = model["Hdis_smooth"]
            arrays[f"{tag}__Hsub_smooth"] = model["Hsub_smooth"]
            arrays[f"{tag}__Hdis_data"] = model["Hdis_data"]
            arrays[f"{tag}__Hmod_background"] = model["Hmod_background"]
            arrays[f"{tag}__quasicolor_fit_params"] = model["quasicolor_fit_params"]
            arrays[f"{tag}__scale_grid"] = model["scale_fit_grid"]
            arrays[f"{tag}__negative_residual_sum"] = model["scale_fit_negative_residual_sum"]
            arrays[f"{tag}__broken_line_params"] = model["scale_fit_broken_line_params"]

        summary_rows.append(row)

    for key, model in models_theta.items():
        b_min, b_max, mag_min, mag_max = key
        row = {
            "model_type": "1D_theta_magb_all_G",
            "b_min": b_min,
            "b_max": b_max,
            "mag_min": mag_min,
            "mag_max": mag_max,
            "valid": model is not None,
        }

        tag = (
            f"b_{b_min:g}_{b_max:g}__m_"
            f"{str(mag_min).replace('-', 'neg').replace('.', 'p')}_"
            f"{str(mag_max).replace('-', 'neg').replace('.', 'p')}__theta_all_G"
        )

        if model is not None:
            row.update({
                "N_true": model["N_true"],
                "N_displaced": model["N_displaced"],
                "N_signal": model["N_signal"],
                "prior_H1": model["prior_H1"],
                "prior_H0": model["prior_H0"],
                "scale_S": model["scale_S"],
                "angular_slope": model["angular_slope"],
                "angular_intercept": model["angular_intercept"],
                "angular_fit_max_arcsec": model["angular_fit_max_arcsec"],
                "angular_negative_bins_floored": model["angular_negative_bins_floored"],
                "Hmod_total_over_Ndisplaced": model["Hmod_total_over_Ndisplaced"],
                "undefined_bayes_cells": model["undefined_bayes_cells"],
            })
            arrays[f"{tag}__bayes_1d"] = model["bayes_1d"]
            arrays[f"{tag}__Htrue_smooth"] = model["Htrue_smooth"]
            arrays[f"{tag}__Hdis_smooth"] = model["Hdis_smooth"]
            arrays[f"{tag}__Hsub_smooth"] = model["Hsub_smooth"]
            arrays[f"{tag}__Hdis_data"] = model["Hdis_data"]
            arrays[f"{tag}__Hmod_background"] = model["Hmod_background"]
            arrays[f"{tag}__scale_grid"] = model["scale_fit_grid"]
            arrays[f"{tag}__negative_residual_sum"] = model["scale_fit_negative_residual_sum"]
            arrays[f"{tag}__broken_line_params"] = model["scale_fit_broken_line_params"]

        summary_rows.append(row)

    for b_key, model in models_1d_b.items():
        b_min, b_max = b_key
        row = {
            "model_type": "1D_missing_WDS_mag",
            "b_min": b_min,
            "b_max": b_max,
            "mag_min": np.nan,
            "mag_max": np.nan,
            "valid": model is not None,
        }
        if model is not None:
            row.update({
                "N_signal": model["N_signal"],
                "prior_H1": model["prior_H1"],
                "prior_H0": model["prior_H0"],
                "scale_S": np.nan,
                "source_scale_min": model["source_scale_min"],
                "source_scale_max": model["source_scale_max"],
                "source_scale_median": model["source_scale_median"],
                "N_source_strata": model["N_source_strata"],
                "undefined_bayes_cells": model["undefined_bayes_cells"],
            })
            tag = f"b_{b_min:g}_{b_max:g}__missing_wds_mag"
            arrays[f"{tag}__bayes_1d"] = model["bayes_1d"]
        summary_rows.append(row)

    for path in (model_summary_path, model_arrays_path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    pd.DataFrame(summary_rows).to_csv(model_summary_path, index=False)
    np.savez_compressed(model_arrays_path, **arrays)

    print(f"Saved model summary to: {model_summary_path}")
    print(f"Saved model arrays to:  {model_arrays_path}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def _ensure_parent(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _check_candidate_pair_uniqueness(scored_candidates):
    """Abort rather than silently repair unexpected duplicate WDS--Gaia edges."""
    duplicated = scored_candidates.duplicated(
        ["upload_id", "source_id"], keep=False
    )
    if duplicated.any():
        n_rows = int(duplicated.sum())
        n_pairs = int(
            scored_candidates.loc[duplicated, ["upload_id", "source_id"]]
            .drop_duplicates()
            .shape[0]
        )
        raise RuntimeError(
            "Gaia retrieval/scoring produced duplicated WDS--Gaia candidate pairs: "
            f"{n_pairs} duplicated pairs involving {n_rows} rows. "
            "The production pipeline does not silently deduplicate them."
        )


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Empirical-Bayesian WDS component crossmatch to Gaia DR3 or DR4."
    )
    parser.add_argument(
        "--backend",
        choices=("ari", "esa"),
        default=DEFAULT_GAIA_BACKEND,
        help=f"Gaia TAP backend (default: {DEFAULT_GAIA_BACKEND}).",
    )
    parser.add_argument(
        "--components",
        default=DEFAULT_COMPONENTS_FILE,
        help="Input WDS component summary file.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_FILE,
        help="Final one-row-per-WDS-component output CSV.",
    )
    parser.add_argument(
        "--candidates",
        default=DEFAULT_CANDIDATE_OUTPUT_FILE,
        help="Scored 5-arcsec candidate-edge CSV.",
    )
    parser.add_argument(
        "--model-summary",
        default=DEFAULT_MODEL_SUMMARY_FILE,
        help="Per-stratum model diagnostic CSV.",
    )
    parser.add_argument(
        "--model-arrays",
        default=DEFAULT_MODEL_ARRAYS_FILE,
        help="Compressed model-array NPZ.",
    )
    return parser


def main(argv=None):
    args = build_argument_parser().parse_args(argv)
    FIT_AUDIT.clear()

    # 1. Parse and prepare WDS components.
    wds_df = parse_wds_components(args.components)
    propagate_coordinates(wds_df)
    flag_non_v_magnitudes(wds_df)
    print(
        f"WDS records with non-V-like magnitudes (notes "
        f"{', '.join(NON_V_MAG_NOTE_CODES)}): {int(wds_df['wds_mag_nonV'].sum())}"
    )

    _ensure_parent(args.output)
    _ensure_parent(args.candidates)
    _ensure_parent(args.model_summary)
    _ensure_parent(args.model_arrays)

    print(f"Using Gaia query backend: {args.backend}")

    # 2. RAW MODEL sample to 15 arcsec, minimal Gaia columns.
    raw_model_results = query_gaia_cached(
        wds_df,
        backend=args.backend,
        components_file=args.components,
        is_displaced=False,
        model_sample=True,
    )

    # 3. DISPLACED MODEL sample to 15 arcsec, minimal Gaia columns.
    disp_results = query_gaia_cached(
        wds_df,
        backend=args.backend,
        components_file=args.components,
        is_displaced=True,
        model_sample=True,
    )

    # 4. RAW CATALOG candidates to 5 arcsec, retaining all Gaia columns.
    raw_results = query_gaia_cached(
        wds_df,
        backend=args.backend,
        components_file=args.components,
        is_displaced=False,
        model_sample=False,
    )

    raw_model_results = attach_non_v_flag(raw_model_results, wds_df)
    disp_results = attach_non_v_flag(disp_results, wds_df)
    raw_results = attach_non_v_flag(raw_results, wds_df)

    raw_model_results = refresh_wds_labels(raw_model_results, wds_df)
    disp_results = refresh_wds_labels(disp_results, wds_df)
    raw_results = refresh_wds_labels(raw_results, wds_df)

    raw_model_results = apply_g_star(raw_model_results)
    disp_results = apply_g_star(disp_results)
    raw_results = apply_g_star(raw_results)

    raw_model_results = drop_duplicate_losers(raw_model_results, "raw model")
    disp_results = drop_duplicate_losers(disp_results, "displaced model")
    raw_results = drop_duplicate_losers(raw_results, "catalog")

    if len(raw_model_results) == 0:
        raise RuntimeError("No Gaia candidates were returned by the 15-arcsec RAW model query.")
    if len(disp_results) == 0:
        raise RuntimeError("No Gaia candidates were returned by the displaced model query.")
    if len(raw_results) == 0:
        raise RuntimeError("No Gaia candidates were returned by the 5-arcsec catalog query.")

    # 5. Verify the frozen q support against both 15-arcsec model samples.
    validate_quasicolor_support(raw_model_results, disp_results)

    # 6. Build the empirical Medan-style Bayesian distributions from 15 arcsec.
    model_bundle = build_empirical_bayesian_models(raw_model_results, disp_results)

    pd.DataFrame(FIT_AUDIT).to_csv(args.model_summary + '.fit_audit.csv', index=False)

    # 7. Save the calibrated model for reproducibility/auditing.
    save_model_diagnostics(
        model_bundle,
        model_summary_path=args.model_summary,
        model_arrays_path=args.model_arrays,
    )

    # 8. Score the full Gaia records returned by the 5-arcsec catalog query.
    scored_candidates = score_candidates(raw_results, model_bundle)

    # Duplicate candidate edges are unexpected with the fixed production query
    # path. Abort rather than silently selecting one representation of the pair.
    _check_candidate_pair_uniqueness(scored_candidates)

    # 9. Save every scored final-candidate edge before assignment.
    scored_candidates.to_csv(args.candidates, index=False)

    # 10. Global one-to-one assignment.
    final_matches = optimize_global_assignments(scored_candidates, wds_df)

    # 10b. Shared sources (component-level rules; no thresholds).
    final_matches = resolve_shared_sources(final_matches)

    # 10c. DR4 only: DR3 source_id of each source (El-Badry et al. 2021, USNO).
    final_matches = attach_dr3_source_ids(final_matches, args.backend)

    # 10d. DR4 only: links to the non-single-star tables (resolved pairs,
    # optical pairs, multiplicity, and the sources' own NSS solutions).
    final_matches = attach_nss_links(final_matches, args.backend)

    # 10e. DR4 only: astrometry and radial velocity consolidated in gaia_source,
    # RV-variability statistics and FLAME masses.
    final_matches = attach_adopted_values(final_matches, args.backend)

    # 11. Save final output: one row per WDS component.
    final_matches.to_csv(args.output, index=False)

    n_assigned = int(
        np.sum(np.asarray(final_matches["assignment_status"]) == "assigned_global")
    )
    n_eligible_scored = int(
        np.sum(
            scored_candidates["assignment_eligible"].astype(bool)
            & np.isfinite(scored_candidates["posterior_prob"])
        )
    )

    print("\nCrossmatch complete!")
    print(f"WDS components: {len(wds_df)}")
    print(
        f"Scored candidates within {ASSIGNMENT_RADIUS_ARCSEC:.1f} arcsec: "
        f"{n_eligible_scored}"
    )
    print(f"Globally assigned components: {n_assigned}")
    n_shared = int((final_matches["shared_source_reason"] != "").sum())
    print(f"Components inheriting a shared source: {n_shared}")
    print(f"Saved final catalog to: {args.output}")
    print(f"Saved scored candidates to: {args.candidates}")


if __name__ == "__main__":
    main()