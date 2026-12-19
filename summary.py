"""
Combines WDS Summary pairs with the component-level WDS -> Gaia crossmatch
(Gaia DR3 or DR4, set by GAIA_RELEASE).

The crossmatch is assumed to use the published schema: the globally selected
Gaia counterpart and all of its Gaia columns are stored with an ``assigned_``
prefix, while ``best_*`` columns are retained only as pairwise diagnostics.

The output retains every WDS Summary field parsed by this script and adds:
- Gaia properties for the globally assigned counterparts,
- Bayesian association and global-assignment diagnostics,
- pair-level parallax/proper-motion/radial-velocity consistency diagnostics,
- projected separation and a simple WD/MS classification,
- El-Badry et al. (2021) and, for DR4, Lindegren et al. (2026) chance-alignment
  cross-references when available, and
- per-component WDS--Gaia proper-motion differences, and
- absolute WDS/Gaia magnitude contrasts and WDS endpoint changes/rates.

Effective counterparts and completeness
---------------------------------------
Each endpoint uses an *effective* Gaia counterpart, recorded in
source_origin_1/2:
- assigned:            the globally assigned source of its own record;
- shared_<reason>:     the source inherited after the global assignment
                       (crossmatch columns shared_source_id/_reason/
                       _with_upload_id; reasons tie, same_label);
- partner:             pair-level rule applied here. An unassigned endpoint
                       inherits the source of its pair partner when the
                       partner's source is itself shared and is this
                       endpoint's own locally preferred candidate.
Gaia quantities of an inherited endpoint are those of the inherited source;
posterior_prob, dist_arcsec and bayes_model are the endpoint's own values
for that source (its best_* values, since the source is its best candidate).

completeness_flag:
  FULL         two distinct effective sources;
  SAME_SOURCE  both endpoints have the same effective source (Gaia does not
               resolve the pair); pair-level Gaia diagnostics are left blank;
  PARTIAL      one endpoint with a source;
  NONE         neither.
completeness_flag_assigned is the same flag computed with the globally
assigned sources only, and assigned_gaia_id_1/2 the assigned identifiers.

Geometric consistency (geom_flag, FULL pairs only)
--------------------------------------------------
The Gaia relative position of endpoint 2 about endpoint 1 at the Gaia reference
epoch (J2016.0 for DR3, J2017.5 for DR4) is moved
back to the last WDS epoch with the Gaia relative proper motion and compared
with (sep_last, pa_last). The tolerance is
    0.1" + 0.05 sep_last
    + |dt| (2 dmu_orb + 3 sigma_dmu) + 0.5 yr |dmu|
with dmu_orb the 5 Msun circular-orbit scale (delta_pm_orbital), sigma_dmu its
propagated Gaia error and the 0.5-yr term for the integer WDS dates.
  consistent    residual within tolerance;
  flipped       consistent only after a 180 deg rotation (A/B labels or
                quadrant ambiguity), not a misidentification;
  inconsistent  neither;
  untestable    missing WDS geometry, sep_last = 999.9, or no parallax for
                either source.
When one source has no proper motion (2-parameter solution), the test asks the
same question under its own hypothesis: if the Gaia pair is the WDS pair, the
two stars share the space motion except for the orbit. The missing proper
motion is replaced by the other source's (dmu = 0, sigma_dmu = 0), and dmu_orb
uses whichever parallax is available. geom_common_pm_assumed marks these pairs.
WDS position angles are not precessed; the fractional term absorbs it for
most epochs. geom_flag is a diagnostic, not a selection.

Gaia DR4 specifics
------------------
- Adopted astrometry and radial velocity: parallax_1/2, pmra_1/2, pmdec_1/2
  (and errors) and radial_velocity_1/2 (and error) are the values that DR4
  gaia_source consolidates for each source; astrometry_origin_1/2 and
  radial_velocity_origin_1/2 name the table they come from (e.g.
  all_source_astrometry for the single-star AGIS solution, nss_two_body_orbit
  for the barycentric parallax and proper motion of an orbital solution;
  all_source_rvs, or nss_two_body_orbit for a systemic velocity). Sources not
  in gaia_source keep the single-star astrometry of all_source_astrometry
  (astrometry_origin empty) and have no adopted radial velocity. The
  single-star values are kept in parallax_single_1/2, pmra_single_1/2, ...,
  radial_velocity_single_1/2. Every derived quantity below uses the adopted
  values. DR3 has no such consolidation: the adopted values are those of DR3
  gaia_source and the origin columns are empty.
- Parallax bias: with APPLY_PARALLAX_BIAS, the archive field
  tentative_parallax_bias (Lindegren et al. 2026) is subtracted from each
  parallax before every derived quantity (projected separation, parallax
  difference and its RUWE inflation, orbital proper-motion scale, absolute
  magnitudes). parallax_1/2 keep the published values; the values used are
  parallax_corrected_1/2, with the subtracted bias in parallax_bias_1/2. DR3
  has no such field and is left uncorrected.
- G*: mag_gaia_1/2 hold G* as computed by crossmatch.py (raw_g_mean_mag when
  phot_g_mean_mag is null or unreliable); g_from_raw_1/2 flag those cases.
- Astrometry provenance: astro_pipeline_1/2 (3 = AGIS of the DR4 cycle; other
  values are earlier AGIS cycles or IDU), unreliable_astrometry_1/2 and
  in_gaia_source_1/2 are copied; the first two enter the classification.
- Non-single stars: nss_inner_1/2 (non_single_star bits 0-2, an unresolved
  binary: candidate inner pair of a hierarchical system) and
  nss_resolved_bit_1/2 (bit 3, the source is in a DR4 resolved pair).
  nss_solution_types_1/2 lists the solution_type of each source's own NSS
  solutions (e.g. Orbital, SB1, EclipsingBinary, Acceleration7, VIMF), and
  nss_period_days_1/2 the shortest orbital period among them.
  gaia_pair_class says whether the two sources of the pair are themselves a
  resolved pair in nss_resolved_pair ('physical', with gaia_pair_solution) or
  an optical_pair ('optical'); nss_n_pairs_1/2 is number_of_pairs in
  nss_multiplicity (>= 2: the source is in several Gaia pairs).

Final classification of FULL pairs
----------------------------------
pair_class is 'physical', 'optical' or 'undetermined' (empty if the pair is
not FULL). Physical: in El-Badry et al. (2021) with R_chance_align <= 0.01, in
the physical pairs of Lindegren et al. (2026, Table 8; DR4 only) with
R_lindegren_2026 <= 0.01, or a Gaia DR4 resolved pair of the two matched
sources whose solution detects the curvature of the relative orbit
(ResolvedPairAcceleration or ResolvedPairJerk: acceleration vectors pointing
at each other, Dsilva et al. 2026); physical_source lists which, joined by
'+' ('elbadry', 'lindegren', 'gaia_curvature', e.g. 'elbadry+lindegren').
Other Gaia resolved pairs (fixed, linear) only show that the parallaxes are
not significantly different, and the re-categorised DiverseAcceleration and
DiverseJerk do not attribute the curvature to the pair; they stay in
gaia_pair_class / gaia_pair_solution without changing pair_class.
Optical: both components pass the quality condition and either test fires.
- Quality: parallax_over_error > 10 and either single-star astrometry with
  RUWE < 1.25 (Penoyre et al. 2022) and (DR4) AGIS astrometry of the DR4
  cycle, or an NSS astrometric solution adopted in gaia_source (orbit,
  multiple orbits, acceleration or VIM), for which the single-star RUWE does
  not apply. Other origins (crowded-field, SEAPipe) are left out.
- Parallax test: difference above 5 sigma (10 sigma below 4"), with the
  magnitude inflation of El-Badry et al. (2021) except for orbital
  solutions (correctly estimated uncertainties, Arenou et al. 2026) and,
  for single-star solutions only, the RUWE inflation of El-Badry (2025)
  (sigma_delta_parallax_inflated), after subtracting the largest parallax
  difference that a bound pair can have (parallax_depth_max_mas): a bound
  pair is at most a Jacobi radius r_J = 1.35 pc (M/Msun)^(1/3) apart (Jiang &
  Tremaine 2010; El-Badry et al. 2021), with M = pair_mass_msun, so its
  line-of-sight separation is at most sqrt(r_J^2 - s_proj^2), with s_proj
  and the conversion to a parallax difference at the nearer component. Negligible beyond ~100 pc,
  it matters for nearby wide pairs, whose depth is measurable.
- Velocity test: delta_v - v_esc > 5 sigma_velocity_test, with v_esc the
  escape velocity of pair_mass_msun at the projected separation and
  sigma_velocity_test the uncertainty of delta_v - v_esc from the proper
  motions, radial velocities and the (inflated) parallax of component 1,
  which sets both the conversion of proper motions to velocities and the
  projected separation. It needs proper
  motions from a single-star or an orbital (barycentric) solution.
  The velocity vectors are built at each star's position (the projection of
  the common motion cancels). delta_v is the 3D difference when both
  components have a usable radial velocity (velocity_test_rv = 'both'); with
  one, the unknown radial velocity is the one that minimizes delta_v ('one');
  with none, the tangential difference ('none'), where the projection of the
  unknown common radial velocity remains (about v_r * theta). A radial velocity is
  usable when it is a systemic velocity (orbital solution, or Cepheid and
  RR Lyrae mean; not the trend solutions), or a single-star velocity of a
  source without NSS flag (bits 0-2) with G_RVS < 13.5 (where Gaia evaluates
  RV variability) and an rv_chisq_pvalue, that is not an RV variable by the
  selection suggested by Gaia (rv_chisq_pvalue < 0.01, rv_renormalised_gof > 4,
  rv_nb_stat_transits_robust >= 10; a missing gof counts as > 4). The gravitational redshift of FLAME is
  subtracted when available for both. pair_mass_msun is the sum of
  M_up + max(M_up, 1.4) over the two components (M_up the 84th percentile of
  the FLAME mass; the second term bounds an unseen companion, luminous or a
  white dwarf) when both are single-star solutions with RUWE < 1.25, no NSS
  flag and a FLAME mass whose atmospheric input has no known issue (second
  digit of flags_flame 0); 10 Msun otherwise (pair_mass_source).
optical_test says which test fires (parallax, velocity or both), whatever
the final class. A physical pair that the optical criterion rejects is left
undetermined, with physical_conflict true and its most likely cause in
physical_conflict_cause (see conflict_causes). The paper
script (everything.py) imports classify_pairs from this file.

Other flags: id_uncertain (WDS note I, identification uncertain) and
wds_mag_nonV (notes B, R or K: magnitudes not V-like). sep_first/sep_last
equal to 999.9 (>= 1000", overflow of the F5.1 field) are treated as missing
in delta_sep_abs, delta_sep_rate and the geometric check.

Inputs:
- WDS Summary file (wdsweb_summ2.txt)
- Bayesian component-level crossmatch output (components_crossmatch_bayesian.csv)
- El-Badry et al. (2021) catalog FITS file (all_columns_catalog.fits) [optional]
- Lindegren et al. (2026) Table 8 (bin.dat, Gaia DR4 source_id) [optional, DR4 only]
"""

import math
import re
import argparse
from pathlib import Path
import warnings

from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u

# Suppress openpyxl styling warnings if any
warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')

# Gaia data release of the cross-match; it must match GAIA_RELEASE in
# crossmatch.py. It sets the reference epoch (Julian years). With DR4, pairs are
# matched to El-Badry et al. (2021) through the DR3 source_id values added by
# crossmatch.py (columns *_dr3_source_id, from dr3_neighbourhood).
GAIA_RELEASE = 'dr4'   # 'dr3' or 'dr4'

# Enable testing mode
test = False

summary_file = './data/wdsweb_summ2.txt'
crossmatch_file = './outputs/' + GAIA_RELEASE.upper() + '/components_crossmatch_bayesian.csv'
output_file = './outputs/' + GAIA_RELEASE.upper() + '/wds_summary_with_gaia.csv'
if test:
    crossmatch_file = './example_outputs/' + GAIA_RELEASE.upper() + '/components_crossmatch_bayesian.csv'
    output_file = './example_outputs/' + GAIA_RELEASE.upper() + '/wds_summary_with_gaia.csv'
# Configuration Paths
elbadry_file = './data/all_columns_catalog.fits'
# Lindegren et al. (2026), Table 8: physical pairs of Gaia DR4 (R <= 0.01 by
# construction), matched by DR4 source_id. Used for DR4 only.
lindegren_file = './data/bin.dat'

GAIA_REF_EPOCHS = {'dr3': 2016.0, 'dr4': 2017.5}
GAIA_REF_EPOCH = GAIA_REF_EPOCHS[GAIA_RELEASE]
# Subtract tentative_parallax_bias (DR4 archive field) from the parallaxes used in
# all derived quantities. No effect when the field is absent (DR3).
APPLY_PARALLAX_BIAS = True
# Also write the Summary as .xlsx next to the CSV (slow for the full WDS:
# several minutes and a few GB of memory). The CSV is always written.
WRITE_EXCEL = True
# WDS Summary separations are F5.1; 999.9 marks separations >= 1000".
WDS_SEP_SENTINEL = 999.9

# Geometric consistency tolerance (see module docstring).
GEOM_TOL_FLOOR_ARCSEC = 0.1
GEOM_TOL_FRACTION = 0.05
GEOM_ORBIT_FACTOR = 2.0
GEOM_PM_NSIGMA = 3.0
GEOM_DATE_HALF_RANGE_YR = 0.5

# Final classification (see module docstring and classify_pairs).
PHYSICAL_R_MAX = 0.01
# Gaia DR4 resolved-pair solutions with the curvature of the relative orbit
# (full names and the abbreviations of Dsilva et al. 2026).
GAIA_CURVATURE_SOLUTIONS = ('ResolvedPairAcceleration', 'ResolvedPairJerk', 'AC', 'JK')
OPTICAL_RUWE_MAX = 1.25             # Penoyre et al. (2022); quality cut for the optical test
OPTICAL_POE_MIN = 10.0              # minimum parallax_over_error
OPTICAL_PLX_NSIGMA = 5.0            # threshold for theta >= 4"
OPTICAL_PLX_NSIGMA_CLOSE = 10.0     # threshold for theta < 4" (doubled, as in El-Badry et al. 2021)
# Jacobi radius in the solar neighbourhood: JACOBI_PC (M/Msun)^(1/3) (Jiang &
# Tremaine 2010, as quoted by El-Badry et al. 2021); bounds the depth of a
# bound pair in the parallax test.
JACOBI_PC = 1.35
OPTICAL_CLOSE_SEP_ARCSEC = 4.0
OPTICAL_ESCAPE_MASS_MSUN = 10.0
# 5 sigma, as the parallax test. delta_v is the norm of a 2D or 3D vector, so
# its noise is not Gaussian: for a bound pair, P(noise > k sigma) is at most
# 1.1% (2D) or 2.9% (3D) for k = 3, and below 2e-5 for k = 5.
OPTICAL_VEL_NSIGMA = 5.0
# DR4: the optical test requires AGIS astrometry of the DR4 cycle
# (astro_pipeline = 3) and unreliable_astrometry false in both components.
# Ignored where the release does not provide astro_pipeline (DR3).
OPTICAL_REQUIRE_DR4_AGIS = True
# Likely causes of a conflict with El-Badry et al. (2021).
CONFLICT_RUWE_ELEVATED = 1.25       # RUWE above which an unresolved companion is suspected
CONFLICT_SMALL_DPLX_MAS = 0.1       # parallax differences below this may be systematic
NSS_INNER_MASK = 0b0111             # non_single_star bits 0-2: unresolved companion
# astrometry_origin values of gaia_source (DR4). An empty origin is a
# single-star solution (DR3, or a source that is not in DR4 gaia_source).
SINGLE_STAR_ORIGINS = ('', 'all_source_astrometry')
NSS_ASTRO_ORIGINS = ('nss_two_body_orbit', 'nss_multiple_orbits', 'nss_acceleration_astro', 'nss_vim_fl')
NSS_PM_ORIGINS = ('nss_two_body_orbit', 'nss_multiple_orbits')   # barycentric proper motion
# radial_velocity_origin values that give a systemic velocity (orbital
# solutions, pulsation-corrected mean of Cepheids and RR Lyrae). Trend
# solutions (nss_non_linear_spectro) are not systemic.
SYSTEMIC_RV_ORIGINS = ('nss_two_body_orbit', 'nss_multiple_orbits', 'rvs_two_body_orbit',
                       'vari_cepheid', 'vari_rrlyrae')
# Radial velocities: Gaia evaluates RV variability up to G_RVS ~ 13.5, and
# suggests rv_chisq_pvalue < 0.01, rv_renormalised_gof > 4 and
# rv_nb_stat_transits_robust >= 10 to select RV variables (DR4 data model).
RV_GRVS_MAX = 13.5
RV_VAR_PVALUE, RV_VAR_GOF, RV_VAR_NTRANSITS = 0.01, 4.0, 10
# Gaia DR4 known issues (2 Dec 2026) on systemic radial velocities: source_id
# lists distributed by ESA with the known issues (unzip them into ./data):
#  - rvs_two_body_orbit: LIA solutions derived from preliminary astrometric
#    orbits (removal flags 1 and 2), file of gaia-dr4-known-issue-
#    NSSSpuriousSrcRVStwobodyorbit.zip;
#  - nss_two_body_orbit: EclipsingSpectroSBx solutions that should have been
#    excluded, file of gaia-dr4-known-issue-NSSEclipsingSpectroSBxExcludedSrcs.zip.
# A listed source does not get the systemic velocity of that origin. If a file
# is missing: no rvs_two_body_orbit velocity is used, and no nss_two_body_orbit
# velocity of an EclipsingSpectroSB1/SB2 source (conservative).
RV_EXCLUSION_LISTS = {
    'rvs_two_body_orbit': './data/gaia-dr4-known-issue-NSSSpuriousSrcRVStwobodyorbit.csv',
    'nss_two_body_orbit': './data/esbxtoReject.csv',
}
RV_EXCLUSION_FALLBACK_TYPES = {
    'rvs_two_body_orbit': None,                                   # None: every source of that origin
    'nss_two_body_orbit': ('EclipsingSpectroSB1', 'EclipsingSpectroSB2'),
}
# Masses for the escape velocity: FLAME 84th percentile plus an unseen
# companion of at most max(M, Chandrasekhar mass).
CHANDRASEKHAR_MSUN = 1.4
KAPPA = 4.740470446                 # km/s per (mas/yr) / mas
# Inflation of the parallax uncertainty for RUWE > 1 (ruwe_inflation):
# El-Badry (2025), Eqs. 3-4, as in his reference code
# (https://nbviewer.org/gist/kareemelbadry/62162e8110112a223b906bc98674aa70):
# per-CCD along-scan uncertainty sigma_eta(G) interpolated in his points
# ("EDR3 adjusted" curve of Holl et al. 2023), clamped outside 4 < G < 20.
ELBADRY_F0, ELBADRY_ALPHA, ELBADRY_BETA, ELBADRY_GAMMA = 3.73, 2.77, 0.065, -0.056
ELBADRY_G = [4, 5, 6, 7, 8.2, 8.4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
ELBADRY_SIGMA_ETA = [0.4, 0.35, 0.15, 0.17, 0.23, 0.13, 0.13, 0.135, 0.125, 0.13, 0.15, 0.23, 0.36,
                     0.63, 1.05, 2.05, 4.1]
SIGMA_ETA_NO_G = 0.12               # mas, when G is missing

# WDS Summary note codes.
ID_UNCERTAIN_NOTE = 'I'
NON_V_MAG_NOTE_CODES = ('B', 'R', 'K')


def parse_summary_line(line):
    """
    Parses a line from the WDS summary file according to wdsweb_format.txt.
    Returns a dictionary of the extracted fields.
    """
    if len(line) < 50:
        return None
    
    try:
        data = {
            'wds_id': line[0:10].strip(),
            'discoverer': line[10:17].strip(),
            'components': line[17:22].strip(),
            'date_first': line[23:27].strip(),
            'date_last': line[28:32].strip(),
            'num_obs': line[33:37].strip(),
            'pa_first': line[38:41].strip(),
            'pa_last': line[42:45].strip(),
            'sep_first': line[46:51].strip(),
            'sep_last': line[52:57].strip(),
            'mag_pri': line[58:63].strip(),
            'mag_sec': line[64:69].strip(),
            'spectral_type': line[70:79].strip(),
            'pm_pri_ra': line[80:84].strip(),
            'pm_pri_dec': line[84:88].strip(),
            'pm_sec_ra': line[89:93].strip(),
            'pm_sec_dec': line[93:97].strip(),
            'dm_number': line[98:106].strip(),
            'notes': line[107:111].strip() if len(line) > 107 else '',
            'coord_precise': line[112:130].strip() if len(line) > 112 else '',
        }
        return data
    except Exception:
        return None


def extract_component_letters(components_str):
    """
    Extracts component letters from a string like 'AB', 'AC', 'Aa,Ab', 'AB-C'.
    Returns a tuple (primary, secondary).
    """
    if not components_str:
        return ('A', 'B')
    
    components_str = components_str.strip()
    
    if ',' in components_str:
        parts = components_str.split(',')
        if len(parts) >= 2:
            first, second = parts[0].strip(), parts[1].strip()
            # Shorthand such as 'Ab1,2' stands for ('Ab1', 'Ab2').
            m = re.match(r'^(.*?[A-Za-z])\d+$', first)
            if m and second.isdigit():
                second = m.group(1) + second
            return (first, second)
    
    if '-' in components_str:
        parts = components_str.split('-')
        if len(parts) >= 2:
            return (parts[0].strip(), parts[1].strip())
    
    if len(components_str) >= 2:
        return (components_str[0], components_str[1])
    
    return (components_str, 'B')


def build_crossmatch_lookup(crossmatch_df):
    """Build component lookups while preserving repeated component labels."""
    lookup = {}
    wds_ids = set()
    by_upload = {}

    for row in crossmatch_df.to_dict(orient='records'):
        wds_id = str(row.get('wds_id', '')).strip()
        comp = str(row.get('component', '')).strip()
        disc = str(row.get('discoverer', '')).replace(' ', '').strip()

        wds_ids.add(wds_id)
        lookup.setdefault((wds_id, comp), []).append(row)
        if disc:
            lookup.setdefault((wds_id, disc, comp), []).append(row)

        upload_id = str(row.get('upload_id', '')).strip()
        if upload_id:
            by_upload[upload_id] = row

    return lookup, wds_ids, by_upload


def _component_candidates(wds_id, discoverer, comp_letter, lookup):
    """Return every crossmatch row compatible with one WDS component label."""
    disc_clean = discoverer.replace(' ', '').strip()
    if disc_clean:
        rows = lookup.get((wds_id, disc_clean, comp_letter), [])
        if rows:
            return rows
    return lookup.get((wds_id, comp_letter), [])


def _row_identity(row):
    if not row:
        return None
    upload_id = _get_val(row, 'upload_id')
    return ('upload_id', upload_id) if upload_id is not None else ('object', id(row))


def find_component(wds_id, discoverer, comp_letter, lookup,
                   preferred_type=None, exclude=None):
    """Retrieve one distinct component row, optionally preferring **p or **s."""
    candidates = _component_candidates(wds_id, discoverer, comp_letter, lookup)
    exclude = set() if exclude is None else set(exclude)

    available = [r for r in candidates if _row_identity(r) not in exclude]
    if preferred_type:
        for row in available:
            if _norm_str(_get_val(row, 'component_type')) == preferred_type:
                return row

    return available[0] if available else {}


def find_pair_components(wds_id, discoverer, comp1, comp2, lookup):
    """
    Resolve the two WDS endpoints as distinct component rows.

    The primary endpoint preferentially uses a ``**p`` row and the secondary
    endpoint a ``**s`` row. This matters for rare hierarchical entries such as
    ``Bb,Bb``, where two different component rows share the same literal label.
    """
    c1 = find_component(
        wds_id, discoverer, comp1, lookup, preferred_type='**p'
    )

    excluded = {_row_identity(c1)} if c1 else set()
    c2 = find_component(
        wds_id, discoverer, comp2, lookup,
        preferred_type='**s', exclude=excluded
    )

    return c1, c2


def load_elbadry_pairs(fits_path):
    """
    Loads El-Badry 2021 catalog into an O(1) lookup dictionary of pair chances.
    """
    if not fits_path or not Path(fits_path).exists():
        return {}
    try:
        with fits.open(fits_path) as hdul:
            data = hdul[1].data
            pairs = {}
            for row in data:
                id1, id2 = int(row['source_id1']), int(row['source_id2'])
                r_chance = float(row['R_chance_align'])
                pairs[(min(id1, id2), max(id1, id2))] = r_chance
            return pairs
    except Exception as e:
        print(f"Warning: Could not load El-Badry catalog: {e}")
        return {}


def load_lindegren_pairs(path):
    """Lindegren et al. (2026), Table 8 (bin.dat, fixed width; see its ReadMe):
    source_id1 in bytes 1-19, source_id2 in 21-39 and R in 293-303. Returns a
    dictionary {(min id, max id): R}."""
    if not path or not Path(path).exists():
        return {}
    pairs = {}
    with open(path, 'r') as f:
        for line in f:
            if len(line) < 303:
                continue
            id1, id2 = int(line[0:19]), int(line[20:39])
            pairs[(min(id1, id2), max(id1, id2))] = float(line[292:303])
    return pairs


def lookup_pair(gaia_id1, gaia_id2, pairs):
    """(True, R) if the unordered pair of identifiers is in a pair catalog
    (El-Badry et al. 2021 or Lindegren et al. 2026), else (False, '')."""
    if not pairs or not gaia_id1 or not gaia_id2:
        return False, ''
    try:
        id1, id2 = int(gaia_id1), int(gaia_id2)
        key = (min(id1, id2), max(id1, id2))
        if key in pairs:
            return True, pairs[key]
        return False, ''
    except (ValueError, TypeError):
        return False, ''


def _norm_str(value):
    if value is None or pd.isna(value):
        return ''
    return str(value).strip()


def _get_val(comp_data, *keys):
    """Safely retrieves the first existing non-null key from a dict."""
    if not comp_data:
        return None
    for k in keys:
        if k in comp_data and comp_data[k] is not None and not pd.isna(comp_data[k]):
            val = comp_data[k]
            if str(val).strip() != '' and str(val).strip().lower() != 'nan':
                return val
    return None


def _to_float(comp_data, *keys):
    """Extracts and casts to float across multiple candidate column names."""
    val = _get_val(comp_data, *keys)
    if val is None:
        return None
    try:
        return float(str(val).strip())
    except Exception:
        return None


def _gaia_val(comp_data, base_key):
    """
    Read a Gaia value from the effective counterpart of an endpoint.

    Pair-level physical diagnostics use only ``assigned_*`` values, which for
    an inherited endpoint hold the inherited source (see effective_component).
    An unassigned ``best_*`` candidate therefore never leaks into the summary.
    """
    if not comp_data:
        return None
    return _get_val(comp_data, f'assigned_{base_key}')


def _gaia_float(comp_data, base_key):
    val = _gaia_val(comp_data, base_key)
    if val is None:
        return None
    try:
        return float(str(val).strip())
    except Exception:
        return None


_ADOPTED_ASTRO_KEYS = ('parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec', 'pmdec_error',
                       'tentative_parallax_bias')


def _adopted(comp_data, has_gs):
    """Adopted astrometry and radial velocity of an endpoint: the gaia_source
    values (DR4, looked up by crossmatch.py as assigned_gs_*) when the source is
    in gaia_source, otherwise the single-star values (see module docstring)."""
    out = {}
    origin = _norm_str(_gaia_val(comp_data, 'gs_astrometry_origin')) if has_gs else ''
    pre = 'gs_' if origin else ''
    for k in _ADOPTED_ASTRO_KEYS:
        out[k] = _gaia_float(comp_data, pre + k)
    # DR4 known issue: 21,584 gaia_source_environment solutions have exactly
    # zero parallax or proper motion where a real value was expected. The
    # parallax is cleared with its error and bias, and the proper motion as a
    # whole (both components and their errors).
    if origin == 'gaia_source_environment':
        if out['parallax'] == 0.0:
            for k in ('parallax', 'parallax_error', 'tentative_parallax_bias'):
                out[k] = None
        if out['pmra'] == 0.0 or out['pmdec'] == 0.0:
            for k in ('pmra', 'pmra_error', 'pmdec', 'pmdec_error'):
                out[k] = None
    out['astrometry_origin'] = origin
    if has_gs:
        out['radial_velocity'] = _gaia_float(comp_data, 'gs_radial_velocity')
        out['radial_velocity_error'] = _gaia_float(comp_data, 'gs_radial_velocity_error')
        out['radial_velocity_origin'] = _norm_str(_gaia_val(comp_data, 'gs_radial_velocity_origin'))
    else:
        out['radial_velocity'] = _gaia_float(comp_data, 'radial_velocity')
        out['radial_velocity_error'] = _gaia_float(comp_data, 'radial_velocity_error')
        out['radial_velocity_origin'] = ''
    return out


def _opt(v):
    return v if v is not None else ''


def _best_val(comp_data, base_key):
    """Read one of the pairwise ``best_*`` diagnostic fields."""
    if not comp_data:
        return None
    return _get_val(comp_data, f'best_{base_key}')


def _has_gaia_match(comp_data):
    """True for an endpoint with an effective Gaia counterpart.

    Raw crossmatch rows count only when globally assigned. Rows prepared by
    effective_component also count when they inherited a source.
    """
    if not comp_data:
        return False

    source_id = _get_val(comp_data, 'assigned_source_id')
    if '_effective_origin' in comp_data:
        return bool(comp_data['_effective_origin']) and source_id is not None
    status = _norm_str(_get_val(comp_data, 'assignment_status'))
    return status == 'assigned_global' and source_id is not None


def _effective_origin(comp_data):
    if not comp_data:
        return ''
    return comp_data.get('_effective_origin', '')


# The inherited source is the endpoint's own best candidate, so its own
# association values for that source are the best_* values.
_OWN_BEST_OVERLAY = {
    'assigned_posterior_prob': 'best_posterior_prob',
    'assigned_dist_arcsec': 'best_dist_arcsec',
    'assigned_bayes_model': 'best_bayes_model',
    'assigned_quasi_color': 'best_quasi_color',
}


def _inherit_from(row, donor, origin):
    """Copy of `row` whose assigned_* Gaia values come from `donor`."""
    eff = dict(row)
    for key, value in donor.items():
        if key.startswith('assigned_'):
            eff[key] = value
    for target, source in _OWN_BEST_OVERLAY.items():
        eff[target] = row.get(source, '')
    eff['_effective_origin'] = origin
    return eff


def effective_component(row, by_upload):
    """Return the endpoint row with its effective Gaia counterpart.

    assigned  -> own globally assigned source;
    shared_*  -> source inherited in the crossmatch (shared_source_id), whose
                 Gaia values are read from the winning record.
    Otherwise the row is returned with origin ''.
    """
    if not row:
        return {}
    if (_norm_str(_get_val(row, 'assignment_status')) == 'assigned_global'
            and _get_val(row, 'assigned_source_id') is not None):
        eff = dict(row)
        eff['_effective_origin'] = 'assigned'
        return eff

    reason = _norm_str(_get_val(row, 'shared_source_reason'))
    donor_id = _norm_str(_get_val(row, 'shared_with_upload_id'))
    shared_id = _norm_str(_get_val(row, 'shared_source_id'))
    donor = by_upload.get(donor_id) if donor_id else None
    if (reason and donor is not None and shared_id
            and _norm_str(_get_val(donor, 'assigned_source_id')) == shared_id):
        return _inherit_from(row, donor, f'shared_{reason}')

    eff = dict(row)
    eff['_effective_origin'] = ''
    return eff


def _nss_bits(value, mask):
    """non_single_star bits (DR4): 0 astrometric, 1 spectroscopic, 2 eclipsing
    binary, 3 resolved astrometric binary. '' when the flag is missing."""
    v = _norm_str(value)
    if not v:
        return ''
    try:
        return bool(int(float(v)) & mask)
    except ValueError:
        return ''


def _nss_inner_value(comp):
    """nss_inner column: non_single_star bits 0-2 or an own NSS solution
    (see _nss_inner); '' when neither the flag nor the solution list exists."""
    v = _nss_bits(_gaia_val(comp, 'non_single_star'), 0b0111)
    if _norm_str(_gaia_val(comp, 'nss_solution_types')):
        return True
    return v


def gaia_resolved_link(c1, c2, gid1, gid2):
    """Whether the two Gaia sources of a pair form a DR4 resolved pair
    (nss_resolved_pair: 'physical' and its solution_type) or an optical pair
    (optical_pair: 'optical'), from the partner lists added by crossmatch.py.
    ('', '') when they are in neither table or the columns are absent."""
    if not gid1 or not gid2 or gid1 == gid2:
        return '', ''
    for a, b in ((c1, gid2), (c2, gid1)):
        partners = _norm_str(_gaia_val(a, 'resolved_partners')).split(';')
        solutions = _norm_str(_gaia_val(a, 'resolved_solution')).split(';')
        if b in partners:
            k = partners.index(b)
            return 'physical', solutions[k] if k < len(solutions) else ''
    for a, b in ((c1, gid2), (c2, gid1)):
        if b in _norm_str(_gaia_val(a, 'optical_partners')).split(';'):
            return 'optical', ''
    return '', ''


def apply_partner_rule(eff1, eff2):
    """Pair-level extension of the shared-source rule.

    An unassigned endpoint without an effective source inherits its partner's
    source when that source was itself inherited (shared_*) and is this
    endpoint's own locally preferred candidate. Typical case: A wins the
    blend, Aa inherits it by a tie, Ab points to the same source without a
    tie; the pair Aa,Ab then becomes SAME_SOURCE.
    """
    def try_inherit(target, partner):
        if not target or _effective_origin(target):
            return target
        if not _effective_origin(partner).startswith('shared_'):
            return target
        if _norm_str(_get_val(target, 'assignment_status')) != 'not_assigned_global':
            return target
        best = _norm_str(_get_val(target, 'best_source_id'))
        if best and best == _norm_str(_get_val(partner, 'assigned_source_id')):
            return _inherit_from(target, partner, 'partner')
        return target

    return try_inherit(eff1, eff2), try_inherit(eff2, eff1)


def _assignment_status(comp_data):
    if not comp_data:
        return ''
    return _norm_str(_get_val(comp_data, 'assignment_status'))


def _wds_pm_used(comp_data):
    """
    Reconstruct the WDS proper-motion vector used by the crossmatch.

    Each component uses its own WDS proper motion when the WDS gives one (a
    printed +000+000 included) and the PM of the other component otherwise:
    secondary-component rows (component_type == '**s') take the secondary PM
    first, all other rows the primary PM first.
    WDS rows with a 'P' note are converted from centiarcsec/yr to mas/yr by
    multiplying by 10, matching the crossmatch. A PM that the WDS does not give
    (blank fields, empty in the crossmatch output) is unavailable.
    """
    if not comp_data:
        return None, None

    pmra_primary = _to_float(comp_data, 'pmra_primary')
    pmdec_primary = _to_float(comp_data, 'pmdec_primary')
    pmra_secondary = _to_float(comp_data, 'pmra_secondary')
    pmdec_secondary = _to_float(comp_data, 'pmdec_secondary')

    component_type = _norm_str(_get_val(comp_data, 'component_type'))
    has_primary_pm = (pmra_primary is not None) or (pmdec_primary is not None)
    has_secondary_pm = (pmra_secondary is not None) or (pmdec_secondary is not None)
    if component_type == '**s':
        use_secondary = has_secondary_pm
    else:
        use_secondary = (not has_primary_pm) and has_secondary_pm
    if use_secondary:
        pmra, pmdec = pmra_secondary, pmdec_secondary
    else:
        pmra, pmdec = pmra_primary, pmdec_primary

    if pmra is None and pmdec is None:
        return None, None
    pmra = 0.0 if pmra is None else pmra
    pmdec = 0.0 if pmdec is None else pmdec

    notes = _norm_str(_get_val(comp_data, 'notes'))
    if 'P' in notes:
        pmra *= 10.0
        pmdec *= 10.0

    return float(pmra), float(pmdec)


def _finite_number(value):
    """Parse a finite number, leaving absent, malformed or infinite inputs unset."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _wds_separation(value):
    """WDS separation in arcsec, or None if absent, negative or 999.9."""
    sep = _finite_number(value)
    if sep is None or sep < 0.0 or math.isclose(sep, WDS_SEP_SENTINEL):
        return None
    return sep


def _pair_change_metrics(summary_data, c1, c2, pair_resolved=True):
    """Magnitude contrasts and endpoint changes; unavailable results stay blank.

    WDS magnitudes come from the pair's original Summary row. Gaia magnitudes
    are G-band values and require two globally assigned counterparts. PA is
    the shortest circular difference (0--180 deg), without orbit unwrapping.
    Separations are arcseconds; the WDS date fields are years. Each metric is
    validated independently, so a missing PA does not discard a valid separation.
    """
    result = dict.fromkeys((
        'delta_mag_wds', 'delta_mag_gaia', 'delta_pa_abs',
        'delta_sep_abs', 'delta_pa_rate', 'delta_sep_rate',
    ), '')

    def abs_difference(first, last):
        first, last = _finite_number(first), _finite_number(last)
        if first is None or last is None:
            return ''
        value = abs(last - first)
        return value if math.isfinite(value) else ''

    result['delta_mag_wds'] = abs_difference(
        summary_data.get('mag_pri'), summary_data.get('mag_sec')
    )
    if pair_resolved and _has_gaia_match(c1) and _has_gaia_match(c2):
        result['delta_mag_gaia'] = abs_difference(
            _gaia_val(c1, 'phot_g_mean_mag'),
            _gaia_val(c2, 'phot_g_mean_mag'),
        )

    pa_first = _finite_number(summary_data.get('pa_first'))
    pa_last = _finite_number(summary_data.get('pa_last'))
    if (pa_first is not None and pa_last is not None
            and 0.0 <= pa_first <= 360.0 and 0.0 <= pa_last <= 360.0):
        result['delta_pa_abs'] = abs((pa_last - pa_first + 180.0) % 360.0 - 180.0)

    sep_first = _wds_separation(summary_data.get('sep_first'))
    sep_last = _wds_separation(summary_data.get('sep_last'))
    if sep_first is not None and sep_last is not None:
        result['delta_sep_abs'] = abs_difference(sep_first, sep_last)

    num_obs = _finite_number(summary_data.get('num_obs'))
    first_epoch = _finite_number(summary_data.get('date_first'))
    last_epoch = _finite_number(summary_data.get('date_last'))
    if (num_obs is not None and num_obs >= 2 and num_obs.is_integer()
            and first_epoch is not None and last_epoch is not None
            and first_epoch > 0.0 and last_epoch > first_epoch):
        interval = last_epoch - first_epoch
        if math.isfinite(interval):
            for quantity in ('pa', 'sep'):
                change = result[f'delta_{quantity}_abs']
                if change != '':
                    rate = change / interval
                    if math.isfinite(rate):
                        result[f'delta_{quantity}_rate'] = rate
    return result


def _geometric_consistency(summary_data, gaia_sep, gaia_pa, pm1, pm2,
                           e_delta_pm, delta_pm_orbital, pair_resolved):
    """Compare the Gaia relative position, moved back to the last WDS epoch,
    with the last WDS measurement. See the module docstring."""
    out = {
        'geom_flag': '', 'geom_resid_arcsec': '', 'geom_resid_flip_arcsec': '',
        'geom_tol_arcsec': '', 'geom_dt_yr': '', 'geom_common_pm_assumed': '',
    }
    if not pair_resolved:
        return out

    rho_w = _wds_separation(summary_data.get('sep_last'))
    pa_w = _finite_number(summary_data.get('pa_last'))
    t_last = _finite_number(summary_data.get('date_last'))
    # A missing proper motion is replaced by the other source's: under the
    # hypothesis tested (the Gaia pair is the WDS pair) the relative motion is
    # orbital, bounded by delta_pm_orbital.
    assumed = False
    if None in pm2 and None not in pm1:
        pm2, assumed = pm1, True
    elif None in pm1 and None not in pm2:
        pm1, assumed = pm2, True
    elif None in pm1 and None in pm2:
        pm1 = pm2 = (0.0, 0.0)
        assumed = True
    out['geom_common_pm_assumed'] = assumed
    numbers = (rho_w, pa_w, t_last, *pm1, *pm2)
    if (any(v is None for v in numbers) or gaia_sep == '' or gaia_pa == ''
            or delta_pm_orbital == ''):
        out['geom_flag'] = 'untestable'
        return out

    dt = GAIA_REF_EPOCH - t_last
    dmu_e = pm2[0] - pm1[0]
    dmu_n = pm2[1] - pm1[1]
    th_g = math.radians(gaia_pa)
    th_w = math.radians(pa_w)

    # Relative position (east, north) in arcsec.
    pred_e = gaia_sep * math.sin(th_g) - dmu_e * dt / 1000.0
    pred_n = gaia_sep * math.cos(th_g) - dmu_n * dt / 1000.0
    wds_e = rho_w * math.sin(th_w)
    wds_n = rho_w * math.cos(th_w)

    resid = math.hypot(pred_e - wds_e, pred_n - wds_n)
    resid_flip = math.hypot(pred_e + wds_e, pred_n + wds_n)

    sigma_dmu = e_delta_pm if (isinstance(e_delta_pm, float) and not assumed) else 0.0
    tol = (
        GEOM_TOL_FLOOR_ARCSEC
        + GEOM_TOL_FRACTION * rho_w
        + (abs(dt) * (GEOM_ORBIT_FACTOR * delta_pm_orbital + GEOM_PM_NSIGMA * sigma_dmu)
           + GEOM_DATE_HALF_RANGE_YR * math.hypot(dmu_e, dmu_n)) / 1000.0
    )

    if resid <= tol:
        flag = 'consistent'
    elif resid_flip <= tol:
        flag = 'flipped'
    else:
        flag = 'inconsistent'

    out.update({
        'geom_flag': flag,
        'geom_resid_arcsec': resid,
        'geom_resid_flip_arcsec': resid_flip,
        'geom_tol_arcsec': tol,
        'geom_dt_yr': dt,
    })
    return out


# -----------------------------------------------------------------------------
# Final classification (vectorized, on the pair table)
# -----------------------------------------------------------------------------
def _truthy(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1"])


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce") if col in df else pd.Series(np.nan, index=df.index)


def ruwe_inflation(parallax, ruwe, g):
    """Inflation factor of the parallax uncertainty for RUWE > 1 (El-Badry 2025);
    1 where RUWE <= 1 or the parallax is not positive."""
    plx = np.atleast_1d(np.asarray(parallax, float))
    r = np.atleast_1d(np.asarray(ruwe, float))
    g = np.atleast_1d(np.asarray(g, float))
    sig = np.interp(g, ELBADRY_G, ELBADRY_SIGMA_ETA)
    sig = np.where(np.isfinite(g), sig, SIGMA_ETA_NO_G)
    f = np.ones_like(plx)
    ok = (r > 1) & (plx > 0) & np.isfinite(r)
    fmax = ELBADRY_F0 * (plx[ok] / 10.0) ** ELBADRY_BETA * (sig[ok] / 0.1) ** ELBADRY_GAMMA
    f[ok] = np.maximum(1 + (fmax - 1) * (1 - np.exp(-ELBADRY_ALPHA * (r[ok] - 1))), 1.0)
    return f


def magnitude_inflation(g):
    """El-Badry et al. (2021), Eq. 16: underestimation of sigma_parallax for
    isolated sources with good astrometry (7 < G < 21; clipped outside)."""
    g = np.clip(np.asarray(g, float), 7.0, 21.0)
    return 0.21 * np.exp(-(g - 12.65) ** 2 / 0.90 ** 2) + 1.141 + 0.0040 * g - 0.00062 * g ** 2


def _str(df, col):
    if col not in df:
        return pd.Series('', index=df.index)
    v = df[col].astype(object).where(df[col].notna(), '').astype(str).str.strip()
    return v.where(v.str.lower() != 'nan', '')


def _parallax_used(df, k, adopted=True):
    """Bias-corrected parallax where available, otherwise the published one.
    adopted=False: the single-star parallax (parallax_single_k) minus the bias."""
    if not adopted and f"parallax_single_{k}" in df:
        plx = _num(df, f"parallax_single_{k}")
        bias = _num(df, f"parallax_bias_{k}").fillna(0.0)
        return plx - bias
    plx = _num(df, f"parallax_{k}")
    corr = _num(df, f"parallax_corrected_{k}")
    return corr.where(corr.notna(), plx)


def _nss_inner(df, k):
    """Unresolved companion of component k: non_single_star bits 0-2, or an own
    NSS solution listed in nss_solution_types. DR4 leaves the bits unset for some
    solution types and for the supplementary NSS tables (known issues)."""
    bits = _num(df, f"non_single_star_{k}").fillna(0).astype(int)
    out = (bits & NSS_INNER_MASK) > 0
    if f"nss_solution_types_{k}" in df:
        out |= _str(df, f"nss_solution_types_{k}") != ""
    return out


_RV_EXCLUDED = {}


def _read_id_list(path):
    """source_id values of an ESA known-issue list (CSV; the column whose name
    contains 'source_id', or the only column). None if the file is missing."""
    if not path or not Path(path).exists():
        return None
    # Comma-separated; whitespace-separated if that gives a single column with
    # blanks in its header. (Delimiter sniffing can split 'source_id' itself.)
    t = pd.read_csv(path, dtype=str, comment='#')
    if t.shape[1] == 1 and ' ' in str(t.columns[0]).strip():
        t = pd.read_csv(path, dtype=str, comment='#', sep=r'\s+')
    cols = [c for c in t.columns if 'source_id' in c.lower()]
    col = 'source_id' if 'source_id' in t.columns else (cols[0] if cols else t.columns[0])
    ids = set()
    for v in t[col].dropna():
        try:
            ids.add(str(int(Decimal(str(v).strip()))))
        except (InvalidOperation, ValueError):
            pass
    print(f"  {path}: {len(ids)} source_id (column '{col}' of {list(t.columns)})")
    return ids


def _rv_excluded(df, k, origin):
    """Components whose systemic velocity of the given origin is excluded by a
    DR4 known issue (see RV_EXCLUSION_LISTS)."""
    if origin not in _RV_EXCLUDED:
        _RV_EXCLUDED[origin] = _read_id_list(RV_EXCLUSION_LISTS.get(origin))
        if _RV_EXCLUDED[origin] is None:
            print(f"  WARNING: no exclusion list for {origin} ({RV_EXCLUSION_LISTS.get(origin)}); "
                  f"fallback: {RV_EXCLUSION_FALLBACK_TYPES.get(origin) or 'all its velocities excluded'}")
    ids = _RV_EXCLUDED[origin]
    if ids is not None:
        gid = _str(df, f"gaia_id_{k}").str.replace(r"\.0$", "", regex=True)
        return gid.isin(ids)
    types = RV_EXCLUSION_FALLBACK_TYPES.get(origin)
    if types is None:
        return pd.Series(True, index=df.index)
    st = _str(df, f"nss_solution_types_{k}")
    return st.apply(lambda v: any(t in v.split(';') for t in types))


def _component(df, k, adopted=True):
    """Astrometry of component k for the classification: adopted values, or
    the single-star ones (adopted=False, for comparison)."""
    single = (not adopted) and f"parallax_single_{k}" in df
    suf = "_single" if single else ""
    c = {
        "plx": _parallax_used(df, k, adopted),
        "eplx": _num(df, f"parallax_error{suf}_{k}"),
        "pmra": _num(df, f"pmra{suf}_{k}"), "epmra": _num(df, f"pmra_error{suf}_{k}"),
        "pmdec": _num(df, f"pmdec{suf}_{k}"), "epmdec": _num(df, f"pmdec_error{suf}_{k}"),
        "origin": (pd.Series('', index=df.index) if single else _str(df, f"astrometry_origin_{k}")),
        "ruwe": _num(df, f"ruwe_{k}"),
    }
    c["nss_inner"] = _nss_inner(df, k)
    c["single"] = c["origin"].isin(SINGLE_STAR_ORIGINS)
    c["nss_astro"] = c["origin"].isin(NSS_ASTRO_ORIGINS)
    c["pm_ok"] = c["single"] | c["origin"].isin(NSS_PM_ORIGINS)
    return c


def _agis_ok(df, k):
    ok = pd.Series(True, index=df.index)
    if not OPTICAL_REQUIRE_DR4_AGIS:
        return ok
    if f"astro_pipeline_{k}" in df and _num(df, f"astro_pipeline_{k}").notna().any():
        ok &= _num(df, f"astro_pipeline_{k}") == 3
    if f"unreliable_astrometry_{k}" in df:
        ok &= ~_truthy(df[f"unreliable_astrometry_{k}"])
    return ok


def dr4_agis_ok(df):
    """Both components with AGIS astrometry of the DR4 cycle (all true for DR3).
    Used by everything.py."""
    return _agis_ok(df, "1") & _agis_ok(df, "2")


def _rv_usable(df, k):
    """Radial velocity usable in the velocity test (see the module docstring)."""
    rv, erv = _num(df, f"radial_velocity_{k}"), _num(df, f"radial_velocity_error_{k}")
    origin = _str(df, f"radial_velocity_origin_{k}")
    # Gaia's selection of RV variables; a missing renormalised gof does not
    # clear a source (conservative), and a source without p-value cannot be
    # evaluated and is not used.
    pval = _num(df, f"rv_chisq_pvalue_{k}")
    gof = _num(df, f"rv_renormalised_gof_{k}")
    variable = ((pval < RV_VAR_PVALUE) & ((gof > RV_VAR_GOF) | gof.isna())
                & (_num(df, f"rv_nb_stat_transits_robust_{k}") >= RV_VAR_NTRANSITS))
    single_ok = ((origin == "all_source_rvs") & ~_nss_inner(df, k)
                 & (_num(df, f"grvs_external_{k}") < RV_GRVS_MAX) & pval.notna() & ~variable)
    systemic = origin.isin(SYSTEMIC_RV_ORIGINS)
    for o in RV_EXCLUSION_LISTS:
        m = origin == o
        if m.any():
            systemic &= ~(m & _rv_excluded(df, k, o))
    return rv.notna() & (erv > 0) & (systemic | single_ok)


def _unit_vectors(ra_deg, dec_deg):
    a, d = np.radians(np.asarray(ra_deg, float)), np.radians(np.asarray(dec_deg, float))
    r = np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    ea = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)])
    ed = np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    return r, ea, ed


def velocity_difference(df, c1, c2, use_rv=True):
    """Velocity difference of the two components, at the distance of component 1
    (the hypothesis of a bound pair), and its uncertainty (km/s). The velocity
    vectors are built at each star's position, so the projection of the common
    motion cancels. With a usable radial velocity for both components the
    difference is 3D ('both'). With one, the unknown radial velocity is the
    one that minimizes the difference (the most conservative choice; it is
    close to the known one), i.e. the difference is projected on the plane of
    the sky of that star ('one'): the projection effect is removed and no
    radial difference is added. With none, the tangential difference of the
    proper motions ('none'). Returns dv, its uncertainty edv from the proper
    motions and radial velocities, rv_mode, and ddv_dplx, the derivative of dv
    with respect to the parallax of component 1 (the proper-motion terms scale
    as 1/parallax), for the propagation of the parallax uncertainty."""
    scale = KAPPA / c1["plx"].where(c1["plx"] > 0)
    dra, ddec = c1["pmra"] - c2["pmra"], c1["pmdec"] - c2["pmdec"]
    dpm = np.hypot(dra, ddec)
    var_ra, var_dec = c1["epmra"] ** 2 + c2["epmra"] ** 2, c1["epmdec"] ** 2 + c2["epmdec"] ** 2
    edpm = np.sqrt(var_ra * dra ** 2 + var_dec * ddec ** 2) / dpm.where(dpm > 0)
    dv, edv = (scale * dpm).copy(), (scale * edpm).copy()
    ddv = (-dv / c1["plx"].where(c1["plx"] > 0)).copy()

    mode = pd.Series("none", index=df.index, dtype=object)
    if not use_rv:
        return dv, edv, mode, ddv
    ok1, ok2 = _rv_usable(df, "1"), _rv_usable(df, "2")
    mode[ok1 & ok2] = "both"
    mode[ok1 ^ ok2] = "one"
    m = ((ok1 | ok2) & scale.notna()).to_numpy(bool)
    mode[~m & (mode != "none")] = "none"
    if not m.any():
        return dv, edv, mode, ddv
    sub = df.loc[m]
    o1, o2 = ok1.to_numpy(bool)[m], ok2.to_numpy(bool)[m]
    rv1, rv2 = _num(sub, "radial_velocity_1").to_numpy(), _num(sub, "radial_velocity_2").to_numpy()
    erv1, erv2 = _num(sub, "radial_velocity_error_1").to_numpy(), _num(sub, "radial_velocity_error_2").to_numpy()
    z1, z2 = _num(sub, "gravredshift_flame_1").to_numpy(), _num(sub, "gravredshift_flame_2").to_numpy()
    # The gravitational redshift always increases the measured velocity; its
    # absolute value is subtracted, whatever the sign convention of the column.
    zz = o1 & o2 & np.isfinite(z1) & np.isfinite(z2)
    rv1 = np.where(zz, rv1 - np.abs(z1), rv1); rv2 = np.where(zz, rv2 - np.abs(z2), rv2)
    # The unknown velocity is set to zero and its direction projected out below.
    rv1, erv1 = np.where(o1, rv1, 0.0), np.where(o1, erv1, 0.0)
    rv2, erv2 = np.where(o2, rv2, 0.0), np.where(o2, erv2, 0.0)
    k = scale.to_numpy()[m]
    r1, a1, d1 = _unit_vectors(_num(sub, "ra_1"), _num(sub, "dec_1"))
    r2, a2, d2 = _unit_vectors(_num(sub, "ra_2"), _num(sub, "dec_2"))
    p = {n: c1[n].to_numpy()[m] for n in ("pmra", "pmdec", "epmra", "epmdec")}
    q = {n: c2[n].to_numpy()[m] for n in ("pmra", "pmdec", "epmra", "epmdec")}
    v1 = rv1 * r1 + k * (p["pmra"] * a1 + p["pmdec"] * d1)
    v2 = rv2 * r2 + k * (q["pmra"] * a2 + q["pmdec"] * d2)
    dvec = v2 - v1
    tvec = k * (q["pmra"] * a2 + q["pmdec"] * d2 - p["pmra"] * a1 - p["pmdec"] * d1)   # proper-motion part
    for unknown, r in ((~o1, r1), (~o2, r2)):
        dvec = dvec - np.where(unknown, (dvec * r).sum(0), 0.0) * r
        tvec = tvec - np.where(unknown, (tvec * r).sum(0), 0.0) * r
    n3 = np.sqrt((dvec ** 2).sum(0))
    u = dvec / np.where(n3 > 0, n3, np.nan)
    var = ((u * r2).sum(0) * erv2) ** 2 + ((u * r1).sum(0) * erv1) ** 2 \
        + ((u * a2).sum(0) * k * q["epmra"]) ** 2 + ((u * d2).sum(0) * k * q["epmdec"]) ** 2 \
        + ((u * a1).sum(0) * k * p["epmra"]) ** 2 + ((u * d1).sum(0) * k * p["epmdec"]) ** 2
    dv.loc[m] = n3
    edv.loc[m] = np.sqrt(var)
    ddv.loc[m] = -(u * tvec).sum(0) / c1["plx"].to_numpy()[m]
    return dv, edv, mode, ddv


def _flame_flags(v):
    """flags_flame as its four digits 'ABCD' (the leading zeros are lost when the
    column is read as a number); '' if missing."""
    t = str(v).strip() if v is not None else ''
    if t.lower() in ('', 'nan', 'none'):
        return ''
    if t.endswith('.0'):
        t = t[:-2]
    return t.zfill(4) if t.isdigit() else t


def _flame_input_ok(df, k):
    """Second digit (B) of flags_flame equal to 0: no known issue in the Apsis
    atmospheric parameters that FLAME uses (unusual Teff, negative A_G, ...; DR4
    documentation, Sect. 16.4 FLAME). The first digit (A) only grades the S/N of
    the astrometry and photometry, whose effect is in the mass percentiles; the
    documentation states that a non-zero flag does not mean a bad result."""
    if f"flags_flame_{k}" not in df:
        return pd.Series(False, index=df.index)
    return df[f"flags_flame_{k}"].map(_flame_flags).str[1:2] == "0"


def pair_mass(df, c1, c2):
    """Total mass for the escape velocity and its source: 'flame' when both
    components are single-star solutions with RUWE < OPTICAL_RUWE_MAX, no NSS
    flag (bits 0-2) and a FLAME mass whose atmospheric input has no known issue
    (second digit of flags_flame 0); each then contributes M_up +
    max(M_up, CHANDRASEKHAR_MSUN) (an unseen companion cannot be more massive
    than the star it hides in without dominating its light, or is at most a
    white dwarf). OPTICAL_ESCAPE_MASS_MSUN otherwise."""
    terms, ok = [], pd.Series(True, index=df.index)
    for k, c in (("1", c1), ("2", c2)):
        mup = _num(df, f"mass_flame_upper_{k}")
        ok &= (c["single"] & ~c["nss_inner"] & (c["ruwe"] < OPTICAL_RUWE_MAX) & (mup > 0)
               & _flame_input_ok(df, k))
        terms.append(mup + np.maximum(mup, CHANDRASEKHAR_MSUN))
    mass = (terms[0] + terms[1]).where(ok, OPTICAL_ESCAPE_MASS_MSUN)
    return mass, pd.Series(np.where(ok, "flame", "default"), index=df.index)


def conflict_causes(df, elbadry=None, rv_difference=None):
    """Most likely cause of a conflict between a physical pair and the optical
    criterion, checked in this order:
      identifier_changed    (El-Badry pairs only, given by the mask elbadry) a
                            source has a different identifier than in Gaia DR3,
                            so the pair may not be the one in El-Badry et al. (2021)
      unresolved_companion  non-single-star flag (bits 0-2) or elevated RUWE in a
                            component, which biases its single-star astrometry
      radial_velocity       (given by the mask rv_difference) optical only by the
                            velocity test with the radial velocities of both
                            components: most likely an unseen spectroscopic
                            companion, whose orbit shifts one radial velocity
                            (higher-order multiplicity, as El-Badry et al. 2021
                            find for their RV outliers)
      possible_systematic   close pair or small absolute parallax difference, where
                            systematic errors can exceed the formal uncertainties
      possible_chance       none of the above: El-Badry et al. (2021) may contain a
                            chance alignment (R <= 0.01 is not zero)
    """
    if elbadry is None:
        elbadry = pd.Series(True, index=df.index)
    changed = pd.Series(False, index=df.index)
    nss = pd.Series(False, index=df.index)
    for k in ("1", "2"):
        if f"dr3_id_{k}" in df:
            dr3 = df[f"dr3_id_{k}"].fillna("").astype(str).str.strip()
            gid = df[f"gaia_id_{k}"].fillna("").astype(str).str.strip()
            changed |= (dr3 != "") & (dr3 != gid)
        nss |= _nss_inner(df, k)
    ruwe = np.maximum(_num(df, "ruwe_1"), _num(df, "ruwe_2"))
    companion = nss | (ruwe >= CONFLICT_RUWE_ELEVATED)
    dplx = (_parallax_used(df, "1") - _parallax_used(df, "2")).abs()
    systematic = (_num(df, "gaia_sep_arcsec") < OPTICAL_CLOSE_SEP_ARCSEC) | (dplx < CONFLICT_SMALL_DPLX_MAS)
    changed &= pd.Series(np.asarray(elbadry, bool), index=df.index)
    rvd = (np.zeros(len(df), bool) if rv_difference is None else np.asarray(rv_difference, bool))
    return np.select([changed.to_numpy(bool), companion.to_numpy(bool), rvd, systematic.to_numpy(bool)],
                     ["identifier_changed", "unresolved_companion", "radial_velocity", "possible_systematic"],
                     "possible_chance")


CLASSIFICATION_COLUMNS = ('pair_class', 'physical_source', 'optical_test', 'physical_conflict',
                          'physical_conflict_cause',
                          'sigma_delta_parallax_inflated', 'parallax_depth_max_mas', 'delta_v_kms', 'e_delta_v_kms',
                          'sigma_velocity_test_kms', 'v_esc_kms',
                          'velocity_test_rv', 'pair_mass_msun', 'pair_mass_source')


def classify_pairs(df, adopted=True, use_rv=True, use_flame=True, plx_error=True, gaia_physical=True,
                   vel_nsigma=None, depth=True, lindegren=True):
    """Final classification of every row of the pair table (see the module
    docstring). Returns a DataFrame with the index of df and the published
    CLASSIFICATION_COLUMNS, plus the booleans physical, quality_ok,
    optical_plx and optical_vel (for the paper script). Non-FULL rows have an
    empty pair_class and False flags. adopted, use_rv and use_flame switch off
    the gaia_source astrometry, the radial velocities and the FLAME masses, and
    plx_error the propagation of the parallax uncertainty in the velocity test,
    gaia_physical the Gaia resolved pairs with curvature as physical, and
    lindegren the pairs of Lindegren et al. (2026) as physical,
    to measure the effect of each (paper script); the published table uses all.
    vel_nsigma replaces OPTICAL_VEL_NSIGMA and depth=False drops the
    depth allowance of the parallax test (paper script only).
    """
    full = (df["completeness_flag"].astype(str) == "FULL").to_numpy(bool)
    c1, c2 = _component(df, "1", adopted), _component(df, "2", adopted)

    def quality(c, k):
        single_ok = c["single"] & (c["ruwe"] < OPTICAL_RUWE_MAX) & _agis_ok(df, k)
        return (single_ok | c["nss_astro"]) & (c["plx"] / c["eplx"] > OPTICAL_POE_MIN)

    elbadry = _truthy(df["in_elbadry_2021"]) & (_num(df, "R_chance_align") <= PHYSICAL_R_MAX)
    lind = pd.Series(False, index=df.index)
    if lindegren and "in_lindegren_2026" in df:
        lind = _truthy(df["in_lindegren_2026"]) & (_num(df, "R_lindegren_2026") <= PHYSICAL_R_MAX)
    gaia_curv = pd.Series(False, index=df.index)
    if gaia_physical and "gaia_pair_class" in df:
        gaia_curv = ((_str(df, "gaia_pair_class") == "physical")
                     & _str(df, "gaia_pair_solution").isin(GAIA_CURVATURE_SOLUTIONS))
    physical = elbadry | lind | gaia_curv
    quality_ok = quality(c1, "1") & quality(c2, "2")

    def sigma_plx(c, k):
        # RUWE inflation for single-star solutions only; magnitude inflation
        # for all but orbital solutions, whose uncertainties Arenou et al.
        # (2026) find correctly estimated.
        g = _num(df, f"mag_gaia_{k}")
        rinf = np.where(c["single"], ruwe_inflation(c["plx"], c["ruwe"], g), 1.0)
        minf = np.where(c["origin"].isin(NSS_PM_ORIGINS), 1.0, magnitude_inflation(g))
        return c["eplx"] * rinf * minf

    mass, mass_src = pair_mass(df, c1, c2)
    if not use_flame:
        mass = pd.Series(OPTICAL_ESCAPE_MASS_MSUN, index=df.index)
        mass_src = pd.Series("default", index=df.index)
    theta = _num(df, "gaia_sep_arcsec")
    s_au = theta * 1000.0 / c1["plx"].where(c1["plx"] > 0)

    e1, e2 = sigma_plx(c1, "1"), sigma_plx(c2, "2")
    dplx = (c1["plx"] - c2["plx"]).abs()
    esum = np.sqrt(e1 ** 2 + e2 ** 2)
    sig = dplx / esum
    # Largest parallax difference of a bound pair: line-of-sight separation up
    # to sqrt(r_J^2 - s_proj^2), with s_proj and the conversion to parallax
    # both at the distance of the nearer component (symmetric in 1 and 2).
    plx_near = np.maximum(c1["plx"], c2["plx"]).where(lambda v: v > 0)
    s_near_pc = theta / 206264.806 * 1000.0 / plx_near
    dd_max = np.sqrt(np.maximum((JACOBI_PC * mass ** (1.0 / 3.0)) ** 2 - s_near_pc ** 2, 0.0))
    dplx_depth = (plx_near - 1000.0 / (1000.0 / plx_near + dd_max)) if depth else pd.Series(0.0, index=df.index)
    thr = np.where(theta < OPTICAL_CLOSE_SEP_ARCSEC, OPTICAL_PLX_NSIGMA_CLOSE, OPTICAL_PLX_NSIGMA)
    opt_plx = quality_ok & ((dplx - dplx_depth) / esum > thr)

    dv, edv, rv_mode, ddv = velocity_difference(df, c1, c2, use_rv)
    vesc = 42.12 * np.sqrt(mass / s_au)
    vel_ok = quality_ok & c1["pm_ok"] & c2["pm_ok"] & (c1["plx"] > 0)
    # dv and v_esc both depend on the parallax of component 1 (dv as 1/plx in
    # its proper-motion part, v_esc as plx^1/2 through s_proj); its inflated
    # uncertainty e1 is propagated to dv - v_esc.
    sig_test = edv
    if plx_error:
        dd = ddv - vesc / (2.0 * c1["plx"].where(c1["plx"] > 0))
        sig_test = np.sqrt(edv ** 2 + (dd * e1) ** 2)
    nsig_vel = OPTICAL_VEL_NSIGMA if vel_nsigma is None else vel_nsigma
    opt_vel = vel_ok & ((dv - vesc) > nsig_vel * sig_test)

    physical = physical.to_numpy(bool) & full
    opt_plx = opt_plx.to_numpy(bool) & full
    opt_vel = opt_vel.to_numpy(bool) & full
    optical = opt_plx | opt_vel
    conflict = physical & optical
    cls = np.where(conflict, "undetermined",
                   np.where(physical, "physical", np.where(optical, "optical", "undetermined")))
    out = pd.DataFrame(index=df.index)
    out["pair_class"] = np.where(full, cls, "")
    out["optical_test"] = np.select([opt_plx & opt_vel, opt_plx, opt_vel], ["both", "parallax", "velocity"], "")
    eb, lg, gc = (elbadry.to_numpy(bool) & full, lind.to_numpy(bool) & full,
                  gaia_curv.to_numpy(bool) & full)
    src = np.full(len(df), "", dtype=object)
    for mask, name in ((eb, "elbadry"), (lg, "lindegren"), (gc, "gaia_curvature")):
        src = np.where(mask, np.where(src == "", name, src + "+" + name), src)
    out["physical_source"] = src
    out["physical_conflict"] = np.where(full, np.where(conflict, "True", "False"), "")
    rv_diff = opt_vel & ~opt_plx & (rv_mode.to_numpy() == "both")
    # The change of identifier between DR3 and DR4 matters only when El-Badry
    # et al. (2021), which uses DR3 identifiers, is the only basis.
    out["physical_conflict_cause"] = np.where(conflict, conflict_causes(df, eb & ~lg & ~gc, rv_diff), "")
    out["sigma_delta_parallax_inflated"] = sig.where(full)
    out["parallax_depth_max_mas"] = dplx_depth.where(full & quality_ok.to_numpy(bool))
    vf = full & vel_ok.to_numpy(bool)
    out["delta_v_kms"] = dv.where(vf)
    out["e_delta_v_kms"] = edv.where(vf)
    out["sigma_velocity_test_kms"] = sig_test.where(vf)
    out["v_esc_kms"] = vesc.where(vf)
    out["velocity_test_rv"] = np.where(vf, rv_mode, "")
    out["pair_mass_msun"] = mass.where(vf)
    out["pair_mass_source"] = np.where(vf, mass_src, "")
    out["physical"], out["quality_ok"] = physical, quality_ok.to_numpy(bool) & full
    out["optical_plx"], out["optical_vel"] = opt_plx, opt_vel
    return out


def generate_summary_with_gaia(summary_path, crossmatch_path, output_path, elbadry_path=None,
                               lindegren_path=None):
    """ Core routine to merge WDS pairs with their Gaia properties. """
    print(f"Reading crossmatch from: {crossmatch_path}")
    # Keep all input columns as strings. Gaia source_id values are 64-bit integers and
    # must never pass through float64, which cannot exactly represent 19-digit IDs.
    crossmatch_df = pd.read_csv(crossmatch_path, dtype=str, keep_default_na=False)
    print(f"  - {len(crossmatch_df)} records in crossmatch")

    required_columns = {
        'wds_id', 'component', 'assignment_status', 'assigned_source_id'
    }
    missing_columns = sorted(required_columns.difference(crossmatch_df.columns))
    if missing_columns:
        raise ValueError(
            "Crossmatch file is missing required columns: "
            + ", ".join(missing_columns)
        )

    # The configured epoch must match the reference epoch of the cross-matched sources.
    if 'assigned_ref_epoch' in crossmatch_df.columns:
        epochs = pd.to_numeric(crossmatch_df['assigned_ref_epoch'], errors='coerce').dropna()
        if len(epochs) and abs(float(epochs.median()) - GAIA_REF_EPOCH) > 1e-6:
            raise ValueError(
                f"GAIA_RELEASE = '{GAIA_RELEASE}' (epoch {GAIA_REF_EPOCH}) does not match the "
                f"crossmatch sources (ref_epoch {float(epochs.median())}). Check both scripts."
            )
    # With DR4, the cross-match provides the DR3 source_id of each source.
    has_dr3_map = 'assigned_dr3_source_id' in crossmatch_df.columns
    has_gs_map = 'assigned_gs_astrometry_origin' in crossmatch_df.columns
    if GAIA_RELEASE != 'dr3' and not has_gs_map:
        print("  Warning: no gaia_source values in the crossmatch (attach_adopted_values); "
              "the single-star astrometry is adopted")
    if GAIA_RELEASE != 'dr3' and not has_dr3_map:
        print("  - Warning: no *_dr3_source_id columns; El-Badry pairs will be matched by "
              f"{GAIA_RELEASE.upper()} source_id.")

    crossmatch_lookup, available_wds_ids, by_upload = build_crossmatch_lookup(crossmatch_df)
    if 'shared_source_reason' not in crossmatch_df.columns:
        print("  - Warning: crossmatch has no shared-source columns; "
              "only globally assigned counterparts are used.")
    print(f"  - {len(available_wds_ids)} unique WDS systems in crossmatch")
    
    elbadry_pairs = {}
    if elbadry_path and Path(elbadry_path).exists():
        print(f"Loading El-Badry 2021 catalog from: {elbadry_path}")
        elbadry_pairs = load_elbadry_pairs(elbadry_path)
        print(f"  - {len(elbadry_pairs)} pairs loaded.")
    lindegren_pairs = {}
    if GAIA_RELEASE == 'dr4' and lindegren_path and Path(lindegren_path).exists():
        print(f"Loading Lindegren et al. 2026 pairs from: {lindegren_path}")
        lindegren_pairs = load_lindegren_pairs(lindegren_path)
        print(f"  - {len(lindegren_pairs)} pairs loaded.")
    elif GAIA_RELEASE == 'dr4':
        print(f"  - Warning: {lindegren_path} not found; Lindegren et al. 2026 pairs not used.")
    
    print(f"Reading summary from: {summary_path}")
    results = []
    
    with open(summary_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    
    start_line = 0
    for i, line in enumerate(lines):
        if line.strip().startswith('00'): 
            start_line = i
            break

    pairs_processed = 0

    print("Combining pairs and calculating metrics...")
    for line in lines[start_line:]:
        if not line.strip() or line.startswith('<') or line.startswith(' '):
            continue
            
        wds_id = line[0:10].strip()
        if wds_id not in available_wds_ids:
            continue
            
        summary_data = parse_summary_line(line)
        if not summary_data or not summary_data['wds_id']:
            continue
            
        pairs_processed += 1
        comp1, comp2 = extract_component_letters(summary_data['components'])
            
        r1, r2 = find_pair_components(
            wds_id, summary_data['discoverer'], comp1, comp2, crossmatch_lookup
        )

        # Effective counterparts: assigned, inherited in the crossmatch, or
        # inherited from the pair partner.
        c1 = effective_component(r1, by_upload)
        c2 = effective_component(r2, by_upload)
        c1, c2 = apply_partner_rule(c1, c2)
        source_origin_1 = _effective_origin(c1)
        source_origin_2 = _effective_origin(c2)

        has_match_1 = _has_gaia_match(c1)
        has_match_2 = _has_gaia_match(c2)

        gaia_id_1 = _norm_str(_gaia_val(c1, 'source_id'))
        gaia_id_2 = _norm_str(_gaia_val(c2, 'source_id'))
        gaia_pair_class, gaia_pair_solution = gaia_resolved_link(c1, c2, gaia_id_1, gaia_id_2)

        if has_match_1 and has_match_2:
            completeness_flag = 'SAME_SOURCE' if gaia_id_1 == gaia_id_2 else 'FULL'
        elif has_match_1 or has_match_2:
            completeness_flag = 'PARTIAL'
        else:
            completeness_flag = 'NONE'
        pair_resolved = completeness_flag == 'FULL'

        # Same flag with the globally assigned sources only.
        assigned_gaia_id_1 = gaia_id_1 if source_origin_1 == 'assigned' else ''
        assigned_gaia_id_2 = gaia_id_2 if source_origin_2 == 'assigned' else ''
        if assigned_gaia_id_1 and assigned_gaia_id_2:
            completeness_flag_assigned = 'FULL'
        elif assigned_gaia_id_1 or assigned_gaia_id_2:
            completeness_flag_assigned = 'PARTIAL'
        else:
            completeness_flag_assigned = 'NONE'

        notes_str = summary_data.get('notes', '') or ''
        id_uncertain = ID_UNCERTAIN_NOTE in notes_str
        wds_mag_nonV = any(code in notes_str for code in NON_V_MAG_NOTE_CODES)

        assignment_status_1 = _assignment_status(c1)
        assignment_status_2 = _assignment_status(c2)

        best_gaia_id_1 = _norm_str(_best_val(c1, 'source_id'))
        best_gaia_id_2 = _norm_str(_best_val(c2, 'source_id'))
        best_posterior_1 = _norm_str(_best_val(c1, 'posterior_prob'))
        best_posterior_2 = _norm_str(_best_val(c2, 'posterior_prob'))
        best_dist_1 = _norm_str(_best_val(c1, 'dist_arcsec'))
        best_dist_2 = _norm_str(_best_val(c2, 'dist_arcsec'))
        best_model_1 = _norm_str(_best_val(c1, 'bayes_model'))
        best_model_2 = _norm_str(_best_val(c2, 'bayes_model'))

        best_equals_assigned_1 = (
            best_gaia_id_1 == assigned_gaia_id_1
            if best_gaia_id_1 and assigned_gaia_id_1 else ''
        )
        best_equals_assigned_2 = (
            best_gaia_id_2 == assigned_gaia_id_2
            if best_gaia_id_2 and assigned_gaia_id_2 else ''
        )

        # Robust Gaia Coordinate Resolution (Checks Gaia coordinates first, avoids raw WDS string strings)
        ra1 = _gaia_float(c1, 'ra')
        dec1 = _gaia_float(c1, 'dec')
        ra2 = _gaia_float(c2, 'ra')
        dec2 = _gaia_float(c2, 'dec')

        gaia_sep_arcsec = ''
        gaia_pa_deg = ''
        if pair_resolved and None not in (ra1, dec1, ra2, dec2):
            sc1 = SkyCoord(ra=ra1 * u.deg, dec=dec1 * u.deg, frame='icrs')
            sc2 = SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg, frame='icrs')
            gaia_sep_arcsec = float(sc1.separation(sc2).arcsec)
            gaia_pa_deg = float(sc1.position_angle(sc2).to(u.deg).value)

        # Adopted astrometry (gaia_source in DR4, see the module docstring).
        # Parallaxes corrected for the tentative DR4 bias when available, which
        # also applies to NSS solutions (Gaia DR4 astrometric binaries,
        # Sect. 3.4.1). The corrected values are used in every derived quantity.
        a1 = _adopted(c1, has_gs_map)
        a2 = _adopted(c2, has_gs_map)
        plx1 = a1['parallax']
        plx2 = a2['parallax']
        bias1 = a1['tentative_parallax_bias'] if APPLY_PARALLAX_BIAS else None
        bias2 = a2['tentative_parallax_bias'] if APPLY_PARALLAX_BIAS else None
        if plx1 is not None and bias1 is not None:
            plx1 = plx1 - bias1
        if plx2 is not None and bias2 is not None:
            plx2 = plx2 - bias2
        eplx1 = a1['parallax_error']
        eplx2 = a2['parallax_error']
        ruwe1 = _gaia_float(c1, 'ruwe')
        ruwe2 = _gaia_float(c2, 'ruwe')

        # Projected separation in AU
        projected_sep_au = ''
        if gaia_sep_arcsec != '' and plx1 is not None and plx1 > 0:
            projected_sep_au = float(gaia_sep_arcsec * 1000.0 / plx1)

        # Delta Radial Velocity
        rv1 = a1['radial_velocity']
        rv2 = a2['radial_velocity']
        erv1 = a1['radial_velocity_error']
        erv2 = a2['radial_velocity_error']

        delta_rv, e_delta_rv, sigma_delta_rv = '', '', ''
        if pair_resolved and rv1 is not None and rv2 is not None:
            delta_rv = abs(float(rv2 - rv1))
            if erv1 is not None and erv2 is not None:
                e = float((erv1 ** 2 + erv2 ** 2) ** 0.5)
                if e > 0:
                    e_delta_rv = e
                    sigma_delta_rv = float(delta_rv / e)

        # El-Badry Criterion 2: Parallax consistency with RUWE error inflation
        # (single-star solutions only: the RUWE is that of the single-star fit).
        inflation_1, inflation_2 = 1.0, 1.0
        if a1['astrometry_origin'] not in SINGLE_STAR_ORIGINS:
            ruwe1 = None
        if a2['astrometry_origin'] not in SINGLE_STAR_ORIGINS:
            ruwe2 = None
        if plx1 is not None and plx1 > 0 and ruwe1 is not None and ruwe1 > 1.0:
            g1 = _gaia_float(c1, 'phot_g_mean_mag')
            inflation_1 = float(ruwe_inflation(plx1, ruwe1, np.nan if g1 is None else g1)[0])
        if plx2 is not None and plx2 > 0 and ruwe2 is not None and ruwe2 > 1.0:
            g2 = _gaia_float(c2, 'phot_g_mean_mag')
            inflation_2 = float(ruwe_inflation(plx2, ruwe2, np.nan if g2 is None else g2)[0])

        delta_parallax, e_delta_parallax, sigma_delta_parallax = '', '', ''
        if pair_resolved and plx1 is not None and plx2 is not None:
            delta_parallax = abs(float(plx1 - plx2))
            if eplx1 is not None and eplx2 is not None:
                e_plx = float(((eplx1 * inflation_1) ** 2 + (eplx2 * inflation_2) ** 2) ** 0.5)
                if e_plx > 0:
                    e_delta_parallax = e_plx
                    sigma_delta_parallax = float(delta_parallax / e_plx)

        # El-Badry Criterion 3: Proper motion consistency with Keplerian orbit
        pmra1, pmra2 = a1['pmra'], a2['pmra']
        pmdec1, pmdec2 = a1['pmdec'], a2['pmdec']
        epmra1, epmra2 = a1['pmra_error'], a2['pmra_error']
        epmdec1, epmdec2 = a1['pmdec_error'], a2['pmdec_error']

        # Per-component WDS--Gaia proper-motion differences. These use the exact
        # WDS PM vector adopted during coordinate propagation in the crossmatch,
        # not the pairwise Gaia--Gaia proper-motion difference calculated below.
        wds_pmra1, wds_pmdec1 = _wds_pm_used(c1)
        wds_pmra2, wds_pmdec2 = _wds_pm_used(c2)

        delta_pmra_wds_gaia_1 = ''
        delta_pmdec_wds_gaia_1 = ''
        delta_pm_wds_gaia_1 = ''
        if None not in (wds_pmra1, wds_pmdec1, pmra1, pmdec1):
            delta_pmra_wds_gaia_1 = float(pmra1 - wds_pmra1)
            delta_pmdec_wds_gaia_1 = float(pmdec1 - wds_pmdec1)
            delta_pm_wds_gaia_1 = float(
                (delta_pmra_wds_gaia_1 ** 2 + delta_pmdec_wds_gaia_1 ** 2) ** 0.5
            )

        delta_pmra_wds_gaia_2 = ''
        delta_pmdec_wds_gaia_2 = ''
        delta_pm_wds_gaia_2 = ''
        if None not in (wds_pmra2, wds_pmdec2, pmra2, pmdec2):
            delta_pmra_wds_gaia_2 = float(pmra2 - wds_pmra2)
            delta_pmdec_wds_gaia_2 = float(pmdec2 - wds_pmdec2)
            delta_pm_wds_gaia_2 = float(
                (delta_pmra_wds_gaia_2 ** 2 + delta_pmdec_wds_gaia_2 ** 2) ** 0.5
            )

        delta_pm, delta_pm_orbital, e_delta_pm, delta_pm_norm = '', '', '', ''
        # Orbital scale from the primary's parallax, or the secondary's when the
        # primary has none (2-parameter solution).
        plx_orb = plx1 if (plx1 is not None and plx1 > 0) else plx2
        if (pair_resolved and plx_orb is not None and plx_orb > 0
                and gaia_sep_arcsec != '' and gaia_sep_arcsec > 0):
            delta_pm_orbital = float(0.44 * (plx_orb ** 1.5) * (gaia_sep_arcsec ** -0.5))
        if pair_resolved and None not in (pmra1, pmra2, pmdec1, pmdec2):
            dmu_ra, dmu_dec = float(pmra1 - pmra2), float(pmdec1 - pmdec2)
            delta_pm = float((dmu_ra ** 2 + dmu_dec ** 2) ** 0.5)
            
            if None not in (epmra1, epmra2, epmdec1, epmdec2) and delta_pm > 0:
                var_ra = epmra1 ** 2 + epmra2 ** 2
                var_dec = epmdec1 ** 2 + epmdec2 ** 2
                e_delta_pm = float((1.0 / delta_pm) * ((var_ra * (dmu_ra ** 2) + var_dec * (dmu_dec ** 2)) ** 0.5))
            
            if delta_pm_orbital != '' and e_delta_pm != '':
                denom = delta_pm_orbital + 2.0 * e_delta_pm
                if denom > 0:
                    delta_pm_norm = float(delta_pm / denom)

        # Stellar Classification (WD vs MS)
        G1 = _gaia_float(c1, 'phot_g_mean_mag')
        G2 = _gaia_float(c2, 'phot_g_mean_mag')
        bp_rp1 = _gaia_float(c1, 'bp_rp')
        bp_rp2 = _gaia_float(c2, 'bp_rp')
        
        col1 = None not in (bp_rp1, G1, plx1) and plx1 > 0
        col2 = None not in (bp_rp2, G2, plx2) and plx2 > 0
        
        # Not applicable when both endpoints are the same Gaia source.
        binary_type = '' if completeness_flag == 'SAME_SOURCE' else '????'
        if completeness_flag != 'SAME_SOURCE' and (col1 or col2):
            Mg1 = G1 + 5.0 * math.log10(plx1 / 100.0) if col1 else None
            Mg2 = G2 + 5.0 * math.log10(plx2 / 100.0) if col2 else None
            
            wd1 = (Mg1 > (3.25 * bp_rp1 + 9.625)) if col1 else False
            wd2 = (Mg2 > (3.25 * bp_rp2 + 9.625)) if col2 else False
            
            if col1 and col2:
                if wd1 and wd2: binary_type = 'WDWD'
                elif wd1 != wd2: binary_type = 'WDMS'
                else: binary_type = 'MSMS'
            elif col1 and not col2:
                binary_type = 'WD??' if wd1 else 'MS??'
            elif col2 and not col1:
                binary_type = 'WD??' if wd2 else 'MS??'

        # El-Badry et al. (2021) cross-reference (their catalog uses DR3 source_id values).
        dr3_id_1 = _norm_str(_gaia_val(c1, 'dr3_source_id')) if has_dr3_map else gaia_id_1
        dr3_id_2 = _norm_str(_gaia_val(c2, 'dr3_source_id')) if has_dr3_map else gaia_id_2
        if pair_resolved:
            in_elbadry, r_chance_align = lookup_pair(dr3_id_1, dr3_id_2, elbadry_pairs)
            # Lindegren et al. (2026): DR4 identifiers of the matched sources.
            in_lindegren, r_lindegren = lookup_pair(gaia_id_1, gaia_id_2, lindegren_pairs)
        else:
            in_elbadry, r_chance_align = False, ''
            in_lindegren, r_lindegren = False, ''

        # Start from the complete parsed WDS Summary row, then append derived and
        # Gaia quantities. This guarantees that every WDS Summary-file column
        # parsed above is retained in the output catalog.
        result = dict(summary_data)
        result.update(_pair_change_metrics(summary_data, c1, c2, pair_resolved))
        result.update(_geometric_consistency(
            summary_data, gaia_sep_arcsec, gaia_pa_deg,
            (pmra1, pmdec1), (pmra2, pmdec2),
            e_delta_pm, delta_pm_orbital, pair_resolved,
        ))
        result.update({
            'wds_id': summary_data['wds_id'],
            'discoverer': summary_data['discoverer'],
            'components': summary_data['components'],
            'date_first': summary_data['date_first'],
            'date_last': summary_data['date_last'],
            'num_obs': summary_data['num_obs'],
            'pa_first': summary_data['pa_first'],
            'pa_last': summary_data['pa_last'],
            'gaia_pa_deg': gaia_pa_deg,
            'sep_first': summary_data['sep_first'],
            'sep_last': summary_data['sep_last'],
            'gaia_sep_arcsec': gaia_sep_arcsec,
            'projected_sep_au': projected_sep_au,
            'spectral_type': summary_data['spectral_type'],
            'dm_number': summary_data['dm_number'],
            'notes': summary_data['notes'],
            'completeness_flag': completeness_flag,
            'completeness_flag_assigned': completeness_flag_assigned,
            'source_origin_1': source_origin_1,
            'source_origin_2': source_origin_2,
            'assigned_gaia_id_1': assigned_gaia_id_1,
            'assigned_gaia_id_2': assigned_gaia_id_2,
            'id_uncertain': id_uncertain,
            'wds_mag_nonV': wds_mag_nonV,
            'assignment_status_1': assignment_status_1,
            'assignment_status_2': assignment_status_2,
            'best_gaia_id_1': best_gaia_id_1,
            'best_gaia_id_2': best_gaia_id_2,
            'best_posterior_prob_1': best_posterior_1,
            'best_posterior_prob_2': best_posterior_2,
            'best_dist_arcsec_1': best_dist_1,
            'best_dist_arcsec_2': best_dist_2,
            'best_bayes_model_1': best_model_1,
            'best_bayes_model_2': best_model_2,
            'best_equals_assigned_1': best_equals_assigned_1,
            'best_equals_assigned_2': best_equals_assigned_2,
            'binary_type': binary_type,
            'in_elbadry_2021': in_elbadry,
            'R_chance_align': r_chance_align,
            'in_lindegren_2026': in_lindegren,
            'R_lindegren_2026': r_lindegren,
            
            'comp1_letter': comp1,
            'comp2_letter': comp2,
            
            'gaia_id_1': gaia_id_1,
            'gaia_id_2': gaia_id_2,
            # Pairwise-association values for the globally assigned counterparts.
            'posterior_prob_1': _norm_str(_gaia_val(c1, 'posterior_prob')),
            'posterior_prob_2': _norm_str(_gaia_val(c2, 'posterior_prob')),
            'dist_arcsec_1': _norm_str(_gaia_val(c1, 'dist_arcsec')),
            'dist_arcsec_2': _norm_str(_gaia_val(c2, 'dist_arcsec')),
            'bayes_model_1': _norm_str(_gaia_val(c1, 'bayes_model')),
            'bayes_model_2': _norm_str(_gaia_val(c2, 'bayes_model')),
            
            'wds_ra_1': _norm_str(_get_val(c1, 'ra')),
            'wds_dec_1': _norm_str(_get_val(c1, 'dec')),
            'wds_ra_2': _norm_str(_get_val(c2, 'ra')),
            'wds_dec_2': _norm_str(_get_val(c2, 'dec')),
            
            'mag_wds_1': _norm_str(_get_val(c1, 'wds_mag')),
            'mag_wds_2': _norm_str(_get_val(c2, 'wds_mag')),
            'mag_gaia_1': _norm_str(_gaia_val(c1, 'phot_g_mean_mag')),
            'mag_gaia_2': _norm_str(_gaia_val(c2, 'phot_g_mean_mag')),
            'bp_rp_1': _norm_str(_gaia_val(c1, 'bp_rp')),
            'bp_rp_2': _norm_str(_gaia_val(c2, 'bp_rp')),
            
            'ra_1': ra1 if ra1 is not None else '',
            'ra_2': ra2 if ra2 is not None else '',
            'dec_1': dec1 if dec1 is not None else '',
            'dec_2': dec2 if dec2 is not None else '',
            
            # Adopted astrometry (see the module docstring) and the single-star
            # values of all_source_astrometry (DR4) or gaia_source (DR3).
            'astrometry_origin_1': a1['astrometry_origin'],
            'astrometry_origin_2': a2['astrometry_origin'],
            # NSS astrometry missing from gaia_source (DR4 known issue) and
            # taken from the NSS table by crossmatch.py.
            'astrometry_recovered_1': 'True' if _norm_str(_gaia_val(c1, 'gs_astrometry_recovered')) == 'True' else '',
            'astrometry_recovered_2': 'True' if _norm_str(_gaia_val(c2, 'gs_astrometry_recovered')) == 'True' else '',
            'parallax_1': _opt(a1['parallax']),
            'parallax_2': _opt(a2['parallax']),
            'parallax_error_1': _opt(a1['parallax_error']),
            'parallax_error_2': _opt(a2['parallax_error']),
            'parallax_single_1': _norm_str(_gaia_val(c1, 'parallax')),
            'parallax_single_2': _norm_str(_gaia_val(c2, 'parallax')),
            'parallax_error_single_1': _norm_str(_gaia_val(c1, 'parallax_error')),
            'parallax_error_single_2': _norm_str(_gaia_val(c2, 'parallax_error')),
            'parallax_bias_1': bias1 if bias1 is not None else '',
            'parallax_bias_2': bias2 if bias2 is not None else '',
            'parallax_corrected_1': plx1 if plx1 is not None else '',
            'parallax_corrected_2': plx2 if plx2 is not None else '',
            'delta_parallax': delta_parallax,
            'e_delta_parallax': e_delta_parallax,
            'sigma_delta_parallax': sigma_delta_parallax,
            
            'pmra_1': _opt(pmra1),
            'pmra_2': _opt(pmra2),
            'pmra_error_1': _opt(epmra1),
            'pmra_error_2': _opt(epmra2),
            'pmdec_1': _opt(pmdec1),
            'pmdec_2': _opt(pmdec2),
            'pmdec_error_1': _opt(epmdec1),
            'pmdec_error_2': _opt(epmdec2),
            'pmra_single_1': _norm_str(_gaia_val(c1, 'pmra')),
            'pmra_single_2': _norm_str(_gaia_val(c2, 'pmra')),
            'pmra_error_single_1': _norm_str(_gaia_val(c1, 'pmra_error')),
            'pmra_error_single_2': _norm_str(_gaia_val(c2, 'pmra_error')),
            'pmdec_single_1': _norm_str(_gaia_val(c1, 'pmdec')),
            'pmdec_single_2': _norm_str(_gaia_val(c2, 'pmdec')),
            'pmdec_error_single_1': _norm_str(_gaia_val(c1, 'pmdec_error')),
            'pmdec_error_single_2': _norm_str(_gaia_val(c2, 'pmdec_error')),

            # WDS PM values actually used for the two component rows and their
            # vector differences from the globally assigned Gaia PMs.
            'wds_pmra_used_1': wds_pmra1 if wds_pmra1 is not None else '',
            'wds_pmdec_used_1': wds_pmdec1 if wds_pmdec1 is not None else '',
            'wds_pmra_used_2': wds_pmra2 if wds_pmra2 is not None else '',
            'wds_pmdec_used_2': wds_pmdec2 if wds_pmdec2 is not None else '',
            'delta_pmra_wds_gaia_1': delta_pmra_wds_gaia_1,
            'delta_pmdec_wds_gaia_1': delta_pmdec_wds_gaia_1,
            'delta_pm_wds_gaia_1': delta_pm_wds_gaia_1,
            'delta_pmra_wds_gaia_2': delta_pmra_wds_gaia_2,
            'delta_pmdec_wds_gaia_2': delta_pmdec_wds_gaia_2,
            'delta_pm_wds_gaia_2': delta_pm_wds_gaia_2,
            
            # Existing Gaia--Gaia component-to-component PM diagnostics.
            'delta_pm': delta_pm,
            'delta_pm_orbital': delta_pm_orbital,
            'e_delta_pm': e_delta_pm,
            'delta_pm_norm': delta_pm_norm,
            
            'ruwe_1': _norm_str(_gaia_val(c1, 'ruwe')),
            'ruwe_2': _norm_str(_gaia_val(c2, 'ruwe')),
            'astro_pipeline_1': _norm_str(_gaia_val(c1, 'astro_pipeline')),
            'astro_pipeline_2': _norm_str(_gaia_val(c2, 'astro_pipeline')),
            'unreliable_astrometry_1': _norm_str(_gaia_val(c1, 'unreliable_astrometry')),
            'unreliable_astrometry_2': _norm_str(_gaia_val(c2, 'unreliable_astrometry')),
            'in_gaia_source_1': _norm_str(_gaia_val(c1, 'in_gaia_source')),
            'in_gaia_source_2': _norm_str(_gaia_val(c2, 'in_gaia_source')),
            'g_from_raw_1': _norm_str(_gaia_val(c1, 'g_from_raw')),
            'g_from_raw_2': _norm_str(_gaia_val(c2, 'g_from_raw')),
            'non_single_star_1': _norm_str(_gaia_val(c1, 'non_single_star')),
            'non_single_star_2': _norm_str(_gaia_val(c2, 'non_single_star')),
            # Bits 0-2: unresolved binary (candidate inner pair); bit 3: the
            # source is in a DR4 resolved pair, usually with its WDS companion.
            'nss_inner_1': _nss_inner_value(c1),
            'nss_inner_2': _nss_inner_value(c2),
            'nss_resolved_bit_1': _nss_bits(_gaia_val(c1, 'non_single_star'), 0b1000),
            'nss_resolved_bit_2': _nss_bits(_gaia_val(c2, 'non_single_star'), 0b1000),
            'nss_solution_types_1': _norm_str(_gaia_val(c1, 'nss_solution_types')),
            'nss_solution_types_2': _norm_str(_gaia_val(c2, 'nss_solution_types')),
            'nss_period_days_1': _norm_str(_gaia_val(c1, 'nss_period_days')),
            'nss_period_days_2': _norm_str(_gaia_val(c2, 'nss_period_days')),
            'nss_n_pairs_1': _norm_str(_gaia_val(c1, 'nss_n_pairs')),
            'nss_n_pairs_2': _norm_str(_gaia_val(c2, 'nss_n_pairs')),
            'gaia_pair_class': gaia_pair_class,
            'gaia_pair_solution': gaia_pair_solution,
            
            'radial_velocity_origin_1': a1['radial_velocity_origin'],
            'radial_velocity_origin_2': a2['radial_velocity_origin'],
            'radial_velocity_1': _opt(rv1),
            'radial_velocity_2': _opt(rv2),
            'radial_velocity_error_1': _opt(erv1),
            'radial_velocity_error_2': _opt(erv2),
            'radial_velocity_single_1': _norm_str(_gaia_val(c1, 'radial_velocity')),
            'radial_velocity_single_2': _norm_str(_gaia_val(c2, 'radial_velocity')),
            'radial_velocity_error_single_1': _norm_str(_gaia_val(c1, 'radial_velocity_error')),
            'radial_velocity_error_single_2': _norm_str(_gaia_val(c2, 'radial_velocity_error')),
            'grvs_external_1': _norm_str(_gaia_val(c1, 'gs_external_apparent_grvs')),
            'grvs_external_2': _norm_str(_gaia_val(c2, 'gs_external_apparent_grvs')),
            'rv_chisq_pvalue_1': _norm_str(_gaia_val(c1, 'rv_chisq_pvalue')),
            'rv_chisq_pvalue_2': _norm_str(_gaia_val(c2, 'rv_chisq_pvalue')),
            'rv_renormalised_gof_1': _norm_str(_gaia_val(c1, 'rv_renormalised_gof')),
            'rv_renormalised_gof_2': _norm_str(_gaia_val(c2, 'rv_renormalised_gof')),
            'rv_nb_stat_transits_robust_1': _norm_str(_gaia_val(c1, 'rv_nb_stat_transits_robust')),
            'rv_nb_stat_transits_robust_2': _norm_str(_gaia_val(c2, 'rv_nb_stat_transits_robust')),
            # FLAME (ap_xp): mass with its 16th/84th percentiles, gravitational
            # redshift and quality flags.
            'mass_flame_1': _norm_str(_gaia_val(c1, 'mass_flame')),
            'mass_flame_2': _norm_str(_gaia_val(c2, 'mass_flame')),
            'mass_flame_lower_1': _norm_str(_gaia_val(c1, 'mass_flame_lower')),
            'mass_flame_lower_2': _norm_str(_gaia_val(c2, 'mass_flame_lower')),
            'mass_flame_upper_1': _norm_str(_gaia_val(c1, 'mass_flame_upper')),
            'mass_flame_upper_2': _norm_str(_gaia_val(c2, 'mass_flame_upper')),
            'gravredshift_flame_1': _norm_str(_gaia_val(c1, 'gravredshift_flame')),
            'gravredshift_flame_2': _norm_str(_gaia_val(c2, 'gravredshift_flame')),
            'flags_flame_1': _flame_flags(_gaia_val(c1, 'flags_flame')),
            'flags_flame_2': _flame_flags(_gaia_val(c2, 'flags_flame')),
            'delta_rv': delta_rv,
            'e_delta_rv': e_delta_rv,
            'sigma_delta_rv': sigma_delta_rv,
            
            'visibility_periods_1': _norm_str(_gaia_val(c1, 'visibility_periods_used')),
            'visibility_periods_2': _norm_str(_gaia_val(c2, 'visibility_periods_used'))
        })
        if has_dr3_map:
            result['dr3_id_1'] = dr3_id_1 if has_match_1 else ''
            result['dr3_id_2'] = dr3_id_2 if has_match_2 else ''
            # 'probable' (dr3_neighbourhood.probable_match), 'position'
            # (closest DR3 source within 60 mas, magnitude not required) or ''.
            result['dr3_match_1'] = (_norm_str(_gaia_val(c1, 'dr3_match')) or '') if has_match_1 else ''
            result['dr3_match_2'] = (_norm_str(_gaia_val(c2, 'dr3_match')) or '') if has_match_2 else ''
        results.append(result)
    
    print("\nSummary:")
    print(f"  - Pairs processed from summary: {pairs_processed}")
    def count(key, value):
        return sum(1 for r in results if r[key] == value)

    print("  completeness_flag (effective)      [assigned only]")
    for flag in ('FULL', 'SAME_SOURCE', 'PARTIAL', 'NONE'):
        print(f"  - {flag:12s} {count('completeness_flag', flag):8d}"
              f"            [{count('completeness_flag_assigned', flag)}]")
    origins = {}
    for r in results:
        for k in (1, 2):
            o = r[f'source_origin_{k}'] or '(none)'
            origins[o] = origins.get(o, 0) + 1
    print("  Endpoint source origins:")
    for o, n in sorted(origins.items(), key=lambda x: -x[1]):
        print(f"  - {o:22s} {n}")
    print("  geom_flag (FULL pairs):")
    for flag in ('consistent', 'flipped', 'inconsistent', 'untestable'):
        print(f"  - {flag:12s} {count('geom_flag', flag)}")
    
    result_df = pd.DataFrame(results)
    
    # Enforce correct types
    text_cols = [
        'wds_id', 'discoverer', 'components', 'spectral_type', 'dm_number', 
        'notes', 'coord_precise', 'completeness_flag', 'binary_type', 'comp1_letter', 'comp2_letter',
        'assignment_status_1', 'assignment_status_2',
        'gaia_id_1', 'gaia_id_2', 'best_gaia_id_1', 'best_gaia_id_2', 'dr3_id_1', 'dr3_id_2', 'dr3_match_1', 'dr3_match_2',
        'best_bayes_model_1', 'best_bayes_model_2', 'bayes_model_1', 'bayes_model_2',
        'wds_ra_1', 'wds_dec_1', 'wds_ra_2', 'wds_dec_2', 'in_elbadry_2021', 'in_lindegren_2026',
        'completeness_flag_assigned', 'source_origin_1', 'source_origin_2',
        'assigned_gaia_id_1', 'assigned_gaia_id_2', 'id_uncertain', 'wds_mag_nonV',
        'geom_flag', 'geom_common_pm_assumed', 'unreliable_astrometry_1', 'unreliable_astrometry_2',
        'in_gaia_source_1', 'in_gaia_source_2', 'g_from_raw_1', 'g_from_raw_2',
        'nss_inner_1', 'nss_inner_2', 'nss_resolved_bit_1', 'nss_resolved_bit_2',
        'gaia_pair_class', 'gaia_pair_solution', 'nss_solution_types_1', 'nss_solution_types_2',
        'pair_class', 'physical_source', 'optical_test', 'physical_conflict', 'physical_conflict_cause',
        'astrometry_origin_1', 'astrometry_origin_2', 'radial_velocity_origin_1', 'radial_velocity_origin_2',
        'astrometry_recovered_1', 'astrometry_recovered_2',
        'flags_flame_1', 'flags_flame_2', 'pair_mass_source', 'velocity_test_rv',
    ]
    
    for col in result_df.columns:
        if col not in text_cols:
            result_df[col] = pd.to_numeric(result_df[col], errors='coerce')

    # Check of the DR4 known issue (gaia_source without parallax for some NSS
    # solutions): after crossmatch.py's recovery, no FULL endpoint should have
    # an NSS astrometry_origin and no adopted parallax.
    full_m = result_df['completeness_flag'].astype(str) == 'FULL'
    for k in (1, 2):
        nss_k = result_df[f'astrometry_origin_{k}'].isin(NSS_ASTRO_ORIGINS) & full_m
        if nss_k.any():
            print(f"  component {k} of FULL pairs with NSS astrometry: {int(nss_k.sum())}; recovered from the NSS "
                  f"tables {int((nss_k & (result_df[f'astrometry_recovered_{k}'] == 'True')).sum())}; "
                  f"without parallax {int((nss_k & result_df[f'parallax_{k}'].isna()).sum())}; "
                  f"with parallax but no bias correction "
                  f"{int((nss_k & result_df[f'parallax_{k}'].notna() & result_df[f'parallax_bias_{k}'].isna()).sum())}")

    # Final classification of FULL pairs.
    cls = classify_pairs(result_df)
    for col in CLASSIFICATION_COLUMNS:
        result_df[col] = cls[col]
    print("  pair_class (FULL pairs):")
    for c in ('physical', 'optical', 'undetermined'):
        print(f"  - {c:12s} {int((cls['pair_class'] == c).sum())}")
    print("  physical_source:")
    for name, n in cls.loc[cls['physical_source'] != '', 'physical_source'].value_counts().items():
        print(f"  - {name:<32} {n}")
    print(f"  physical pairs rejected by the optical test (undetermined): "
          f"{int((cls['physical_conflict'] == 'True').sum())}")
    print(f"  velocity test with radial velocities (both / one): {int((cls['velocity_test_rv'] == 'both').sum())} / "
          f"{int((cls['velocity_test_rv'] == 'one').sum())}; "
          f"escape velocity from FLAME masses: {int((cls['pair_mass_source'] == 'flame').sum())}")

    # Save CSV
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False, float_format='%.15g')
    print(f"\nSaved CSV: {output_path}")

    # Save Excel. Text columns (Gaia IDs among them) are written as strings by
    # pandas, so no per-cell formatting is needed; widths come from the header
    # and the first rows. (Formatting every cell took tens of minutes.)
    if WRITE_EXCEL:
        excel_path = str(output_path).replace('.csv', '.xlsx')
        try:
            with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                result_df.to_excel(writer, index=False, sheet_name='WDS_Gaia')
                worksheet = writer.sheets['WDS_Gaia']
                head = result_df.head(1000)
                for col_idx, col_name in enumerate(result_df.columns, start=1):
                    col_letter = worksheet.cell(row=1, column=col_idx).column_letter
                    if col_name in text_cols:
                        worksheet.column_dimensions[col_letter].number_format = '@'
                    width = max([len(str(col_name))] + [len(str(v)) for v in head[col_name].tolist()])
                    worksheet.column_dimensions[col_letter].width = min(width + 2, 50)
            print(f"Saved Excel: {excel_path}")
        except Exception as e:
            print(f"Excel export failed (CSV is safe). Error: {e}")

    return result_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Combines WDS pairs with globally assigned Gaia counterparts, retains all parsed WDS Summary columns, and adds pair/component diagnostics.')
    parser.add_argument('--summary', default=summary_file, help='Path to WDS summary file.')
    parser.add_argument('--crossmatch', default=crossmatch_file, help='Path to Bayesian crossmatch CSV.')
    parser.add_argument('--output', default=output_file, help='Path to output CSV.')
    parser.add_argument('--elbadry', default=elbadry_file, help='Path to El-Badry FITS file.')
    parser.add_argument('--skip-elbadry', action='store_true', help='Skip El-Badry chance alignment catalog.')
    parser.add_argument('--lindegren', default=lindegren_file,
                        help='Path to Lindegren et al. (2026) Table 8 (bin.dat); DR4 only.')
    args = parser.parse_args()

    elbadry_path = None if args.skip_elbadry else args.elbadry
    generate_summary_with_gaia(args.summary, args.crossmatch, args.output, elbadry_path, args.lindegren)