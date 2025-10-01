# Python code to generate theoretical isotope patterns for molecular fragments (e.g., 'HgCl')
# and match them against a noisy high-resolution mass spectrum.
# The code includes:
# - a small isotope database for common elements (Hg, Cl, I, C, H, O, N, S, P)
# - a parser for simple molecular formulas (no parentheses, simple elements with optional counts)
# - generation of theoretical isotope clusters (masses and relative intensities)
# - matching routine that finds observed peaks within a ppm tolerance and scores matches
#
# Example at the end creates a noisy spectrum containing HgClI2 and searches for "HgCl".

import re
import numpy as np
from itertools import product
from collections import defaultdict

# Small isotope database: masses (u) and abundances (relative, not normalized)
ISOTOPES = {
    'H': [(1.00782503223, 0.999885), (2.01410177812, 0.000115)],
    'C': [(12.0, 0.9893), (13.00335483507, 0.0107)],
    'N': [(14.00307400443, 0.99632), (15.00010889888, 0.00368)],
    'O': [(15.99491461957, 0.99757), (16.99913175650, 0.00038), (17.99915961286, 0.00205)],
    'S': [(31.9720711744, 0.9499), (32.9714589098, 0.0075), (33.96786701, 0.0425)],
    'P': [(30.97376199842, 1.0)],
    'Cl': [(34.968852682, 0.7578), (36.965902602, 0.2422)],
    'I': [(126.904471999, 1.0)],
    # Mercury isotopes (approx masses and natural abundances)
    'Hg': [
        (195.965_8, 0.0015),
        (197.966_8, 0.0997),
        (198.968_3, 0.1687),
        (199.968_3, 0.2310),
        (200.970_3, 0.1318),
        (201.970_6, 0.2986),
        (203.973_5, 0.0687)
    ]
}

# parse formula like "HgCl", "HgClI2", "C6H6", "Fe2O3" etc.
_element_re = re.compile(r'([A-Z][a-z]?)(\d*)')

def parse_formula(formula):
    counts = defaultdict(int)
    for elem, num in _element_re.findall(formula):
        if elem not in ISOTOPES:
            raise ValueError(f"Element '{elem}' not supported in isotope DB. Add its isotopes.")
        counts[elem] += int(num) if num else 1
    return dict(counts)

def convolve_isotopes(elem, count):
    """Return list of (mass, rel_abundance) for an element repeated count times"""
    # Start with a single "zero" mass
    pattern = [(0.0, 1.0)]
    isotopes = ISOTOPES[elem]
    for _ in range(count):
        newpat = []
        for base_mass, base_ab in pattern:
            for iso_mass, iso_ab in isotopes:
                newpat.append((base_mass + iso_mass, base_ab * iso_ab))
        # combine nearly identical masses to avoid explosion
        pattern = _combine_close_peaks(newpat, tol_da=1e-6)  # 1e-6 Da combiner for numerical stability
    return pattern

def _combine_close_peaks(peaks, tol_da=1e-5):
    """Combine peaks with masses within tol_da into a single peak (sum intensities), return sorted by mass"""
    peaks_sorted = sorted(peaks, key=lambda x: x[0])
    combined = []
    for m, a in peaks_sorted:
        if not combined:
            combined.append([m, a])
            continue
        if abs(m - combined[-1][0]) <= tol_da:
            # weighted average mass
            w = a + combined[-1][1]
            combined[-1][0] = (combined[-1][0] * combined[-1][1] + m * a) / w
            combined[-1][1] = w
        else:
            combined.append([m, a])
    return [(m, a) for m, a in combined]

def theoretical_isotopic_pattern(formula, top_n=None, normalize=True):
    """Compute theoretical isotopic pattern for a molecular formula.
    Returns arrays: masses, intensities (relative; can be normalized to 1)
    top_n: optionally keep only top_n peaks by intensity (helps matching)
    """
    counts = parse_formula(formula)
    # Start with single empty pattern
    pattern = [(0.0, 1.0)]
    for elem, cnt in counts.items():
        # convolve elem cnt times
        elem_pat = convolve_isotopes(elem, cnt)
        newpat = []
        for m1, a1 in pattern:
            for m2, a2 in elem_pat:
                newpat.append((m1 + m2, a1 * a2))
        # combine small close peaks and keep going
        pattern = _combine_close_peaks(newpat, tol_da=1e-5)
    masses = np.array([m for m, a in pattern])
    intensities = np.array([a for m, a in pattern])
    if normalize and intensities.sum() > 0:
        intensities = intensities / intensities.sum()
    # optionally keep top N peaks
    if top_n is not None and top_n < len(intensities):
        idx = np.argsort(intensities)[-top_n:]
        idx = np.sort(idx)
        masses = masses[idx]
        intensities = intensities[idx]
        intensities = intensities / intensities.sum()
    return masses, intensities

def match_pattern_to_spectrum(theo_masses, theo_intens, obs_mz, obs_intensity, ppm=5.0, mz_tolerance_da=None):
    """Match theoretical peaks to observed spectrum.
    Returns a score and details of matched peaks.
    - ppm: allowed error in ppm
    - mz_tolerance_da: optional absolute Da tolerance (overrides ppm if provided)
    Scoring: combination of fraction of theoretical peak intensity matched and correlation of intensities.
    """
    obs_mz = np.asarray(obs_mz)
    obs_intensity = np.asarray(obs_intensity)
    matched = []
    for tm, ti in zip(theo_masses, theo_intens):
        if mz_tolerance_da is None:
            tol = tm * ppm * 1e-6
        else:
            tol = mz_tolerance_da
        # find observed peaks within tolerance
        diffs = np.abs(obs_mz - tm)
        idx = np.where(diffs <= tol)[0]
        if idx.size == 0:
            matched.append((tm, ti, None, None))  # no match
        else:
            # take the closest observed peak
            j = idx[np.argmin(diffs[idx])]
            matched.append((tm, ti, obs_mz[j], obs_intensity[j]))
    # compute match metrics
    matched_mask = np.array([1 if m[2] is not None else 0 for m in matched])
    frac_intensity_matched = sum([m[1] for m in matched if m[2] is not None]) / max(1e-12, np.sum(theo_intens))
    # intensity correlation (only for matched peaks)
    matched_theo_ints = np.array([m[1] for m in matched if m[2] is not None])
    matched_obs_ints = np.array([m[3] for m in matched if m[2] is not None])
    if matched_theo_ints.size >= 2 and np.std(matched_obs_ints) > 0 and np.std(matched_theo_ints) > 0:
        corr = np.corrcoef(matched_theo_ints, matched_obs_ints)[0,1]
    else:
        corr = 0.0 if matched_theo_ints.size > 0 else 0.0
    # final score: weighted sum
    score = 0.6 * frac_intensity_matched + 0.4 * max(0, corr)
    return {
        'matches': matched,
        'frac_intensity_matched': float(frac_intensity_matched),
        'corr': float(corr),
        'score': float(score),
        'n_theo': len(theo_masses),
        'n_matched': int(matched_mask.sum())
    }

# helper to find candidate peaks in spectrum near expected precursor mass ± window
def find_candidates(obs_mz, obs_intensity, precursor_mz, window_da=1.0):
    obs_mz = np.asarray(obs_mz)
    mask = np.abs(obs_mz - precursor_mz) <= window_da
    return obs_mz[mask], obs_intensity[mask]

# monoisotopic mass: choose the isotope with highest abundance for each element (approx)
def monoisotopic_mass(formula_counts):
    mass = 0.0
    for elem, cnt in formula_counts.items():
        # pick the isotope with maximum abundance (most likely monoisotopic in our simple approach)
        isotopes = ISOTOPES[elem]
        # choose the isotope with highest abundance (not strictly monoisotopic for elements with lighter isotope at 0 mass like C=12, but ok)
        iso = max(isotopes, key=lambda x: x[1])
        mass += iso[0] * cnt
    return mass

def formula_mass(formula):
    counts = parse_formula(formula)
    return monoisotopic_mass(counts)

def find_fragment_as_subformula(fragment, obs_mz, ppm=5.0, allowed_extra_elems=None, max_extra_atoms=3):
    """Try to find observed peaks that can be explained as fragment + extra atoms.
    allowed_extra_elems: list of element symbols to consider as additions (e.g., ['I','Cl'])
    max_extra_atoms: maximum total number of extra atoms to try (keeps combinatorics limited)
    Returns list of candidate matches with the extra composition and mass difference.
    """
    if allowed_extra_elems is None:
        allowed_extra_elems = ['I', 'Cl', 'H', 'C', 'O', 'N', 'S', 'P']
    frag_mass = formula_mass(fragment)
    obs_mz = np.asarray(obs_mz)
    candidates = []
    # precompute element monoisotopic masses to speed up
    elem_masses = {e: monoisotopic_mass({e:1}) for e in allowed_extra_elems}
    # generate combinations of extras up to max_extra_atoms (composition, not permutations)
    # We'll iterate total extra atom count from 0..max_extra_atoms and generate multiset combinations
    for n_extra in range(0, max_extra_atoms+1):
        # generate all multisets of size n_extra from allowed elements (with replacement)
        if n_extra == 0:
            extras = [()]  # empty composition
        else:
            extras = combinations_with_replacement(allowed_extra_elems, n_extra)
        for comp in extras:
            # compute extra mass
            extra_counts = defaultdict(int)
            for e in comp:
                extra_counts[e] += 1
            extra_mass = sum(elem_masses[e]*c for e, c in extra_counts.items())
            target_mass = frag_mass + extra_mass
            # tolerance
            tol = target_mass * ppm * 1e-6
            # find observed peaks within tol
            diffs = np.abs(obs_mz - target_mass)
            idx = np.where(diffs <= tol)[0]
            for i in idx:
                candidates.append({
                    'observed_mz': float(obs_mz[i]),
                    'target_mass': float(target_mass),
                    'ppm_error': float((obs_mz[i] - target_mass)/target_mass*1e6),
                    'extra_counts': dict(extra_counts),
                    'total_extra_atoms': n_extra
                })
    # sort candidates by absolute ppm error
    candidates = sorted(candidates, key=lambda x: abs(x['ppm_error']))
    return candidates

# Example usage: create a synthetic noisy spectrum that contains HgClI2 and try to match HgCl
if __name__ == "__main__":
    # build theoretical pattern for HgClI2 (source of peaks)
    true_formula = "HgClI2"
    true_masses, true_ints = theoretical_isotopic_pattern(true_formula, top_n=30)
    precursor_mz = np.sum([m * c for m, c in zip([], [])]) if False else None  # placeholder

    # create observed peaks by taking the theoretical peaks, shifting slightly (random ppm) and adding noise peaks
    rng = np.random.default_rng(12345)
    # convert to single-charged m/z (neutral mass ~ sum of isotopic masses) - here patterns are already masses
    obs_mz = []
    obs_intensity = []
    for m, inten in zip(true_masses, true_ints):
        # simulate measurement noise in ppm within ±3 ppm
        shift_ppm = rng.normal(0, 2.0)
        mz_obs = m * (1 + shift_ppm * 1e-6)
        # scale intensity and add some instrument variation
        intensity_obs = inten * rng.normal(1.0, 0.1)
        obs_mz.append(mz_obs)
        obs_intensity.append(max(0.0, intensity_obs))
    # add extra random noise peaks across the m/z range
    low = min(obs_mz) - 1.0
    high = max(obs_mz) + 1.0
    n_noise = 200
    noise_mz = rng.uniform(low, high, size=n_noise)
    noise_int = rng.exponential(scale=0.001, size=n_noise)
    obs_mz = np.concatenate([obs_mz, noise_mz])
    obs_intensity = np.concatenate([obs_intensity, noise_int])
    # normalize observed intensities so instrument scale doesn't matter
    obs_intensity = obs_intensity / np.max(obs_intensity)
    # Now try to match fragment "HgCl"
    target = "HgCl"
    theo_m, theo_i = theoretical_isotopic_pattern(target, top_n=10)
    result = match_pattern_to_spectrum(theo_m, theo_i, obs_mz, obs_intensity, ppm=10.0)
    # Print results
    print("Target:", target)
    print("Score:", result['score'])
    print("Fraction theoretical intensity matched:", result['frac_intensity_matched'])
    print("Correlation:", result['corr'])
    print("Matched peaks (theo_m/z, theo_rel_int, obs_m/z, obs_int):")
    for tm, ti, om, oi in result['matches']:
        print(f" {tm:.6f}  {ti:.4f}  ->  {('%.6f'%om) if om is not None else '---'}  {('%.4f'%oi) if oi is not None else '---'}")

    # Show a simple decision: if score > 0.2 and at least one theoretical peak matched, call it a hit
    hit = (result['score'] > 0.2 and result['n_matched'] > 0)
    print("\nDetected match?" , hit)
