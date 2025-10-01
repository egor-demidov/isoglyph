import pandas as pd
import numpy as np
from pyteomics import mass
from scipy.spatial.distance import cosine

# -----------------------------
# Parameters
# -----------------------------
ppm_tolerance = 20   # mass tolerance for peak matching
similarity_threshold = 0.8  # cosine similarity cutoff
max_iodines = 3      # maximum number of I atoms to add

# -----------------------------
# Load experimental spectrum
# -----------------------------
def load_spectrum(filename):
    df = pd.read_csv(filename)
    masses = df['Mass'].values
    intensities = df['Signal'].values
    return masses, intensities

# -----------------------------
# Generate isotopic distribution
# -----------------------------
def theoretical_isotopic_pattern(formula, charge=0, min_abundance=1e-3):
    """
    Returns (masses, intensities) for isotopic distribution of given formula.
    Intensities are normalized to 1.
    """
    isotopes = mass.isotopologues(formula, charge=charge, relative_abundance=True)
    masses = []
    intensities = []
    for iso in isotopes:
        i = mass.isotopic_composition_abundance(iso)
        m = mass.calculate_mass(iso)
        if i >= min_abundance:
            masses.append(m)
            intensities.append(i)
    intensities = np.array(intensities)
    intensities = intensities / intensities.max()
    return np.array(masses), intensities

# -----------------------------
# Extract experimental window
# -----------------------------
def extract_window(masses, intensities, center_mass, window=5.0):
    mask = (masses >= center_mass - window) & (masses <= center_mass + window)
    return masses[mask], intensities[mask]

# -----------------------------
# Match isotopic distributions
# -----------------------------
def cosine_similarity(theo_masses, theo_ints, exp_masses, exp_ints, ppm_tol=20):
    matched_theo = []
    matched_exp = []
    for m_theo, i_theo in zip(theo_masses, theo_ints):
        tol = m_theo * ppm_tol * 1e-6
        diffs = np.abs(exp_masses - m_theo)
        if diffs.size == 0:
            continue
        idx = np.argmin(diffs)
        if diffs[idx] <= tol:
            matched_theo.append(i_theo)
            matched_exp.append(exp_ints[idx] / exp_ints.max() if exp_ints.max() > 0 else 0)
        else:
            matched_theo.append(i_theo)
            matched_exp.append(0.0)
    if np.all(np.array(matched_exp) == 0):
        return 0.0
    return 1 - cosine(matched_theo, matched_exp)  # cosine similarity

# -----------------------------
# Generate formula variants
# -----------------------------
def generate_variants(base_formula, max_iodine=3):
    variants = []
    for i in range(max_iodine + 1):
        formula = base_formula.copy()
        formula['I'] = i   # overwrite instead of +=
        variants.append(formula.copy())
    return variants


# -----------------------------
# Run matching
# -----------------------------
def run_matching(filename, base_formula):
    masses, intensities = load_spectrum(filename)
    variants = generate_variants(base_formula, max_iodine=max_iodines)

    results = []
    for var in variants:
        formula_str = ''.join([f"{el}{n if n > 1 else ''}" for el, n in var.items()])
        theo_masses, theo_ints = theoretical_isotopic_pattern(var)

        if len(theo_masses) == 0:
            continue

        # Take window around monoisotopic peak
        center = theo_masses[0]
        exp_m, exp_i = extract_window(masses, intensities, center, window=5.0)

        if len(exp_m) == 0:
            continue

        score = cosine_similarity(theo_masses, theo_ints, exp_m, exp_i, ppm_tol=ppm_tolerance)

        results.append((formula_str, score))

    return results

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    spectrum_file = "NTP2908-6-2 max580 (HgClI2&HgI3) 350.csv"

    # Base fragment: HgCl
    base_formula = {"Hg": 1, "Cl": 1}

    matches = run_matching(spectrum_file, base_formula)

    print("Fragment matches based on isotopic pattern similarity:")
    for formula, score in matches:
        print(f"{formula:<10}  Cosine similarity = {score:.3f}")
        if score >= similarity_threshold:
            print("   -> MATCH ✅")
