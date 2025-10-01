#!/usr/bin/env python3
"""
match_fragments.py

Standalone script to match molecular fragments (e.g., HgCl) in a high-resolution mass spectrum CSV file.
It supports matching the fragment itself and variants formed by adding additional atoms (e.g., Iodine).
Produces a CSV of matches and prints a short report.

Usage examples:
    python match_fragments.py --input spectrum.csv --formula HgCl --extra I --max-extra 3 --ppm 10
"""

import argparse
import pandas as pd
import re
import itertools

# Monoisotopic masses (expandable)
MONO_MASSES = {
    'H': 1.00782503223,
    'C': 12.0,
    'N': 14.00307400443,
    'O': 15.99491461957,
    'S': 31.9720711744,
    'Cl': 34.968852682,
    'Br': 78.9183376,
    'I': 126.904473,
    'Hg': 201.970643,
    'Na': 22.9897692820,
    'K': 38.9637064864,
    'P': 30.97376199842,
    'Si': 27.97692653465,
}

def parse_formula(formula):
    pattern = r'([A-Z][a-z]?)(\d*)'
    matches = re.findall(pattern, formula)
    if not matches:
        raise ValueError(f"Unable to parse formula: {formula}")
    comp = {}
    for elem, count in matches:
        if elem not in MONO_MASSES:
            raise ValueError(f"Element '{elem}' not in mass table. Add it to MONO_MASSES.")
        comp[elem] = comp.get(elem, 0) + (int(count) if count else 1)
    return comp

def formula_mass(comp):
    mass = 0.0
    for el, n in comp.items():
        if el not in MONO_MASSES:
            raise ValueError(f"Element '{el}' not found in mass table.")
        mass += MONO_MASSES[el] * n
    return mass

def read_spectrum(path):
    df = pd.read_csv(path)
    cols = [c.lower() for c in df.columns]
    mz_col = None
    int_col = None
    for c in df.columns:
        if c.lower() in ('mz','m/z','mass','mass_to_charge'):
            mz_col = c
        if c.lower() in ('intensity','abundance','counts','count'):
            int_col = c
    if mz_col is None:
        numeric = df.select_dtypes('number').columns.tolist()
        if len(numeric) >= 1:
            mz_col = numeric[0]
        else:
            raise ValueError('Could not find m/z column in CSV. Please supply a CSV with m/z and intensity.')
    if int_col is None:
        numeric = df.select_dtypes('number').columns.tolist()
        if len(numeric) >= 2:
            int_col = numeric[1]
        else:
            df['intensity'] = 1.0
            int_col = 'intensity'
    spec = df[[mz_col, int_col]].copy()
    spec.columns = ['mz', 'intensity']
    spec = spec.dropna().sort_values('mz').reset_index(drop=True)
    return spec

def find_nearest_peak(spec_mz, mz):
    import bisect
    i = bisect.bisect_left(spec_mz, mz)
    if i == 0:
        return 0
    if i >= len(spec_mz):
        return len(spec_mz) - 1
    before = spec_mz[i-1]
    after = spec_mz[i]
    if abs(before - mz) <= abs(after - mz):
        return i-1
    else:
        return i

def match_variants(spec, target_formula, extra_elements, max_extra_counts, ppm_tol=10.0, da_tol=None, restrict_single_extra=True):
    base_comp = parse_formula(target_formula)
    base_mass = formula_mass(base_comp)
    spec_mz = spec['mz'].values
    results = []

    extras = []
    if not extra_elements:
        extras = [ {} ]
    else:
        if restrict_single_extra:
            extras.append({})
            for el in extra_elements:
                maxc = max_extra_counts.get(el, 0)
                for n in range(1, maxc+1):
                    extras.append({el: n})
        else:
            el_list = extra_elements
            ranges = [ range(0, max_extra_counts.get(el,0)+1) for el in el_list ]
            for counts in itertools.product(*ranges):
                comp = {el: c for el, c in zip(el_list, counts) if c>0}
                extras.append(comp)

    for extra_comp in extras:
        variant_comp = base_comp.copy()
        for el, c in extra_comp.items():
            variant_comp[el] = variant_comp.get(el,0) + c
        variant_mass = formula_mass(variant_comp)
        idx = find_nearest_peak(spec_mz, variant_mass)
        meas_mz = float(spec_mz[idx])
        ppm = abs((meas_mz - variant_mass) / variant_mass) * 1e6
        da = abs(meas_mz - variant_mass)
        ok = (ppm <= ppm_tol) or (da_tol is not None and da <= da_tol)
        results.append({
            'variant_formula': ''.join(f"{el}{variant_comp[el] if variant_comp[el]>1 else ''}"
                                       for el in sorted(variant_comp.keys(), key=lambda x: (x not in base_comp, x))),
            'variant_mass': variant_mass,
            'matched_mz': meas_mz,
            'intensity': float(spec.loc[idx, 'intensity']),
            'ppm_error': ppm,
            'da_error': da,
            'match_index': int(idx),
            'extra_comp': extra_comp,
            'is_match': ok
        })
    return pd.DataFrame(results).sort_values('ppm_error')

def main():
    parser = argparse.ArgumentParser(description='Match fragment formulas in a high-res mass spec CSV.')
    parser.add_argument('--input', '-i', required=True, help='CSV file (m/z, intensity)')
    parser.add_argument('--formula', '-f', required=True, help='Target fragment formula e.g., HgCl')
    parser.add_argument('--extra', '-e', nargs='*', default=['I'], help='Extra elements allowed to attach (default: I)')
    parser.add_argument('--max-extra', '-m', type=int, default=3, help='Max count per extra element (default: 3)')
    parser.add_argument('--ppm', type=float, default=10.0, help='ppm tolerance (default: 10)')
    parser.add_argument('--da', type=float, default=None, help='Absolute Da tolerance (optional)')
    parser.add_argument('--restrict-single-extra', action='store_true', help='Only add one type of extra element at a time (controls combinatorics)')
    parser.add_argument('--out', '-o', default=None, help='Output CSV path for matches (default: matches_{formula}.csv)')
    args = parser.parse_args()

    spec = read_spectrum(args.input)
    max_counts = {el: args.max_extra for el in args.extra}

    matches = match_variants(spec, args.formula, args.extra, max_counts, ppm_tol=args.ppm, da_tol=args.da, restrict_single_extra=args.restrict_single_extra)
    out_path = args.out if args.out else f"matches_{args.formula}_matches.csv"
    matches.to_csv(out_path, index=False)
    print(f"Read {len(spec)} peaks from {args.input}")
    print(f"Wrote {len(matches)} candidate variants to {out_path}")
    print(matches.to_string(index=False))

if __name__ == '__main__':
    main()
