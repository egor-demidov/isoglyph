from chat_gpt_code import theoretical_isotopic_pattern, match_pattern_to_spectrum, find_fragment_as_subformula
import numpy as np


reference = theoretical_isotopic_pattern('HgCl')

# Read the data from file
experimental_data = np.loadtxt('NTP2908-6-2 max580 (HgClI2&HgI3) 350.csv', delimiter=',', skiprows=1)

experimental = (
    experimental_data[:, 0],
    experimental_data[:, 1]
)

result = find_fragment_as_subformula(reference[0], reference[1], experimental[0], experimental[1])

print("Fraction theoretical intensity matched:", result['frac_intensity_matched'])
print("Correlation:", result['corr'])
print("Matched peaks (theo_m/z, theo_rel_int, obs_m/z, obs_int):")
for tm, ti, om, oi in result['matches']:
    print(
        f" {tm:.6f}  {ti:.4f}  ->  {('%.6f' % om) if om is not None else '---'}  {('%.4f' % oi) if oi is not None else '---'}")

# Show a simple decision: if score > 0.2 and at least one theoretical peak matched, call it a hit
hit = (result['score'] > 0.2 and result['n_matched'] > 0)
print("\nDetected match?", hit)
