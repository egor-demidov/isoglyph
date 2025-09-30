from matchms import Spectrum
from matchms.similarity import CosineGreedy
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs
import numpy as np

theoretical_spectrum = Spectrum(
    np.array([10, 20], dtype=np.float64),
    np.array([1.0, 2.0], dtype=np.float64)
)

experimental_spectrum = Spectrum(
    np.array([9, 10, 20, 21], dtype=np.float64),
    np.array([0.1, 1.0, 0.1, 2.0], dtype=np.float64)
)

tolerance = 1.5

cosine = CosineGreedy(tolerance=tolerance, mz_power=0.0, intensity_power=1.0)

result = cosine.pair(experimental_spectrum, theoretical_spectrum)

print(result)

matching_pairs_scores = collect_peak_pairs(theoretical_spectrum.peaks.to_numpy, experimental_spectrum.peaks.to_numpy, tolerance=tolerance)
matching_pairs_scores = matching_pairs_scores[np.argsort(matching_pairs_scores[:, 2], kind="mergesort")[::-1], :]

print(matching_pairs_scores)

ref_idx = []
exp_idx = []
for i in range(matching_pairs_scores.shape[0]):
    if not matching_pairs_scores[i, 0] in ref_idx and not matching_pairs_scores[i, 1] in exp_idx:
        ref_idx.append(int(matching_pairs_scores[i, 0]))
        exp_idx.append(int(matching_pairs_scores[i, 1]))

print(ref_idx, exp_idx)

a_vec = theoretical_spectrum.intensities[ref_idx]
b_vec = experimental_spectrum.intensities[exp_idx]
cosine_score = np.dot(a_vec, b_vec) / np.linalg.norm(a_vec) / np.linalg.norm(b_vec)

print(cosine_score)
