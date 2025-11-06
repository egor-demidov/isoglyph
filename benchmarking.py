from gui_processing_logic import get_theoretical_spectrum
import matplotlib.pyplot as plt
import numpy as np
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs, score_best_matches
from matchms import Spectrum


BENCHMARKING_COMPOUNDS = [
    'Hg', 'Sn', 'Xe', 'Mo', 'Gd',
    'HgBr', 'SnBr', 'XeBr', 'MoBr', 'GdBr',
    'HgCl', 'SnCl', 'XeCl', 'MoCl', 'GdCl',
    'HgBrCl', 'SnBrCl', 'XeBrCl', 'MoBrCl', 'GdBrCl',
]
RESOLUTIONS = [
    0.0,
    # 0.01, 0.05, 0.1
]
NS_RANGE = np.logspace(-5, -1, 80, base=10)
# NS_RANGE = np.linspace(0.0, 0.2, 40)
SEED = 54754

rng = np.random.default_rng(seed=SEED)


def generate_noisy_spectrum(masses, intensities, noise_to_signal=0.2, false_peak_prob=0.05, mass_range=None):
    """
    Generate a noisy 'experimental' mass spectrum from a theoretical one.

    Parameters
    ----------
    masses : array-like
        m/z values of the theoretical spectrum.
    intensities : array-like
        Normalized intensities (tallest peak = 1.0).
    noise_to_signal : float, optional
        Maximum amplitude of noise relative to the tallest peak (default 0.2).
        For example, 0.5 means noise can be up to 0.5 intensity.
    false_peak_prob : float, optional
        Probability of inserting a false (spurious) peak near each real peak (default 0.05).
    mass_range : tuple or None
        (min_mz, max_mz). If None, determined from input masses.

    Returns
    -------
    noisy_masses : np.ndarray
        m/z values of the noisy spectrum.
    noisy_intensities : np.ndarray
        Intensities with noise added and false peaks included.
    """
    masses = np.asarray(masses)
    intensities = np.asarray(intensities)

    # --- 1. Add random amplitude noise to existing peaks ---
    noise = rng.uniform(-noise_to_signal, noise_to_signal, size=intensities.shape)
    noisy_intensities = np.clip(intensities + noise, 0, None)

    # --- 2. Add random false peaks ---
    if mass_range is None:
        mass_range = (masses.min(), masses.max())

    n_false = int(len(masses) * false_peak_prob)
    false_masses = rng.uniform(mass_range[0], mass_range[1], n_false)
    false_intensities = rng.uniform(0, noise_to_signal, n_false)

    # --- 3. Combine true + false peaks and shuffle ---
    all_masses = np.concatenate([masses, false_masses])
    all_intensities = np.concatenate([noisy_intensities, false_intensities])
    sort_idx = np.argsort(all_masses)

    return Spectrum(all_masses[sort_idx], all_intensities[sort_idx], metadata={'precursor_mz': 0.0})

data = {k: {'x': [], 'y': []} for k in RESOLUTIONS}

for res in RESOLUTIONS:
    for ns in NS_RANGE:
        for compound in BENCHMARKING_COMPOUNDS:

            theoretical_spectrum = get_theoretical_spectrum(compound, min_rel_intensity=ns, min_peak_separation=res)
            experimental_spectrum = generate_noisy_spectrum(theoretical_spectrum.mz, theoretical_spectrum.intensities, noise_to_signal=ns, false_peak_prob=2.0)

            matching_pairs_scores = collect_peak_pairs(theoretical_spectrum.peaks.to_numpy,
                                                       experimental_spectrum.peaks.to_numpy,
                                                       tolerance=0.02)
            if matching_pairs_scores is None:
                cosine_score = 0.0
                match_count = 0
                experimental_gain = 0.0
                area_ratio = 0.0
                rsq = 0.0
            else:
                matching_pairs_scores = matching_pairs_scores[
                                        np.argsort(matching_pairs_scores[:, 2], kind="mergesort")[::-1],
                                        :]
                score, n_matches = score_best_matches(matching_pairs_scores,
                                                      theoretical_spectrum.peaks.to_numpy,
                                                      experimental_spectrum.peaks.to_numpy)

                match_count = n_matches

                ref_idx = []
                exp_idx = []
                for j in range(matching_pairs_scores.shape[0]):
                    if not matching_pairs_scores[j, 0] in ref_idx and not matching_pairs_scores[j, 1] in exp_idx:
                        ref_idx.append(matching_pairs_scores[j, 0])
                        exp_idx.append(matching_pairs_scores[j, 1])

                ref_idx = np.array(ref_idx, dtype=np.int64)
                exp_idx = np.array(exp_idx, dtype=np.int64)

                # Custom way to compute cosine score
                cosine_score = (np.dot(experimental_spectrum.intensities[exp_idx],
                                           theoretical_spectrum.intensities[ref_idx]) /
                                    np.linalg.norm(theoretical_spectrum.intensities[ref_idx]) /
                                    np.linalg.norm(experimental_spectrum.intensities[exp_idx]))

                gain = np.sum(experimental_spectrum.intensities[exp_idx] * theoretical_spectrum.intensities[
                    ref_idx]) / np.sum(experimental_spectrum.intensities[exp_idx] ** 2.0)

                experimental_gains = gain

                theoretical_matched_peak_area = np.sum(theoretical_spectrum.intensities[ref_idx])
                experimental_matched_peak_area = gain * np.sum(experimental_spectrum.intensities[exp_idx])

                area_ratio = experimental_matched_peak_area / theoretical_matched_peak_area

                parity_plot_data = np.zeros((theoretical_spectrum.intensities.shape[0], 2))
                parity_plot_data[:, 0] = theoretical_spectrum.intensities
                parity_plot_data[ref_idx, 1] = gain * experimental_spectrum.intensities[exp_idx]

                parity_plot_order = np.argsort(parity_plot_data[:, 0])

                parity_plot_data[:, :] = parity_plot_data[parity_plot_order, :]

                parity_plot_rsq = 1.0 - np.sum((parity_plot_data[:, 1] - parity_plot_data[:, 0]) ** 2.0) / np.sum(
                    (parity_plot_data[:, 1] - np.mean(parity_plot_data[:, 1])) ** 2.0)

                rsq = parity_plot_rsq

            weighted_score = cosine_score * area_ratio ** 3.0 * rsq * (
                        float(match_count) / float(len(theoretical_spectrum.mz))) ** 3.0

            data[res]['x'].append(ns)
            data[res]['y'].append(weighted_score)

            # print(compound, ns, weighted_score)

        # plt.vlines(experimental_spectrum.mz, [0.0], experimental_spectrum.intensities, colors='orange')
        # plt.vlines(theoretical_spectrum.mz, [0.0], theoretical_spectrum.intensities, colors='blue')
        # plt.title(compound)
        # plt.show()

plt.plot(data[RESOLUTIONS[0]]['x'], data[RESOLUTIONS[0]]['y'], 'o', markersize=4)
plt.xlabel('Noise-to-signal ratio')
plt.ylabel('Weighted score')
# plt.ylim((0.45, 1.05))
plt.xscale('log')
# plt.plot(data[RESOLUTIONS[3]]['x'], data[RESOLUTIONS[3]]['y'], 'o')
plt.show()

