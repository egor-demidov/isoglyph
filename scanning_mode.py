import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matchms import Spectrum
from matchms.filtering import select_by_relative_intensity
from matchms.filtering import normalize_intensities
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs
from scipy.optimize import minimize
from matchms.similarity import CosineGreedy
import IsoSpecPy
from pathlib import Path
import numpy as np

# Mass tolerance – Peaks will be considered a match when <= tolerance apart.
TOLERANCE = 0.02
# Minimum relative intensity (peaks below will be removed from the spectrum)
MIN_REL_INTENSITY = 0.0
# List of formulas of compounds that need to be matched
SKELETON_ELEMENT = 'Hg'
# Path to experimental spectrum
EXPERIMENTAL_SPECTRUM_PATH = Path('test_spectra/NTP2908-6-2 max580 (HgClI2&HgI3) 350.csv')
# Cosine score threshold
SCORE_THRESHOLD = 0.10


def get_theoretical_spectrum(formula: str, prob_to_cover: float = 0.9999) -> Spectrum | None:
    """Calculates a theoretical mass spectrum from a chemical formula

    Parameters
    ----------
    formula : str
        Chemical formula of the compound
    prob_to_cover : float
        Total cumulative area of the distribution

    Returns
    -------
    Spectrum or None
        Generated spectrum or None if an empty spectrum was generated
    """

    # Generate the spectrum
    sp = IsoSpecPy.IsoTotalProb(formula=formula, prob_to_cover=prob_to_cover)

    # Convert to numpy arrays from cffi buffers
    theoretical_masses = np.frombuffer(IsoSpecPy.isoFFI.ffi.buffer(sp.masses), dtype=np.float64)
    theoretical_probs = np.frombuffer(IsoSpecPy.isoFFI.ffi.buffer(sp.probs), dtype=np.float64)

    # Sort the spectrum by mass
    order = np.argsort(theoretical_masses)
    theoretical_masses = theoretical_masses[order]
    theoretical_probs = theoretical_probs[order]

    # Create a matchms Spectrum
    theoretical_spectrum = Spectrum(theoretical_masses, theoretical_probs, metadata={'id': formula, 'precursor_mz': 0.0})
    theoretical_spectrum = normalize_intensities(theoretical_spectrum)

    return theoretical_spectrum


def get_experimental_spectrum(path: Path) -> Spectrum | None:
    """Loads an experimental spectrum from a file

    Parameters
    ----------
    path : Path
        Path to the file to read
    bounds : list
        Optionally truncate the spectrum to a given mass range

    Returns
    -------
    Spectrum or None
        Loaded spectrum or None if an empty spectrum was loaded
    """

    # Read the data from file
    experimental_data = np.loadtxt(path, delimiter=',', skiprows=1)

    # Create a matchms Spectrum
    experimental_spectrum = Spectrum(experimental_data[:, 0], experimental_data[:, 1],
                                     metadata={'id': 'experimental', 'precursor_mz': 0.0})

    # Discard peaks below certain relative intensity and normalize
    experimental_spectrum = select_by_relative_intensity(experimental_spectrum, intensity_from=MIN_REL_INTENSITY, intensity_to=1.0)
    # experimental_spectrum = normalize_intensities(experimental_spectrum)

    return experimental_spectrum


def main():

    reference_spectrum = get_theoretical_spectrum(SKELETON_ELEMENT)
    experimental_spectrum = get_experimental_spectrum(EXPERIMENTAL_SPECTRUM_PATH)

    max_mass = experimental_spectrum.mz[-1] - reference_spectrum.mz[-1]
    min_mass = reference_spectrum.mz[0]

    shifts = np.arange(0.0, max_mass - min_mass, TOLERANCE)
    scores = np.zeros(shifts.shape)
    match_counts = np.zeros(shifts.shape)

    cosine = CosineGreedy(tolerance=TOLERANCE, mz_power=0.0, intensity_power=1.0)

    matched_spectra_counter = 0

    for i, shift in zip(range(len(shifts)), shifts):
        shifted_reference_spectrum = Spectrum(reference_spectrum.mz.copy() + shift, reference_spectrum.intensities.copy(), metadata=reference_spectrum.metadata)
        result = cosine.pair(experimental_spectrum, shifted_reference_spectrum)
        score, n_matches = result['score'], result['matches']

        if n_matches == len(reference_spectrum.mz):

            match_counts[i] = n_matches
            scores[i] = score

            # Create a plot (in case the score is passing)
            if score >= SCORE_THRESHOLD:

                matched_spectra_counter += 1
                matching_pairs_scores = collect_peak_pairs(shifted_reference_spectrum.peaks.to_numpy, experimental_spectrum.peaks.to_numpy,
                                                           tolerance=TOLERANCE)
                if matching_pairs_scores is None:
                    continue
                matching_pairs_scores = matching_pairs_scores[
                    np.argsort(matching_pairs_scores[:, 2], kind="mergesort")[::-1], :]

                ref_idx = []
                exp_idx = []
                for i in range(matching_pairs_scores.shape[0]):
                    if not matching_pairs_scores[i, 0] in ref_idx and not matching_pairs_scores[i, 1] in exp_idx:
                        ref_idx.append(matching_pairs_scores[i, 0])
                        exp_idx.append(matching_pairs_scores[i, 1])

                ref_idx = np.array(ref_idx, dtype=np.int64)
                exp_idx = np.array(exp_idx, dtype=np.int64)

                optfun = lambda x: np.sum(
                    (shifted_reference_spectrum.intensities[ref_idx] - x[0] * experimental_spectrum.intensities[exp_idx]) ** 2.0)

                experimental_gain = minimize(optfun, [1.0]).x[0]

                fig = plt.figure(figsize=(8, 6))

                gs = gridspec.GridSpec(2, 2, figure=fig)

                ax_hi = fig.add_subplot(gs[0, 0])
                ax_lo = fig.add_subplot(gs[1, 0])
                ax_right = fig.add_subplot(gs[:, 1])

                ax_right.set_aspect('equal')

                # not_in_ref_idx = np.array(list(set(range(ref.intensities.shape[0])) - set(ref_idx)))

                parity_plot_data = np.zeros((shifted_reference_spectrum.intensities.shape[0], 2))
                parity_plot_data[:, 0] = shifted_reference_spectrum.intensities
                parity_plot_data[ref_idx, 1] = experimental_gain * experimental_spectrum.intensities[exp_idx]

                parity_plot_order = np.argsort(parity_plot_data[:, 0])

                parity_plot_data[:, :] = parity_plot_data[parity_plot_order, :]

                ax_right.plot([0, 1], [0, 1], '--k')
                ax_right.plot(parity_plot_data[:, 0], parity_plot_data[:, 1], 'ok')
                ax_right.set_xlim((-0.05, 1.05))
                ax_right.set_ylim((-0.05, 1.05))
                ax_right.set_xlabel('Theoretical intensities')
                ax_right.set_ylabel('Matched experimental intensities')

                # fig, (ax_hi, ax_lo) = plt.subplots(2, 1, figsize=(6, 6), sharex=True)

                ax_hi.vlines(shifted_reference_spectrum.mz, [0], shifted_reference_spectrum.intensities, colors='blue')
                ax_hi.vlines(experimental_spectrum.mz[exp_idx], [0],
                             experimental_gain * experimental_spectrum.intensities[exp_idx],
                             colors='red', alpha=0.5, linewidth=3.0)

                ax_lo.vlines(shifted_reference_spectrum.mz, [0], shifted_reference_spectrum.intensities, colors='blue')
                ax_lo.vlines(experimental_spectrum.mz[min(exp_idx):max(exp_idx)], [0],
                             experimental_gain * experimental_spectrum.intensities[min(exp_idx):max(exp_idx)],
                             colors='red', alpha=0.5, linewidth=3.0)

                ax_lo.set_xlabel('m/z')
                ax_lo.set_ylabel('Intensity')
                ax_hi.set_ylabel('Intensity')

                fig.legend(['Theoretical', 'Experimental'])
                fig.suptitle(shifted_reference_spectrum.get('id'))

                plt.tight_layout()
                plt.savefig(f'matched_spectra_details/spec_{matched_spectra_counter:04d}.png')
                plt.close()


    passing_scores = scores >= SCORE_THRESHOLD

    plt.plot(shifts, scores)
    plt.plot(shifts[passing_scores], scores[passing_scores], 'or')
    plt.savefig('matched_spectra_locations.png', dpi=300)
    plt.show()

    # print(np.sum(reference_spectrum.intensities))


    # # Generate a theoretical spectrum for every compound that needs to be matched
    # theoretical_spectra = [
    #     get_theoretical_spectrum(formula) for formula in COMPOUNDS_TO_MATCH
    # ]
    #
    # lo_bound, hi_bound = float('inf'), 0.0
    # for spectrum in theoretical_spectra:
    #     if lo_bound > spectrum.mz[0]:
    #         lo_bound = spectrum.mz[0]
    #     if hi_bound < spectrum.mz[-1]:
    #         hi_bound = spectrum.mz[-1]
    #
    # experimental_spectrum = get_experimental_spectrum(
    #     EXPERIMENTAL_SPECTRUM_PATH,
    #     # bounds=(lo_bound, hi_bound)
    # )
    #
    # cosine = CosineGreedy(tolerance=TOLERANCE, mz_power=0.0, intensity_power=1.0)
    #
    # for ref in theoretical_spectra:
    #     result = cosine.pair(experimental_spectrum, ref)
    #     score, n_matches = result['score'], result['matches']
    #
    #     print(10*'-' + ' ' + ref.get('id') + ' ' + 10*'-')
    #
    #     print(f'  Cosine score: {score:.03f}')
    #     print(f'  Matched peaks: {n_matches} / {len(ref.mz)}')
    #
    #     matching_pairs_scores = collect_peak_pairs(ref.peaks.to_numpy, experimental_spectrum.peaks.to_numpy, tolerance=TOLERANCE)
    #     if matching_pairs_scores is None:
    #         continue
    #     matching_pairs_scores = matching_pairs_scores[np.argsort(matching_pairs_scores[:, 2], kind="mergesort")[::-1], :]
    #
    #     ref_idx = []
    #     exp_idx = []
    #     for i in range(matching_pairs_scores.shape[0]):
    #         if not matching_pairs_scores[i, 0] in ref_idx and not matching_pairs_scores[i, 1] in exp_idx:
    #             ref_idx.append(matching_pairs_scores[i, 0])
    #             exp_idx.append(matching_pairs_scores[i, 1])
    #
    #     ref_idx = np.array(ref_idx, dtype=np.int64)
    #     exp_idx = np.array(exp_idx, dtype=np.int64)
    #
    #     average_shift = np.mean(experimental_spectrum.mz[exp_idx] - ref.mz[ref_idx])
    #
    #     print(f'  Average shift: {average_shift}')
    #
    #     optfun = lambda x: np.sum((ref.intensities[ref_idx] - x[0] * experimental_spectrum.intensities[exp_idx]) ** 2.0)
    #
    #     experimental_gain = minimize(optfun, [1.0]).x[0]
    #
    #     fig = plt.figure(figsize=(8, 6))
    #
    #     gs = gridspec.GridSpec(2, 2, figure=fig)
    #
    #     ax_hi = fig.add_subplot(gs[0, 0])
    #     ax_lo = fig.add_subplot(gs[1, 0])
    #     ax_right = fig.add_subplot(gs[:, 1])
    #
    #     ax_right.set_aspect('equal')
    #
    #     # not_in_ref_idx = np.array(list(set(range(ref.intensities.shape[0])) - set(ref_idx)))
    #
    #     parity_plot_data = np.zeros((ref.intensities.shape[0], 2))
    #     parity_plot_data[:, 0] = ref.intensities
    #     parity_plot_data[ref_idx, 1] = experimental_gain * experimental_spectrum.intensities[exp_idx]
    #
    #     parity_plot_order = np.argsort(parity_plot_data[:, 0])
    #
    #     parity_plot_data[:, :] = parity_plot_data[parity_plot_order, :]
    #
    #     ax_right.plot([0, 1], [0, 1], '--k')
    #     ax_right.plot(parity_plot_data[:, 0], parity_plot_data[:, 1], 'ok')
    #     ax_right.set_xlim((-0.05, 1.05))
    #     ax_right.set_ylim((-0.05, 1.05))
    #     ax_right.set_xlabel('Theoretical intensities')
    #     ax_right.set_ylabel('Matched experimental intensities')
    #
    #     # fig, (ax_hi, ax_lo) = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    #
    #     ax_hi.vlines(ref.mz, [0], ref.intensities, colors='blue')
    #     ax_hi.vlines(experimental_spectrum.mz[exp_idx], [0],
    #                  experimental_gain * experimental_spectrum.intensities[exp_idx],
    #                  colors='red', alpha=0.5, linewidth=3.0)
    #
    #     ax_lo.vlines(ref.mz, [0], ref.intensities, colors='blue')
    #     ax_lo.vlines(experimental_spectrum.mz[min(exp_idx):max(exp_idx)], [0],
    #                  experimental_gain * experimental_spectrum.intensities[min(exp_idx):max(exp_idx)],
    #                  colors='red', alpha=0.5, linewidth=3.0)
    #
    #     ax_lo.set_xlabel('m/z')
    #     ax_lo.set_ylabel('Intensity')
    #     ax_hi.set_ylabel('Intensity')
    #
    #     fig.legend(['Theoretical', 'Experimental'])
    #     fig.suptitle(ref.get('id'))
    #
    #     plt.tight_layout()
    #     plt.show()


if __name__ == '__main__':
    main()
