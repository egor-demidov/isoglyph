import matplotlib.pyplot as plt
from matplotlib.pyplot import Figure
import numpy as np
from pathlib import Path
from abc import ABC, abstractmethod
from centroiding import centroid_spectrum_iterative
from gui_processing_logic import get_theoretical_spectrum
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs, score_best_matches
from matchms import Spectrum
from matplotlib.patches import Patch


class Plot:
    def __init__(self):
        self.fig, self.ax = plt.subplots(figsize=(4,3))
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.axis("off")

    def plot(self, *args, **kwargs):
        return self.ax.plot(*args, **kwargs)

    def vlines(self, *args, **kwargs):
        return self.ax.vlines(*args, **kwargs)

    def save(self, path: Path):
        self.fig.savefig(path, bbox_inches='tight', transparent=True)


class SquarePlot(Plot):
    def __init__(self):
        super().__init__()

        self.ax.set_aspect('equal')


class ProfileSpectrum(Plot):
    def __init__(self, spectrum_path: Path, plot_path: Path):
        super().__init__()

        experimental_data = np.loadtxt(spectrum_path, delimiter='\t', skiprows=0)

        self.mz = experimental_data[:, 0]
        self.signal = experimental_data[:, 1]

        self.plot(self.mz, self.signal, '-k')
        self.save(plot_path)

    def get_centroid_data(self):
        mz, signal = centroid_spectrum_iterative(self.mz, self.signal, 0.1, 15, 4, 0.5, 4.0)
        return mz, signal


class CentroidSpectrum(Plot):
    def __init__(self, spectrum_data, plot_path: Path):
        super().__init__()

        self.mz, self.signal = spectrum_data

        self.vlines(self.mz, [0], self.signal, colors='red', alpha=0.6, linewidth=3.0)
        self.save(plot_path)


class TheoreticalSpectrum(Plot):
    def __init__(self, formula: str, plot_path: Path):
        super().__init__()

        spectrum = get_theoretical_spectrum(formula, min_rel_intensity=0.01, min_peak_separation=0.1)

        self.mz = spectrum.mz
        self.signal = spectrum.intensities

        self.vlines(self.mz, [0], self.signal, colors='blue', alpha=1.0, linewidth=1.0)
        self.save(plot_path)


class CombinedSpectrum(Plot):
    def __init__(self, plot_offset: float, centroid: CentroidSpectrum, theoretical: TheoreticalSpectrum, plot_path: Path):
        super().__init__()

        self.mz_exp = centroid.mz
        self.signal_exp = centroid.signal

        self.mz_ref = theoretical.mz
        self.signal_ref = theoretical.signal

        # Re-scale
        factor = np.max(self.signal_exp) / np.max(self.signal_ref) * 1/2
        self.signal_ref *= factor

        self.vlines(self.mz_exp - plot_offset, [0], self.signal_exp, colors='red', alpha=0.6, linewidth=3.0)
        self.vlines(self.mz_ref, [0], self.signal_ref, colors='blue', alpha=1.0, linewidth=1.0)
        self.save(plot_path)


class MatchedSpectrum(Plot):
    def __init__(self, combined_spectrum: CombinedSpectrum, plot_path: Path):
        super().__init__()

        mms_theoretical_spec = Spectrum(mz=combined_spectrum.mz_ref, intensities=combined_spectrum.signal_ref, metadata={'id': 'experimental', 'precursor_mz': 0.0})
        mms_experimental_spec = Spectrum(mz=combined_spectrum.mz_exp, intensities=combined_spectrum.signal_exp, metadata={'id': 'experimental', 'precursor_mz': 0.0})

        matching_pairs_scores = collect_peak_pairs(mms_theoretical_spec.peaks.to_numpy,
                                                   mms_experimental_spec.peaks.to_numpy,
                                                   tolerance=0.1)

        if matching_pairs_scores is None:
            return
        matching_pairs_scores = matching_pairs_scores[np.argsort(matching_pairs_scores[:, 2], kind="mergesort")[::-1],
                                :]

        ref_idx = []
        exp_idx = []
        for i in range(matching_pairs_scores.shape[0]):
            if not matching_pairs_scores[i, 0] in ref_idx and not matching_pairs_scores[i, 1] in exp_idx:
                ref_idx.append(matching_pairs_scores[i, 0])
                exp_idx.append(matching_pairs_scores[i, 1])

        ref_idx = np.array(sorted(ref_idx), dtype=np.int64)
        exp_idx = np.array(sorted(exp_idx), dtype=np.int64)

        # Minimum index for ax_lo
        min_exp_idx_lo_plot = np.searchsorted(combined_spectrum.mz_exp, combined_spectrum.mz_ref[0],
                                              side="left")
        if min(exp_idx) < min_exp_idx_lo_plot:
            min_exp_idx_lo_plot = min(exp_idx)

        # Maximum index for ax_lo
        max_exp_idx_lo_plot = np.searchsorted(combined_spectrum.mz_exp, combined_spectrum.mz_ref[-1],
                                              side="right")
        if max(exp_idx) > max_exp_idx_lo_plot:
            max_exp_idx_lo_plot = max(exp_idx)

        self.gain = np.sum(
            combined_spectrum.signal_exp[exp_idx] * combined_spectrum.signal_ref[
                ref_idx]) / np.sum(combined_spectrum.signal_exp[exp_idx] ** 2.0)

        self.parity_plot_data = np.zeros((combined_spectrum.signal_ref.shape[0], 2))
        self.parity_plot_data[:, 0] = combined_spectrum.signal_ref
        self.parity_plot_data[ref_idx, 1] = self.gain * combined_spectrum.signal_exp[exp_idx]

        parity_plot_order = np.argsort(self.parity_plot_data[:, 0])

        self.parity_plot_data[:, :] = self.parity_plot_data[parity_plot_order, :]

        self.max_value = np.max(self.parity_plot_data.flatten())
        if self.max_value < 1.0:
            self.max_value = 1.0

        self.mz_exp = combined_spectrum.mz_exp[exp_idx]
        self.signal_exp = combined_spectrum.signal_exp[exp_idx]

        self.mz_ref = combined_spectrum.mz_ref[ref_idx]
        self.signal_ref = combined_spectrum.signal_ref[ref_idx]

        self.vlines(self.mz_exp, [0], self.signal_exp * self.gain, colors='red', alpha=0.6, linewidth=3.0)
        self.vlines(self.mz_ref, [0], self.signal_ref, colors='blue', alpha=1.0, linewidth=1.0)

        self.save(plot_path)


class ParityPlot(SquarePlot):
    def __init__(self, matched_spectrum: MatchedSpectrum, plot_path: Path):
        super().__init__()

        self.plot([0, matched_spectrum.max_value], [0, matched_spectrum.max_value], '--k')
        self.plot(matched_spectrum.parity_plot_data[:, 0], matched_spectrum.parity_plot_data[:, 1], 'ok')

        print(matched_spectrum.parity_plot_data)

        self.ax.axis("on")
        self.ax.set_xlabel('Theoretical', fontsize=16)
        self.ax.set_ylabel('Experimental', fontsize=16)

        self.ax.spines["top"].set_visible(False)
        self.ax.spines["right"].set_visible(False)

        self.save(plot_path)


class MixtureSpectrum(Plot):
    def __init__(self, peaks_a, peaks_b, frac_a: float, matched_spectrum: MatchedSpectrum, plot_path: Path):
        super().__init__()

        self.mz_ref_a = matched_spectrum.mz_ref[peaks_a]
        self.signal_ref_a = [matched_spectrum.signal_ref[i] * frac_a if i in peaks_b else matched_spectrum.signal_ref[i]
                             for i in peaks_a]

        self.mz_ref_b = matched_spectrum.mz_ref[peaks_b]
        self.signal_ref_b = np.array([matched_spectrum.signal_ref[i] * (1.0-frac_a) if i in peaks_a else matched_spectrum.signal_ref[i]
                             for i in peaks_b])

        self.signal_ref_b_baseline = np.array([
            matched_spectrum.signal_ref[i] * frac_a if i in peaks_a else 0.0
            for i in peaks_b])

        self.vlines(matched_spectrum.mz_exp, [0], matched_spectrum.signal_exp * matched_spectrum.gain, colors='red', alpha=0.6, linewidth=3.0)
        self.vlines(self.mz_ref_a, [0], self.signal_ref_a, colors='blue', alpha=1.0, linewidth=1.0)
        self.vlines(self.mz_ref_b, self.signal_ref_b_baseline, self.signal_ref_b_baseline+self.signal_ref_b, colors='cyan', alpha=1.0, linewidth=1.0)

        legend_handles = [
            Patch(facecolor="blue", edgecolor="none", label="Compound A"),
            Patch(facecolor="cyan", edgecolor="none", label="Compound B"),
        ]

        self.ax.legend(
            handles=legend_handles,
            loc="upper right",
            frameon=False,
        )

        self.save(plot_path)



# Plot the profile spectrum pipeline
prefix = Path('data_for_paper/profile_single_component')
profile = ProfileSpectrum(prefix / 'profile_HgCl2F.tsv', prefix / 'profile.pdf')
centroid = CentroidSpectrum(profile.get_centroid_data(), prefix / 'centroid.pdf')
theoretical = TheoreticalSpectrum('HgCl2F', prefix / 'theoretical.pdf')
combined = CombinedSpectrum(1.5, centroid, theoretical, prefix / 'combined.pdf')
matched = MatchedSpectrum(combined, prefix / 'matched.pdf')
parity = ParityPlot(matched, prefix / 'parity.pdf')
mixture = MixtureSpectrum(np.array([0, 1, 2, 5], dtype=np.int64), np.array([0, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64), 0.6, matched, prefix / 'mixture.pdf')

