import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
from algorithms import align_with_tolerance
from solver import optimize_mixture_fraction
from matchms.Spectrum import Spectrum as ms_Spectrum
from enum import Enum


class Spectrum:
    def __init__(self, mz: npt.NDArray[np.floating], intensity: npt.NDArray[np.floating]):
        if len(mz) != len(intensity):
            raise ValueError(
                f'Shape mismatch: mz.shape={mz.shape}, intensity.shape={intensity.shape}'
            )

        self.mz = mz
        self.intensity = intensity

        assert np.all(mz[:-1] <= mz[1:])

    @classmethod
    def from_matchms_spectrum(cls, spectrum: ms_Spectrum, copy_buffers=False):
        if copy_buffers:
            return cls(spectrum.mz.copy(), spectrum.intensities.copy())
        return cls(spectrum.mz, spectrum.intensities)

    def to_matchms_spectrum(self, copy_buffers=False) -> ms_Spectrum:
        if copy_buffers:
            return ms_Spectrum(self.mz.copy(), self.intensity.copy(), metadata={'id': None, 'precursor_mz': 0.0})
        return ms_Spectrum(self.mz, self.intensity, metadata={'id': None, 'precursor_mz': 0.0})

    def normalize(self):
        self.intensity /= np.sum(self.intensity)

    def extend_mz(self, other_mz, mz_tolerance):
        self.mz, self.intensity = align_with_tolerance(self.mz, self.intensity, other_mz, mz_tolerance)

    def __str__(self):
        return f'n:\t{len(self.mz)}\nmz:\n\t{self.mz}\nintensity:\n\t{self.intensity}'

    def to_np_matrix(self):
        return np.vstack((self.mz.copy(), self.intensity.copy())).T


class PeakSource(Enum):
    A = 1
    B = 2
    BOTH = 3
    NA = 4


class MixedSpectrum(Spectrum):
    def __init__(self, mz: npt.NDArray[np.floating],
                 intensity: npt.NDArray[np.floating],
                 sources: list[tuple[PeakSource, list, list]]):
        super().__init__(mz, intensity)
        self.sources = sources

    def extend_mz(self, other_mz, mz_tolerance):
        raise AttributeError('extend_mz is not available in MixedSpectrum')


class Match:
    def __init__(self, theoretical_idx: npt.NDArray[np.integer],
                 experimental_idx: npt.NDArray[np.integer],
                 sources: list[tuple[PeakSource, list, list]]):
        if len(theoretical_idx) != len(experimental_idx):
            raise ValueError(
                f'Shape mismatch: theoretical_idx.shape={theoretical_idx.shape}, experimental_idx.shape={experimental_idx.shape}'
            )

        self.theoretical_idx = theoretical_idx
        self.experimental_idx = experimental_idx
        self.sources = sources

    def __str__(self):
        return f'n:\t{len(self.theoretical_idx)}\nreference:\n\t{self.theoretical_idx}\nexperimental:\n\t{self.experimental_idx}'


def align_compounds_to_mixed_spectrum(
        compound_a: Spectrum,
        compound_b: Spectrum,
        mixture: MixedSpectrum,
) -> tuple[Spectrum, Spectrum]:
    """Project the two pure compounds onto ``mixture`` by source indices."""
    if len(mixture.sources) != len(mixture.mz):
        raise ValueError(
            "MixedSpectrum must have one sources entry for every mixed peak."
        )

    dtype = np.result_type(compound_a.intensity.dtype,
                           compound_b.intensity.dtype,
                           np.float64)
    intensity_a = np.zeros(len(mixture.mz), dtype=dtype)
    intensity_b = np.zeros(len(mixture.mz), dtype=dtype)

    for mixed_idx, source in enumerate(mixture.sources):
        if len(source) != 2:
            raise ValueError(
                "Expected each MixedSpectrum.sources entry to be "
                "(compound_a_indices, compound_b_indices)."
            )

        source_a = np.asarray(source[0], dtype=np.int64)
        source_b = np.asarray(source[1], dtype=np.int64)

        if np.any(source_a < 0) or np.any(source_a >= len(compound_a.mz)):
            raise IndexError("Mixed spectrum contains an A index out of range.")
        if np.any(source_b < 0) or np.any(source_b >= len(compound_b.mz)):
            raise IndexError("Mixed spectrum contains a B index out of range.")

        intensity_a[mixed_idx] = np.sum(compound_a.intensity[source_a])
        intensity_b[mixed_idx] = np.sum(compound_b.intensity[source_b])

    return (
        Spectrum(mixture.mz.copy(), intensity_a),
        Spectrum(mixture.mz.copy(), intensity_b),
    )


def align_compounds_to_match(
        compound_a: Spectrum,
        compound_b: Spectrum,
        experimental: Spectrum,
        match: Match,
) -> tuple[Spectrum, Spectrum, Spectrum]:
    """Build A, B, and experimental spectra on one index-aligned grid.

    ``match.sources[k]`` contains the original compound-A and compound-B peak
    indices that contributed to mixed theoretical peak
    ``match.theoretical_idx[k]``. That mixed peak was matched to
    ``match.experimental_idx[k]``.

    The returned spectra are sorted by experimental index and therefore have
    identical m/z arrays and identical lengths. A missing contribution from a
    compound is represented by zero intensity, not by an inserted theoretical
    m/z value.
    """
    theoretical_idx = np.asarray(match.theoretical_idx, dtype=np.int64)
    experimental_idx = np.asarray(match.experimental_idx, dtype=np.int64)

    n_matches = len(experimental_idx)
    if len(theoretical_idx) != n_matches:
        raise ValueError(
            "Match theoretical_idx and experimental_idx must have equal length."
        )
    if len(match.sources) != n_matches:
        raise ValueError(
            "Match sources must have one entry for every matched peak: "
            f"len(sources)={len(match.sources)}, n_matches={n_matches}."
        )
    if n_matches == 0:
        raise ValueError("Cannot align an empty match.")
    if np.any(experimental_idx < 0) or np.any(experimental_idx >= len(experimental.mz)):
        raise IndexError("Match contains an experimental peak index out of range.")
    if len(np.unique(experimental_idx)) != n_matches:
        raise ValueError("Match contains duplicate experimental peak indices.")

    # Match entries are selected in score order, not necessarily m/z order.
    # Sort the complete mapping together so Spectrum's m/z array is ascending.
    order = np.argsort(experimental_idx, kind="stable")
    experimental_idx = experimental_idx[order]

    dtype = np.result_type(compound_a.intensity.dtype,
                           compound_b.intensity.dtype,
                           np.float64)
    intensity_a = np.zeros(n_matches, dtype=dtype)
    intensity_b = np.zeros(n_matches, dtype=dtype)

    for aligned_idx, match_idx in enumerate(order):
        source = match.sources[int(match_idx)]
        if len(source) != 2:
            raise ValueError(
                "Expected each Match.sources entry to be "
                "(compound_a_indices, compound_b_indices)."
            )

        source_a, source_b = source
        source_a = np.asarray(source_a, dtype=np.int64)
        source_b = np.asarray(source_b, dtype=np.int64)

        if np.any(source_a < 0) or np.any(source_a >= len(compound_a.mz)):
            raise IndexError("Match contains a compound-A peak index out of range.")
        if np.any(source_b < 0) or np.any(source_b >= len(compound_b.mz)):
            raise IndexError("Match contains a compound-B peak index out of range.")

        # More than one original peak can contribute when mix_spectra merged
        # nearby peaks from the same compound.
        intensity_a[aligned_idx] = np.sum(compound_a.intensity[source_a])
        intensity_b[aligned_idx] = np.sum(compound_b.intensity[source_b])

    aligned_mz = experimental.mz[experimental_idx].copy()
    aligned_experimental_intensity = experimental.intensity[experimental_idx].copy()

    return (
        Spectrum(aligned_mz.copy(), intensity_a),
        Spectrum(aligned_mz.copy(), intensity_b),
        Spectrum(aligned_mz, aligned_experimental_intensity),
    )


def solve_for_fraction(compound_a: Spectrum,
                       compound_b: Spectrum,
                       mixture: Spectrum,
                       xa_0: float = 0.5,
                       mz_tolerance: float = 0.05,
                       max_iter: int = 50):
    """Solve using spectra that already share the same aligned peak grid."""
    if not (len(compound_a.mz) == len(compound_b.mz) == len(mixture.mz)):
        raise ValueError(
            "Shape mismatch between aligned spectra: "
            f"A={len(compound_a.mz)}, B={len(compound_b.mz)}, "
            f"experimental={len(mixture.mz)}."
        )

    if len(mixture.mz) == 0:
        raise ValueError("Cannot solve for a fraction with no aligned peaks.")

    if not np.allclose(compound_a.mz, mixture.mz,
                       rtol=0.0, atol=mz_tolerance):
        raise ValueError("Compound A is not on the experimental m/z grid.")
    if not np.allclose(compound_b.mz, mixture.mz,
                       rtol=0.0, atol=mz_tolerance):
        raise ValueError("Compound B is not on the experimental m/z grid.")

    x_best, c_best, info = optimize_mixture_fraction(
        compound_a.intensity,
        compound_b.intensity,
        mixture.intensity,
        x0=xa_0,
        max_iter=max_iter,
    )

    return x_best, c_best, info


def mix_spectra(compound_a: Spectrum, compound_b: Spectrum, x_a: float, mz_tolerance: float):
    # Generate a mixture
    concat_mz = np.concatenate([compound_a.mz, compound_b.mz])
    concat_intensity = np.concatenate([compound_a.intensity * x_a, compound_b.intensity * (1.0 - x_a)])
    concat_sources = np.concatenate([
        np.array([(PeakSource.A, i) for i in range(len(compound_a.mz))]),
        np.array([(PeakSource.B, i) for i in range(len(compound_b.mz))])
    ])
    # Sort my mz
    mz_order = np.argsort(concat_mz)
    concat_mz = concat_mz[mz_order]
    concat_intensity = concat_intensity[mz_order]
    concat_sources = concat_sources[mz_order]
    # Merge overlapping peaks
    mix_mz = [concat_mz[0]]
    mix_intensity = [concat_intensity[0]]
    if concat_sources[0][0] == PeakSource.A:
        mix_sources = [([concat_sources[0][1]], [])]
    else:
        mix_sources = [([], [concat_sources[0][1]])]

    for i in range(1, len(concat_mz)):
        if abs(concat_mz[i] - concat_mz[i - 1]) < mz_tolerance:
            mix_mz[-1] = (concat_mz[i] + mix_mz[-1]) / 2.0
            mix_intensity[-1] += concat_intensity[i]
            if concat_sources[i][0] == PeakSource.A:
                mix_sources[-1][0].append(concat_sources[i][1])
            elif concat_sources[i][0] == PeakSource.B:
                mix_sources[-1][1].append(concat_sources[i][1])
        else:
            mix_mz.append(concat_mz[i])
            mix_intensity.append(concat_intensity[i])
            if concat_sources[i][0] == PeakSource.A:
                mix_sources.append(([concat_sources[i][1]], []))
            elif concat_sources[i][0] == PeakSource.B:
                mix_sources.append(([], [concat_sources[i][1]]))

    return MixedSpectrum(mz=np.array(mix_mz), intensity=np.array(mix_intensity), sources=mix_sources)


def shift_spectrum(in_spectrum: Spectrum, shift: float) -> Spectrum:
    out_spectrum = Spectrum(in_spectrum.mz.copy() + shift, in_spectrum.intensity.copy())
    return out_spectrum


def main():
    MZ_TOLERANCE = 0.1

    COMPOUND_A = Spectrum(
        mz=np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
        intensity=np.array([0.1, 0.2, 0.4, 0.3, 0.5])
    )

    COMPOUND_B = Spectrum(
        mz=np.array([2.0, 3.0, 4.0, 5.0, 6.0]),
        intensity=np.array([0.3, 0.1, 0.1, 0.4, 0.1])
    )

    X_A = 0.3  # mol fraction of A

    MIXTURE = mix_spectra(COMPOUND_A, COMPOUND_B, X_A, MZ_TOLERANCE)

    # Synthetic case where every mixed peak is matched to an experimental peak
    # at the same index. In the GUI, Match is produced by search_for_match().
    match = Match(
        theoretical_idx=np.arange(len(MIXTURE.mz), dtype=np.int64),
        experimental_idx=np.arange(len(MIXTURE.mz), dtype=np.int64),
        sources=MIXTURE.sources,
    )
    aligned_a, aligned_b, aligned_exp = align_compounds_to_match(
        COMPOUND_A, COMPOUND_B, MIXTURE, match
    )

    solve_for_fraction(aligned_a, aligned_b, aligned_exp)

if __name__ == '__main__':
    main()
