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


def solve_for_fraction(compound_a: Spectrum,
                       compound_b: Spectrum,
                       mixture: Spectrum,
                       xa_0: float = 0.5,
                       mz_tolerance: float = 0.05,
                       max_iter: int = 50):

    if len(compound_a.mz) != len(compound_b.mz):
        raise ValueError(
            f'Shape mismatch: compound_a.mz.shape={compound_a.mz.shape}, compound_b.mz.shape={compound_b.mz.shape}'
        )

    if len(compound_a.mz) != len(mixture.mz):
        raise ValueError(
            f'Shape mismatch: compound_a.mz.shape={compound_a.mz.shape}, mixture.mz.shape={mixture.mz.shape}'
        )

    x_best, c_best, info = optimize_mixture_fraction(compound_a.intensity, compound_b.intensity, mixture.intensity, x0=xa_0, max_iter=max_iter)
    # print("x_best =", x_best)
    # print("c_best =", c_best)
    # print("iterations =", info["iterations"])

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

    # Align spectra of components A and B
    comp_a_mz = COMPOUND_A.mz.copy()
    COMPOUND_A.extend_mz(COMPOUND_B.mz, MZ_TOLERANCE)
    COMPOUND_B.extend_mz(comp_a_mz, MZ_TOLERANCE)

    solve_for_fraction(COMPOUND_A, COMPOUND_B, MIXTURE)

if __name__ == '__main__':
    main()
