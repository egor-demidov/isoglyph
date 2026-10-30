from matchms import Spectrum
from matchms.filtering import select_by_relative_intensity, select_by_intensity
from matchms.filtering import normalize_intensities
import IsoSpecPy
from pathlib import Path
import numpy as np
from dataclasses import dataclass
from centroiding import centroid_spectrum_hi_res, centroid_spectrum_iterative
from numpy.typing import ArrayLike, NDArray


@dataclass
class CompoundLine:
    formula: str | None
    fraction: float | None
    charge: int | None


def get_theoretical_spectrum(formula: str, charge: float = 1.0, min_rel_intensity: float = 0.0, min_peak_separation: float = 0.0, prob_to_cover: float = 0.9999) -> Spectrum | None:
    """Calculates a theoretical mass spectrum from a chemical formula

    Parameters
    ----------
    formula : str
        Chemical formula of the compound\
    charge : float
        Charge of the molecule, all masses get scaled by the factor of 1/charge
    min_rel_intensity : float
        Intensity relative to the highest peak peaks below which are discarded
    min_peak_separation : float
        Mass separation beyond which peaks are merged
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
    theoretical_masses = np.frombuffer(IsoSpecPy.isoFFI.ffi.buffer(sp.masses), dtype=np.float64) / charge
    theoretical_probs = np.frombuffer(IsoSpecPy.isoFFI.ffi.buffer(sp.probs), dtype=np.float64)

    # Sort the spectrum by mass
    order = np.argsort(theoretical_masses)
    theoretical_masses = theoretical_masses[order]
    theoretical_probs = theoretical_probs[order]

    merged_masses = [theoretical_masses[0]]
    merged_probs = [theoretical_probs[0]]

    for i in range(1, len(theoretical_masses)):
        dm = theoretical_masses[i] - merged_masses[-1]

        if dm < min_peak_separation:
            p_old = merged_probs[-1]
            p_new = theoretical_probs[i]

            merged_masses[-1] = (
                                        merged_masses[-1] * p_old
                                        + theoretical_masses[i] * p_new
                                ) / (p_old + p_new)

            merged_probs[-1] = p_old + p_new
        else:
            merged_masses.append(theoretical_masses[i])
            merged_probs.append(theoretical_probs[i])

    # Create a matchms Spectrum
    theoretical_spectrum = Spectrum(np.array(merged_masses), np.array(merged_probs), metadata={'id': formula, 'precursor_mz': 0.0})
    theoretical_spectrum = select_by_relative_intensity(theoretical_spectrum, intensity_from=min_rel_intensity,
                                                         intensity_to=1.0)
    theoretical_spectrum = normalize_intensities(theoretical_spectrum)

    return theoretical_spectrum


def get_mixed_theoretical_spectrum(compounds: list[CompoundLine], min_rel_intensity: float = 0.0, min_peak_separation: float = 0.0, prob_to_cover: float = 0.9999) -> Spectrum | None:

    masses = np.array([], dtype=np.float64)
    probs = np.array([], dtype=np.float64)

    for compound in compounds:
        # Generate the spectrum
        sp = IsoSpecPy.IsoTotalProb(formula=compound.formula, prob_to_cover=prob_to_cover)

        # Convert to numpy arrays from cffi buffers
        theoretical_masses = np.frombuffer(IsoSpecPy.isoFFI.ffi.buffer(sp.masses), dtype=np.float64) / compound.charge
        theoretical_probs = np.frombuffer(IsoSpecPy.isoFFI.ffi.buffer(sp.probs), dtype=np.float64) * compound.fraction

        masses = np.concatenate((masses, theoretical_masses))
        probs = np.concatenate((probs, theoretical_probs))

    # Sort the spectrum by mass
    order = np.argsort(masses)
    masses = masses[order]
    probs = probs[order]

    merged_masses = [masses[0]]
    merged_probs = [probs[0]]

    for i in range(1, len(masses)):
        dm = masses[i] - merged_masses[-1]

        if dm < min_peak_separation:
            merged_masses[-1] = (merged_masses[-1] + masses[i]) / 2.0
            merged_probs[-1] += probs[i]
        else:
            merged_masses.append(masses[i])
            merged_probs.append(probs[i])

    # Generate a formula string for the spectrum
    if len(compounds) == 1:
        formula_string = compounds[0].formula
    else:
        formula_string = ' + '.join([f'{compound.fraction}*{compound.formula}' for compound in compounds])
        formula_string = f'[{formula_string}]'

    # Create a matchms Spectrum
    theoretical_spectrum = Spectrum(np.array(merged_masses), np.array(merged_probs),
                                    metadata={'id': formula_string, 'precursor_mz': 0.0})
    theoretical_spectrum = select_by_relative_intensity(theoretical_spectrum, intensity_from=min_rel_intensity,
                                                        intensity_to=1.0)
    theoretical_spectrum = normalize_intensities(theoretical_spectrum)

    return theoretical_spectrum


def average_repeated_mz(
    mz: ArrayLike,
    signal: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Reduce repeated m/z values to one point by averaging their signals.

    The returned m/z array is sorted in ascending order.

    Parameters
    ----------
    mz
        One-dimensional array of m/z values.
    signal
        One-dimensional array of corresponding signal values.

    Returns
    -------
    unique_mz
        Sorted unique m/z values.
    mean_signal
        Mean signal for each unique m/z value.
    """
    mz = np.asarray(mz, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)

    if mz.ndim != 1 or signal.ndim != 1:
        raise ValueError("mz and signal must be one-dimensional arrays")

    if mz.shape != signal.shape:
        raise ValueError(
            f"mz and signal must have the same shape; "
            f"got {mz.shape} and {signal.shape}"
        )

    if mz.size == 0:
        return mz.copy(), signal.copy()

    if not np.all(np.isfinite(mz)):
        raise ValueError("mz contains NaN or infinite values")

    unique_mz, inverse, counts = np.unique(
        mz,
        return_inverse=True,
        return_counts=True,
    )

    signal_sums = np.bincount(
        inverse,
        weights=signal,
        minlength=unique_mz.size,
    )

    mean_signal = signal_sums / counts

    return unique_mz, mean_signal


def get_experimental_spectrum(path: Path, min_abs_intensity: float = 0.0,
                              spectrum_type_centroid: bool = False,
                              centroiding_algorithm_hires: bool = False,
                              sn_ratio: float = 1.0,
                              sg_poly_order: int = 3,
                              sg_frame_length: int = 41,
                              centroid_separation: float = 0.5,
                              peak_width: float = 1.0,
                              spacing_difference: float = 1.5,
                              baseline_window: float = 3.0) -> tuple[Spectrum | None, Spectrum | None, Spectrum | None]:

    """Loads an experimental spectrum from a file

    Parameters
    ----------
    path : Path
        Path to the file to read
    min_abs_intensity : float
        Minimum absolute intensity below which peaks are discarded

    Returns
    -------
    Spectrum or None
        Loaded spectrum or None if an empty spectrum was loaded
    """

    # Read the data from file
    experimental_data = np.loadtxt(path, delimiter='\t', skiprows=0)

    mz = experimental_data[:, 0]
    signal = experimental_data[:, 1]

    mz, signal = average_repeated_mz(mz, signal)

    profile_spectrum = None
    smooth_spectrum = None

    # Centroid the spectrum if it is a profile spectrum
    if not spectrum_type_centroid:
        profile_mz = mz.copy()
        profile_signal = signal.copy()

        if centroiding_algorithm_hires:
            mz, signal, mz_smooth, signal_smooth = centroid_spectrum_hi_res(mz, signal, sn_ratio=sn_ratio, frame_length=sg_frame_length, poly_order=sg_poly_order, min_sep=centroid_separation, baseline_window=baseline_window)
        else:
            mz, signal, mz_smooth, signal_smooth = centroid_spectrum_iterative(mz, signal, sn_ratio=sn_ratio, frame_length=sg_frame_length, poly_order=sg_poly_order, peak_width=peak_width, spacing_difference=spacing_difference, baseline_window=baseline_window)

        if len(signal) > 0:
            profile_signal = profile_signal / np.max(profile_signal) * np.max(signal)
        profile_spectrum = Spectrum(profile_mz, profile_signal, metadata={'id': 'experimental', 'precursor_mz': 0.0})
        smooth_spectrum = Spectrum(mz_smooth, signal_smooth, metadata={'id': 'experimental', 'precursor_mz': 0.0})

    # Create a matchms Spectrum
    experimental_spectrum = Spectrum(mz, signal,
                                     metadata={'id': 'experimental', 'precursor_mz': 0.0})

    # Discard peaks below certain relative intensity and normalize
    experimental_spectrum = select_by_intensity(experimental_spectrum, intensity_from=min_abs_intensity, intensity_to=float('inf'))

    return experimental_spectrum, profile_spectrum, smooth_spectrum


def shift_spectrum(in_spectrum: Spectrum, shift: float) -> Spectrum:
    out_spectrum = Spectrum(in_spectrum.mz.copy() + shift, in_spectrum.intensities.copy(), metadata=in_spectrum.metadata.copy())
    return out_spectrum

