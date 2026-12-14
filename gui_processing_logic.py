from matchms import Spectrum
from matchms.filtering import select_by_relative_intensity, select_by_intensity
from matchms.filtering import normalize_intensities
import IsoSpecPy
from pathlib import Path
import numpy as np
from dataclasses import dataclass
from centroiding import centroid_spectrum_hi_res, centroid_spectrum_iterative
from numpy.typing import ArrayLike, NDArray
import pyopenms as oms


@dataclass
class CompoundLine:
    formula: str | None
    fraction: float | None
    charge: int | None


def _gaussian_broaden_and_pick(
    masses: np.ndarray,
    probabilities: np.ndarray,
    fwhm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Broaden all sticks together, then return peak positions and heights."""
    sigma = fwhm / np.sqrt(8.0 * np.log(2.0))
    dx = fwhm / 20.0

    lo = masses[0] - 6.0 * sigma
    hi = masses[-1] + 6.0 * sigma
    n_grid = int(np.ceil((hi - lo) / dx)) + 1

    if n_grid > 10_000_000:
        raise ValueError(
            f"Broadening requires {n_grid:,} grid points. "
            "Increase min_peak_separation or restrict the mass range."
        )

    grid = lo + dx * np.arange(n_grid)
    profile = np.zeros(n_grid, dtype=np.float64)
    gaussian_norm = sigma * np.sqrt(2.0 * np.pi)

    for mass, probability in zip(masses, probabilities):
        left = np.searchsorted(grid, mass - 6.0 * sigma)
        right = np.searchsorted(
            grid, mass + 6.0 * sigma, side="right"
        )

        z = (grid[left:right] - mass) / sigma
        profile[left:right] += (
            probability / gaussian_norm
        ) * np.exp(-0.5 * z**2)

    raw = oms.MSSpectrum()
    raw.set_peaks((grid, profile))
    raw.setType(oms.SpectrumSettings.SpectrumType.PROFILE)

    picker = oms.PeakPickerHiRes()
    params = picker.getParameters()
    params.setValue("signal_to_noise", 0.0)
    picker.setParameters(params)

    centroided = oms.MSSpectrum()
    picker.pick(raw, centroided)

    return centroided.get_peaks()


def _build_theoretical_spectrum(
    components,
    spectrum_id: str,
    min_rel_intensity: float,
    min_peak_separation: float,
    prob_to_cover: float,
) -> Spectrum | None:
    """Shared pipeline; components contains (formula, charge, fraction)."""
    if not 0.0 <= min_rel_intensity <= 1.0:
        raise ValueError("min_rel_intensity must lie in [0, 1].")
    if (
        not np.isfinite(min_peak_separation)
        or min_peak_separation < 0
    ):
        raise ValueError(
            "min_peak_separation must be finite and nonnegative."
        )
    if not 0.0 < prob_to_cover <= 1.0:
        raise ValueError("prob_to_cover must lie in (0, 1].")

    mass_parts = []
    probability_parts = []

    for formula, charge, fraction in components:
        if fraction is None:
            raise ValueError("Each component must have a fraction.")

        fraction = float(fraction)
        if not np.isfinite(fraction) or fraction < 0:
            raise ValueError("Fractions must be finite and nonnegative.")
        if fraction == 0:
            continue

        if charge is None:
            raise ValueError("Each component must have a nonzero charge.")

        charge = float(charge)
        if not np.isfinite(charge) or charge == 0:
            raise ValueError("Charges must be finite and nonzero.")

        sp = IsoSpecPy.IsoTotalProb(
            formula=formula,
            prob_to_cover=prob_to_cover,
        )
        n = len(sp)
        if n == 0:
            continue

        nbytes = n * np.dtype(np.float64).itemsize

        # Copy before sp is replaced or destroyed.
        masses = np.frombuffer(
            IsoSpecPy.isoFFI.ffi.buffer(sp.masses, nbytes),
            dtype=np.float64,
        ).copy() / abs(charge)

        probabilities = np.frombuffer(
            IsoSpecPy.isoFFI.ffi.buffer(sp.probs, nbytes),
            dtype=np.float64,
        ).copy() * fraction

        mass_parts.append(masses)
        probability_parts.append(probabilities)

    if not mass_parts:
        return None

    masses = np.concatenate(mass_parts)
    intensities = np.concatenate(probability_parts)

    # Sort and sum exactly coincident sticks, including across compounds.
    masses, inverse = np.unique(masses, return_inverse=True)
    intensities = np.bincount(inverse, weights=intensities)

    keep = intensities > 0
    masses, intensities = masses[keep], intensities[keep]

    if masses.size == 0:
        return None

    if min_peak_separation > 0:
        masses, intensities = _gaussian_broaden_and_pick(
            masses,
            intensities,
            fwhm=min_peak_separation,
        )

    if intensities.size == 0 or intensities.max() <= 0:
        return None

    # Filter after combining and broadening, then normalize the base peak.
    keep = (
        (intensities > 0)
        & (intensities >= min_rel_intensity * intensities.max())
    )
    masses, intensities = masses[keep], intensities[keep]

    if intensities.size == 0:
        return None

    return Spectrum(
        mz=np.asarray(masses, dtype=np.float64),
        intensities=np.asarray(
            intensities / intensities.max(),
            dtype=np.float64,
        ),
        metadata={"id": spectrum_id, "precursor_mz": 0.0},
    )


def get_theoretical_spectrum(
    formula: str,
    charge: float = 1.0,
    min_rel_intensity: float = 0.0,
    min_peak_separation: float = 0.0,
    prob_to_cover: float = 0.9999,
) -> Spectrum | None:
    """Generate one compound's spectrum.

    min_peak_separation is Gaussian FWHM in m/z units.
    Zero disables broadening. Nonzero broadening returns peak heights.
    """
    return _build_theoretical_spectrum(
        components=[(formula, charge, 1.0)],
        spectrum_id=formula,
        min_rel_intensity=min_rel_intensity,
        min_peak_separation=min_peak_separation,
        prob_to_cover=prob_to_cover,
    )


def get_mixed_theoretical_spectrum(
    compounds: list[CompoundLine],
    min_rel_intensity: float = 0.0,
    min_peak_separation: float = 0.0,
    prob_to_cover: float = 0.9999,
) -> Spectrum | None:
    """Generate a weighted mixture, broadening all compounds together.

    min_peak_separation is Gaussian FWHM in m/z units.
    Zero disables broadening. Nonzero broadening returns peak heights.
    """
    if len(compounds) == 1:
        formula_string = compounds[0].formula
    else:
        formula_string = "[" + " + ".join(
            f"{compound.fraction}*{compound.formula}"
            for compound in compounds
        ) + "]"

    return _build_theoretical_spectrum(
        components=(
            (compound.formula, compound.charge, compound.fraction)
            for compound in compounds
        ),
        spectrum_id=formula_string,
        min_rel_intensity=min_rel_intensity,
        min_peak_separation=min_peak_separation,
        prob_to_cover=prob_to_cover,
    )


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

