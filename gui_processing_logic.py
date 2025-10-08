from matchms import Spectrum
from matchms.filtering import select_by_relative_intensity
from matchms.filtering import normalize_intensities
import IsoSpecPy
from pathlib import Path
import numpy as np



def get_theoretical_spectrum(formula: str, prob_to_cover: float = 0.9999) -> Spectrum:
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
    theoretical_spectrum = Spectrum(theoretical_masses, theoretical_probs, metadata={'id': formula})
    theoretical_spectrum = normalize_intensities(theoretical_spectrum)

    return theoretical_spectrum



def get_experimental_spectrum(path: Path, min_rel_intensity: float = 0.0) -> Spectrum:
    """Loads an experimental spectrum from a file

    Parameters
    ----------
    path : Path
        Path to the file to read
    min_rel_intensity : float
        Minimum relative intensity beyond which peaks are truncated

    Returns
    -------
    Spectrum or None
        Loaded spectrum or None if an empty spectrum was loaded
    """

    # Read the data from file
    experimental_data = np.loadtxt(path, delimiter='\t', skiprows=0)


    # Create a matchms Spectrum
    experimental_spectrum = Spectrum(experimental_data[:, 0], experimental_data[:, 1],
                                     metadata={'id': 'experimental'})

    # Discard peaks below certain relative intensity and normalize
    experimental_spectrum = select_by_relative_intensity(experimental_spectrum, intensity_from=min_rel_intensity, intensity_to=1.0)

    return experimental_spectrum


def shift_spectrum(in_spectrum: Spectrum, shift: float) -> Spectrum:
    out_spectrum = Spectrum(in_spectrum.mz.copy() + shift, in_spectrum.intensities.copy(), metadata=in_spectrum.metadata.copy())
    return out_spectrum

