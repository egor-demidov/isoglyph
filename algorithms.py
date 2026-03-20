import numpy as np

def align_with_tolerance(
    mz: np.ndarray,
    intensity: np.ndarray,
    mz_other: np.ndarray,
    tol: float,
    representative: str = "left",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Expand (mz, intensity) so that values from mz_other are included.
    If a value in mz_other is within `tol` of a value in mz, they are treated
    as the same peak and no new point is inserted.
    Otherwise, the mz_other value is inserted with intensity 0.

    Parameters
    ----------
    mz : np.ndarray
        Sorted original m/z array.
    intensity : np.ndarray
        Intensities corresponding to mz.
    mz_other : np.ndarray
        Sorted m/z values to merge in.
    tol : float
        Absolute tolerance for considering two m/z values equal.
    representative : {"left", "right", "mean"}
        Which m/z to keep when two values match within tolerance:
        - "left": keep mz[i]
        - "right": keep mz_other[j]
        - "mean": keep 0.5 * (mz[i] + mz_other[j])

    Returns
    -------
    mz_new : np.ndarray
        Merged sorted m/z array.
    intensity_new : np.ndarray
        Expanded intensity array, with zeros for inserted mz_other-only peaks.
    """
    mz = np.asarray(mz)
    intensity = np.asarray(intensity)
    mz_other = np.asarray(mz_other)

    if mz.ndim != 1 or intensity.ndim != 1 or mz_other.ndim != 1:
        raise ValueError("All inputs must be 1D arrays.")
    if len(mz) != len(intensity):
        raise ValueError("mz and intensity must have the same length.")
    if len(mz) > 1 and np.any(np.diff(mz) < 0):
        raise ValueError("mz must be sorted.")
    if len(mz_other) > 1 and np.any(np.diff(mz_other) < 0):
        raise ValueError("mz_other must be sorted.")
    if representative not in {"left", "right", "mean"}:
        raise ValueError("representative must be 'left', 'right', or 'mean'.")

    i = 0
    j = 0
    mz_new = []
    intensity_new = []

    while i < len(mz) and j < len(mz_other):
        dmz = mz[i] - mz_other[j]

        if abs(dmz) <= tol:
            if representative == "left":
                mz_rep = mz[i]
            elif representative == "right":
                mz_rep = mz_other[j]
            else:
                mz_rep = 0.5 * (mz[i] + mz_other[j])

            mz_new.append(mz_rep)
            intensity_new.append(intensity[i])
            i += 1
            j += 1

        elif mz[i] < mz_other[j] - tol:
            mz_new.append(mz[i])
            intensity_new.append(intensity[i])
            i += 1

        else:
            mz_new.append(mz_other[j])
            intensity_new.append(0)
            j += 1

    while i < len(mz):
        mz_new.append(mz[i])
        intensity_new.append(intensity[i])
        i += 1

    while j < len(mz_other):
        mz_new.append(mz_other[j])
        intensity_new.append(0)
        j += 1

    return np.asarray(mz_new), np.asarray(intensity_new, dtype=intensity.dtype)