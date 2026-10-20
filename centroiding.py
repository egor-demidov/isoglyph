import pyopenms as oms
import matplotlib.pyplot as plt
import numpy as np

import numpy as np
import pyopenms as oms


def filter_spectrum(
    spectrum,
    sg_window,
    sg_order,
    baseline_width,
    uniform_rtol=0.01,
):
    """
    Accept and return an oms.MSSpectrum without modifying the input.

    sg_window: odd smoothing window in points; None disables SG.
    sg_order: smoothing polynomial order.
    baseline_width: baseline window in m/z; None disables correction.

    Automatically resamples nonuniform data when filtering is enabled.
    Applies SG before baseline correction.
    """
    profile = oms.MSSpectrum(spectrum)

    if sg_window is None and baseline_width is None:
        return profile

    if sg_window is not None:
        if (
            not isinstance(sg_window, (int, np.integer))
            or sg_window < 3
            or sg_window % 2 == 0
            or not isinstance(sg_order, (int, np.integer))
            or not 0 <= sg_order < sg_window
        ):
            raise ValueError(
                "sg_window must be odd and >= 3; "
                "sg_order must be an integer >= 0 and < sg_window."
            )

    if baseline_width is not None:
        if not np.isfinite(baseline_width) or baseline_width <= 0:
            raise ValueError("baseline_width must be finite and positive.")

    if not np.isfinite(uniform_rtol) or uniform_rtol < 0:
        raise ValueError("uniform_rtol must be finite and nonnegative.")

    mz, intensity = profile.get_peaks()
    valid = np.isfinite(mz) & np.isfinite(intensity)
    mz, intensity = mz[valid], intensity[valid]

    # Sort masses and average intensities at duplicate masses.
    mz, inverse, counts = np.unique(
        mz, return_inverse=True, return_counts=True
    )
    intensity = np.bincount(inverse, weights=intensity) / counts

    if mz.size < 2:
        raise ValueError("At least two distinct valid m/z values are required.")

    spacing = np.diff(mz)
    step = np.median(spacing)

    if not np.allclose(spacing, step, rtol=uniform_rtol, atol=0.0):
        n_intervals = max(1, int(np.ceil((mz[-1] - mz[0]) / step)))
        grid = np.linspace(mz[0], mz[-1], n_intervals + 1)
        intensity = np.interp(grid, mz, intensity)
        mz = grid

    # Per-point annotations no longer align after sorting/resampling.
    profile.setFloatDataArrays([])
    profile.setIntegerDataArrays([])
    profile.setStringDataArrays([])
    profile.set_peaks((mz, intensity.astype(np.float32)))

    if sg_window is not None:
        if sg_window > mz.size:
            raise ValueError("sg_window exceeds the processed spectrum length.")

        smoother = oms.SavitzkyGolayFilter()
        params = smoother.getParameters()
        params.setValue("frame_length", int(sg_window))
        params.setValue("polynomial_order", int(sg_order))
        smoother.setParameters(params)
        smoother.filter(profile)

    if baseline_width is not None:
        baseline = oms.MorphologicalFilter()
        params = baseline.getParameters()
        params.setValue("method", "tophat")
        params.setValue("struc_elem_length", float(baseline_width))
        params.setValue("struc_elem_unit", "Thomson")
        baseline.setParameters(params)
        baseline.filter(profile)

    return profile

def centroid_spectrum_iterative(mz, signal, sn_ratio, frame_length, poly_order, peak_width, spacing_difference, baseline_window):

    spec = oms.MSSpectrum()
    spec.set_peaks((mz, signal))

    # Filter the spectrum
    filtered_spec = filter_spectrum(spec, frame_length, poly_order, baseline_window)

    centroid_spec = oms.MSSpectrum()

    pp = oms.PeakPickerIterative()

    # Set the parameters
    params = pp.getParameters()
    params.setValue("signal_to_noise_", sn_ratio)
    params.setValue("peak_width", peak_width)
    params.setValue("spacing_difference", spacing_difference)
    params.setValue("check_width_internally", "true")

    pp.setParameters(params)

    pp.pick(filtered_spec, centroid_spec)

    mz, inten = centroid_spec.get_peaks()
    mz_smooth, inten_smooth = filtered_spec.get_peaks()

    return mz, inten, mz_smooth, inten_smooth


def centroid_spectrum_hi_res(mz, signal, sn_ratio, frame_length, poly_order, min_sep, baseline_window):

    spec = oms.MSSpectrum()
    spec.set_peaks((mz, signal))

    filtered_spec = filter_spectrum(spec, frame_length, poly_order, baseline_window)

    centroid_spec = oms.MSSpectrum()

    pp = oms.PeakPickerHiRes()

    # Set the parameters
    params = pp.getParameters()
    params.setValue("signal_to_noise", sn_ratio)
    # params.setValue("ms_levels", [1])  # pick only MS1 (optional)
    # params.setValue("spacing_difference", 10000.0)

    pp.setParameters(params)

    pp.pick(filtered_spec, centroid_spec)

    mz, inten = centroid_spec.get_peaks()
    mz_smooth, inten_smooth = filtered_spec.get_peaks()

    keep = []
    for i in range(len(mz)):
        if not keep or mz[i] - mz[keep[-1]] >= min_sep:
            keep.append(i)
        elif inten[i] > inten[keep[-1]]:
            keep[-1] = i

    return mz[keep], inten[keep], mz_smooth, inten_smooth

    # centroid_spec.set_peaks((mz[keep], inten[keep]))

    # return centroid_spec


if __name__ == '__main__':
    profile_spectra = oms.MSExperiment()
    spec = oms.MSSpectrum()

    # Load example data
    data = np.loadtxt('test_spectra/profile_HgCl2F.tsv', delimiter='\t')

    mz = data[:, 0]
    signal = data[:, 1]

    mz_cent, signal_cent = centroid_spectrum_hi_res(mz, signal, 1.0, 41, 3, 0.5)

    centroid_spec = oms.MSSpectrum()
    centroid_spec.set_peaks((mz_cent, signal_cent))

    plt.plot(spec.get_peaks()[0], spec.get_peaks()[1])
    # plt.plot(smoothed_spec.get_peaks()[0], smoothed_spec.get_peaks()[1])
    plt.stem(centroid_spec.get_peaks()[0], centroid_spec.get_peaks()[1], linefmt='r-', markerfmt='ro', basefmt='r')
    print(centroid_spec.get_peaks()[0])
    plt.show()

