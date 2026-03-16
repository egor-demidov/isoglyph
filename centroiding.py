import pyopenms as oms
import matplotlib.pyplot as plt
import numpy as np


def centroid_spectrum_iterative(mz, signal, sn_ratio, frame_length, poly_order, peak_width, spacing_difference):

    spec = oms.MSSpectrum()
    spec.set_peaks((mz, signal))

    # Filter the spectrum
    sg = oms.SavitzkyGolayFilter()
    sg_par = sg.getParameters()
    sg_par.setValue("frame_length", frame_length)
    sg_par.setValue("polynomial_order", poly_order)
    sg.setParameters(sg_par)

    smoothed_spec = oms.MSSpectrum(spec)

    sg.filter(smoothed_spec)

    centroid_spec = oms.MSSpectrum()

    pp = oms.PeakPickerIterative()

    # Set the parameters
    params = pp.getParameters()
    params.setValue("signal_to_noise_", sn_ratio)
    params.setValue("peak_width", peak_width)
    params.setValue("spacing_difference", spacing_difference)
    params.setValue("check_width_internally", "true")

    pp.setParameters(params)

    pp.pick(smoothed_spec, centroid_spec)

    mz, inten = centroid_spec.get_peaks()
    return mz, inten


def centroid_spectrum_hi_res(mz, signal, sn_ratio, frame_length, poly_order, min_sep):

    spec = oms.MSSpectrum()
    spec.set_peaks((mz, signal))

    # Filter the spectrum
    sg = oms.SavitzkyGolayFilter()
    sg_par = sg.getParameters()
    sg_par.setValue("frame_length", frame_length)
    sg_par.setValue("polynomial_order", poly_order)
    sg.setParameters(sg_par)

    smoothed_spec = oms.MSSpectrum(spec)

    sg.filter(smoothed_spec)

    centroid_spec = oms.MSSpectrum()

    pp = oms.PeakPickerHiRes()

    # Set the parameters
    params = pp.getParameters()
    params.setValue("signal_to_noise", sn_ratio)
    # params.setValue("ms_levels", [1])  # pick only MS1 (optional)
    # params.setValue("spacing_difference", 10000.0)

    pp.setParameters(params)

    pp.pick(smoothed_spec, centroid_spec)

    mz, inten = centroid_spec.get_peaks()

    keep = []
    for i in range(len(mz)):
        if not keep or mz[i] - mz[keep[-1]] >= min_sep:
            keep.append(i)
        elif inten[i] > inten[keep[-1]]:
            keep[-1] = i

    return mz[keep], inten[keep]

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

