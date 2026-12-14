import json
import sys

import matplotlib
from PyQt6.QtWidgets import QLineEdit, QSpinBox, QFileDialog, QMessageBox

matplotlib.use('qtagg')

from PyQt6 import QtWidgets, uic
from PyQt6.QtCore import QSettings, QObject, QThread, QUrl, pyqtSignal
from PyQt6.QtNetwork import (
    QNetworkAccessManager,
    QNetworkReply,
    QNetworkRequest,
)
from PyQt6.QtGui import QIcon

from MainWindow import Ui_MainWindow

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from pathlib import Path
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs, score_best_matches
from matchms import Spectrum
import numpy as np
from datetime import datetime
from dataclasses import dataclass
from deconvolution import (mix_spectra, Match, solve_for_fraction, PeakSource,
                           align_compounds_to_match,
                           align_compounds_to_mixed_spectrum)
from deconvolution import Spectrum as dc_Spectrum
from deconvolution import MixedSpectrum as dc_MixedSpectrum

from CentroidedPlotDialog import CentroidedPlotDialog
from UpdateDialog import UpdateDialog

import resources_rc

PYI = False
if PYI:
    import pyi_splash


from gui_processing_logic import get_experimental_spectrum, get_mixed_theoretical_spectrum, get_theoretical_spectrum, shift_spectrum, CompoundLine
from excel_writer import write_data_to_excel, SearchResult

# Command to package app:
# pyinstaller --onefile --icon="logo/isoglyph.ico" --name "IsoGlyph" --noconsole --exclude PyQt5 --splash .\splash.png .\gui_app.py
# on Mac:
# pyinstaller --windowed --icon logo/isoglyph.icns --name "IsoGlyph" --additional-hooks-dir=hooks gui_app.py
# hdiutil create -volname "IsoGlyph" -srcfolder "dist/IsoGlyph.app" -ov -format UDZO "dist/IsoGlyph.dmg"


# TO RUN WITH MEANINGFUL ERROR MESSAGES ON WINDOWS:
# python -X faulthandler .\gui_app.py

VERSION_MAJOR = 1
VERSION_MINOR = 12
ROOT_URL = 'https://raw.githubusercontent.com/'
VERSION_URL = '/egor-demidov/isoglyph/refs/heads/main/versions.json'
VERSION_STRING = f'{VERSION_MAJOR}.{VERSION_MINOR}'


class JsonClient(QObject):
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.manager = QNetworkAccessManager(self)

    def get(self, url: QUrl):
        request = QNetworkRequest(url)
        request.setRawHeader(b"Accept", b"application/json")

        reply = self.manager.get(request)
        reply.finished.connect(lambda: self._handle_reply(reply))

    def _handle_reply(self, reply: QNetworkReply):
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                self.failed.emit(reply.errorString())
                return

            raw_data = bytes(reply.readAll())
            data = json.loads(raw_data.decode("utf-8"))
            self.succeeded.emit(data)

        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            self.failed.emit(f"Invalid JSON response: {error}")

        finally:
            reply.deleteLater()

class MplCanvas(FigureCanvasQTAgg):

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 6), dpi=100)
        gs = GridSpec(2, 2, figure=self.fig)

        self.ax_hi = self.fig.add_subplot(gs[0, 0])
        self.ax_lo = self.fig.add_subplot(gs[1, 0])
        self.ax_right = self.fig.add_subplot(gs[:, 1])

        self.ax_right.set_aspect('equal')

        # self.fig.legend(['Experimental', 'Theoretical'],
        #                                loc='upper left',
        #                                bbox_to_anchor=(0.60, 1.0),
        #                                bbox_transform=self.fig.transFigure)

        # self.axes = fig.add_subplot(111)
        super().__init__(self.fig)

        self.reset()

    def reset(self):

        self.ax_hi.clear()
        self.ax_lo.clear()
        self.ax_right.clear()

        self.ax_right.set_xlim((-0.05, 1.05))
        self.ax_right.set_ylim((-0.05, 1.05))
        self.ax_right.set_xlabel('Theoretical intensities')
        self.ax_right.set_ylabel('Matched experimental intensities')

        self.ax_lo.set_xlabel('m/z')
        self.ax_lo.set_ylabel('Intensity')
        self.ax_hi.set_ylabel('Intensity')

        self.fig.tight_layout()
        for leg in self.fig.legends:
            leg.remove()

class SearchWorker(QObject):

    finished = pyqtSignal()
    transmit_result = pyqtSignal(dict)  # Takes a list of SearchResult instances
    transmit_failure = pyqtSignal(str)
    progress = pyqtSignal(int)

    def __init__(self,
                 theoretical_spectrum: Spectrum,
                 experimental_spectrum: Spectrum,
                 mass_stdev: float | None,
                 search_window_absolute: bool,
                 search_window_min: float,
                 search_window_max: float,
                 search_window_width: float,
                 tolerance: float,
                 overlap_factor: float,
                 n_candidates: int,
                 estimate_background: bool,
                 spectrum_type_centroid: bool,
                 sn_ratio: float,
                 sg_poly_order: int,
                 sg_frame_length: int,
                 centroid_separation: float,
                 # Mixture solver parameters
                 find_mixture_mode: bool,
                 compound_a_spectrum: Spectrum,
                 compound_b_spectrum: Spectrum,
                 compound_a_fraction: float
            ):

        self.theoretical_spectrum = Spectrum(theoretical_spectrum.mz.copy(), theoretical_spectrum.intensities.copy(), metadata=theoretical_spectrum.metadata.copy())
        self.experimental_spectrum = Spectrum(experimental_spectrum.mz.copy(), experimental_spectrum.intensities.copy(), metadata=experimental_spectrum.metadata.copy())
        self.mass_stdev = mass_stdev
        self.search_window_absolute = search_window_absolute
        self.search_window_min = search_window_min
        self.search_window_max = search_window_max
        self.search_window_width = search_window_width
        self.tolerance = tolerance
        self.overlap_factor = overlap_factor
        self.n_candidates = n_candidates
        self.estimate_background = estimate_background

        self.sn_ratio = sn_ratio
        self.sg_poly_order = sg_poly_order
        self.sg_frame_length = sg_frame_length
        self.centroid_separation = centroid_separation

        # Mixture solver parameters
        self.find_mixture_mode = find_mixture_mode
        self.compound_a_spectrum = compound_a_spectrum
        self.compound_b_spectrum = compound_b_spectrum
        self.compound_a_fraction = compound_a_fraction
        # self.mixed_theoretical_spectrum = mix_spectra(
        #     dc_Spectrum.from_matchms_spectrum(compound_a_spectrum),
        #     dc_Spectrum.from_matchms_spectrum(compound_b_spectrum),
        #     compound_a_fraction, tolerance)

        super().__init__()

    def estimate_sn_ratio(self, matched_exp_idx):

        matched_mz = self.experimental_spectrum.mz[matched_exp_idx]

        keep = np.any(
            np.abs(self.experimental_spectrum.mz[:, None] - matched_mz[None, :]) <= self.tolerance,
            axis=1
        )

        keep[matched_exp_idx] = False

        background_intensity = np.mean(self.experimental_spectrum.intensities[keep])
        matched_intensity = np.mean(self.experimental_spectrum.intensities[matched_exp_idx])

        return matched_intensity / background_intensity

    def search_for_match(self, theoretical_spectrum: Spectrum, dc_theoretical_spectrum: dc_MixedSpectrum):
        if self.search_window_absolute:
            shifts = np.arange(self.search_window_min - theoretical_spectrum.mz[0],
                               self.search_window_max - theoretical_spectrum.mz[0] + self.tolerance,
                               self.tolerance)
        else:
            shifts = np.arange(-self.search_window_width / 2.0, self.search_window_width / 2.0 + self.tolerance / self.overlap_factor,
                               self.tolerance / self.overlap_factor)
        cosine_scores = np.zeros(shifts.shape)
        match_counts = np.zeros(shifts.shape, dtype=np.int64)
        experimental_gains = np.zeros(shifts.shape)
        experimental_backgrounds = np.zeros(shifts.shape)
        area_ratios = np.zeros(shifts.shape)
        rsqs = np.zeros(shifts.shape)
        rms_mz_peak_offsets = np.zeros(shifts.shape)
        sn_ratios = np.zeros(shifts.shape)
        matches = [None] * shifts.shape[0]

        progress_update_period = int(len(shifts) / 100)

        for i, shift in zip(range(len(shifts)), shifts):

            if progress_update_period > 0 and i % progress_update_period == 0:
                self.progress.emit(int(i / progress_update_period))

            shifted_theoretical_spectrum = shift_spectrum(theoretical_spectrum, shift)
            # result = similarity_object.pair(experimental_spectrum, shifted_theoretical_spectrum)
            matching_pairs_scores = collect_peak_pairs(shifted_theoretical_spectrum.peaks.to_numpy,
                                                       self.experimental_spectrum.peaks.to_numpy,
                                                       tolerance=self.tolerance, mass_stdev=self.mass_stdev)
            if matching_pairs_scores is None:
                cosine_scores[i] = 0.0
                match_counts[i] = 0
                experimental_gains[i] = 0.0
            else:
                matching_pairs_scores = matching_pairs_scores[
                                        np.argsort(matching_pairs_scores[:, 2], kind="mergesort")[::-1],
                                        :]
                score, n_matches = score_best_matches(matching_pairs_scores,
                                                      shifted_theoretical_spectrum.peaks.to_numpy,
                                                      self.experimental_spectrum.peaks.to_numpy)

                # cosine_scores[i] = score

                match_counts[i] = n_matches

                ref_idx = []
                exp_idx = []
                for j in range(matching_pairs_scores.shape[0]):
                    if not matching_pairs_scores[j, 0] in ref_idx and not matching_pairs_scores[j, 1] in exp_idx:
                        ref_idx.append(matching_pairs_scores[j, 0])
                        exp_idx.append(matching_pairs_scores[j, 1])

                ref_idx = np.array(ref_idx, dtype=np.int64)
                exp_idx = np.array(exp_idx, dtype=np.int64)

                if len(ref_idx) == 0:
                    cosine_scores[i] = np.nan
                    continue

                # Store the index mapping as soon as a valid peak pairing is
                # available. Candidate ranking must distinguish a zero-scored
                # real match from a shift that had no matches at all.
                if self.find_mixture_mode:
                    peak_sources = [(PeakSource.NA, None, None)] * len(ref_idx)
                else:
                    peak_sources = [dc_theoretical_spectrum.sources[j] for j in ref_idx]
                matches[i] = Match(ref_idx, exp_idx, peak_sources)

                matched_theoretical = shifted_theoretical_spectrum.intensities[ref_idx]
                matched_experimental = self.experimental_spectrum.intensities[exp_idx]

                matched_theoretical_mz = shifted_theoretical_spectrum.mz[ref_idx]
                matched_experimental_mz = self.experimental_spectrum.mz[exp_idx]

                if self.estimate_background:
                    mean_matched_experimental = np.mean(matched_experimental)
                    mean_matched_theoretical = np.mean(matched_theoretical)

                    # Estimate and subtract background
                    beta_denominator = np.sum((matched_theoretical - mean_matched_theoretical) ** 2.0)
                    if beta_denominator == 0.0:
                        cosine_scores[i] = np.nan
                        continue

                    beta = (
                        np.sum((matched_theoretical - mean_matched_theoretical) * (matched_experimental - mean_matched_experimental)) /
                        beta_denominator
                    )
                    alpha = mean_matched_experimental - beta * mean_matched_theoretical
                    experimental_backgrounds[i] = alpha

                    matched_experimental_background_corrected = matched_experimental - alpha
                    peaks_to_mask = matched_experimental_background_corrected < 0
                    matched_experimental_background_corrected[peaks_to_mask] = 0.0

                    if beta < 0.0:
                        cosine_scores[i] = np.nan
                        continue

                else:
                    beta_denominator = np.sum(matched_theoretical ** 2.0)
                    if beta_denominator == 0.0:
                        cosine_scores[i] = np.nan
                        continue

                    beta = (
                            np.sum(matched_theoretical * matched_experimental) /
                            beta_denominator
                    )
                    experimental_backgrounds[i] = np.nan

                    matched_experimental_background_corrected = matched_experimental

                    if beta < 0.0:
                        cosine_scores[i] = np.nan
                        continue

                gain = 1.0 / beta
                experimental_gains[i] = gain

                theoretical_norm = np.linalg.norm(matched_theoretical)
                experimental_norm = np.linalg.norm(matched_experimental_background_corrected)
                if theoretical_norm == 0.0 or experimental_norm == 0.0:
                    cosine_scores[i] = np.nan
                    continue

                # Custom way to compute cosine score
                mass_weights = np.ones(matched_experimental_background_corrected.shape)
                if self.mass_stdev is not None:
                    delta_m = matched_experimental_mz - matched_theoretical_mz
                    mass_weights = np.exp(-0.5 * (delta_m / self.mass_stdev) ** 2.0)

                cosine_scores[i] = (
                        np.dot(matched_experimental_background_corrected * mass_weights, matched_theoretical)
                        / theoretical_norm
                        / experimental_norm
                )

                theoretical_matched_peak_area = np.sum(matched_theoretical)
                if theoretical_matched_peak_area == 0.0:
                    cosine_scores[i] = np.nan
                    continue

                experimental_matched_peak_area = gain * np.sum(matched_experimental_background_corrected)
                area_ratios[i] = (
                    experimental_matched_peak_area
                    / theoretical_matched_peak_area
                )

                parity_plot_data = np.zeros((shifted_theoretical_spectrum.intensities.shape[0], 2))
                parity_plot_data[:, 0] = shifted_theoretical_spectrum.intensities
                parity_plot_data[ref_idx, 1] = gain * matched_experimental_background_corrected

                parity_plot_order = np.argsort(parity_plot_data[:, 0])
                parity_plot_data[:, :] = parity_plot_data[parity_plot_order, :]

                residual_sum = np.sum(
                    (parity_plot_data[:, 1] - parity_plot_data[:, 0]) ** 2.0
                )
                total_sum = np.sum(
                    (parity_plot_data[:, 1]
                     - np.mean(parity_plot_data[:, 1])) ** 2.0
                )
                rsqs[i] = 0.0 if total_sum == 0.0 else 1.0 - residual_sum / total_sum

                # if area_ratios[i] < 0.5:
                #     area_ratios[i] = 0.0

                # Calculate peak offset statistics
                rms_mz_peak_offsets[i] = np.sqrt(np.mean((shifted_theoretical_spectrum.mz[ref_idx] - self.experimental_spectrum.mz[exp_idx])**2.0))

                # Calculate SN ratio
                sn_ratios[i] = self.estimate_sn_ratio(exp_idx)

        weighted_scores = cosine_scores * area_ratios ** 3.0 * rsqs * (
                np.asarray(match_counts, dtype=np.float64) / float(len(theoretical_spectrum.mz))) ** 3.0
        weighted_scores = np.nan_to_num(
            weighted_scores,
            nan=-np.inf,
            posinf=-np.inf,
            neginf=-np.inf,
        )

        # Unmatched shifts have matches[i] is None. They must not participate
        # in candidate ranking, even when every score is zero and argsort would
        # otherwise select an arbitrary unmatched shift. Non-finite scores are
        # ranked below finite scores, but only real matches are eligible.
        valid_candidate_indices = np.array([
            i for i, match in enumerate(matches)
            if (match is not None
                and len(match.theoretical_idx) > 0)
        ], dtype=np.int64)

        if len(valid_candidate_indices) == 0:
            return []

        valid_order = np.argsort(
            weighted_scores[valid_candidate_indices],
            kind='stable',
        )[::-1]
        top_candidate_indices = valid_candidate_indices[valid_order[:self.n_candidates]]

        top_candidates = []

        for i in top_candidate_indices:
            top_candidates.append(SearchResult(
                shift=shifts[i],
                tolerance=self.tolerance,
                match_count=match_counts[i],
                cosine_score=cosine_scores[i],
                weighted_score=weighted_scores[i],
                experimental_gain=experimental_gains[i],
                experimental_background=experimental_backgrounds[i],
                parity_plot_rsq=rsqs[i],
                area_ratio=area_ratios[i],
                sn_ratio=sn_ratios[i],
                rms_mz_offset=rms_mz_peak_offsets[i],
                match=matches[i]
            ))

        return top_candidates

    def run(self):
        if self.find_mixture_mode:
            top_candidates = self.search_for_match(self.theoretical_spectrum, None)
            if not top_candidates:
                self.transmit_failure.emit(
                    'No theoretical peaks matched the experimental spectrum '
                    'within the selected shift range and m/z tolerance.'
                )
                self.finished.emit()
                return
        else:
            compound_a = dc_Spectrum.from_matchms_spectrum(
                self.compound_a_spectrum)
            compound_b = dc_Spectrum.from_matchms_spectrum(
                self.compound_b_spectrum)

            # # Align
            # comp_a_mz = compound_a.mz.copy()
            # compound_a.extend_mz(compound_b.mz, self.tolerance)
            # compound_b.extend_mz(comp_a_mz, self.tolerance)

            MAX_RUNS = 5
            REL_TOLERANCE = 0.001
            ABS_TOLERANCE = 0.01

            for i in range(MAX_RUNS):
                mixture = mix_spectra(compound_a, compound_b, self.compound_a_fraction, self.tolerance)
                top_candidates = self.search_for_match(mixture.to_matchms_spectrum(), mixture)

                if not top_candidates:
                    self.transmit_failure.emit(
                        'Cannot solve for mixture: no mixed-theoretical peaks '
                        'matched the experimental spectrum within the selected '
                        'shift range and m/z tolerance.'
                    )
                    self.finished.emit()
                    return

                top_match = top_candidates[0].match

                # Build one row per matched experimental peak. The A and B
                # intensities are obtained from top_match.sources, so no second
                # m/z-based matching or tolerance-dependent union is performed.
                experimental_dc = dc_Spectrum.from_matchms_spectrum(
                    self.experimental_spectrum
                )

                try:
                    compound_a_aligned, compound_b_aligned, matched_exp = \
                        align_compounds_to_match(
                            compound_a,
                            compound_b,
                            experimental_dc,
                            top_match,
                        )

                    new_compound_a_fraction, c_best, info = solve_for_fraction(
                        compound_a_aligned,
                        compound_b_aligned,
                        matched_exp,
                        self.compound_a_fraction,
                        self.tolerance,
                        max_iter=50,
                    )
                except (ValueError, IndexError) as exc:
                    self.transmit_failure.emit(
                        f'Cannot solve for mixture: {exc}'
                    )
                    self.finished.emit()
                    return

                delta = np.abs(self.compound_a_fraction - new_compound_a_fraction)
                rel_delta = delta / max(abs(new_compound_a_fraction),
                                        np.finfo(np.float64).eps)

                self.compound_a_fraction = new_compound_a_fraction

                if delta <= ABS_TOLERANCE or rel_delta <= REL_TOLERANCE:
                    break


        self.transmit_result.emit({
            'top_candidates': top_candidates,
            'compound_a_fraction': self.compound_a_fraction
        })

        self.finished.emit()

class MainWindow(QtWidgets.QMainWindow, Ui_MainWindow):

    def __init__(self, *args, obj=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.setupUi(self)

        self.window().setWindowTitle(self.window().windowTitle() + ' v' + VERSION_STRING)

        self.plot_canvas = MplCanvas(self.plotWidget)
        # self.plot_canvas.axes.plot([0, 1, 2, 3, 4], [10, 1, 20, 3, 40])

        # layout = QtWidgets.QVBoxLayout()
        self.plotWidget.layout().addWidget(self.plot_canvas)
        # self.plotWidget.setLayout(layout)

        self.buttonRun.clicked.connect(self.handle_search)
        self.buttonNextPlot.clicked.connect(self.handle_next_plot)
        self.buttonPreviousPlot.clicked.connect(self.handle_prev_plot)
        self.buttonExport.clicked.connect(self.handle_export)
        self.buttonSavePreset.clicked.connect(self.handle_save_preset)
        self.buttonLoadPreset.clicked.connect(self.handle_load_preset)
        self.inputLinear.toggled.connect(self.update_ax_lo_scale)
        self.checkMassStdev.toggled.connect(self.toggleInputMassStdev)
        self.buttonPreviewCentroided.clicked.connect(self.handle_preview_centroided_spectrum)

        self.checkMinX.toggled.connect(lambda event: self.inputMinX.setEnabled(event))
        self.checkMinY.toggled.connect(lambda event: self.inputMinY.setEnabled(event))
        self.checkMaxX.toggled.connect(lambda event: self.inputMaxX.setEnabled(event))
        self.checkMaxY.toggled.connect(lambda event: self.inputMaxY.setEnabled(event))

        self.buttonAddCompound.clicked.connect(self.add_compound_line)
        self.buttonRemoveCompound.clicked.connect(self.remove_compound_line)

        self.plotted_result_idx = 0

        # Check for updates
        self.json_client = JsonClient(self)
        self.json_client.get(QUrl(ROOT_URL).resolved(QUrl(VERSION_URL)))
        self.json_client.succeeded.connect(self.handle_version_json)

        # Component: (id, getter, setter)
        self.inputMap = {
            'checkSubtractBackground'        : (lambda : int(self.checkSubtractBackground.isChecked()), lambda i : self.checkSubtractBackground.setChecked(bool(i))),
            'checkSGGroup'                   : (lambda: int(self.groupSGFilter.isChecked()),
                                                    lambda i: self.groupSGFilter.setChecked(bool(i))),
            'checkBaselineGroup'             : (lambda: int(self.groupBaselineFilter.isChecked()),
                                                    lambda i: self.groupBaselineFilter.setChecked(bool(i))),
            'inputCandidates'                : (self.inputCandidates.value, self.inputCandidates.setValue),
            'checkMassStdev'                 : (self.checkMassStdev.isChecked, lambda v: self.checkMassStdev.setChecked(bool(v))),
            'inputMassStdev'                 : (self.inputMassStdev.text, self.inputMassStdev.setText),
            'inputMinIntensityExperimental'  : (self.inputMinIntensityExperimental.text, self.inputMinIntensityExperimental.setText),
            'inputMinIntensityTheoretical'   : (self.inputMinIntensityTheoretical.text, self.inputMinIntensityTheoretical.setText),
            'inputPath'                      : (self.inputPath.text, self.inputPath.setText),
            'inputPeakSeparation'            : (self.inputPeakSeparation.text, self.inputPeakSeparation.setText),
            'inputTolerance'                 : (self.inputTolerance.text, self.inputTolerance.setText),
            'inputOverlapFactor'             : (self.inputOverlapFactor.text, self.inputOverlapFactor.setText),
            'inputWindowWidth'               : (self.inputWindowWidth.text, self.inputWindowWidth.setText),
            'inputWindowMin'                 : (self.inputWindowMin.text, self.inputWindowMin.setText),
            'inputWindowMax'                 : (self.inputWindowMax.text, self.inputWindowMax.setText),
            'inputLinear'                    : (self.getScaleSelection, self.setScaleSelection),
            'searchWindowWidget'             : (self.searchWindowWidget.currentIndex, self.searchWindowWidget.setCurrentIndex),
            'spectrumTypeWidget'             : (self.spectrumTypeWidget.currentIndex, self.spectrumTypeWidget.setCurrentIndex),
            'centroidingAlgorithmWidget'     : (self.centroidingAlgorithmWidget.currentIndex, self.centroidingAlgorithmWidget.setCurrentIndex),
            'inputFrameLength'               : (self.inputFrameLength.value, self.inputFrameLength.setValue),
            'inputPolyOrder'                 : (self.inputPolyOrder.value, self.inputPolyOrder.setValue),
            'inputBaseline'                  : (self.inputBaseline.text, self.inputBaseline.setText),
            'inputSnRatio'                   : (self.inputSnRatio.text, self.inputSnRatio.setText),
            'inputCentroidSeparation'        : (self.inputCentroidSeparation.text, self.inputCentroidSeparation.setText),
            'inputCentroidPeakWidth'         : (self.inputCentroidPeakWidth.text, self.inputCentroidPeakWidth.setText),
            'inputCentroidSpacingDifference' : (self.inputCentroidSpacingDifference.text, self.inputCentroidSpacingDifference.setText),

            # Parameters for mixture search / mixture solver
            'mixtureModeWidget'              : (self.mixtureModeWidget.currentIndex, self.mixtureModeWidget.setCurrentIndex),
            'inputFormulaCompoundA'          : (self.inputFormulaCompoundA.text, self.inputFormulaCompoundA.setText),
            'inputFormulaCompoundB'          : (self.inputFormulaCompoundB.text, self.inputFormulaCompoundB.setText),
            'inputFractionCompoundA'         : (self.inputFractionCompoundA.text, self.inputFractionCompoundA.setText),
            'inputFractionCompoundB'         : (self.inputFractionCompoundB.text, self.inputFractionCompoundB.setText),
            'inputChargeCompoundA'           : (self.inputChargeCompoundA.value, self.inputChargeCompoundA.setValue),
            'inputChargeCompoundB'           : (self.inputChargeCompoundB.value, self.inputChargeCompoundB.setValue),
            'compoundLines'                  : (self.serialize_compound_lines, self.deserialize_compound_lines)
        }

        # Set the default compound if running for the first time
        self.compound_lines = [CompoundLine('HgI3', 1.0, 1)]

        # Initialize settings
        self.settings = QSettings("edemidov.com", "Mass Spec Processing")
        # self.settings.clear()
        self.load_defaults()

        self.layout_row_count = 2
        self.load_compound_lines()

    def toggleInputMassStdev(self, event):
        self.inputMassStdev.setEnabled(event)

    def handle_version_json(self, data):
        self.latest_major_version = data[0]['major']
        self.latest_minor_version = data[0]['minor']

        if data[0]['major'] > VERSION_MAJOR or (data[0]['major'] == VERSION_MAJOR and data[0]['minor'] > VERSION_MINOR):

            # Check if version has been skipped
            skipped_major_version = self.settings.value('skipped_major_version', 0, type=int)
            skipped_minor_version = self.settings.value('skipped_minor_version', 0, type=int)

            if data[0]['major'] > skipped_major_version or (
                    data[0]['major'] == skipped_major_version and data[0]['minor'] > skipped_minor_version):

                update_dialog = UpdateDialog(self.handle_skip_version, self,
                                             QUrl(ROOT_URL).resolved(QUrl(data[0]['release-notes'])),
                                             QUrl(data[0]['download-link']))
                update_dialog.exec()

    def handle_skip_version(self, dialog):
        self.settings.setValue('skipped_major_version', self.latest_major_version)
        self.settings.setValue('skipped_minor_version', self.latest_minor_version)
        dialog.close()

    def ask_save_json(self, parent=None):
        default_path = Path.cwd() / 'preset.json'

        filename, selected_filter = QFileDialog.getSaveFileName(
            parent,
            "Save JSON Preset",
            str(default_path),
            "JSON File (*.json);;All Files (*)"
        )

        if not filename:
            return None  # user cancelled

        # Ensure .xlsx extension
        if not filename.lower().endswith(".json"):
            filename += ".json"

        return filename

    def ask_load_json(self, parent=None):
        default_path = Path.cwd()

        filename, selected_filter = QFileDialog.getOpenFileName(
            parent,
            "Save JSON Preset",
            str(default_path),
            "JSON File (*.json);;All Files (*)"
        )

        if not filename:
            return None  # user cancelled

        # Ensure .xlsx extension
        if not filename.lower().endswith(".json"):
            filename += ".json"

        return filename

    def handle_save_preset(self):
        filename = self.ask_save_json()

        if filename is None:
            return

        try:
            # In particular, serialize_compound_lines() first synchronizes the
            # dynamic row widgets back into self.compound_lines.
            preset_object = {}
            for input_id, (getter, _setter) in self.inputMap.items():
                preset_object[input_id] = getter()
        except (ValueError, RuntimeError) as exc:
            QMessageBox.warning(
                self,
                "Cannot Save Preset",
                f"One or more compound rows contain invalid data.\n\n{exc}",
            )
            return

        with open(filename, 'w') as preset_file:
            json.dump(preset_object, preset_file, indent=4)

    def handle_load_preset(self):
        filename = self.ask_load_json()

        if filename is None:
            return

        with open(filename, 'r') as preset_file:
            preset_object = json.load(preset_file)

        compound_lines_loaded = False
        for input_id, (_getter, setter) in self.inputMap.items():
            if input_id in preset_object:
                setter(preset_object[input_id])
                if input_id == 'compoundLines':
                    compound_lines_loaded = True

        # The compound rows are dynamic widgets. Replacing self.compound_lines
        # is not enough: remove the old widgets before creating the preset rows.
        # Otherwise two widgets occupy each grid position and itemAtPosition()
        # can return the older, hidden widget.
        if compound_lines_loaded:
            self.rebuild_compound_lines()

    def serialize_compound_lines(self):
        # Always save what is currently visible in the compound row widgets,
        # rather than potentially stale values in self.compound_lines.
        self.parse_compound_data()

        return [
            {
                "formula": compound.formula,
                "fraction": compound.fraction,
                "charge": compound.charge,
            }
            for compound in self.compound_lines
        ]

    def deserialize_compound_lines(self, lst: list):
        self.compound_lines = [CompoundLine(**entry) for entry in lst]

    def parse_compound_data(self):
        layout = self.compoundScrollWidget.layout()

        for i, compound in enumerate(self.compound_lines):
            row = i + 1
            formula_item = layout.itemAtPosition(row, 0)
            fraction_item = layout.itemAtPosition(row, 1)
            charge_item = layout.itemAtPosition(row, 2)

            if formula_item is None or fraction_item is None or charge_item is None:
                raise RuntimeError(f"Compound row {i + 1} is missing a widget.")

            formula_edit = formula_item.widget()
            fraction_edit = fraction_item.widget()
            charge_edit = charge_item.widget()

            if formula_edit is None or fraction_edit is None or charge_edit is None:
                raise RuntimeError(f"Compound row {i + 1} is incomplete.")

            compound.formula = formula_edit.text().strip()
            compound.fraction = float(fraction_edit.text())
            compound.charge = int(charge_edit.value())

    def clear_compound_line_widgets(self):
        """Remove all dynamic compound-row widgets from the grid layout."""
        layout = self.compoundScrollWidget.layout()
        layout.removeWidget(self.compundControlWidget)

        # Iterate through layout items rather than grid positions. This also
        # removes duplicate/overlapping widgets left by an earlier preset load.
        for item_index in range(layout.count() - 1, -1, -1):
            item = layout.itemAt(item_index)
            widget = item.widget()
            if widget is None or widget is self.compundControlWidget:
                continue

            row, column, _row_span, _column_span = layout.getItemPosition(item_index)
            if row >= 1 and column in (0, 1, 2):
                layout.removeWidget(widget)
                widget.deleteLater()

        self.layout_row_count = 2
        layout.addWidget(self.compundControlWidget, 1, 0)
        layout.setRowStretch(1, 0)
        layout.setRowStretch(2, 1)
        self.enable_compound_removal_button()

    def rebuild_compound_lines(self):
        self.clear_compound_line_widgets()
        self.load_compound_lines()


    def enable_compound_removal_button(self):
        self.buttonRemoveCompound.setEnabled(self.layout_row_count >= 4)

    def append_compound_line(self, formula_edit, fraction_edit, charge_edit):
        self.compoundScrollWidget.layout().removeWidget(self.compundControlWidget)

        self.compoundScrollWidget.layout().addWidget(formula_edit, self.layout_row_count - 1, 0)
        self.compoundScrollWidget.layout().addWidget(fraction_edit, self.layout_row_count - 1, 1)
        self.compoundScrollWidget.layout().addWidget(charge_edit, self.layout_row_count - 1, 2)

        self.compoundScrollWidget.layout().addWidget(self.compundControlWidget, self.layout_row_count, 0)
        self.compoundScrollWidget.layout().setRowStretch(self.layout_row_count, 0)
        self.compoundScrollWidget.layout().setRowStretch(self.layout_row_count + 1, 1)
        self.layout_row_count += 1

        self.enable_compound_removal_button()

    def pop_compound_line(self):
        self.compoundScrollWidget.layout().removeWidget(self.compundControlWidget)

        self.layout_row_count -= 1

        for col in range(3):
            item = self.compoundScrollWidget.layout().itemAtPosition(self.layout_row_count - 1, col)
            if item is not None:
                widget = item.widget()
                self.compoundScrollWidget.layout().removeWidget(widget)
                if widget:
                    widget.deleteLater()

        self.compoundScrollWidget.layout().addWidget(self.compundControlWidget, self.layout_row_count, 0)
        self.compoundScrollWidget.layout().setRowStretch(self.layout_row_count, 0)
        self.compoundScrollWidget.layout().setRowStretch(self.layout_row_count + 1, 1)

        self.enable_compound_removal_button()

    def load_compound_lines(self):
        for line, i in zip(self.compound_lines, range(len(self.compound_lines))):

            formula_edit = QLineEdit(line.formula)
            fraction_edit = QLineEdit(str(line.fraction))
            charge_edit = QSpinBox(value=line.charge)
            charge_edit.setMinimum(1)
            charge_edit.setMaximum(99)

            # if i == len(self.compound_lines) - 1:
            #     fraction_edit.setEnabled(False)

            self.append_compound_line(formula_edit, fraction_edit, charge_edit)

    def ask_save_xlsx(self, parent=None):
        input_path = Path(self.inputPath.text())
        default_path = Path.cwd() / input_path.parent / input_path.stem
        default_path = default_path.with_name(default_path.stem + '_processed.xlsx')

        filename, selected_filter = QFileDialog.getSaveFileName(
            parent,
            "Save Excel File",
            str(default_path),
            "Excel Files (*.xlsx);;All Files (*)"
        )

        if not filename:
            return None  # user cancelled

        # Ensure .xlsx extension
        if not filename.lower().endswith(".xlsx"):
            filename += ".xlsx"

        return filename

    def handle_preview_centroided_spectrum(self):

        experimental_spectrum_path = Path(self.inputPath.text())

        try:
            spectrum_type_centroid = self.spectrumTypeWidget.currentIndex() == 0
            sn_ratio = float(self.inputSnRatio.text())
            sg_frame_length = int(self.inputFrameLength.value()) if self.groupSGFilter.isChecked() else None
            sg_poly_order = int(self.inputPolyOrder.value()) if self.groupSGFilter.isChecked() else None
            baseline_window = float(self.inputBaseline.text()) if self.groupBaselineFilter.isChecked() else None
            centroid_separation = float(self.inputCentroidSeparation.text())
            centroid_peak_width = float(self.inputCentroidPeakWidth.text())
            centroid_spacing_difference = float(self.inputCentroidSpacingDifference.text())
            minX = float(self.inputMinX.text()) if self.inputMinX.isEnabled() else None
            minY = float(self.inputMinY.text()) if self.inputMinY.isEnabled() else None
            maxX = float(self.inputMaxX.text()) if self.inputMaxX.isEnabled() else None
            maxY = float(self.inputMaxY.text()) if self.inputMaxY.isEnabled() else None
        except ValueError:
            self.textOutput.append('  ERROR parsing numeric parameters. Aborting...\n')
            return

        # Perform validation of inputs
        if sg_poly_order is not None and sg_frame_length is not None:
            if sg_poly_order >= sg_frame_length:
                self.textOutput.append('  S.G. frame length must be greater than S.G. polynomial order. Aborting...\n')
                return
            if sg_frame_length % 2 == 0:
                self.textOutput.append('  S.G. frame length must be an odd number. Aborting...\n')
                return
        if centroid_spacing_difference <= 1.0:
            self.textOutput.append('  Spacing difference must be greater than 1. Aborting...\n')
            return

        centroiding_hi_res = self.centroidingAlgorithmWidget.currentIndex() == 0

        # Load the experimental spectrum
        try:
            experimental_spectrum, profile_spectrum, smooth_spectrum = get_experimental_spectrum(
                experimental_spectrum_path, min_abs_intensity=0.0,
                spectrum_type_centroid=spectrum_type_centroid, centroiding_algorithm_hires=centroiding_hi_res, sn_ratio=sn_ratio,
                sg_poly_order=sg_poly_order, sg_frame_length=sg_frame_length,
                centroid_separation=centroid_separation, peak_width=centroid_peak_width, spacing_difference=centroid_spacing_difference, baseline_window=baseline_window)
        except FileNotFoundError:
            self.textOutput.append('  ERROR loading experimental spectrum (file not found). Aborting...\n')
            return
        except ValueError:
            self.textOutput.append('  ERROR loading experimental spectrum (parsing numeric values). Aborting...\n')
            return

        plot_dialog = CentroidedPlotDialog(experimental_spectrum, profile_spectrum, smooth_spectrum,
                                           (minX, maxX, minY, maxY), self)
        plot_dialog.exec()


    def handle_export(self):

        filename = self.ask_save_xlsx(self)

        if not filename:
            return

        ### Args to add to write_data_to_excel():
        # candidate_ranking
        # candidate_count

        # Compute average mass
        shift = self.search_results[self.plotted_result_idx].shift
        shifted_theoretical_spectrum = shift_spectrum(self.theoretical_spectrum, shift)

        average_mass = np.dot(shifted_theoretical_spectrum.mz, shifted_theoretical_spectrum.intensities / np.sum(
            shifted_theoretical_spectrum.intensities))

        if self.find_mixture_mode:
            compound_lines = self.compound_lines
        else:
            compound_lines = [
                CompoundLine(self.compound_a_formula, self.compound_a_fraction, self.compound_a_charge),
                CompoundLine(self.compound_b_formula, 1.0 - self.compound_a_fraction, self.compound_b_charge)
            ]

        # Export data
        result = write_data_to_excel(
            self.search_results[self.plotted_result_idx],
            self.plot_canvas.figure,
            average_mass,
            compound_lines,
            self.plotted_result_idx+1,
            len(self.search_results),
            self.min_rel_intensity_theoretical,
            self.min_abs_intensity_experimental,
            self.peak_separation,
            self.search_window_absolute,
            self.search_window_min,
            self.search_window_max,
            self.search_window_width,
            self.tolerance,
            self.estimate_background,
            self.spectrum_type_centroid,
            self.centroiding_hi_res,
            self.sn_ratio,
            self.sg_poly_order,
            self.sg_frame_length,
            self.centroid_separation,
            self.centroid_peak_width,
            self.centroid_spacing_difference,
            self.experimental_spectrum_path,
            self.theoretical_spectrum,
            self.experimental_spectrum,
            self.matched_theoretical_spectrum,
            self.matched_experimental_spectrum,
            filename,
            self.find_mixture_mode,
            (self.shifted_compound_a_spectrum if not self.find_mixture_mode else None),
            (self.shifted_compound_b_spectrum if not self.find_mixture_mode else None),
            (self.matched_compound_a_spectrum if not self.find_mixture_mode else None),
            (self.matched_compound_b_spectrum if not self.find_mixture_mode else None)
        )

        if not result:
            QMessageBox.critical(
                self,
                "Export Failed",
                "Could not save the Excel file.\n\nCheck file permissions."
            )


    def add_compound_line(self):
        formula_edit = QLineEdit()
        fraction_edit = QLineEdit()
        # fraction_edit.setEnabled(False)
        charge_edit = QSpinBox(value=1)
        charge_edit.setMinimum(1)
        charge_edit.setMaximum(99)

        self.compound_lines.append(CompoundLine(formula=None, fraction=None, charge=None))

        # Make the second to last compound fraction editable
        # self.compoundScrollWidget.layout().itemAtPosition(self.layout_row_count - 2, 1).widget().setEnabled(True)

        self.append_compound_line(formula_edit, fraction_edit, charge_edit)

    def remove_compound_line(self):
        self.compound_lines.pop()

        self.pop_compound_line()


    def update_candidate_switcher(self):
        self.buttonNextPlot.setEnabled(self.plotted_result_idx < len(self.search_results) - 1)
        self.buttonPreviousPlot.setEnabled(self.plotted_result_idx > 0)
        self.plotNumberLabel.setText(f'{self.plotted_result_idx + 1} / {len(self.search_results)}')

    def handle_next_plot(self):
        self.plot_canvas.reset()
        if self.plotted_result_idx < len(self.search_results) - 1:
            self.plotted_result_idx += 1
            self.plot_search_result(self.plotted_result_idx)
            self.update_candidate_switcher()

    def handle_prev_plot(self):
        self.plot_canvas.reset()
        if self.plotted_result_idx > 0:
            self.plotted_result_idx -= 1
            self.plot_search_result(self.plotted_result_idx)
            self.update_candidate_switcher()

    def update_progress(self, val: int):
        self.progressBar.setValue(val)
        self.progressBar.update()

    def load_defaults(self):
        for id in self.inputMap:
            g, s = self.inputMap[id]
            if self.settings.contains(id):
                s(self.settings.value(id))

    def save_defaults(self):
        for id in self.inputMap:
            g, s = self.inputMap[id]
            self.settings.setValue(id, g())

    def getScaleSelection(self) -> bool:
        return self.inputLinear.isChecked()

    def setScaleSelection(self, state):
        if state == 'true':
            self.inputLinear.setChecked(True)
        else:
            self.inputLog.setChecked(True)

    def reset_candidate_outputs(self):
        self.outputCandidateCosineScore.clear()
        self.outputCandidateMatchedPeaks.clear()
        self.outputCandidateAreaRatio.clear()
        self.outputCandidateRsq.clear()
        self.outputCandidateWeightedScore.clear()
        self.outputCandidateScalingFactor.clear()
        self.outputCandidateInverseScalingFactor.clear()
        self.outputCandidateShift.clear()
        self.outputCandidateAverageMass.clear()

    def plot_search_result(self, idx: int):
        score = self.search_results[idx].cosine_score
        matched_peaks = self.search_results[idx].match_count
        area_ratio = self.search_results[idx].area_ratio
        parity_plot_rsq = self.search_results[idx].parity_plot_rsq
        weighted_score = self.search_results[idx].weighted_score
        scaling_factor = self.search_results[idx].experimental_gain
        background = self.search_results[idx].experimental_background
        inverse_scaling_factor = 1.0 / scaling_factor
        shift = self.search_results[idx].shift
        tolerance = self.search_results[idx].tolerance
        experimental_gain = self.search_results[idx].experimental_gain

        if self.find_mixture_mode:
            shifted_theoretical_spectrum = shift_spectrum(self.theoretical_spectrum, shift)
        else:
            source_compound_a = dc_Spectrum.from_matchms_spectrum(
                shift_spectrum(self.compound_a_spectrum, shift)
            )
            source_compound_b = dc_Spectrum.from_matchms_spectrum(
                shift_spectrum(self.compound_b_spectrum, shift)
            )

            mixed = mix_spectra(
                source_compound_a,
                source_compound_b,
                self.compound_a_fraction,
                self.tolerance,
            )
            self.shifted_compound_a_spectrum, self.shifted_compound_b_spectrum = \
                align_compounds_to_mixed_spectrum(
                    source_compound_a,
                    source_compound_b,
                    mixed,
                )
            shifted_theoretical_spectrum = mixed.to_matchms_spectrum()

            # Scale component contributions after projecting both compounds onto
            # the exact mixed-spectrum index grid.
            self.shifted_compound_a_spectrum.intensity *= self.compound_a_fraction
            self.shifted_compound_b_spectrum.intensity *= (1.0 - self.compound_a_fraction)
            self.shifted_compound_a_spectrum = self.shifted_compound_a_spectrum.to_matchms_spectrum()
            self.shifted_compound_b_spectrum = self.shifted_compound_b_spectrum.to_matchms_spectrum()

        average_mass = np.dot(shifted_theoretical_spectrum.mz, shifted_theoretical_spectrum.intensities / np.sum(shifted_theoretical_spectrum.intensities))

        # Set the output fields under the plot
        self.outputCandidateCosineScore.setText(f'{score:.03f}')
        self.outputCandidateMatchedPeaks.setText(f'{matched_peaks} / {len(shifted_theoretical_spectrum.mz)}')
        self.outputCandidateAreaRatio.setText(f'{area_ratio:.03f}')
        self.outputCandidateRsq.setText(f'{parity_plot_rsq:.03f}')
        self.outputCandidateWeightedScore.setText(f'{weighted_score:.03f}')
        self.outputCandidateScalingFactor.setText(f'{scaling_factor:.03e}')
        self.outputCandidateInverseScalingFactor.setText(f'{inverse_scaling_factor:.03e}')
        self.outputCandidateShift.setText(f'{shift:.03f}')
        self.outputCandidateAverageMass.setText(f'{average_mass:.03f}')
        if self.estimate_background:
            self.outputCandidateBackground.setText(f'{background:.03f}')
        else:
            self.outputCandidateBackground.setText(f'N/A')

        # Reuse the exact index mapping produced during the search. These
        # indices refer to shifted_theoretical_spectrum and experimental_spectrum,
        # respectively. Do not sort the two arrays independently, because that
        # would break the theoretical-to-experimental peak correspondence.
        match = self.search_results[idx].match
        if match is None:
            return

        ref_idx = np.asarray(match.theoretical_idx, dtype=np.int64)
        exp_idx = np.asarray(match.experimental_idx, dtype=np.int64)

        if ref_idx.shape != exp_idx.shape:
            raise ValueError(
                f'Match index shape mismatch: {ref_idx.shape=} vs {exp_idx.shape=}'
            )

        if np.any(ref_idx < 0) or np.any(ref_idx >= len(shifted_theoretical_spectrum.mz)):
            raise IndexError(
                'Stored theoretical match index is outside the plotted spectrum: '
                f'max index={ref_idx.max(initial=-1)}, '
                f'spectrum size={len(shifted_theoretical_spectrum.mz)}'
            )

        if np.any(exp_idx < 0) or np.any(exp_idx >= len(self.experimental_spectrum.mz)):
            raise IndexError(
                'Stored experimental match index is outside the experimental spectrum: '
                f'max index={exp_idx.max(initial=-1)}, '
                f'spectrum size={len(self.experimental_spectrum.mz)}'
            )

        # Sorting by theoretical index is optional for display/export, but the
        # same permutation must be applied to both arrays.
        match_order = np.argsort(ref_idx)
        ref_idx = ref_idx[match_order]
        exp_idx = exp_idx[match_order]
        unmatched_ref_idx = np.array(sorted(set(range(len(shifted_theoretical_spectrum.mz))) - set(ref_idx)))

        if not self.find_mixture_mode:
            self.matched_compound_a_spectrum = Spectrum(
                self.shifted_compound_a_spectrum.mz[ref_idx].copy(),
                self.shifted_compound_a_spectrum.intensities[ref_idx].copy(),
                metadata={'id': 'experimental', 'precursor_mz': 0.0},
            )
            self.matched_compound_b_spectrum = Spectrum(
                self.shifted_compound_b_spectrum.mz[ref_idx].copy(),
                self.shifted_compound_b_spectrum.intensities[ref_idx].copy(),
                metadata={'id': 'experimental', 'precursor_mz': 0.0},
            )

        # Minimum index for ax_lo
        min_exp_idx_lo_plot = np.searchsorted(self.experimental_spectrum.mz, shifted_theoretical_spectrum.mz[0], side="left")
        if min(exp_idx) < min_exp_idx_lo_plot:
            min_exp_idx_lo_plot = min(exp_idx)

        # Maximum index for ax_lo
        max_exp_idx_lo_plot = np.searchsorted(self.experimental_spectrum.mz, shifted_theoretical_spectrum.mz[-1],
                                              side="right")
        if max(exp_idx) > max_exp_idx_lo_plot:
            max_exp_idx_lo_plot = max(exp_idx)

        if self.profile_spectrum:
            # Minimum profile index for ax_lo
            min_profile_exp_idx_lo_plot = np.searchsorted(self.profile_spectrum.mz, shifted_theoretical_spectrum.mz[0],
                                                  side="left")
            # if min(exp_idx) < min_profile_exp_idx_lo_plot:
            #     min_profile_exp_idx_lo_plot = min(exp_idx)

            # Maximum profile index for ax_lo
            max_profile_exp_idx_lo_plot = np.searchsorted(self.profile_spectrum.mz, shifted_theoretical_spectrum.mz[-1],
                                                  side="right")
            # if max(exp_idx) > max_profile_exp_idx_lo_plot:
            #     max_profile_exp_idx_lo_plot = max(exp_idx)


        if self.estimate_background:
            corrected_matched_experimental_spectrum = self.experimental_spectrum.intensities[exp_idx] - background
        else:
            corrected_matched_experimental_spectrum = self.experimental_spectrum.intensities[exp_idx]

        parity_plot_data = np.zeros((shifted_theoretical_spectrum.intensities.shape[0], 2))
        parity_plot_data[:, 0] = shifted_theoretical_spectrum.intensities
        parity_plot_data[ref_idx, 1] = experimental_gain * corrected_matched_experimental_spectrum

        parity_plot_order = np.argsort(parity_plot_data[:, 0])

        parity_plot_data[:, :] = parity_plot_data[parity_plot_order, :]

        max_value = np.max(parity_plot_data.flatten())
        if max_value < 1.0:
            max_value = 1.0

        self.plot_canvas.ax_right.set_xlim((-0.05, max_value + 0.05))
        self.plot_canvas.ax_right.set_ylim((-0.05, max_value + 0.05))

        self.plot_canvas.ax_right.plot([0, max_value], [0, max_value], '--k')
        self.plot_canvas.ax_right.plot(parity_plot_data[:, 0], parity_plot_data[:, 1], 'ok')

        # Generate spectra containing only the matched peaks. ref_idx indexes
        # shifted_theoretical_spectrum, not self.theoretical_spectrum. In mixture
        # solving mode those spectra can have different numbers of peaks.
        self.matched_theoretical_spectrum = Spectrum(
            shifted_theoretical_spectrum.mz[ref_idx].copy(),
            shifted_theoretical_spectrum.intensities[ref_idx].copy(),
            metadata={'id': 'theoretical', 'precursor_mz': 0.0},
        )
        self.matched_experimental_spectrum = Spectrum(
            self.experimental_spectrum.mz[exp_idx].copy(),
            corrected_matched_experimental_spectrum.copy(),
            metadata={'id': 'experimental', 'precursor_mz': 0.0},
        )

        self.plot_canvas.ax_hi.vlines(self.experimental_spectrum.mz[exp_idx], [0],
                     experimental_gain * corrected_matched_experimental_spectrum,
                     colors='red', alpha=0.5, linewidth=3.0)
        if self.find_mixture_mode:
            self.plot_canvas.ax_hi.vlines(shifted_theoretical_spectrum.mz[ref_idx], [0], shifted_theoretical_spectrum.intensities[ref_idx], colors='blue')
            if len(unmatched_ref_idx) > 0:
                self.plot_canvas.ax_hi.vlines(shifted_theoretical_spectrum.mz[unmatched_ref_idx], [0],
                                              shifted_theoretical_spectrum.intensities[unmatched_ref_idx], colors='blue', ls='--')
        else:
            self.plot_canvas.ax_hi.vlines(self.shifted_compound_a_spectrum.mz, [0],
                                          self.shifted_compound_a_spectrum.intensities, colors='blue')
            self.plot_canvas.ax_hi.vlines(self.shifted_compound_a_spectrum.mz, self.shifted_compound_a_spectrum.intensities,
                                          self.shifted_compound_b_spectrum.intensities + self.shifted_compound_a_spectrum.intensities, colors='cyan')


        # Plot profile on ax_lo, if available
        if self.profile_spectrum:
            self.plot_canvas.ax_lo.plot(self.profile_spectrum.mz[min_profile_exp_idx_lo_plot:max_profile_exp_idx_lo_plot+1],
                                        experimental_gain * self.profile_spectrum.intensities[min_profile_exp_idx_lo_plot:max_profile_exp_idx_lo_plot+1], '-k')

        if self.estimate_background:
            self.plot_canvas.ax_lo.vlines(self.experimental_spectrum.mz[min_exp_idx_lo_plot:max_exp_idx_lo_plot+1], [0],
                     experimental_gain * (self.experimental_spectrum.intensities[min_exp_idx_lo_plot:max_exp_idx_lo_plot+1] - background),
                     colors='red', alpha=0.5, linewidth=3.0)
        else:
            self.plot_canvas.ax_lo.vlines(self.experimental_spectrum.mz[min_exp_idx_lo_plot:max_exp_idx_lo_plot + 1],
                                          [0],
                                          experimental_gain * (self.experimental_spectrum.intensities[
                                                               min_exp_idx_lo_plot:max_exp_idx_lo_plot + 1]),
                                          colors='red', alpha=0.5, linewidth=3.0)

        if self.find_mixture_mode:
            self.plot_canvas.ax_lo.vlines(shifted_theoretical_spectrum.mz, [0], shifted_theoretical_spectrum.intensities, colors='blue')
        else:
            self.plot_canvas.ax_lo.vlines(self.shifted_compound_a_spectrum.mz, [0],
                                          self.shifted_compound_a_spectrum.intensities, colors='blue')
            self.plot_canvas.ax_lo.vlines(self.shifted_compound_a_spectrum.mz, self.shifted_compound_a_spectrum.intensities,
                                          self.shifted_compound_b_spectrum.intensities + self.shifted_compound_a_spectrum.intensities,
                                          colors='cyan')

        self.update_ax_lo_scale()

        if self.find_mixture_mode:
            legend_entries = ['Experimental', 'Theoretical']
            if len(unmatched_ref_idx) > 0:
                legend_entries.append('Unmatched theoretical')
        else:
            legend_entries = ['Experimental', 'Theoretical (compound #1)', 'Theoretical (compound #2)']

        self.plot_canvas.figure.legend(legend_entries,
            loc='upper left',
            bbox_to_anchor=(0.60, 1.0),
            bbox_transform=self.plot_canvas.figure.transFigure)

        self.plot_canvas.draw()


    def output_error(self, message: str):

        self.textOutput.append(f'Search failed with the following error:\n"{message}"')

        self.buttonRun.setEnabled(True)
        self.buttonExport.setEnabled(True)
        self.buttonPreviewCentroided.setEnabled(True)
        self.progressBar.setValue(0)
        self.progressBar.update()


    def output_results(self, results_dict: dict[str, list[SearchResult] | float]):

        search_results = results_dict['top_candidates']
        self.search_results = results_dict['top_candidates'].copy()

        self.compound_a_fraction = results_dict['compound_a_fraction']
        self.inputFractionCompoundA.setText(f'{self.compound_a_fraction:.03f}')
        self.inputFractionCompoundA.update()

        for idx in range(len(search_results)):

            shift = search_results[idx].shift
            tolerance = search_results[idx].tolerance
            match_count = search_results[idx].match_count
            cosine_score = search_results[idx].cosine_score
            weighted_score = search_results[idx].weighted_score
            experimental_gain = search_results[idx].experimental_gain
            parity_plot_rsq = search_results[idx].parity_plot_rsq
            area_ratio = search_results[idx].area_ratio
            experimental_background = search_results[idx].experimental_background
            sn_ratio = search_results[idx].sn_ratio
            rms_mz_offset = search_results[idx].rms_mz_offset

            if self.find_mixture_mode:
                shifted_theoretical_spectrum = shift_spectrum(self.theoretical_spectrum, shift)
                compound_label = self.theoretical_spectrum.get('id')
            else:
                self.shifted_compound_a_spectrum = dc_Spectrum.from_matchms_spectrum(
                    shift_spectrum(self.compound_a_spectrum, shift))
                self.shifted_compound_b_spectrum = dc_Spectrum.from_matchms_spectrum(
                    shift_spectrum(self.compound_b_spectrum, shift))
                shifted_theoretical_spectrum = mix_spectra(
                    self.shifted_compound_a_spectrum,
                    self.shifted_compound_b_spectrum,
                    self.compound_a_fraction,
                    self.tolerance,
                ).to_matchms_spectrum()

                compound_label = f'{self.compound_a_fraction:.03f}*{self.compound_a_formula} + {(1.0 - self.compound_a_fraction):.03f}*{self.compound_b_formula}'


            self.textOutput.append(10 * '-' + ' ' + compound_label + f' candidate {idx+1} / {self.n_candidates} ' + 10 * '-')

            self.textOutput.append(f'  Cosine score [c]: {cosine_score:.03e}')
            self.textOutput.append(
                f'  Matched peaks [n / N]: {match_count} / {len(shifted_theoretical_spectrum.mz)}')
            self.textOutput.append(f'  Area ratio [a / A]: {area_ratio:.03e}')
            self.textOutput.append(f'  Parity plot R^2: {parity_plot_rsq:.03f}')
            self.textOutput.append(f'  Weighted score [c * R^2 * (a / A)^3 * (n / N)^3]: {weighted_score:.03e}')
            self.textOutput.append(f'  Scaling factor [k]: {experimental_gain:.03e}')
            self.textOutput.append(f'  Inverse scaling factor [1 / k]: {1.0 / experimental_gain:.03e}')
            # self.textOutput.append(f'  Shift scan range: {min_shift:.03f}:{tolerance}:{max_shift:.03f} amu')
            self.textOutput.append(f'  Shift applied to theoretical spectrum: {shift:.03f} amu')
            self.textOutput.append(f'  Average mass: {np.dot(shifted_theoretical_spectrum.mz, shifted_theoretical_spectrum.intensities / np.sum(shifted_theoretical_spectrum.intensities)):.03f} amu')
            self.textOutput.append(f'  Signal to noise ratio: {sn_ratio:.03f}')
            self.textOutput.append(f'  R.M.S. m/z offset: {rms_mz_offset:.03e} amu')
            if self.estimate_background:
                self.textOutput.append(
                    f'  Background signal: {experimental_background:.03f}\n')
            else:
                self.textOutput.append(
                    f'  Background signal: N/A\n')

        self.plotted_result_idx = 0
        self.plot_search_result(0)
        self.update_candidate_switcher()

        self.buttonRun.setEnabled(True)
        self.buttonExport.setEnabled(True)
        self.buttonPreviewCentroided.setEnabled(True)
        self.progressBar.setValue(0)
        self.progressBar.update()

    def update_ax_lo_scale(self):
        if self.inputLinear.isChecked():
            self.plot_canvas.ax_lo.set_yscale('linear')
            self.plot_canvas.ax_lo.autoscale(enable=True, axis='y')
        else:
            self.plot_canvas.ax_lo.set_yscale('log')
            self.plot_canvas.ax_lo.set_ylim(bottom=1.0e-2)

        self.plot_canvas.draw()

    def handle_search(self):

        self.plot_canvas.reset()
        self.reset_candidate_outputs()
        self.buttonNextPlot.setEnabled(False)
        self.buttonPreviousPlot.setEnabled(False)
        self.buttonExport.setEnabled(False)
        self.buttonPreviousPlot.setEnabled(False)

        self.plot_canvas.draw()

        self.textOutput.append(f'Processing run started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n')

        try:
            self.tolerance = float(self.inputTolerance.text())
            self.overlap_factor = float(self.inputOverlapFactor.text())
            if self.overlap_factor < 1.0:
                self.textOutput.append('  ERROR Tol. overlap factor must be greater than or equal to 1. Aborting...\n')

            self.min_rel_intensity_theoretical = float(self.inputMinIntensityTheoretical.text())
            self.min_abs_intensity_experimental = float(self.inputMinIntensityExperimental.text())

            if self.checkMassStdev.isChecked():
                self.mass_stdev = float(self.inputMassStdev.text())
            else:
                self.mass_stdev = None

            self.peak_separation = float(self.inputPeakSeparation.text())
            self.search_window_width = float(self.inputWindowWidth.text())
            self.search_window_min = float(self.inputWindowMin.text())
            self.search_window_max = float(self.inputWindowMax.text())
            self.sn_ratio = float(self.inputSnRatio.text())
            self.sg_frame_length = int(self.inputFrameLength.value()) if self.groupSGFilter.isChecked() else None
            self.sg_poly_order = int(self.inputPolyOrder.value()) if self.groupSGFilter.isChecked() else None
            self.baseline_window = float(self.inputBaseline.text()) if self.groupBaselineFilter.isChecked() else None
            self.centroid_separation = float(self.inputCentroidSeparation.text())
            self.centroid_peak_width = float(self.inputCentroidPeakWidth.text())
            self.centroid_spacing_difference = float(self.inputCentroidSpacingDifference.text())
            self.n_candidates = int(self.inputCandidates.value())

            # Parameters for mixture solver
            self.compound_a_fraction = float(self.inputFractionCompoundA.text())
            self.compound_a_charge = int(self.inputChargeCompoundA.text())
            self.compound_b_charge = int(self.inputChargeCompoundB.value())

        except ValueError:
            self.textOutput.append('  ERROR parsing numeric parameters. Aborting...\n')
            return

        # Validate Sav-Gol filter parameters and provide more specific error messages
        if self.sg_poly_order is not None and self.sg_frame_length is not None:
            if self.sg_poly_order >= self.sg_frame_length:
                self.textOutput.append('  S.G. frame length must be greater than S.G. polynomial order. Aborting...\n')
                return
            if self.sg_frame_length % 2 == 0:
                self.textOutput.append('  S.G. frame length must be an odd number. Aborting...\n')
                return
        if self.centroid_spacing_difference <= 1.0:
            self.textOutput.append('  Spacing difference must be greater than 1. Aborting...\n')
            return

        # Validate compound A fraction
        if self.compound_a_fraction < 0.0 or self.compound_a_fraction > 1.0:
            self.textOutput.append('  Compound A fraction must be between 0 and 1. Aborting...\n')
            return

        self.search_window_absolute = self.searchWindowWidget.currentIndex() == 0
        self.spectrum_type_centroid = self.spectrumTypeWidget.currentIndex() == 0
        self.centroiding_hi_res = self.centroidingAlgorithmWidget.currentIndex() == 0
        self.find_mixture_mode = self.mixtureModeWidget.currentIndex() == 0

        self.experimental_spectrum_path = Path(self.inputPath.text())

        # Parameters for mixture solver
        self.compound_a_formula = self.inputFormulaCompoundA.text()
        self.compound_b_formula = self.inputFormulaCompoundB.text()

        # Parse components, fractions, and charges from the form
        try:
            self.parse_compound_data()
        except ValueError:
            self.textOutput.append('  ERROR parsing numeric parameters. Aborting...\n')
            return

        # Generate a theoretical spectrum for every compound that needs to be matched
        try:
            self.theoretical_spectrum = get_mixed_theoretical_spectrum(self.compound_lines, min_rel_intensity=self.min_rel_intensity_theoretical, min_peak_separation=self.peak_separation)
            self.compound_a_spectrum = get_theoretical_spectrum(self.compound_a_formula, self.compound_a_charge,
                                                                min_rel_intensity=self.min_rel_intensity_theoretical,
                                                                min_peak_separation=self.peak_separation)
            self.compound_b_spectrum = get_theoretical_spectrum(self.compound_b_formula, self.compound_b_charge,
                                                                min_rel_intensity=self.min_rel_intensity_theoretical,
                                                                min_peak_separation=self.peak_separation)

            # self.theoretical_spectrum = get_theoretical_spectrum(self.compound_lines[0].formula, min_rel_intensity=min_rel_intensity_theoretical, min_peak_separation=peak_separation, charge=self.compound_lines[0].charge)
        except ValueError:
            self.textOutput.append('  ERROR parsing chemical formulas. Aborting...\n')
            return

        # Load the experimental spectrum
        try:
            self.experimental_spectrum, self.profile_spectrum, self.smooth_spectrum = get_experimental_spectrum(
                self.experimental_spectrum_path,
                min_abs_intensity=self.min_abs_intensity_experimental,
                spectrum_type_centroid=self.spectrum_type_centroid,
                centroiding_algorithm_hires=self.centroiding_hi_res,
                sn_ratio=self.sn_ratio,
                sg_poly_order=self.sg_poly_order,
                sg_frame_length=self.sg_frame_length,
                centroid_separation=self.centroid_separation,
                peak_width=self.centroid_peak_width,
                spacing_difference=self.centroid_spacing_difference
            )
        except FileNotFoundError:
            self.textOutput.append('  ERROR loading experimental spectrum (file not found). Aborting...\n')
            return
        except ValueError:
            self.textOutput.append('  ERROR loading experimental spectrum (parsing numeric values). Aborting...\n')
            return

        self.estimate_background = self.checkSubtractBackground.isChecked()

        # Validation of user inputs passed, save...
        self.save_defaults()

        # Worder thread starts here...
        self.thread = QThread()
        self.worker = SearchWorker(
            estimate_background=self.estimate_background,
            theoretical_spectrum=self.theoretical_spectrum,
            mass_stdev=self.mass_stdev,
            experimental_spectrum=self.experimental_spectrum,
            search_window_absolute=self.search_window_absolute,
            search_window_min=self.search_window_min,
            search_window_max=self.search_window_max,
            search_window_width=self.search_window_width,
            tolerance=self.tolerance,
            overlap_factor=self.overlap_factor,
            n_candidates=self.n_candidates,
            spectrum_type_centroid=self.spectrum_type_centroid,
            sn_ratio=self.sn_ratio,
            sg_poly_order=self.sg_poly_order,
            sg_frame_length=self.sg_frame_length,
            centroid_separation=self.centroid_separation,
            # Mixture solver parameters
            find_mixture_mode=self.find_mixture_mode,
            compound_a_spectrum=self.compound_a_spectrum,
            compound_b_spectrum=self.compound_b_spectrum,
            compound_a_fraction=self.compound_a_fraction
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.transmit_result.connect(self.output_results)
        self.worker.transmit_failure.connect(self.output_error)
        self.worker.finished.connect(self.thread.quit)
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

        # Set the UI to run in progress state
        self.buttonRun.setEnabled(False)


if __name__ == "__main__":
    if PYI:
        pyi_splash.close()

    app = QtWidgets.QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
