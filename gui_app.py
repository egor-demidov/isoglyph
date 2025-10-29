import sys
import matplotlib

matplotlib.use('qtagg')

from PyQt6 import QtWidgets, uic
from PyQt6.QtCore import QSettings, QObject, QThread, pyqtSignal

from MainWindow import Ui_MainWindow

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from pathlib import Path
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs, score_best_matches
import numpy as np
from datetime import datetime
from time import sleep

PYI = False
if PYI:
    import pyi_splash


from gui_processing_logic import get_experimental_spectrum, get_theoretical_spectrum, shift_spectrum

# Command to package app:
# pyinstaller --onefile --noconsole --exclude PyQt5 --splash .\splash.png .\gui_app.py

VERSION_STRING = '1.3'

class MplCanvas(FigureCanvasQTAgg):

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 6), dpi=100)
        gs = GridSpec(2, 2, figure=self.fig)

        self.ax_hi = self.fig.add_subplot(gs[0, 0])
        self.ax_lo = self.fig.add_subplot(gs[1, 0])
        self.ax_right = self.fig.add_subplot(gs[:, 1])

        self.ax_right.set_aspect('equal')

        self.fig.legend(['Experimental', 'Theoretical'])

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


class SearchWorker(QObject):

    finished = pyqtSignal()
    progress = pyqtSignal(int)

    def run(self):
        for i in range(5):
            sleep(1)
            self.progress.emit(i + 1)
            print('Slept..')
        self.finished.emit()

class MainWindow(QtWidgets.QMainWindow, Ui_MainWindow):

    def __init__(self, *args, obj=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.setupUi(self)

        self.window().setWindowTitle(self.window().windowTitle().title() + ' v' + VERSION_STRING)

        self.plot_canvas = MplCanvas(self.plotWidget)
        # self.plot_canvas.axes.plot([0, 1, 2, 3, 4], [10, 1, 20, 3, 40])

        # layout = QtWidgets.QVBoxLayout()
        self.plotWidget.layout().addWidget(self.plot_canvas)
        # self.plotWidget.setLayout(layout)

        self.buttonRun.clicked.connect(self.handle_search)
        self.inputLinear.toggled.connect(self.update_ax_lo_scale)

        # Component: (id, getter, setter)
        self.inputMap = {
            'inputCharge'                    : (self.inputCharge.value, self.inputCharge.setValue),
            'inputCompounds'                 : (self.inputCompounds.text, self.inputCompounds.setText),
            'inputMinIntensityExperimental'  : (self.inputMinIntensityExperimental.text, self.inputMinIntensityExperimental.setText),
            'inputMinIntensityTheoretical'   : (self.inputMinIntensityTheoretical.text, self.inputMinIntensityTheoretical.setText),
            'inputPath'                      : (self.inputPath.text, self.inputPath.setText),
            'inputPeakSeparation'            : (self.inputPeakSeparation.text, self.inputPeakSeparation.setText),
            'inputTolerance'                 : (self.inputTolerance.text, self.inputTolerance.setText),
            'inputWindowWidth'               : (self.inputWindowWidth.text, self.inputWindowWidth.setText),
            'inputWindowMin'                 : (self.inputWindowMin.text, self.inputWindowMin.setText),
            'inputWindowMax'                 : (self.inputWindowMax.text, self.inputWindowMax.setText),
            'inputLinear'                    : (self.getScaleSelection, self.setScaleSelection),
            'searchWindowWidget'             : {self.searchWindowWidget.currentIndex, self.searchWindowWidget.setCurrentIndex}
        }

        # Initialize settings
        self.settings = QSettings("edemidov.com", "Mass Spec Processing")
        #self.settings.clear()
        self.load_defaults()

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

    def update_ax_lo_scale(self):
        if self.inputLinear.isChecked():
            self.plot_canvas.ax_lo.set_yscale('linear')
            self.plot_canvas.ax_lo.autoscale(enable=True, axis='y')
        else:
            self.plot_canvas.ax_lo.set_yscale('log')
            self.plot_canvas.ax_lo.set_ylim(bottom=1.0e-2)

        self.plot_canvas.draw()

    def handle_search(self):

        self.thread = QThread()
        self.worker = SearchWorker()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

        self.plot_canvas.reset()

        self.plot_canvas.draw()

        self.textOutput.append(f'Processing run started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}')

        try:
            tolerance = float(self.inputTolerance.text())
            min_rel_intensity_theoretical = float(self.inputMinIntensityTheoretical.text())
            min_abs_intensity_experimental = float(self.inputMinIntensityExperimental.text())
            peak_separation = float(self.inputPeakSeparation.text())
            search_window_width = float(self.inputWindowWidth.text())
            search_window_min = float(self.inputWindowMin.text())
            search_window_max = float(self.inputWindowMax.text())
            charge = float(self.inputCharge.text())
        except ValueError:
            self.textOutput.append('  ERROR parsing numeric parameters. Aborting...\n')
            return

        search_window_absolute = self.searchWindowWidget.currentIndex() == 0

        experimental_spectrum_path = Path(self.inputPath.text())
        compound_to_match = self.inputCompounds.text()

        # Generate a theoretical spectrum for every compound that needs to be matched
        try:
            theoretical_spectrum = get_theoretical_spectrum(compound_to_match, min_rel_intensity=min_rel_intensity_theoretical, min_peak_separation=peak_separation, charge=charge)
        except ValueError:
            self.textOutput.append('  ERROR parsing chemical formulas. Aborting...\n')
            return

        # Load the experimental spectrum
        try:
            experimental_spectrum = get_experimental_spectrum(experimental_spectrum_path, min_abs_intensity=min_abs_intensity_experimental)
        except FileNotFoundError:
            self.textOutput.append('  ERROR loading experimental spectrum (file not found). Aborting...\n')
            return
        except ValueError:
            self.textOutput.append('  ERROR loading experimental spectrum (parsing numeric values). Aborting...\n')
            return

        # Validation of user inputs passed, save...
        self.save_defaults()

        if search_window_absolute:
            shifts = np.arange(search_window_min - theoretical_spectrum.mz[0], search_window_max - theoretical_spectrum.mz[0] + tolerance, tolerance)
        else:
            shifts = np.arange(-search_window_width / 2.0, search_window_width / 2.0 + tolerance, tolerance)
        cosine_scores = np.zeros(shifts.shape)
        match_counts = np.zeros(shifts.shape, dtype=np.int64)
        experimental_gains = np.zeros(shifts.shape)
        area_ratios = np.zeros(shifts.shape)
        rsqs = np.zeros(shifts.shape)

        for i, shift in zip(range(len(shifts)), shifts):

            shifted_theoretical_spectrum = shift_spectrum(theoretical_spectrum, shift)
            # result = similarity_object.pair(experimental_spectrum, shifted_theoretical_spectrum)
            matching_pairs_scores = collect_peak_pairs(shifted_theoretical_spectrum.peaks.to_numpy,
                                                       experimental_spectrum.peaks.to_numpy,
                                                       tolerance=tolerance)
            if matching_pairs_scores is None:
                cosine_scores[i] = 0.0
                match_counts[i] = 0
                experimental_gains[i] = 0.0
            else:
                matching_pairs_scores = matching_pairs_scores[
                                        np.argsort(matching_pairs_scores[:, 2], kind="mergesort")[::-1],
                                        :]
                score, n_matches = score_best_matches(matching_pairs_scores, shifted_theoretical_spectrum.peaks.to_numpy, experimental_spectrum.peaks.to_numpy)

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

                # Custom way to compute cosine score
                cosine_scores[i] = (np.dot(experimental_spectrum.intensities[exp_idx], shifted_theoretical_spectrum.intensities[ref_idx]) /
                                    np.linalg.norm(shifted_theoretical_spectrum.intensities[ref_idx]) /
                                    np.linalg.norm(experimental_spectrum.intensities[exp_idx]))

                gain = np.sum(experimental_spectrum.intensities[exp_idx] * shifted_theoretical_spectrum.intensities[ref_idx]) / np.sum(experimental_spectrum.intensities[exp_idx] ** 2.0)

                experimental_gains[i] = gain

                theoretical_matched_peak_area = np.sum(shifted_theoretical_spectrum.intensities[ref_idx])
                experimental_matched_peak_area = gain * np.sum(experimental_spectrum.intensities[exp_idx])

                area_ratios[i] = experimental_matched_peak_area / theoretical_matched_peak_area

                parity_plot_data = np.zeros((shifted_theoretical_spectrum.intensities.shape[0], 2))
                parity_plot_data[:, 0] = shifted_theoretical_spectrum.intensities
                parity_plot_data[ref_idx, 1] = gain * experimental_spectrum.intensities[exp_idx]

                parity_plot_order = np.argsort(parity_plot_data[:, 0])

                parity_plot_data[:, :] = parity_plot_data[parity_plot_order, :]

                parity_plot_rsq = 1.0 - np.sum((parity_plot_data[:, 1] - parity_plot_data[:, 0]) ** 2.0) / np.sum(
                    (parity_plot_data[:, 1] - np.mean(parity_plot_data[:, 1])) ** 2.0)

                rsqs[i] = parity_plot_rsq

                # if area_ratios[i] < 0.5:
                #     area_ratios[i] = 0.0

        weighted_scores = cosine_scores * area_ratios ** 3.0 * rsqs * (np.asarray(match_counts, dtype=np.float64) / float(len(theoretical_spectrum.mz))) ** 3.0

        best_match_index = np.argmax(weighted_scores)
        shifted_theoretical_spectrum = shift_spectrum(theoretical_spectrum, shifts[best_match_index])

        matching_pairs_scores = collect_peak_pairs(shifted_theoretical_spectrum.peaks.to_numpy, experimental_spectrum.peaks.to_numpy,
                                                   tolerance=tolerance)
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

        ref_idx = np.array(ref_idx, dtype=np.int64)
        exp_idx = np.array(exp_idx, dtype=np.int64)

        experimental_gain = experimental_gains[best_match_index]

        parity_plot_data = np.zeros((shifted_theoretical_spectrum.intensities.shape[0], 2))
        parity_plot_data[:, 0] = shifted_theoretical_spectrum.intensities
        parity_plot_data[ref_idx, 1] = experimental_gain * experimental_spectrum.intensities[exp_idx]

        parity_plot_order = np.argsort(parity_plot_data[:, 0])

        parity_plot_data[:, :] = parity_plot_data[parity_plot_order, :]

        parity_plot_rsq = 1.0 - np.sum((parity_plot_data[:, 1] - parity_plot_data[:, 0]) ** 2.0) / np.sum((parity_plot_data[:, 1] - np.mean(parity_plot_data[:, 1])) ** 2.0)

        self.textOutput.append(10 * '-' + ' ' + theoretical_spectrum.get('id') + ' ' + 10 * '-')

        self.textOutput.append(f'  Cosine score [c]: {cosine_scores[best_match_index]:.03e}')
        self.textOutput.append(
            f'  Matched peaks [n / N]: {match_counts[best_match_index]} / {len(theoretical_spectrum.mz)}')
        self.textOutput.append(f'  Area ratio [a / A]: {area_ratios[best_match_index]:.03e}')
        self.textOutput.append(f'  Parity plot R^2: {parity_plot_rsq:.03f}')
        self.textOutput.append(f'  Weighted score [c * R^2 * (a / A)^3 * (n / N)^3]: {weighted_scores[best_match_index]:.03e}')
        self.textOutput.append(f'  Scaling factor [k]: {experimental_gains[best_match_index]:.03e}')
        self.textOutput.append(f'  Inverse scaling factor [1 / k]: {1.0 / experimental_gains[best_match_index]:.03e}')
        self.textOutput.append(f'  Shift scan range: {shifts[0]:.03f}:{tolerance}:{shifts[-1]:.03f} amu')
        self.textOutput.append(f'  Shift applied to theoretical spectrum: {shifts[best_match_index]:.03f} amu\n')

        max_value = np.max(parity_plot_data.flatten())
        if max_value < 1.0:
            max_value = 1.0

        self.plot_canvas.ax_right.set_xlim((-0.05, max_value + 0.05))
        self.plot_canvas.ax_right.set_ylim((-0.05, max_value + 0.05))

        self.plot_canvas.ax_right.plot([0, max_value], [0, max_value], '--k')
        self.plot_canvas.ax_right.plot(parity_plot_data[:, 0], parity_plot_data[:, 1], 'ok')

        self.plot_canvas.ax_hi.vlines(experimental_spectrum.mz[exp_idx], [0],
                     experimental_gain * experimental_spectrum.intensities[exp_idx],
                     colors='red', alpha=0.5, linewidth=3.0)
        self.plot_canvas.ax_hi.vlines(shifted_theoretical_spectrum.mz, [0], shifted_theoretical_spectrum.intensities, colors='blue')

        self.plot_canvas.ax_lo.vlines(experimental_spectrum.mz[min(exp_idx):max(exp_idx)+1], [0],
                     experimental_gain * experimental_spectrum.intensities[min(exp_idx):max(exp_idx)+1],
                     colors='red', alpha=0.5, linewidth=3.0)
        self.plot_canvas.ax_lo.vlines(shifted_theoretical_spectrum.mz, [0], shifted_theoretical_spectrum.intensities, colors='blue')

        self.update_ax_lo_scale()

        self.plot_canvas.figure.legend(['Experimental', 'Theoretical'])

        self.plot_canvas.draw()

if __name__ == "__main__":
    if PYI:
        pyi_splash.close()

    app = QtWidgets.QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
