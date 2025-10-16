import sys
import matplotlib
matplotlib.use('qtagg')

from PyQt5 import QtWidgets, uic

from MainWindow import Ui_MainWindow

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from pathlib import Path
from matchms.similarity.spectrum_similarity_functions import collect_peak_pairs
from scipy.optimize import minimize
from matchms.similarity import CosineGreedy
import numpy as np

PYI = False
if PYI:
    import pyi_splash


from gui_processing_logic import get_experimental_spectrum, get_theoretical_spectrum, shift_spectrum

# Command to package app:
# pyinstaller --onefile --noconsole --exclude PyQt6 --splash .\splash.png .\gui_app.py

VERSION_STRING = '1.1'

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

    def handle_search(self):

        self.plot_canvas.reset()

        self.plot_canvas.draw()

        try:
            tolerance = float(self.inputTolerance.text())
            min_rel_intensity = float(self.inputMinIntensity.text())
            search_window = float(self.inputWindow.text())
        except ValueError:
            self.textOutput.append('ERROR parsing numeric parameters. Aborting...')
            return

        experimental_spectrum_path = Path(self.inputPath.text())
        compound_to_match = self.inputCompounds.text()

        # Generate a theoretical spectrum for every compound that needs to be matched
        try:
            theoretical_spectrum = get_theoretical_spectrum(compound_to_match)
        except ValueError:
            self.textOutput.append('ERROR parsing chemical formulas. Aborting...')
            return

        # Load the experimental spectrum
        try:
            experimental_spectrum = get_experimental_spectrum(self.inputPath.text(), min_rel_intensity)
        except FileNotFoundError:
            self.textOutput.append('ERROR loading experimental spectrum (file not found). Aborting...')
            return
        except ValueError:
            self.textOutput.append('ERROR loading experimental spectrum (parsing numeric values). Aborting...')
            return

        similarity_object = CosineGreedy(tolerance=tolerance, mz_power=0.0, intensity_power=1.0)

        self.textOutput.append(f'Attempting theoretical spectrum shifts from {-search_window/2.0} to {search_window/2.0} in increments of {tolerance} to find the best fit...')

        shifts = np.arange(-search_window / 2.0, search_window / 2.0 + tolerance, tolerance)
        cosine_scores = np.zeros(shifts.shape)
        match_counts = np.zeros(shifts.shape, dtype=np.int64)

        for i, shift in zip(range(len(shifts)), shifts):

            shifted_theoretical_spectrum = shift_spectrum(theoretical_spectrum, shift)
            result = similarity_object.pair(experimental_spectrum, shifted_theoretical_spectrum)
            score, n_matches = result['score'], result['matches']

            cosine_scores[i] = score
            match_counts[i] = n_matches

        weighted_scores = cosine_scores * (np.asarray(match_counts, dtype=np.float64) / float(len(theoretical_spectrum.mz))) ** 3.0

        best_match_index = np.argmax(weighted_scores)
        shifted_theoretical_spectrum = shift_spectrum(theoretical_spectrum, shifts[best_match_index])

        self.textOutput.append(10 * '-' + ' ' + theoretical_spectrum.get('id') + ' ' + 10 * '-')

        self.textOutput.append(f'  Cosine score [c]: {cosine_scores[best_match_index]:.03f}')
        self.textOutput.append(f'  Matched peaks [n / N]: {match_counts[best_match_index]} / {len(theoretical_spectrum.mz)}')
        self.textOutput.append(f'  Weighted score [c * (n / N)^3]: {weighted_scores[best_match_index]:.03f}')
        self.textOutput.append(f'  Shift applied to theoretical spectrum: {shifts[best_match_index]:.03f} amu')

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

        optfun = lambda x: np.sum((shifted_theoretical_spectrum.intensities[ref_idx] - x[0] * experimental_spectrum.intensities[exp_idx]) ** 2.0)

        experimental_gain = minimize(optfun, [1.0]).x[0]

        parity_plot_data = np.zeros((shifted_theoretical_spectrum.intensities.shape[0], 2))
        parity_plot_data[:, 0] = shifted_theoretical_spectrum.intensities
        parity_plot_data[ref_idx, 1] = experimental_gain * experimental_spectrum.intensities[exp_idx]

        parity_plot_order = np.argsort(parity_plot_data[:, 0])

        parity_plot_data[:, :] = parity_plot_data[parity_plot_order, :]

        self.plot_canvas.ax_right.plot([0, 1], [0, 1], '--k')
        self.plot_canvas.ax_right.plot(parity_plot_data[:, 0], parity_plot_data[:, 1], 'ok')

        self.plot_canvas.ax_hi.vlines(experimental_spectrum.mz[exp_idx], [0],
                     experimental_gain * experimental_spectrum.intensities[exp_idx],
                     colors='red', alpha=0.5, linewidth=3.0)
        self.plot_canvas.ax_hi.vlines(shifted_theoretical_spectrum.mz, [0], shifted_theoretical_spectrum.intensities, colors='blue')

        self.plot_canvas.ax_lo.vlines(experimental_spectrum.mz[min(exp_idx):max(exp_idx)], [0],
                     experimental_gain * experimental_spectrum.intensities[min(exp_idx):max(exp_idx)],
                     colors='red', alpha=0.5, linewidth=3.0)
        self.plot_canvas.ax_lo.vlines(shifted_theoretical_spectrum.mz, [0], shifted_theoretical_spectrum.intensities, colors='blue')

        self.plot_canvas.figure.legend(['Theoretical', 'Experimental'])

        self.plot_canvas.draw()

if __name__ == "__main__":
    if PYI:
        pyi_splash.close()

    app = QtWidgets.QApplication(sys.argv)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())
