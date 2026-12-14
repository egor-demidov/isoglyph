import sys
import numpy as np

from matchms import Spectrum

from PyQt6.QtWidgets import QDialog, QVBoxLayout, QApplication
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from matchms import Spectrum


class CentroidedPlotDialog(QDialog):
    def __init__(self, centroided_spectrum: Spectrum, profile_spectrum: Spectrum, smooth_spectrum: Spectrum, bounds, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Centroided spectrum preview")

        layout = QVBoxLayout(self)

        # Create matplotlib figure
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)

        # Optional toolbar
        self.toolbar = NavigationToolbar(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        # Plot data
        self.plot(centroided_spectrum, profile_spectrum, smooth_spectrum, bounds)

    def plot(self, centroided_spectrum: Spectrum, profile_spectrum: Spectrum, smooth_spectrum: Spectrum, bounds):

        minX, maxX, minY, maxY = bounds

        centroided_already = profile_spectrum is None or smooth_spectrum is None

        # Rescale smoothed spectrum
        if not centroided_already:
            scaling_factor = np.max(profile_spectrum.intensities) / np.max(smooth_spectrum.intensities)

        ax = self.figure.add_subplot(111)
        if not centroided_already:
            ax.plot(profile_spectrum.mz, profile_spectrum.intensities, '-k', label='Raw')
            ax.plot(smooth_spectrum.mz, smooth_spectrum.intensities * scaling_factor, '-b', alpha=0.7, label='Filtered')
        ax.vlines(centroided_spectrum.mz, [0], centroided_spectrum.intensities, colors='red', alpha=0.5, linewidth=3.0, label='Centroided')
        ax.set_xlabel("m/z")
        ax.set_ylabel("Intensity")
        ax.set_xlim((minX, maxX))
        ax.set_ylim((minY, maxY))
        if not centroided_already:
            ax.legend()
        self.figure.tight_layout()
        self.canvas.draw()
