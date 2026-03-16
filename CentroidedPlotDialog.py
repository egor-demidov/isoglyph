import sys
import numpy as np

from matchms import Spectrum

from PyQt6.QtWidgets import QDialog, QVBoxLayout, QApplication
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from matchms import Spectrum


class CentroidedPlotDialog(QDialog):
    def __init__(self, centroided_spectrum: Spectrum, profile_spectrum: Spectrum, parent=None):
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
        self.plot(centroided_spectrum, profile_spectrum)

    def plot(self, centroided_spectrum: Spectrum, profile_spectrum: Spectrum):
        ax = self.figure.add_subplot(111)
        ax.plot(profile_spectrum.mz, profile_spectrum.intensities, '-k')
        ax.vlines(centroided_spectrum.mz, [0], centroided_spectrum.intensities, colors='red', alpha=0.5, linewidth=3.0)
        ax.set_xlabel("m/z")
        ax.set_ylabel("Intensity")
        self.figure.tight_layout()
        self.canvas.draw()
