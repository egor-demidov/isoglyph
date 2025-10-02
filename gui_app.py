import sys
import matplotlib
matplotlib.use('qtagg')

from PyQt6 import QtWidgets, uic

from MainWindow import Ui_MainWindow

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

class MplCanvas(FigureCanvasQTAgg):

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = fig.add_subplot(111)
        super().__init__(fig)

class MainWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    def __init__(self, *args, obj=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.setupUi(self)

        sc = MplCanvas(self.plotWidget, width=5, height=4, dpi=100)
        sc.axes.plot([0, 1, 2, 3, 4], [10, 1, 20, 3, 40])

        # layout = QtWidgets.QVBoxLayout()
        self.plotWidget.layout().addWidget(sc)
        # self.plotWidget.setLayout(layout)


app = QtWidgets.QApplication(sys.argv)

window = MainWindow()
window.show()
app.exec()
