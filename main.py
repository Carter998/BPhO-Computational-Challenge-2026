import sys

from PyQt6.QtWidgets import QApplication
from ui.main_window import QuantumLab


app = QApplication(sys.argv)

window = QuantumLab()
window.show()

sys.exit(app.exec())