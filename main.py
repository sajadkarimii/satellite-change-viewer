from PyQt6.QtWidgets import QApplication,QWidget,QListWidget,QVBoxLayout,QHBoxLayout,QTabWidget,QLabel,QPushButton,QGridLayout,QFileDialog
from PyQt6.QtGui import QPixmap,QImage
from PyQt6.QtCore import Qt
from worker import Worker
import numpy as np
import cv2
from model_adapter import ModelAdapter
import sys

class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image processing")
        self.resize(1024, 720)
        self.setMinimumHeight(720)
        self.setMinimumWidth(1024)

        self.first_image = None
        self.second_image = None

        self.dstypes = ["Multispectral","Sar","Hyperspectral","Vhr","Heterogeneous"]
        self.multispdt = ["oscd"]
        self.multispm = ["U-Net","DeepLab"]

        layout = QGridLayout()
        buttonvlay = QVBoxLayout()
        listhlay = QHBoxLayout()
        hlay = QHBoxLayout()

        self.dataset_type = QListWidget()
        self.dataset_type.addItems(self.dstypes)
        self.datasets = QListWidget()
        self.models = QListWidget()
        self.dataset_type.itemClicked.connect(self.datasetlist)

        dstl = QLabel()
        dstl.setText("Select the dataset type:")
        ds = QLabel()
        ds.setText("Select the dataset :")
        ml = QLabel()
        ml.setText("Select the model :")

        self.selectpi = QPushButton()
        self.selectpi.clicked.connect(self.select_first_image)
        self.selectai = QPushButton()
        self.selectai.clicked.connect(self.select_second_image)
        self.start = QPushButton()
        self.start.clicked.connect(self.run_model)
        
        self.selectpi.setText("Select first image:")
        self.selectai.setText("Select second image:")
        self.start.setText("start")

        tabs = QTabWidget()
        tabs.setMinimumSize(600, 500)

        previous = QWidget(tabs)
        after = QWidget(tabs)
        changes = QWidget(tabs)

        tabs.addTab(previous,"previous image")
        tabs.addTab(after,"after image")
        tabs.addTab(changes,"Map of changes")

        imgboxf = QHBoxLayout(previous)
        imgboxs = QHBoxLayout(after)
        imgresult = QVBoxLayout(changes)

        self.fpicture = QLabel(previous)
        self.fpicture2 = QLabel(previous)
        self.spicture = QLabel(after)
        self.spicture2 = QLabel(after)
        self.resultpic = QLabel(changes)

        self.worker = Worker()
        self.worker.result_ready.connect(self.show_result)

        imgboxf.addWidget(self.fpicture, alignment=Qt.AlignmentFlag.AlignCenter)
        imgboxf.addWidget(self.fpicture2, alignment=Qt.AlignmentFlag.AlignCenter)
        imgboxs.addWidget(self.spicture, alignment=Qt.AlignmentFlag.AlignCenter)
        imgboxs.addWidget(self.spicture2, alignment=Qt.AlignmentFlag.AlignCenter)
        imgresult.addWidget(self.resultpic, alignment=Qt.AlignmentFlag.AlignCenter)

        hlay.addWidget(dstl)
        hlay.addWidget(ds)
        hlay.addWidget(ml)

        buttonvlay.addWidget(self.selectpi)
        buttonvlay.addWidget(self.selectai)
        buttonvlay.addWidget(self.start)

        listhlay.addWidget(self.dataset_type)
        listhlay.addWidget(self.datasets)
        listhlay.addWidget(self.models)
        
        layout.addLayout(hlay, 0, 0, 1, 1)
        layout.addLayout(listhlay, 1, 0, 1, 1)
        layout.addLayout(buttonvlay, 0, 1, 2, 1)
        layout.addWidget(tabs, 2, 0, 1, 2)

        self.setLayout(layout)

    def datasetlist(self, item):
        if item.text() == self.dstypes[0]:
            self.datasets.clear()
            self.datasets.addItems(self.multispdt)
        else:
            self.datasets.clear()

    def select_first_image(self):
        filename,_ = QFileDialog.getOpenFileName(self,"select image")
        if filename != "":
            self.first_image = filename
            pixmap = QPixmap(filename)
            self.fpicture.setPixmap(pixmap)
            try:
                self.adapter = ModelAdapter("D:/gui/model/Landsat/changenet_768.onnx")
            except Exception as e:
                print("Failed to create ModelAdapter:", e)
                return            

    def select_second_image(self):
        filename,_ = QFileDialog.getOpenFileName(self,"select image")
        if filename != "":
            self.second_image = filename
            pixmap = QPixmap(filename)
            self.spicture.setPixmap(pixmap)
    
    def run_model(self):
        self.worker.set_inputs(self.adapter, self.first_image, self.second_image)
        self.worker.start()

    def show_result(self, result):
        pics = [self.resultpic,self.fpicture2,self.spicture2]
        if result is None:
            return
        for i in range(3):
            arr = np.ascontiguousarray(result[i])
            if arr.ndim == 2: 
                img = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
            elif arr.ndim == 3:
                h, w, ch = arr.shape
                if ch == 1:
                    img = cv2.cvtColor(arr[:, :, 0].astype(np.uint8), cv2.COLOR_GRAY2BGR)
                elif ch == 3:
                    img = arr.astype(np.uint8)
                else:
                    raise ValueError(f"Unsupported channel count: {ch}")
            else:
                raise ValueError(f"Unexpected result shape: {arr.shape}")
            h, w, ch = img.shape
            bytes_per_line = ch * w
            qimg = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
            pics[i].setPixmap(QPixmap.fromImage(qimg))




if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Window()
    window.show()
    sys.exit(app.exec())