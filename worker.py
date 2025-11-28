from PyQt6.QtCore import QThread, pyqtSignal
import traceback

class Worker(QThread):
    result_ready = pyqtSignal(object) 

    def __init__(self):
        super().__init__()
        self.adapter = None
        self.first_image_path = None
        self.second_image_path = None

    def set_inputs(self, adapter, first_image_path,second_image_path):
        self.adapter = adapter
        self.first_image_path = first_image_path
        self.second_image_path = second_image_path

    def run(self):
        try:
            if not self.adapter:
                raise RuntimeError("Adapter is not set")
            if not self.first_image_path or not self.second_image_path:
                raise RuntimeError("Image paths not set")
            result = self.adapter.predict(self.first_image_path, self.second_image_path)
            self.result_ready.emit(result)
        except Exception as e:
            tb = traceback.format_exc()
            print("Worker exception:", tb)
    

