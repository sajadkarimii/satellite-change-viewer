import numpy as np
from skimage import io
import cv2

class ModelAdapter:
    def __init__(self, model_path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.COLORMAP = [[255, 255, 255], [255, 165, 0], [230, 30, 100], [70, 140, 0], [218, 112, 214], [0, 170, 240], [127, 235, 170], [230, 80, 0], [205, 220, 57], [218, 165, 32]]
        self.SCD_COLORMAP = [[255, 255, 255], [0, 155, 0], [255, 165, 0], [230, 30, 100], [0, 170, 240]]
        self.MAP_A = [0, 1, 1, 2, 2, 2, 3, 3, 4, 4]
        self.MAP_B = [0, 2, 3, 1, 3, 4, 1, 2, 1, 2]


    def preprocess_image(self,image_path, input_size=(768, 768)):
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, input_size)
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        image = np.expand_dims(image, axis=0)
        return image

    def predict(self, first_image_path,second_image_path):
        input_image1 = self.preprocess_image(first_image_path)
        input_image2 = self.preprocess_image(second_image_path)
        inputs = {self.session.get_inputs()[0].name: input_image1, self.session.get_inputs()[1].name: input_image2}
        outputs = self.session.run(None, inputs)
        output = np.argmax(outputs[4], axis=1)
        n = output[0].astype(np.uint8)
        resized_image = cv2.resize(n, (419, 419), interpolation=cv2.INTER_AREA)
        labelA, labelB = self.MCD2SCD(resized_image)
        return self.Index2Color1(resized_image) ,self.Index2Color2(labelA),self.Index2Color2(labelB)

    def MCD2SCD(self,label):
        label = np.asarray(label)
        mapA = np.asarray(self.MAP_A)
        mapB = np.asarray(self.MAP_B)
        labelA = mapA[label]
        labelB = mapB[label]
        return labelA.astype(np.uint8), labelB.astype(np.uint8)
    
    def Index2Color1(self,mask):
        colormap = np.asarray(self.COLORMAP, dtype='uint8')
        x = np.asarray(mask, dtype='int32')
        return colormap[x, :]
    
    def Index2Color2(self,mask):
        colormap = np.asarray(self.SCD_COLORMAP, dtype='uint8')
        x = np.asarray(mask, dtype='int32')
        return colormap[x, :]

