import os
import cv2
import numpy as np
from keras.utils import to_categorical


def load_data(data_dir, image_size=(64, 64), num_classes=43):
    images = []
    labels = []
    
    for class_id in range(num_classes):
        class_path = os.path.join(data_dir, str(class_id))
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            image = cv2.imread(img_path)
            image = cv2.resize(image, image_size)
            images.append(image)
            labels.append(class_id)
    
    images = np.array(images, dtype='float32') / 255.0
    labels = to_categorical(labels, num_classes)
    
    return images, labels
