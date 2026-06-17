import os
import cv2
import numpy as np
import random

DATA_PATH = "../dataset/train"
CATEGORIES = ["cats", "dogs"]
IMG_SIZE = 100

def prepare_data():
    data = []

    for category in CATEGORIES:
        path = os.path.join(DATA_PATH, category)
        label = CATEGORIES.index(category)

        for img in os.listdir(path):
            try:
                img_path = os.path.join(path, img)
                img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                img_resized = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                data.append([img_resized.flatten(), label])
            except:
                pass

    random.shuffle(data)

    X = []
    y = []

    for features, label in data:
        X.append(features)
        y.append(label)

    return np.array(X), np.array(y)