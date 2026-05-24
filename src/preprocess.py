import os
import cv2
import numpy as np

IMG_SIZE = 224

def load_data(data_dir):
    categories = ["NORMAL", "PNEUMONIA"]
    data = []

    for category in categories:
        path = os.path.join(data_dir, category)
        label = categories.index(category)

        for img in os.listdir(path):
            try:
                img_path = os.path.join(path, img)
                image = cv2.imread(img_path)

                if image is None:
                    continue

                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                data.append([image, label])

            except Exception as e:
                pass

    return data


def preprocess_data(data):
    X = []
    y = []

    for features, label in data:
        X.append(features)
        y.append(label)

    X = np.array(X) / 255.0
    y = np.array(y)

    return X, y