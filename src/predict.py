import numpy as np
import cv2
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

IMG_SIZE = 224

# Load trained model
model = load_model("models/pneumonia_model.h5")

# Predict function
def predict_image(img_path):

    image = cv2.imread(img_path)

    image_resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    image_normalized = image_resized / 255.0

    image_reshaped = np.reshape(
        image_normalized,
        (1, IMG_SIZE, IMG_SIZE, 3)
    )

    prediction = model.predict(image_reshaped)

    score = prediction[0][0] 

    print("Prediction score:" , score)

    if score > 0.5:
        result = "PNEUMONIA"
    else:
        result = "NORMAL"

    # Show image
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(f"Prediction: {result}")
    plt.axis("off")
    plt.show()

    return result


# Test image
test_image = "data/test/PNEUMONIA/person1946_bacteria_4874.jpeg"

output = predict_image(test_image)

print("Final Prediction:", output)