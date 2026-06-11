from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
import numpy as np

# Load model
model = load_model("mnist_model.keras")

# Load dataset
(_, _), (X_test, y_test) = mnist.load_data()

# Choose image
index = 10

image = X_test[index]

# Prepare image
image_input = image.reshape(1, 784) / 255.0

# Predict
prediction = model.predict(image_input)

predicted_digit = np.argmax(prediction)

print("Actual Digit:", y_test[index])
print("Predicted Digit:", predicted_digit)