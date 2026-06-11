import streamlit as st
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Load trained model
model = load_model("mnist_model.keras")

st.title("✍️ Handwritten Digit Recognition")

st.write("Draw a digit (0-9) and click Predict")

canvas_result = st_canvas(
    fill_color="white",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if st.button("Predict"):

    if canvas_result.image_data is not None:

        # Convert drawing to image
        img = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        )

        # Convert to grayscale
        img = img.convert("L")

        # Resize to MNIST size
        img = img.resize((28, 28))

        # Convert to numpy array
        img_array = np.array(img)

        # Normalize
        img_array = img_array / 255.0

        # Reshape for model
        img_array = img_array.reshape(1, 784)

        # Predict
        prediction = model.predict(img_array)

        digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        st.success(f"Predicted Digit: {digit}")
        st.write(f"Confidence: {confidence:.2f}%")