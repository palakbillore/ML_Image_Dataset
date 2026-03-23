import gradio as gr
import tensorflow as tf
import numpy as np
import json

# Load model
model = tf.keras.models.load_model("model.h5")

# Load class names
with open("class_names.json") as f:
    class_names = json.load(f)

def predict_image(img):
    img = img.resize((128,128))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    return class_names[np.argmax(pred)]

interface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Image Classifier"
)

interface.launch()