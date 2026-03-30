import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224

def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    original = np.array(image)
    resized = image.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(resized).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return original, arr

def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except:
            continue

    for layer in reversed(model.layers):
        if hasattr(layer, "layers"):
            for sublayer in reversed(layer.layers):
                try:
                    if len(sublayer.output.shape) == 4:
                        return sublayer.name
                except:
                    continue

    raise ValueError("No convolutional layer found.")

def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    target_layer = None

    try:
        target_layer = model.get_layer(last_conv_layer_name)
    except:
        for layer in model.layers:
            if hasattr(layer, "layers"):
                for sublayer in layer.layers:
                    if sublayer.name == last_conv_layer_name:
                        target_layer = sublayer
                        break

    if target_layer is None:
        raise ValueError(f"Layer '{last_conv_layer_name}' not found in model.")

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap(original_img, heatmap, alpha=0.4):
    h, w, _ = original_img.shape
    heatmap = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_img, 1 - alpha, heatmap_color, alpha, 0)
    return overlay, heatmap

def draw_suspicious_region(original_img, heatmap, threshold=0.5):
    h, w, _ = original_img.shape
    heatmap = cv2.resize(heatmap, (w, h))
    mask = (heatmap > threshold).astype("uint8") * 255

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxed = original_img.copy()

    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        cv2.rectangle(boxed, (x, y), (x + bw, y + bh), (255, 0, 0), 3)
        cv2.putText(
            boxed,
            "Suspicious Region",
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

    return boxed, mask