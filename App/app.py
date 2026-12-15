import gradio as gr
import pandas as pd
import skops.io as sio

model_path = "./Model/crop_pipeline.skops"
unknown_types = sio.get_untrusted_types(file=model_path)
pipe = sio.load(model_path, trusted=unknown_types)


def predict_crop(n, p, k, ph):
    """Recommend the best crop based on soil nutrients and pH."""
    features = pd.DataFrame([{"N": n, "P": p, "K": k, "ph": ph}])
    predicted_crop = pipe.predict(features)[0]
    return f"Recommended Crop: {predicted_crop}"


inputs = [
    gr.Slider(0, 150, step=1, value=80, label="Nitrogen (N)"),
    gr.Slider(5, 160, step=1, value=48, label="Phosphorus (P)"),
    gr.Slider(5, 220, step=1, value=40, label="Potassium (K)"),
    gr.Slider(4.0, 9.0, step=0.1, value=6.4, label="Soil pH"),
]
outputs = [gr.Textbox(label="Prediction")]

examples = [
    [80, 47, 40, 6.4],    # rice
    [40, 68, 80, 7.3],    # chickpea
    [21, 134, 200, 5.9],  # apple
]

gr.Interface(
    fn=predict_crop,
    inputs=inputs,
    outputs=outputs,
    examples=examples,
    title="Smart Agriculture Crop Advisor",
    description="Enter soil N, P, K, and pH levels to get a crop recommendation.",
    theme=gr.themes.Soft(),
).launch()
