"""Upload an MRI image and classify it with one of the three trained models."""

import altair as alt
import pandas as pd
import streamlit as st

import utils

utils.page_header("Model Prediction",
                  "Upload a brain MRI image, choose a trained model and see how it classifies the scan.",
                  tag="INFERENCE")

# ---------------------------------------------------------------- model choice
names = {spec.name: key for key, spec in utils.MODELS.items()}
choice = st.selectbox("Choose a model", list(names), index=0,
                      help="Each model applies the preprocessing it was trained with.")
key = names[choice]
spec = utils.MODELS[key]

with st.expander(f"How the {spec.name} prepares an image", expanded=False):
    st.markdown(f"**{spec.subtitle}**")
    st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(spec.preprocessing, start=1)))
    st.caption(f"Model input: {spec.input_shape} · Output: {spec.output} · Source: `{spec.source}`")

if missing := utils.missing_files(spec):
    st.error(f"**{spec.name} is not available.** Missing file(s): {', '.join(missing)}. "
             "If you cloned the repository, run `git lfs pull` to download large model files.",
             icon=":material/error:")
    st.stop()

# ---------------------------------------------------------------- image input
st.subheader("1 · Provide an MRI image")
upload_tab, sample_tab = st.tabs([":material/upload: Upload an image", ":material/photo_library: Use a sample image"])
data, source_name = None, None
with upload_tab:
    uploaded = st.file_uploader("Upload a brain MRI image (JPG, JPEG or PNG, up to 10 MB)",
                                type=list(utils.ALLOWED_EXTENSIONS), accept_multiple_files=False)
    st.caption("Images are processed in memory only and are never saved.")
    if uploaded is not None:
        data, source_name = uploaded.getvalue(), uploaded.name
with sample_tab:
    samples = utils.sample_images()
    if samples:
        st.caption("Sample images from the dataset's Testing folder, one per class.")
        sample = st.selectbox("Sample image", ["—"] + list(samples))
        if sample != "—" and data is None:
            data, source_name = samples[sample].read_bytes(), samples[sample].name
        elif sample != "—":
            st.info("An uploaded image is selected. Remove it to use a sample image.")
    else:
        st.info("No sample images are included in this installation.")

if data is None:
    st.info("Upload an MRI image or choose a sample image to start.", icon=":material/info:")
    st.write("")
    utils.disclaimer_box()
    st.stop()

try:
    utils.validate_image(data, source_name)
except utils.ImageValidationError as exc:
    st.error(f"**Invalid image.** {exc}", icon=":material/broken_image:")
    st.stop()

# ---------------------------------------------------------------- prediction
st.subheader("2 · Result")
try:
    with st.spinner(f"Loading the {spec.name} and analysing the image..."):
        result = utils.predict(key, data)
except utils.ModelUnavailableError as exc:
    st.error(f"**The model could not be loaded.** {exc}", icon=":material/error:")
    st.stop()
except utils.AppError as exc:
    st.error(f"**The image could not be analysed.** {exc}", icon=":material/error:")
    st.stop()

image_col, result_col = st.columns([1, 1.25], gap="large")
with image_col:
    st.image(data, caption=f"Uploaded image: {source_name}", width="stretch")
    with st.expander("What the model receives"):
        if key == "svm":
            a, b = st.columns(2)
            a.image(result.preview, caption="Grayscale 128 × 128", clamp=True, width="stretch")
            try:
                b.image(utils.hog_visualisation(result.preview), caption="HOG features (visualised)",
                        clamp=True, width="stretch")
            except Exception:
                b.caption("HOG visualisation is not available.")
        else:
            st.image(result.preview, caption="RGB 128 × 128 (before normalisation)", width="stretch")

with result_col:
    color = utils.CLASS_COLORS[result.label]
    confidence = (f'<p class="small-muted">Model confidence: <strong>{result.confidence:.1%}</strong></p>'
                  if result.confidence is not None else "")
    st.markdown(f'<div class="result" style="--accent:{color}"><p class="label">Predicted class · {spec.name}</p>'
                f'<p class="value">{result.label}</p>{confidence}</div>', unsafe_allow_html=True)
    st.write("")
    if result.probabilities is not None:
        frame = pd.DataFrame({"Class": list(result.probabilities), "Probability": list(result.probabilities.values())})
        chart = (alt.Chart(frame).mark_bar(cornerRadiusEnd=4, height=22).encode(
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
            y=alt.Y("Class:N", sort=list(utils.CLASS_LABELS.values()), title=None),
            color=alt.Color("Class:N", scale=alt.Scale(domain=list(utils.CLASS_COLORS),
                                                        range=list(utils.CLASS_COLORS.values())), legend=None),
            tooltip=["Class", alt.Tooltip("Probability:Q", format=".2%")],
        ) + alt.Chart(frame).mark_text(align="left", dx=4, fontSize=12).encode(
            x="Probability:Q", y=alt.Y("Class:N", sort=list(utils.CLASS_LABELS.values())),
            text=alt.Text("Probability:Q", format=".1%"))).properties(height=190, title="Class probabilities")
        st.altair_chart(chart, width="stretch")
        st.caption("Probabilities are the model's softmax outputs. They show how sure the model is, "
                   "not the medical likelihood of a tumor.")
    else:
        st.info("**No confidence score for the SVM.** The saved SVM was trained without probability "
                "estimates (`SVC(probability=False)`), so it returns only a class label. No confidence value "
                "is invented here.", icon=":material/info:")

# ---------------------------------------------------------------- all models
st.write("")
with st.expander("Compare all three models on this image"):
    st.caption("Loads each model the first time it is needed, which can take a few seconds.")
    if st.button("Run all three models", icon=":material/compare:"):
        rows = []
        for other_key, other in utils.MODELS.items():
            try:
                with st.spinner(f"Running {other.name}..."):
                    other_result = utils.predict(other_key, data)
                rows.append({"Model": other.name, "Prediction": other_result.label,
                             "Confidence": f"{other_result.confidence:.1%}" if other_result.confidence is not None
                             else "Not available (no probability estimates)"})
            except utils.AppError as exc:
                rows.append({"Model": other.name, "Prediction": "Error", "Confidence": str(exc)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.write("")
utils.disclaimer_box()
