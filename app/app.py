"""Brain Tumor Classification Using Neural Networks - Streamlit entry point.

Run from the project root:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

import streamlit as st

# Make app/utils.py importable here and in every page (pages run after this file),
# whatever folder the app is started from.
APP_DIR = str(Path(__file__).resolve().parent)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import utils  # noqa: E402

st.set_page_config(
    page_title="Brain Tumor Classification",
    page_icon=":material/neurology:",
    layout="wide",
    initial_sidebar_state="expanded",
)
utils.apply_style()


def home() -> None:
    utils.page_header(
        "Brain Tumor Classification Using Neural Networks",
        "MRI-Based Brain Tumor Classification Using Machine Learning and Deep Learning.",
        tag="UNIVERSITY PROJECT · MEDICAL AI",
    )

    # ---- Actual test results, read from the saved reports ----
    reports = {key: utils.read_report(str(spec.report)) for key, spec in utils.MODELS.items()}
    available = {k: r for k, r in reports.items() if r}
    best = max(available, key=lambda k: available[k]["accuracy"]) if available else None

    st.subheader("Model performance on the test set")
    columns = st.columns(3)
    for column, (key, spec) in zip(columns, utils.MODELS.items()):
        with column:
            report = reports[key]
            if report:
                utils.metric_card(spec.name, utils.fmt_pct(report["accuracy"], report["accuracy_decimals"]),
                                  f"Test accuracy · {spec.subtitle}", accent=spec.color, best=key == best)
            else:
                utils.metric_card(spec.name, "—", "Saved results not found", accent=spec.color)
    st.caption("Accuracy values are read from the evaluation reports saved by each notebook. The CNN + DNN and "
               "TensorFlow models were tested on 1,584 images after duplicate removal; the SVM on all 1,600 Testing "
               "images. See **Model Comparison** for details.")

    st.write("")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.subheader("Project overview")
        st.write(
            "This project classifies brain MRI scans into four categories. It compares a classical machine "
            "learning approach with two deep learning approaches, all trained on the same public dataset "
            "of 7,200 MRI images. This web application lets you upload an MRI image, choose one of the three "
            "trained models and see its prediction, and explore how each model was built and evaluated."
        )
        st.subheader("Objectives")
        st.markdown(
            "- Explore and clean a public brain MRI dataset.\n"
            "- Build three classifiers with different techniques: a support vector machine, a CNN + DNN "
            "trained from scratch, and a transfer-learning model based on VGG16.\n"
            "- Evaluate every model on unseen test images with accuracy, precision, recall and F1-score.\n"
            "- Compare the approaches and present them in an interactive application."
        )
        st.subheader("What is MRI classification?")
        st.write(
            "Magnetic resonance imaging (MRI) produces detailed images of the brain. An image classifier "
            "learns visual patterns, such as shape, texture and brightness, that differ between tumor types. "
            "Given a new image, the model outputs the most likely class. Here, models learn only from labelled "
            "example images and do not use any other clinical information."
        )
    with right:
        st.subheader("Supported classes")
        descriptions = {
            "Glioma": "Tumor that starts in the glial (supporting) cells of the brain.",
            "Meningioma": "Tumor that grows from the meninges, the membranes around the brain.",
            "Pituitary": "Tumor of the pituitary gland at the base of the brain.",
            "No Tumor": "MRI scan without a visible tumor.",
        }
        for number, (name, text) in enumerate(descriptions.items(), start=1):
            with st.container(border=True):
                st.markdown(f"**{number}. {name}**  \n<span class='small-muted'>{text}</span>",
                            unsafe_allow_html=True)

    st.subheader("The three implemented models")
    columns = st.columns(3, gap="medium")
    texts = {
        "tensorflow": "Uses VGG16, a deep network pre-trained on ImageNet, as a feature extractor. A new "
                      "classifier head was trained on the MRI images, then the last VGG16 block was fine-tuned.",
        "cnn_dnn": "A compact convolutional network (six convolution layers) learns image features from scratch. "
                   "A dense neural network (128 → 64 neurons) turns these features into a class.",
        "svm": "A classical approach: Histogram of Oriented Gradients (HOG) features describe edges and shapes, "
               "and a Support Vector Machine with an RBF kernel separates the four classes.",
    }
    for column, (key, spec) in zip(columns, utils.MODELS.items()):
        with column, st.container(border=True):
            st.markdown(f"#### {spec.name}")
            st.caption(spec.subtitle)
            st.write(texts[key])
            st.markdown(f"<span class='small-muted'>Input: {spec.input_shape}<br>Output: {spec.output}</span>",
                        unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2)
    with left:
        st.page_link("pages/1_Model_Prediction.py", label="Try a prediction", icon=":material/biotech:")
        st.page_link("pages/2_Model_Comparison.py", label="Compare the models", icon=":material/leaderboard:")
    with right:
        st.page_link("pages/4_Model_Evaluation.py", label="Evaluation details", icon=":material/fact_check:")
        st.page_link("pages/3_Project_Information.py", label="Methodology", icon=":material/menu_book:")
    st.write("")
    utils.disclaimer_box()


pages = {
    "Overview": [st.Page(home, title="Home", icon=":material/home:", default=True)],
    "Models": [
        st.Page("pages/1_Model_Prediction.py", title="Model Prediction", icon=":material/biotech:"),
        st.Page("pages/2_Model_Comparison.py", title="Model Comparison", icon=":material/leaderboard:"),
        st.Page("pages/4_Model_Evaluation.py", title="Model Evaluation", icon=":material/fact_check:"),
    ],
    "About": [st.Page("pages/3_Project_Information.py", title="Project Information", icon=":material/menu_book:")],
}
navigation = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown("### :material/neurology: Brain Tumor AI")
    st.caption("MRI classification with three trained models")
    st.divider()
    st.markdown("**Model files**")
    for spec in utils.MODELS.values():
        ok = not utils.missing_files(spec)
        st.markdown(f"{':material/check_circle:' if ok else ':material/error:'} {spec.name}"
                    f"{'' if ok else ' — missing'}")
    st.divider()
    st.caption(utils.DISCLAIMER)

navigation.run()
