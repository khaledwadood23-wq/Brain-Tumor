"""Educational overview of the project's methodology."""

import pandas as pd
import streamlit as st

import utils

utils.page_header("Project Information",
                  "How the data was prepared and how the three models were built, trained and evaluated.",
                  tag="METHODOLOGY")

SECTIONS = [
    "1. Dataset Description", "2. Exploratory Data Analysis (EDA)", "3. Data Cleaning", "4. Data Preprocessing",
    "5. Data Augmentation", "6. Dimensionality Reduction", "7. Neural Networks", "8. CNN + DNN Architecture",
    "9. TensorFlow Model", "10. SVM Model", "11. Model Training", "12. Model Evaluation",
    "13. Data Leakage Prevention",
]
section = st.pills("Jump to a topic", SECTIONS, default=SECTIONS[0], selection_mode="single") or SECTIONS[0]
st.divider()


def figure(name: str, caption: str) -> None:
    path = utils.EDA_DIR / name
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")


if section == SECTIONS[0]:
    st.header("Dataset description")
    st.write("The project uses the public **Brain Tumor MRI Dataset** by Masoud Nickparvar (Kaggle). It contains "
             "7,200 JPG images of brain MRI scans in four classes, already split into a Training and a Testing folder.")
    st.dataframe(pd.DataFrame({
        "Class": ["Glioma", "Meningioma", "No Tumor", "Pituitary", "Total"],
        "Training": [1400, 1400, 1400, 1400, 5600],
        "Testing": [400, 400, 400, 400, 1600],
        "Total": [1800, 1800, 1800, 1800, 7200],
    }), hide_index=True, width="stretch")
    st.write("The classes are perfectly balanced, so accuracy is a meaningful headline metric. The images come from "
             "several sources and have 447 different sizes, from 150 to 1,446 pixels per side.")
    st.link_button("Dataset on Kaggle", "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset",
                   icon=":material/open_in_new:")

elif section == SECTIONS[1]:
    st.header("Exploratory data analysis")
    st.write("EDA checks the data before any model is trained: how many images each class has, what they look "
             "like, and whether simple properties such as size or brightness differ between classes.")
    left, right = st.columns(2)
    with left:
        figure("class_distribution.png", "Images per class and split")
    with right:
        figure("sample_images.png", "Example images from each class")
    left, right = st.columns(2)
    with left:
        figure("image_dimensions.png", "Image width and height per class")
    with right:
        figure("pixel_intensity.png", "Mean pixel intensity per class")
    st.markdown("**Key findings**")
    st.markdown(
        "- Images have 1 (3,067 images), 3 (4,130) or 4 (3) colour channels, so every model converts them to one format.\n"
        "- *No Tumor* images are smaller (about 308 × 320 pixels on average, versus about 490–512 for the tumor "
        "classes) and brighter (mean intensity 61.5 versus 34.7–49.4).\n"
        "- A model could learn these source differences instead of anatomy. This is a known limitation of the "
        "dataset, and a reason to be careful when applying the models to MRI images from other hospitals."
    )

elif section == SECTIONS[2]:
    st.header("Data cleaning")
    st.write("Before training the deep learning models, every image was checked with OpenCV and an MD5 "
             "fingerprint was computed for each file to find identical copies.")
    st.dataframe(pd.DataFrame({
        "Check": ["Invalid labels", "Invalid formats", "Corrupted images", "Duplicates with conflicting labels",
                  "Training images duplicated in Testing", "Duplicates inside the same split"],
        "Found": [0, 0, 0, 0, 0, 187],
    }), hide_index=True, width="stretch")
    st.write("The 187 repeated copies (171 in Training, 16 in Testing) were excluded from the image lists, leaving "
             "7,013 images. The original files stay on disk. The SVM notebooks checked for unreadable images but "
             "did not remove duplicates, so the SVM was trained and tested on all 7,200 images.")

elif section == SECTIONS[3]:
    st.header("Data preprocessing")
    st.write("Each model has its own preprocessing pipeline. The app reuses exactly the same steps for new images, "
             "because a model only works reliably on inputs prepared like its training data.")
    for spec in utils.MODELS.values():
        with st.container(border=True):
            st.markdown(f"**{spec.name}** · {spec.subtitle}")
            st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(spec.preprocessing, start=1)))
    st.caption("All three models use the class order Glioma (0), Meningioma (1), No Tumor (2), Pituitary (3).")

elif section == SECTIONS[4]:
    st.header("Data augmentation")
    st.write("Augmentation creates slightly changed copies of training images, so the model learns patterns that do "
             "not depend on exact position or orientation. It is applied only during training, never to test images "
             "or to the images you upload.")
    st.markdown(
        "- **CNN + DNN:** random horizontal flips and random shifts of up to 4% in each direction "
        "(`RandomFlip`, `RandomTranslation` layers inside the model; they are inactive during prediction).\n"
        "- **TensorFlow model (VGG16):** random horizontal flips and spatial dropout while fine-tuning the last "
        "VGG16 block.\n"
        "- **SVM:** no augmentation; it was fitted once on the HOG features of the original images."
    )

elif section == SECTIONS[5]:
    st.header("Dimensionality reduction")
    st.write("A 128 × 128 RGB image has 49,152 values. Reducing this to a smaller set of informative features "
             "makes learning faster and lowers the risk of overfitting.")
    st.markdown(
        "- **CNN + DNN:** a stride of 2 in the first convolution and four pooling stages shrink the image, and "
        "*Global Average Pooling* turns the last 6 × 6 × 128 feature maps into 128 numbers. With `Flatten` the "
        "first dense layer would need 589,952 parameters; with global average pooling it needs 16,512.\n"
        "- **TensorFlow model:** the VGG16 convolution blocks compress each image into a 4 × 4 × 512 feature map.\n"
        "- **SVM:** the 128 × 128 grayscale image (16,384 pixels) is described by 8,100 HOG values, which summarise "
        "edge directions in small cells instead of raw pixels."
    )

elif section == SECTIONS[6]:
    st.header("Neural networks")
    st.write("A neural network is a chain of layers. Each layer multiplies its inputs by learned weights, adds a "
             "bias and applies a non-linear function such as ReLU. Training adjusts the weights step by step to "
             "reduce a loss function that measures how wrong the predictions are.")
    st.markdown(
        "- **Convolutional layers** slide small filters over the image to detect local patterns such as edges, "
        "textures and shapes.\n"
        "- **Pooling layers** keep the strongest responses and reduce the image size.\n"
        "- **Dense (fully connected) layers** combine all features to make the final decision.\n"
        "- **Softmax** turns the final scores into four probabilities that add up to 100%."
    )

elif section == SECTIONS[7]:
    st.header("CNN + DNN architecture")
    st.write("The CNN extracts image features, and the DNN (dense neural network) uses them to predict the class. "
             "The whole model has **309,476 parameters** and was trained from scratch.")
    st.dataframe(pd.DataFrame({
        "Stage": ["Input", "Augmentation (training only)", "CNN block 1", "CNN block 2", "CNN block 3",
                  "CNN block 4", "Global Average Pooling", "DNN", "Output"],
        "Layers": ["128 × 128 × 3 image scaled to [0, 1]", "RandomFlip, RandomTranslation (4%)",
                   "Conv2D 16 filters, 5 × 5, stride 2 → MaxPooling → BatchNorm",
                   "Conv2D 32 → MaxPooling → BatchNorm",
                   "Conv2D 64 → BatchNorm → Conv2D 64 → MaxPooling → BatchNorm",
                   "Conv2D 128 → BatchNorm → Conv2D 128 → BatchNorm", "6 × 6 × 128 → 128 features",
                   "Dense 128 (ReLU) → Dropout 30% → Dense 64 (ReLU)", "Dense 4 (softmax)"],
    }), hide_index=True, width="stretch")

elif section == SECTIONS[8]:
    st.header("TensorFlow model: VGG16 transfer learning")
    st.write("Transfer learning reuses a network that was already trained on a large dataset. VGG16 learned general "
             "visual features from more than a million ImageNet photos; this project reuses those features for MRI.")
    st.markdown(
        "1. **Frozen feature extractor.** The 13 VGG16 convolution layers (14,714,688 parameters) were kept "
        "unchanged and turned each 128 × 128 image into a 4 × 4 × 512 feature map.\n"
        "2. **New classifier head.** BatchNorm → Dropout 25% → Flatten → Dense 128 (ReLU) → BatchNorm → "
        "Dropout 40% → Dense 4 (softmax) was trained on these features. Test accuracy: 90.21%.\n"
        "3. **Fine-tuning.** Block 5 of VGG16 was unfrozen and trained together with the head at a very small "
        "learning rate (0.00001). Test accuracy: 91.35%. This fine-tuned model is the one used in the app.\n"
    )
    st.caption("Total parameters of the saved model: 15,766,468. Images are prepared with VGG16's own "
               "`preprocess_input`, which subtracts the ImageNet mean colour.")

elif section == SECTIONS[9]:
    st.header("SVM model")
    st.write("The Support Vector Machine is the classical machine learning baseline. Instead of learning features "
             "from pixels, it uses hand-crafted features.")
    st.markdown(
        "1. **HOG features.** The Histogram of Oriented Gradients divides the grayscale image into 8 × 8-pixel "
        "cells and records the direction of edges in each cell (9 orientation bins, 2 × 2-cell blocks, L2-Hys "
        "normalisation), giving 8,100 values per image.\n"
        "2. **Standardisation.** A `StandardScaler` gives every feature zero mean and unit variance.\n"
        "3. **Classifier.** An SVM with an RBF kernel (C = 1, gamma = 'scale') finds boundaries that separate the "
        "four classes with the largest possible margin.\n"
    )
    st.info("The SVM was trained without probability estimates (`probability=False`). It returns a class, but no "
            "confidence score, so the app shows only its predicted class.", icon=":material/info:")
    st.caption("A grid search over kernel, C and gamma was also run (88.81% test accuracy), but that model was not "
               "saved. The app uses the saved baseline SVM (89.25%).")

elif section == SECTIONS[10]:
    st.header("Model training")
    st.dataframe(pd.DataFrame({
        "": ["Training data", "Validation data", "Optimiser / method", "Batch size", "Epochs",
             "Model selection", "Training time"],
        "CNN + DNN": ["4,343 images", "1,086 images (stratified 80/20 split, seed 42)",
                      "Adam, learning rate 0.001 with cosine decay", "64", "Up to 28 (early stopping, patience 7)",
                      "Lowest validation loss (ModelCheckpoint)", utils.training_time("cnn_dnn") or "Not recorded"],
        "TensorFlow (VGG16)": ["4,343 images", "1,086 images (same split)",
                               "Adam: 0.0005 for the head, 0.00001 for fine-tuning",
                               "64 (head), 32 (fine-tuning)", "Up to 20 (head), 9 (fine-tuning)",
                               "Highest validation accuracy", utils.training_time("tensorflow") or "Not recorded"],
        "SVM": ["5,600 HOG feature vectors", "None", "SVC (RBF kernel, C = 1)", "—", "—",
                "Single fit", "Not recorded"],
    }), hide_index=True, width="stretch")
    st.write("The loss function for both neural networks is sparse categorical cross-entropy, which compares the "
             "predicted probabilities with the integer class labels.")

elif section == SECTIONS[11]:
    st.header("Model evaluation")
    st.write("Each model was evaluated once on test images it never saw during training.")
    st.markdown(
        "- **Accuracy:** share of all test images classified correctly.\n"
        "- **Precision:** when the model predicts a class, how often it is right.\n"
        "- **Recall (sensitivity):** of all images of a class, how many the model found.\n"
        "- **F1-score:** the harmonic mean of precision and recall.\n"
        "- **Macro average:** the mean over the four classes, so every class counts equally.\n"
        "- **Confusion matrix:** a table of true versus predicted classes that shows which mistakes happen."
    )
    st.page_link("pages/2_Model_Comparison.py", label="See the comparison of all three models",
                 icon=":material/leaderboard:")

elif section == SECTIONS[12]:
    st.header("Data leakage prevention")
    st.write("Data leakage happens when information from the test set reaches the model during training. The "
             "model then looks better than it really is.")
    st.markdown(
        "- **Separate test set.** The Testing folder was never used for training or for choosing epochs; it was "
        "used once, at the end.\n"
        "- **Validation split from Training only.** Model selection used a stratified 20% validation split of the "
        "Training folder.\n"
        "- **Duplicate detection.** MD5 fingerprints found no file shared between Training and Testing. Exact "
        "copies inside the same split were removed for the neural networks.\n"
        "- **Same preprocessing everywhere.** Scaling parameters (the SVM's `StandardScaler`) were fitted on "
        "training data only and reused for test images.\n"
    )
    st.warning("**Remaining limitation:** the dataset has no patient IDs, so different scans of the same patient "
               "may appear in both Training and Testing. MD5 fingerprints detect only identical files, not "
               "near-duplicates.", icon=":material/warning:")

st.write("")
utils.disclaimer_box()
