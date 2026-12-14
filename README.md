# Brain Tumor Classification Using Neural Networks

**MRI-Based Brain Tumor Classification Using Machine Learning and Deep Learning.**

This university project classifies brain MRI scans into four classes: **Glioma**, **Meningioma**, **Pituitary** and **No Tumor**. It compares three trained models and presents them in an interactive Streamlit web application.

| App name | Model | Saved model file |
|---|---|---|
| **TensorFlow Model** | VGG16 transfer learning, fine-tuned (TensorFlow/Keras) | `VGG-16/VGG16_Transfer_Learning/models/vgg16_finetuned/best_model.keras` |
| **CNN + DNN Model** | CNN + dense network trained from scratch (TensorFlow/Keras) | `CNN_DNN_Model/models/best_model.keras` |
| **SVM Model** | HOG features + RBF Support Vector Machine (scikit-learn) | `SVM_Model/models/svm_model.pkl` + `scaler.pkl` + `label_encoder.pkl` |

> **Medical disclaimer.** This application is developed for educational and research purposes only. It is not a medical diagnostic tool and should not be used to make medical decisions. Always consult a qualified healthcare professional.

## Results

All values come from the evaluation reports saved by the notebooks. No model was retrained for the app.

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1-score (macro) | Test images | Report |
|---|---:|---:|---:|---:|---|---|
| **CNN + DNN** | **93.69%** | 94.01% | 93.57% | 93.50% | 1,584 | [report](CNN_DNN_Model/results/classification_report.txt) |
| TensorFlow (VGG16 fine-tuned) | 91.35% | 91.68% | 91.21% | 91.10% | 1,584 | [report](VGG-16/VGG16_Transfer_Learning/results/vgg16_finetuned/classification_report.txt) |
| SVM (HOG) | 89.25% | 90% | 89% | 89% | 1,600 | [report](SVM_Model/results/classification_report.txt) |

- **Test sets differ.** The CNN + DNN and TensorFlow models were tested on 1,584 images after exact duplicates were removed. The SVM was tested on all 1,600 Testing images.
- **SVM precision.** The SVM notebook printed its per-class metrics with 2 decimals, so they are shown as whole percentages.
- **Validation results.** These come from the saved training histories: 98.16% for the CNN + DNN (epoch 28, lowest validation loss) and 95.12% for VGG16 (epoch 8, highest validation accuracy). The SVM had no validation split.

## The Streamlit application

| Page | What it shows |
|---|---|
| **Home** | Project overview, objectives, the four classes, the three models and their test accuracy |
| **Model Prediction** | Upload a JPG/PNG MRI image (or pick a sample) and choose a model. The page shows the predicted class, plus the confidence and class probabilities for the two neural networks. You can also run all three models on the same image. |
| **Model Comparison** | Metrics table and charts for accuracy, precision, recall and F1, with the best model highlighted. Validation results are shown separately. |
| **Model Evaluation** | Confusion matrix, per-class report and training/validation curves for each model |
| **Project Information** | Methodology: dataset, EDA, cleaning, preprocessing, augmentation, dimensionality reduction, architectures, training, evaluation and data-leakage prevention |

### How the app handles predictions

**Each model gets its own preprocessing**, the same steps it was trained with:

| Model | Preprocessing |
|---|---|
| TensorFlow (VGG16) | Decode in color → BGR to RGB → resize to 128 × 128 (`INTER_AREA`) → `keras.applications.vgg16.preprocess_input` |
| CNN + DNN | Decode in color → BGR to RGB → resize to 128 × 128 (`INTER_AREA`) → divide by 255 |
| SVM | Decode in grayscale → resize to 128 × 128 and divide by 255 → HOG (9 orientations, 8 × 8 cells, 2 × 2 blocks, L2-Hys, 8,100 values) → saved `StandardScaler` → saved `SVC` |

The SVM step reuses the project's own code in `SVM_Model/src/brain_tumor/`.

- **Class order:** all models use Glioma (0), Meningioma (1), No Tumor (2), Pituitary (3).
- **No SVM confidence:** the saved SVM was trained with `probability=False`, so the app shows its predicted class only and never invents a confidence score.
- **Lazy loading:** each model is loaded the first time it is used and then cached with `st.cache_resource`. Nothing is loaded at startup.
- **Uploads stay in memory:** uploaded images are never written to disk.
- **Friendly errors:** missing model files, invalid or corrupted images, unsupported formats and missing results all show a clear message instead of a crash.

## Project structure

```text
Brain_Tumor_Classification_Professional/
├── app/                                Streamlit application
│   ├── __init__.py
│   ├── app.py                          entry point, navigation and home page
│   ├── utils.py                        model registry, preprocessing, loading, saved-results parsing, styling
│   ├── pages/
│   │   ├── 1_Model_Prediction.py
│   │   ├── 2_Model_Comparison.py
│   │   ├── 3_Project_Information.py
│   │   └── 4_Model_Evaluation.py
│   └── assets/samples/                 4 test images (one per class) for trying the app
├── .streamlit/config.toml              theme and upload limit
├── requirements.txt                    app / deployment dependencies (pinned)
├── requirements-notebooks.txt          extra packages for running the notebooks
├── .gitignore   .gitattributes   README.md
├── data/raw/                           dataset (not in the repository, see below)
├── CNN_DNN_Model/
│   ├── notebooks/brain_tumor.ipynb     src/brain_tumor.py
│   ├── models/                         best_model.keras, baseline_81/best_model.keras
│   └── results/                        reports, histories, figures, eda/
├── VGG-16/VGG16_Transfer_Learning/
│   ├── notebooks/                      brain_tumor_vgg16.ipynb, brain_tumor_vgg16_finetune.ipynb
│   ├── models/                         brain_tumor_vgg16.keras, vgg16_finetuned/best_model.keras
│   └── results/                        vgg16/, vgg16_finetuned/
└── SVM_Model/
    ├── notebooks/                      1_data_audit … 6_hyperparameter_tuning, DNN.ipynb
    ├── src/brain_tumor/                preprocessing.py, features.py
    ├── models/                         svm_model.pkl, scaler.pkl, label_encoder.pkl, svm_pipeline_v2.joblib
    ├── features/                       HOG feature matrices (not in the repository)
    └── results/                        classification_report.txt, confusion_matrix.png, hyperparameter_tuning_report.txt
```

## Run locally

Use Python 3.13, the version the models were built with. Run all commands from the project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

On macOS/Linux, use `source .venv/bin/activate` and then `pip install -r requirements.txt` and `streamlit run app/app.py`.

The app opens at http://localhost:8501. It works without the dataset: use the upload box or the built-in sample images.

To run the **notebooks**, also install `requirements-notebooks.txt` and download the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) into `data/raw/Training` and `data/raw/Testing`.

## Model file sizes and GitHub limits

| File | Size | In the repository |
|---|---:|---|
| `SVM_Model/models/svm_model.pkl` | 234.5 MB | Yes, with **Git LFS** (GitHub rejects files over 100 MB) |
| `VGG-16/.../vgg16_finetuned/best_model.keras` | 68.3 MB | Yes (GitHub warns over 50 MB but accepts it) |
| `VGG-16/.../models/brain_tumor_vgg16.keras` | 68.3 MB | Yes (used only by the fine-tuning notebook) |
| `SVM_Model/models/svm_pipeline_v2.joblib` | 7.9 MB | Yes (not used by the app) |
| `CNN_DNN_Model/models/best_model.keras` | 3.6 MB | Yes |
| `data/raw/` (7,200 images) | 177 MB | **No**, excluded by `.gitignore` |
| `SVM_Model/features/*.npy` | 223 MB | **No**, can be regenerated by notebook 4 |

**Git LFS** stores large files outside the normal Git history and downloads them on clone. `.gitattributes` already marks `svm_model.pkl` for LFS. LFS storage and bandwidth count against your GitHub account's quota, and each Streamlit Cloud deployment downloads the file again.

**External hosting** is an alternative. Upload the large file to a GitHub Release or the Hugging Face Hub, and download it into `SVM_Model/models/` before starting the app. If a model file is missing, the app keeps working and shows a clear message for that model only.

## Upload to GitHub

Your user folder (`C:\Users\<you>`) is itself a Git repository. Create a **separate** repository inside the project folder so that only this project is uploaded.

1. Install [Git LFS](https://git-lfs.com) once, then run these commands in the project folder:
   ```powershell
   git init
   git lfs install
   git add .gitattributes
   git add .
   git status            # check: no data/raw, no .npy files, no .venv
   git lfs ls-files      # should list SVM_Model/models/svm_model.pkl
   git commit -m "Brain tumor classification project with Streamlit app"
   ```
2. Create an empty repository on GitHub (no README), then run:
   ```powershell
   git branch -M main
   git remote add origin https://github.com/<your-username>/<repository-name>.git
   git push -u origin main
   ```

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub as above. It can be public or private.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and click **Create app**.
3. Choose the repository and the branch `main`, and set **Main file path** to `app/app.py`.
4. Open **Advanced settings** and select **Python 3.13**.
5. Click **Deploy**. Community Cloud installs `requirements.txt` from the repository root and reads `.streamlit/config.toml`.

Deployment notes:
- **First start is slow.** Installing TensorFlow takes several minutes. Each model also loads when first selected, which takes a few seconds for VGG16 and the SVM.
- **Memory.** Community Cloud apps have limited memory. All three models together use several hundred MB. If the app runs out of memory, use only the models you need, or deploy on a platform with more RAM.
- **LFS file missing on Cloud.** If `svm_model.pkl` is not downloaded, the SVM page shows a "model files are missing" message. In that case, check that the file is really stored in LFS (`git lfs ls-files`) or use external hosting.

## Limitations

- The models were trained on one public dataset with images from several sources. *No Tumor* images are smaller and brighter on average, so models may partly learn source differences. Performance on MRI images from other scanners or hospitals is unknown.
- The dataset has no patient IDs. MD5 checks remove identical files only, not different scans of the same patient.
- The SVM's results are on a different test set (1,600 images, no duplicate removal) from the neural networks (1,584 images). It also has no probability output, and no training time was recorded for it.
- The app checks that a file is a valid JPG/PNG image. It cannot check whether the image is actually a brain MRI, so the models will return a class for any picture.
- Softmax probabilities show how confident a model is, not the clinical probability of a tumor.

## Changes from the original folders

This folder is an organised copy of the original project folders. The originals were not modified, and files keep their original names.

- **Moved files:** the trained `.keras` files moved from `results/` to `models/` folders, and the CNN + DNN script moved to `src/`.
- **Updated paths:** only path lines in the notebooks and in `brain_tumor.py` were edited, so they find `data/raw/` and the `models/` folders. Notebook outputs, metrics and plots are unchanged.
- **SVM results:** `SVM_Model/results/` was added. It holds the SVM's classification report and confusion-matrix figure, copied unchanged from the saved outputs of notebooks 5 and 6.
