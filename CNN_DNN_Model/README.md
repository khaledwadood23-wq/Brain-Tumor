# Brain Tumor Classification with a CNN and a DNN

This university project uses TensorFlow and Keras to classify MRI images as **Glioma**, **Meningioma**, **No Tumor** or **Pituitary**. One network learns from scratch. A CNN extracts features and a dense neural network (DNN) uses them to predict the class.

> This project is for education only. Its predictions must never be used for medical decisions.

## Measured results

The new model classified **1,484 of 1,584 test images correctly (93.69%)**. That is 199 more correct predictions than the earlier run on the same cleaned test set.

| Test metric | [Previous report](results/baseline_81/classification_report.txt) | [CNN + DNN report](results/classification_report.txt) |
|---|---:|---:|
| Accuracy | 81.12% | **93.69%** |
| Macro precision | 81.73% | 94.01% |
| Macro recall | 80.97% | 93.57% |
| Macro F1 | 80.32% | 93.50% |
| Incorrect predictions | 299 | 100 |

The best validation loss was 0.0858 at epoch 28, with **98.16% validation accuracy**. Fitting took **4.94 minutes** on this laptop's CPU, excluding file scanning, preprocessing and evaluation. Timing and scores can vary on a new run.

The model labelled 9 Meningioma images as No Tumor, down from 80. Glioma remains the hardest class. The model recognised 310 of 386 Glioma images (80.31% recall) and labelled 40 as Meningioma.

## Run in VS Code

In this organised copy the notebook is in `notebooks/`, the script in `src/`, the trained model in `models/` and the shared dataset in `../data/raw/`. Select the Python environment that has the dependencies installed. This run used Python 3.13.5 and TensorFlow 2.22.0.

**Notebook** — Open [brain_tumor.ipynb](notebooks/brain_tumor.ipynb), select the kernel and click **Run All**. The notebook shows each stage and its plots.

**Script** — Run one of these commands from the `CNN_DNN_Model` folder.

```powershell
python src/brain_tumor.py
python src/brain_tumor.py "C:\path\to\my_mri.jpg"
```

Both versions load [the saved model](models/best_model.keras) if it exists and skip fitting. They still scan the dataset, generate plots and calculate test metrics. If the model is missing, they train it. To retrain and overwrite the saved model and history, set `TRAIN_MODEL = True` (Section 5.3 in the notebook, Section 2 in the script), then run from the start.

To try an image in the notebook, edit `image_path` in Section 10 after running the notebook once. Rerun just that cell. An empty path selects a random example from Testing.

### First setup on Windows

If you need a fresh environment, open the VS Code terminal and run the commands below. Select `.venv` in **Python: Select Interpreter** and in the notebook kernel picker.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ..\requirements.txt
```

If the dataset is missing, download the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and extract its folders into `data/raw/` at the project root. Different releases can have different counts.

```text
data/raw/
  Training/
    glioma/  meningioma/  notumor/  pituitary/
  Testing/
    glioma/  meningioma/  notumor/  pituitary/
```

## How the project works

### 1. Explore and clean

The local copy contains 7,200 images, with 1,400 training and 400 test files per class. The images have 447 different sizes and one, three or four channels. The No Tumor images are smaller and brighter on average. The model might learn these differences, which can limit how well it works on other datasets.

OpenCV checks that each image can be read. The script checks folder names and file types, then uses MD5 fingerprints to detect identical files. It excluded 171 duplicate training files and 16 duplicate test files. The originals stay on disk. The [cleaning report](results/cleaning_report.txt) lists every exclusion.

### 2. Split and preprocess

We split the cleaned Training folder by class with seed 42. This gives 4,343 training images and 1,086 validation images. The 1,584 cleaned Testing images stay separate. No identical files were shared between these sets. Different images of the same person may still exist across sets because the split uses images and lacks verified patient IDs.

We reuse the bytes read during the scan. OpenCV converts each image to RGB and resizes it to 128 × 128. Dividing by 255 puts the pixels in [0, 1]. The label numbers are glioma 0, meningioma 1, notumor 2 and pituitary 3.

### 3. Learn from images

| Part | Purpose |
|---|---|
| Data augmentation | During fitting only, flip images horizontally at random and shift them by up to 4% in each direction. |
| CNN | Six convolutions use 16, 32, 64, 64, 128 and 128 filters. A stride of 2 in the first layer reduces the spatial size early to save CPU time. |
| Max pooling and batch normalization | Pooling keeps strong responses and reduces image size. Batch normalization keeps feature scales more consistent. |
| Global average pooling | Average each of the 128 feature maps, turning 6 × 6 × 128 numbers into 128 features. |
| DNN | Two hidden layers with 128 and 64 neurons combine the features. Dropout randomly switches off 30% of the first hidden layer during training. |
| Output | Softmax gives a probability for each of the four classes. |

With Flatten, the first dense layer would need 589,952 parameters. Global average pooling reduces this to 16,512 and helps limit overfitting. The [whole model](results/model_summary.txt) has 309,476 parameters.

### 4. Train and select a model

Adam starts with a learning rate of 0.001 and gradually takes smaller steps. Sparse categorical crossentropy works with the integer labels. Each batch contains up to 64 images. Training runs for up to 28 epochs and stops early after seven epochs without a drop in validation loss.

ModelCheckpoint saves the model with the lowest validation loss. The script reloads it before testing. The [training history](results/cnn_dnn_history.csv) and [learning curves](results/accuracy_loss.png) show how training and validation changed.

For this run, another program had the old `training_history.csv` open. The new `cnn_dnn_history.csv` contains all 28 epochs from the training log, rounded to four decimal places. New runs write directly to this file.

### 5. Evaluate and predict

Accuracy is the share of correct predictions. Precision measures how often a predicted class is right. Recall measures the share of a class that the model finds. F1 combines precision and recall. Macro averages give each class equal weight.

See the [classification report](results/classification_report.txt), [confusion matrix](results/confusion_matrix.png) and [example prediction](results/example_prediction.png). The prediction uses the same preprocessing as training. The displayed score is the model's softmax output.

The [EDA plots](results/eda/), [preprocessing example](results/preprocessing_example.png) and [training log](results/run_log.txt) are also saved locally.
