# 🌱 Crop Disease Detection Using Deep Learning

An AI-powered web application that identifies whether an uploaded image contains a leaf and predicts possible crop diseases using Deep Learning and MobileNetV2.

## 📌 Project Overview

This project uses two trained TensorFlow/Keras models:

1. **Leaf Validator:** Checks whether the uploaded image contains a leaf.
2. **Crop Disease Classifier:** Predicts the possible disease and displays the top 3 predictions with confidence scores.

The application is built using Streamlit and allows users to upload images through a simple web interface.

## ✨ Features

- Leaf and non-leaf image validation.
- Crop disease classification across 28 classes.
- Top 3 disease predictions.
- Confidence scores for predictions.
- Interactive Streamlit web interface.

## 🛠️ Technologies Used

- Python
- TensorFlow and Keras
- MobileNetV2
- NumPy
- Pillow (PIL)
- Streamlit

## 🧠 Models Used

| Model | Purpose |
|---|---|
| Leaf Validator | Leaf / non-leaf image classification |
| MobileNetV2 | Crop disease classification |

### Model Performance

| Model | Test Accuracy |
|---|---:|
| Leaf Validator | 99.75% |
| Disease Classifier | 50.40% |

*Note: These results are based on the project's test datasets. Performance on real-world images may vary.*

## 📂 Project Structure

```text
crop-disease-detection/
│
├── app.py
├── class_names.txt
├── leaf_validator.keras
├── mobilenet_finetuned.keras
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/crop-disease-detection.git
```

Navigate into the project folder:

```bash
cd crop-disease-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 🔄 Application Workflow

1. Upload an image.
2. The Leaf Validator checks the uploaded image.
3. If the image is not a leaf, the application rejects it.
4. If it is a leaf, the disease classifier processes the image.
5. The application displays the top 3 predictions and confidence scores.

## ⚠️ Limitations

- The disease classifier currently achieves 50.40% test accuracy.
- Predictions may be incorrect for images that differ from the training dataset.
- This project is experimental and should not be used as the sole basis for agricultural treatment decisions.

## 🚀 Future Improvements

- Improve disease classification accuracy.
- Expand the dataset with diverse real-world images.
- Add more crop disease categories.
- Improve image preprocessing and model generalization.
- Deploy the application for public access.

## 👨‍💻 Author

**Dwijesh Tatipigari**

GitHub: https://github.com/YOUR-USERNAME
