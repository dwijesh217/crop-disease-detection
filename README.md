# 🌿 AI-Based Crop Disease Detection

An AI-powered web application that uses Deep Learning and MobileNetV2 to identify possible crop leaf diseases from uploaded images.

The application follows a two-stage prediction pipeline:
1. **Leaf Validation:** Checks whether the uploaded image contains a plant leaf.
2. **Disease Classification:** Predicts the three most likely disease classes from 28 categories.

## 🚀 Live Demo

[Try the Crop Disease Detection Application](https://crop-disease-detectiongit-fdwvh7aqtaydefla8sskzm.streamlit.app/)

## ✨ Features

- Upload leaf images in JPG, JPEG, and PNG formats.
- Leaf and non-leaf image validation.
- Deep learning-based crop disease classification.
- Top 3 prediction results with prediction scores.
- Interactive web interface built with Streamlit.
- Two TensorFlow/Keras models integrated into one application.

## 🧠 Technologies Used

- Python
- TensorFlow and Keras
- MobileNetV2
- NumPy
- Pillow
- Streamlit
- Git and GitHub

## 📊 Model Performance

| Model | Performance |
|---|---:|
| Leaf Validation Model | 99.75% test accuracy |
| Crop Disease Classifier | 50.40% test accuracy |
| Disease Categories | 28 |

*Results are based on the project's evaluation datasets. Performance on real-world images may differ.*

## ⚙️ Application Workflow

1. User uploads a plant image.
2. The leaf validation model checks whether the image contains a leaf.
3. Non-leaf images are rejected.
4. Valid leaf images are passed to the MobileNetV2 disease classifier.
5. The application displays the top three predictions.

## 📁 Project Structure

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

## 💻 Run Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project:

```bash
cd crop-disease-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## ⚠️ Limitations

- The disease classifier achieved 50.40% accuracy on the test dataset.
- Predictions are experimental and should not be treated as confirmed agricultural diagnoses.
- Performance may vary with image quality, lighting, background, and unseen leaf varieties.

## 🔮 Future Improvements

- Improve disease classification accuracy.
- Expand and balance the training dataset.
- Experiment with image augmentation and fine-tuning.
- Improve generalization to real-world images.
- Add more crop disease categories.

## Application Screenshots

### Screenshot 1
![Crop Disease Detection App - Screenshot 1](application_image.png)

### Screenshot 2
![Crop Disease Detection App - Screenshot 2](application_image%282%29.png)

## 👨‍💻 Author

**Dwijesh Tatipigari**

Computer Science Graduate | Aspiring AI/ML Engineer

