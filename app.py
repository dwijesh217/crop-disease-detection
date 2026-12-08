
import streamlit as st
import tensorflow as tf
import numpy as np
import os

from PIL import Image


# Page configuration
st.set_page_config(
    page_title="Crop Disease Detection",
    page_icon="🌿",
    layout="centered"
)


# Application title
st.title("🌿 AI-Based Crop Disease Detection")

st.markdown(
    """
    Identify possible plant leaf diseases using a
    Deep Learning model powered by MobileNetV2.

    Upload a leaf image below to get the Top 3 predictions.
    """
)


# Sidebar
st.sidebar.title("🌱 About Project")

st.sidebar.write(
    """
    This application uses a Deep Learning model
    to identify possible crop leaf diseases.
    """
)

st.sidebar.subheader("Model Information")

st.sidebar.write("**Architecture:** MobileNetV2")
st.sidebar.write("**Framework:** TensorFlow / Keras")
st.sidebar.write("**Input Image Size:** 224 × 224")
st.sidebar.write("**Number of Classes:** 28")

st.sidebar.info(
    "This application is for educational purposes. "
    "Predictions are not confirmed disease diagnoses."
)


# Load both models only once
@st.cache_resource
def load_models():

    # Leaf validation model
    leaf_model = tf.keras.models.load_model(
        "leaf_validator.keras",
        safe_mode=False
    )

    # Crop disease classification model
    disease_model = tf.keras.models.load_model(
        "mobilenet_finetuned.keras",
        custom_objects={
            "preprocess_input":
                tf.keras.applications.mobilenet_v2.preprocess_input
        },
        safe_mode=False
    )

    return leaf_model, disease_model

st.write("Files available to Streamlit:", os.listdir(os.path.dirname(__file__)))
leaf_model, model = load_models()


# Load class names from text file
with open("class_names.txt", "r") as file:
    class_names = [line.strip() for line in file if line.strip()]


# Image uploader
uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:
        # Open image
        image = Image.open(uploaded_file).convert("RGB")

    except Exception:
        st.error(
            "Invalid image file. Please upload a valid JPG or PNG image."
        )
        st.stop()

    # Display uploaded image
    st.image(
        image,
        caption="Uploaded Image",
        width="stretch"
    )

    st.success("Image uploaded successfully!")

    # Prediction button
    if st.button("Predict Disease"):

        # Resize image
        resized_image = image.resize((224, 224))

        # Convert image to NumPy array
        image_array = np.array(resized_image)

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # --------------------------------
        # STEP 1: LEAF VALIDATION
        # --------------------------------

        leaf_prediction = leaf_model.predict(
            image_array,
            verbose=0
        )

        non_leaf_probability = float(
            leaf_prediction[0][0]
        )

        # Reject non-leaf images
        if non_leaf_probability >= 0.5:

            st.error(
                "This image does not appear to be a plant leaf. "
                "Please upload a clear leaf image."
            )

            st.stop()

        else:

            st.success(
                "Leaf detected successfully! "
                "Now identifying possible disease..."
            )

        # --------------------------------
        # STEP 2: DISEASE CLASSIFICATION
        # --------------------------------

        predictions = model.predict(
            image_array,
            verbose=0
        )

        # Get Top 3 prediction indices
        top_3_indices = np.argsort(
            predictions[0]
        )[-3:][::-1]

        # --------------------------------
        # STEP 3: DISPLAY RESULTS
        # --------------------------------

        st.subheader("🏆 Top 3 Prediction Results")

        for rank, index in enumerate(
            top_3_indices,
            start=1
        ):

            predicted_class = class_names[index]

            confidence = float(
                predictions[0][index]
            ) * 100

            with st.container(border=True):

                st.markdown(
                    f"### {rank}. {predicted_class.replace('_', ' ')}"
                )

                st.metric(
                    label="Prediction Score",
                    value=f"{confidence:.2f}%"
                )

                st.progress(confidence / 100)

        # Display warning
        st.warning(
            "This is an experimental ML prediction, "
            "not a confirmed plant disease diagnosis. "
            "The disease classification model achieved "
            "50.40% accuracy on our test dataset."
        )


# Footer
st.markdown("---")

st.markdown(
    """
    <div style="text-align: center;">
        <p>🌿 AI-Based Crop Disease Detection</p>
        <p>Built using Python, TensorFlow, MobileNetV2 and Streamlit</p>
        <p>Educational Project | 2026</p>
    </div>
    """,
    unsafe_allow_html=True
)
