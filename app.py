import streamlit as st
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from gtts import gTTS

# Load VGG16 model
vgg_model = VGG16()
vgg_model = Model(inputs=vgg_model.inputs, outputs=vgg_model.layers[-2].output)

# Load the trained image captioning model
model = load_model('model.h5')

# Load the tokenizer
with open('tokenizer.pkl', 'rb') as tokenizer_file:
    tokenizer = pickle.load(tokenizer_file)
    
# Set custom web page title
st.set_page_config(page_title="Caption Generator App", page_icon="📷")

# Streamlit app
st.title("Image Caption Generator")
st.markdown(
    "Upload an image, and this app will generate a caption for it using a trained LSTM model."
)

# Upload image
uploaded_image = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

# Process uploaded image
if uploaded_image is not None:
    st.subheader("Uploaded Image")
    st.image(uploaded_image, use_container_width=True)
    
    # Add a button to trigger caption generation
    if st.button("Generate Caption", type="primary"):
        # Display loading spinner while processing
        with st.spinner("Generating caption..."):
            # Load image
            image = load_img(uploaded_image, target_size=(224, 224))
            image = img_to_array(image)
            image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
            image = preprocess_input(image)

            # Extract features using VGG16
            image_features = vgg_model.predict(image, verbose=0)

            # Max caption length
            max_caption_length = 35
            
            # Define function to get word from index
            def get_word_from_index(index, tokenizer):
                return next(
                    (word for word, idx in tokenizer.word_index.items() if idx == index), None
                )

            # Generate caption using the model
            def predict_caption(model, image_features, tokenizer, max_caption_length):
                caption = "startseq"
                for _ in range(max_caption_length):
                    sequence = tokenizer.texts_to_sequences([caption])[0]
                    # The model expects shape (None, 34), so maxlen must be 34 (max_caption_length - 1)
                    sequence = pad_sequences([sequence], maxlen=max_caption_length - 1)
                    yhat = model.predict([image_features, sequence], verbose=0)
                    predicted_index = np.argmax(yhat)
                    predicted_word = get_word_from_index(predicted_index, tokenizer)
                    if predicted_word is None:
                        break
                    caption += " " + predicted_word
                    if predicted_word == "endseq":
                        break
                return caption

            # Generate caption
            generated_caption = predict_caption(model, image_features, tokenizer, max_caption_length)

            # Remove startseq and endseq
            clean_caption = generated_caption.replace("startseq", "").replace("endseq", "").strip()

            st.markdown("### Generated Caption")
            st.subheader(clean_caption)

            # Step 1: Generate the audio for the caption using gTTS
            tts = gTTS(clean_caption, lang='en')
            audio_path = "predicted_caption.mp3"
            tts.save(audio_path)

            # Step 2: Display the audio player
            st.audio(audio_path, format='audio/mp3')