import tensorflow as tf
from tensorflow.keras.models import load_model
import streamlit as st
import numpy as np

# Set the title and add some styling
st.markdown(
    """
    <style>
    body {
        background-color: rgb(236, 196, 214);
        margin: 0;
        display: flex;
        flex-direction: column;
        height: 100vh;
    }
    .container {
        flex-grow: 1;  
        display: flex;
        flex-direction: column;
        justify-content: center;  
    }
    .content {
        border: 2px solid #4CAF50;
        border-radius: 15px;
        color: orange;
        margin: 20px auto;
        max-width: 600px;
        background-color: rgba(237, 235, 224, 0.78);
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
        padding: 10px;
    }
    .header {
        text-align: center;
        font-size: 2.5em;
        color: #4CAF50;
        padding: 10px;
        border-bottom: 3px solid #388E3C;
    }
    .footer {
        text-align: center;
        font-size: 1.2em;
        color: #888;
        border-top: 2px solid #388E3C;
        padding: 10px 0;
        position: fixed; 
        bottom: 0; 
        left: 0;
        right: 0;
        background-color: #f0f4f7; 
    }
    .prediction {
        font-size: 1.5em;
        color: #D32F2F;
        font-weight: bold;
    }
    .accuracy {
        color: #1976D2;
    }
    </style>
    """, unsafe_allow_html=True
)

st.markdown('<div class="header">Yams Image Classification model</div>', unsafe_allow_html=True)

# Load model
model = load_model("C:\Users\Dominic\OneDrive\Desktop\Image_Classifications\Image_Class_Model.ipynb")

data_cat = ['nyamiti', 'olondo', 'punna']
img_height = 180
img_width = 180

# Main content area
with st.container():
    st.markdown('<div class="container">', unsafe_allow_html=True)
    st.markdown('<div class="content"><marquee><big> Welcome to the yams classification application 🤝🤷‍♂️</big></marquee>', unsafe_allow_html=True)

    # User input for image upload 
    uploaded_file = st.file_uploader("Upload an image of yam", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Display the uploaded image
        st.image(uploaded_file, width=200)

        # Load and preprocess the image
        try:
            image_load = tf.keras.utils.load_img(uploaded_file, target_size=(img_height, img_width))
            img_arr = tf.keras.utils.img_to_array(image_load)
            img_bat = tf.expand_dims(img_arr, 0)

            # Make prediction with a progress indicator
            with st.spinner('Classifying...'):
                predict = model.predict(img_bat)
                score = tf.nn.softmax(predict)

            # Get the predicted class
            predicted_class = data_cat[np.argmax(score)]
            confidence = np.max(score)

            # Check if the predicted class is recognized
            if predicted_class in data_cat:
                st.markdown(f'<div class="prediction">The yam in the image is {predicted_class}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="accuracy">With an accuracy of {confidence * 100:.2f}%</div>', unsafe_allow_html=True)
            else:
                st.error("The image is not recognized.")

            # check if predicted class is a specific yam and the price
            if predicted_class is 'punna':
                st.markdown(f'<div><h4>The price of punna ranges from GHs20 to GHs100.</h4> This is the most quality yam </div>', unsafe_allow_html=True )
            elif predicted_class is 'nyamiti':
                st.markdown(f'<div><h4>The price of nyamiti ranges from GHs10 to GHs80.</h4> This is second most quality yam </div>', unsafe_allow_html=True )
            elif predicted_class is 'olondo':
                st.markdown(f'<div><h4>The price of olondo ranges from GHs5 to GHs80.</h4> This is third most quality yam </div>', unsafe_allow_html=True )
            else:
                st.markdown(f'<div><h4>The price of the yam can not be predicted.</h4></div>', unsafe_allow_html=True )
                

        except Exception as e:
            st.error("Error processing image. Please try again.")
    else:
        st.warning("Please upload an image to classify.")

    st.markdown('</div>', unsafe_allow_html=True)  # Close content div
    st.markdown('</div>', unsafe_allow_html=True)  # Close container div

# Footer
st.markdown('<div class="footer">Dominic, the SpiderMan ❤️</div>', unsafe_allow_html=True)







