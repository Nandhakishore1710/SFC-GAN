from flask import Flask, render_template, request
from keras.models import load_model
import numpy as np
import cv2
import os
from datetime import datetime

  
app = Flask(__name__)


UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


MODEL_PATH = 'model/all_person.h5'
model = load_model(MODEL_PATH, compile=False)


def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (256, 256))
    img = img / 127.5 - 1   
    img = np.expand_dims(img, 0)
    return img 


def postprocess_image(pred):
    pred = ((pred + 1) * 127.5).astype(np.uint8)
    return pred

@app.route('/')
def home():
    return render_template('index.html', input_image=None, output_image=None)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return "No file uploaded", 400

    file = request.files['image']
    if file.filename == '':
        return "No file selected", 400

    
    filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
    input_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(input_path)

    
    img = preprocess_image(input_path)

    
    pred = model.predict(img)[0]
    pred = postprocess_image(pred)

    
    output_filename = "generated_" + filename
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)
    cv2.imwrite(output_path, pred)

    
    return render_template('index.html',
                           input_image=input_path,
                           output_image=output_path)

if __name__ == '__main__':
    app.run(debug=True)
