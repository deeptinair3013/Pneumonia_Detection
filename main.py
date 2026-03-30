from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Load Model
model = load_model('model/chest_xray_using_transferlearning_model.h5')

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Prediction function
def predict_pneumonia(img_path):
    img = image.load_img(img_path, target_size=(224, 224)) # change size if needed
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)

    if prediction[0][0] > 0.5:
        return 'Pneumonia Detected'
    else:
        return 'Normal'

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    img_path = None

    if request.method == 'POST':
        file = request.files['file']
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            result = predict_pneumonia(filepath)
            img_path = filepath

    return render_template('index.html', result=result, img_path=img_path)
if __name__ == '__main__':
    app.run(debug=True)

