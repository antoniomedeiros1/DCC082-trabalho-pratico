from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64

from processing.preprocess import preprocess_image, draw_label
from processing.model import tflite_predict

app = Flask(__name__)

def process_image(image_data):
    """Process image in memory without saving to disk"""
    try:
        # Convert image data to OpenCV format
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # # Example processing: convert to grayscale and detect edges
        # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # edges = cv2.Canny(gray, 100, 200)

        # # Convert processed image back to base64
        # _, buffer = cv2.imencode('.jpg', edges)
        # processed_image_base64 = base64.b64encode(buffer).decode('utf-8')

        preprocessed_image, preprocessed_image_landmarks = preprocess_image(image)
        prediction = tflite_predict(preprocessed_image)

        # final_image = draw_label(preprocessed_image_landmarks, prediction)

        _, buffer = cv2.imencode('.jpg', preprocessed_image_landmarks)
        processed_image_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "status": "success",
            "result": prediction,
            "processed_image": f"data:image/jpeg;base64,{processed_image_base64}"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image provided"})

    image_file = request.files['image']
    image_data = image_file.read()

    result = process_image(image_data)
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)
