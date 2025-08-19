from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
import base64

from processing.preprocess import preprocess_image, draw_label
from processing.model import tflite_predict

app = Flask(__name__)
socketio = SocketIO(app)

def process_image(image_data):
    """Process image in memory without saving to disk"""
    try:
        # Convert image data to OpenCV format
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        preprocessed_image, preprocessed_image_landmarks = preprocess_image(image)
        prediction = tflite_predict(preprocessed_image)

        _, buffer = cv2.imencode('.jpg', preprocessed_image_landmarks)
        processed_image_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "status": "success",
            "result": prediction,
            "processed_image": f"data:image/jpeg;base64,{processed_image_base64}"
        }
    except Exception as e:
        print(f"Error processing image: {e}")
        return {"status": "error", "message": str(e)}

@app.route('/')
def index():
    return render_template('index.html')

@socketio.on('connect')
def handle_connect():
    print('Client connected')

@socketio.on('video_frame')
def handle_video_frame(data):
    # The incoming data is a base64 string, so we need to decode it
    image_b64 = data['image'].split(',')[1]
    image_data = base64.b64decode(image_b64)
    
    result = process_image(image_data)
    emit('processed_frame', result)


if __name__ == '__main__':
    socketio.run(app, debug=True)