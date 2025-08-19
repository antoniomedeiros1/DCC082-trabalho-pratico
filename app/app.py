from flask import Flask, render_template
from flask_socketio import SocketIO
import cv2
import numpy as np
import base64
import eventlet

from processing.preprocess import preprocess_image, draw_label
from processing.model import tflite_predict

eventlet.monkey_patch()
app = Flask(__name__)
socketio = SocketIO(app, async_mode='eventlet')

def process_frame(frame_data):
    """Process a single video frame in memory"""
    try:
        # Convert base64 image data to OpenCV format
        nparr = np.frombuffer(base64.b64decode(frame_data.split(',')[1]), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Example processing: convert to grayscale and detect edges
        # gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # processed_frame = cv2.Canny(gray, 100, 200)

        preprocessed_image, preprocessed_image_landmarks = preprocess_image(frame)
        prediction = tflite_predict(preprocessed_image)

        # Convert processed frame back to base64
        _, buffer = cv2.imencode('.jpg', preprocessed_image_landmarks)
        processed_image = f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"
        return {
            "image": processed_image,
            "label": prediction,
        }
    except Exception as e:
        print(f"Processing error: {str(e)}")
        return None

@socketio.on('connect')
def handle_connect():
    print('Client connected')

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

@socketio.on('video_frame')
def handle_frame(frame_data):
    # Process the frame and send back the result
    processed_frame = process_frame(frame_data)
    if processed_frame:
        socketio.emit('processed_frame', processed_frame)

@app.route('/')
def index():
    return render_template('index.html')

if __name__ == '__main__':
    socketio.run(app, debug=True, port=5000)
