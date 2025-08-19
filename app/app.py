from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from threading import Thread
import subprocess
import cv2
import numpy as np
import base64

from processing.preprocess import preprocess_image, draw_label
from processing.model import tflite_predict

app = Flask(__name__)
# app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app)

# Global variable to hold our FFmpeg process
ffmpeg_process = None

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
    print('Client connected. Starting FFmpeg process.')
    global ffmpeg_process
    # Command to start FFmpeg, listening on stdin for video data
    # and outputting raw frames to stdout.
    ffmpeg_command = [
        'ffmpeg',
        '-i', 'pipe:0',          # Input from stdin
        '-f', 'image2pipe',      # Output format: sequence of images
        '-pix_fmt', 'bgr24',     # Pixel format for OpenCV
        '-vcodec', 'rawvideo',   # Uncompressed video codec
        'pipe:1'                 # Output to stdout
    ]
    ffmpeg_process = subprocess.Popen(ffmpeg_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    
    # Start a background thread to read and process frames from FFmpeg
    thread = Thread(target=read_and_process_frames, args=(ffmpeg_process.stdout,))
    thread.daemon = True
    thread.start()

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected. Terminating FFmpeg process.')
    global ffmpeg_process
    if ffmpeg_process:
        ffmpeg_process.stdin.close()
        ffmpeg_process.terminate()
        ffmpeg_process.wait()
        ffmpeg_process = None

@socketio.on('video_chunk')
def handle_video_chunk(chunk):
    """Receives a binary video chunk and pipes it to FFmpeg."""
    global ffmpeg_process
    if ffmpeg_process and ffmpeg_process.stdin:
        try:
            ffmpeg_process.stdin.write(chunk)
        except BrokenPipeError:
            print("Broken pipe: FFmpeg process may have terminated.")

def read_and_process_frames(stdout):
    """Reads raw frames from FFmpeg's stdout, processes them, and emits results."""
    frame_size = 640 * 480 * 3  # Assuming 640x480 resolution, 3 bytes per pixel (BGR)
    while True:
        frame_data = stdout.read(frame_size)
        if len(frame_data) != frame_size:
            break # End of stream
        
        # Convert raw data to a NumPy array and then to an OpenCV image
        frame = np.frombuffer(frame_data, dtype=np.uint8).reshape((480, 640, 3))
        # We need to re-encode the frame to JPEG for the process_image function
        result = process_image(cv2.imencode('.jpg', frame)[1].tobytes())
        socketio.emit('processed_frame', result)

if __name__ == '__main__':
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)
