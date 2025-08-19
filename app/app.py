from flask import Flask, render_template
from flask_socketio import SocketIO, emit
from threading import Thread
import subprocess
import re
import cv2
import numpy as np
import base64

# Assuming these modules exist in a 'processing' directory
from processing.preprocess import preprocess_image, draw_label
from processing.model import tflite_predict

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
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

def video_processing_thread():
    """
    Starts an FFmpeg subprocess and creates a thread to process its output.
    This function now dynamically determines the video resolution from FFmpeg's stderr.
    """
    global ffmpeg_process
    try:
        ffmpeg_command = [
            'ffmpeg',
            '-i', 'pipe:0',          # Input from stdin
            '-f', 'image2pipe',      # Output format: sequence of images
            '-pix_fmt', 'bgr24',     # Pixel format for OpenCV
            '-vcodec', 'rawvideo',   # Uncompressed video codec
            'pipe:1'                 # Output to stdout
        ]
        ffmpeg_process = subprocess.Popen(
            ffmpeg_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

        # --- Dynamic Resolution Parsing ---
        width, height = None, None
        # Read from FFmpeg's stderr pipe line by line
        for line in iter(ffmpeg_process.stderr.readline, b''):
            line_str = line.decode('utf-8').strip()
            print(f"FFMPEG: {line_str}") # Log FFmpeg output for debugging
            
            # Search for the resolution pattern (e.g., "1280x720")
            match = re.search(r'(\d{2,})x(\d{2,})', line_str)
            if match:
                width = int(match.group(1))
                height = int(match.group(2))
                print(f"Successfully detected stream resolution: {width}x{height}")
                break # Stop searching once found
        
        if width and height:
            # If resolution was found, start the frame processing loop
            read_and_process_frames(ffmpeg_process.stdout, width, height)
        else:
            print("Could not determine video resolution from FFmpeg output.")

    except Exception as e:
        print(f"Error in video processing thread: {e}")

@socketio.on('connect')
def handle_connect():
    """Starts the video processing thread when a client connects."""
    print('Client connected. Starting video processing thread.')
    thread = Thread(target=video_processing_thread)
    thread.daemon = True
    thread.start()

@socketio.on('disconnect')
def handle_disconnect():
    """Cleans up the FFmpeg process when a client disconnects."""
    print('Client disconnected. Terminating FFmpeg process.')
    global ffmpeg_process
    if ffmpeg_process:
        try:
            ffmpeg_process.stdin.close()
            ffmpeg_process.terminate()
            ffmpeg_process.wait()
        except Exception as e:
            print(f"Error terminating FFmpeg: {e}")
        finally:
            ffmpeg_process = None

@socketio.on('video_chunk')
def handle_video_chunk(chunk):
    """Receives a binary video chunk and pipes it to FFmpeg's stdin."""
    global ffmpeg_process
    if ffmpeg_process and ffmpeg_process.stdin and not ffmpeg_process.stdin.closed:
        try:
            ffmpeg_process.stdin.write(chunk)
        except BrokenPipeError:
            print("Broken pipe: FFmpeg process may have terminated unexpectedly.")
        except Exception as e:
            print(f"Error writing to FFmpeg stdin: {e}")

def read_and_process_frames(stdout, width, height):
    """
    Reads raw frames from FFmpeg's stdout, processes them, and emits results.
    It now uses the dynamically detected width and height.
    """
    frame_size = width * height * 3
    while True:
        try:
            frame_data = stdout.read(frame_size)
            if len(frame_data) != frame_size:
                print("Incomplete frame read, ending stream.")
                break
            
            # Convert raw byte data to a NumPy array with the correct dimensions
            frame = np.frombuffer(frame_data, dtype=np.uint8).reshape((height, width, 3))
            
            # Re-encode the raw frame to JPEG bytes for the process_image function
            is_success, jpeg_buffer = cv2.imencode('.jpg', frame)
            if is_success:
                result = process_image(jpeg_buffer.tobytes())
                socketio.emit('processed_frame', result)

        except Exception as e:
            print(f"Error in frame processing loop: {e}")
            break

if __name__ == '__main__':
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)
