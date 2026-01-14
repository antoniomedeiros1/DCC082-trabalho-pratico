# Libras Translator

Simple app built with Flask for realtime recognition of LIBRAS hand signs, using WebSocket and RMTP protocols for video streaming, using a `.tflite` model.

> The image classification model was previously trained with an original dataset consisting of 40 hand signs (mostly words related to health context such as fever, flu and other diseases and symptoms, since the original idea was for it to be an assistant in hospitals).

## Project Structure

```
.
├── main.py
├── pyproject.toml
├── app/
│   ├── app.py
│   ├── model/
│   │   ├── hand_landmarker.task
│   │   └── model.tflite
│   ├── processing/
│   │   ├── __main__.py
│   │   ├── defaults.py
│   │   ├── dict.txt
│   │   ├── labels.txt
│   │   ├── model.py
│   │   └── preprocess.py
│   ├── static/
│   │   └── script.js
│   └── templates/
│       └── index.html
```

## Requirements

- [UV](https://docs.astral.sh/uv/getting-started/installation/)
- Python 3.10+

## Installation

1. Clone the repo:
    ```sh
    git clone <url-do-repositorio>
    cd DCC082-trabalho-pratico
    ```

2. Install deps:
    ```sh
    uv sync
    ```

## Run

1. Activate virtual environment:
    ```sh
    source .venv/bin/activate
    ```

2. Run Flask server from `app` folder:
    ```sh
    cd app
    flask run
    ```

3. Access at [http://localhost:5000](http://localhost:5000)

## License

This project is for academic purposes only.
