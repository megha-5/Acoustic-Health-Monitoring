
import os
import json
import joblib
import librosa
import librosa.display
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datetime import datetime
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024

os.makedirs("uploads", exist_ok=True)
os.makedirs("static", exist_ok=True)

HISTORY_FILE = "history.json"

# Load trained model
model = joblib.load("model/random_forest_model.pkl")

with open("model/class_names.json", "r") as f:
    class_names = json.load(f)


def load_audio(audio_path):
    audio, sr = librosa.load(
        audio_path,
        sr=16000,
        duration=5
    )

    if len(audio) == 0:
        raise ValueError("The uploaded audio is empty.")

    target_length = 16000 * 5

    if len(audio) < target_length:
        audio = np.pad(
            audio,
            (0, target_length - len(audio))
        )

    return audio, sr


def extract_mfcc(audio_path):
    audio, sr = load_audio(audio_path)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1)
    ])

    return features.reshape(1, -1)


def generate_visualizations(audio_path):
    audio, sr = load_audio(audio_path)

    # Generate waveform
    plt.figure(figsize=(10, 3))

    librosa.display.waveshow(
        audio,
        sr=sr
    )

    plt.title("Uploaded Audio Waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("static/waveform.png", dpi=120)
    plt.close()

    # Generate Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=1024,
        hop_length=512,
        n_mels=128
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    plt.figure(figsize=(10, 4))

    librosa.display.specshow(
        mel_db,
        sr=sr,
        hop_length=512,
        x_axis="time",
        y_axis="mel",
        cmap="magma"
    )

    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel Spectrogram")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig("static/spectrogram.png", dpi=120)
    plt.close()


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_history(history):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=4)


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    probabilities = None
    error = None
    waveform = False
    spectrogram = False

    if request.method == "POST":

        if "audio" not in request.files:
            error = "Please select an audio file."

        else:
            file = request.files["audio"]

            if file.filename == "":
                error = "Please select an audio file."

            elif not file.filename.lower().endswith(".wav"):
                error = "Please upload a valid WAV audio file."

            else:
                original_filename = secure_filename(file.filename)

                unique_filename = (
                    datetime.now().strftime("%Y%m%d%H%M%S%f")
                    + "_"
                    + original_filename
                )

                audio_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    unique_filename
                )

                try:
                    file.save(audio_path)

                    features = extract_mfcc(audio_path)

                    generate_visualizations(audio_path)

                    waveform = True
                    spectrogram = True

                    predicted_class = model.predict(features)[0]
                    prediction = class_names[int(predicted_class)]

                    if hasattr(model, "predict_proba"):
                        probability_values = model.predict_proba(
                            features
                        )[0]

                        probabilities = [
                            {
                                "name": class_names[int(class_id)],
                                "value": round(float(probability) * 100, 2)
                            }
                            for class_id, probability
                            in zip(model.classes_, probability_values)
                        ]

                    # Save prediction to history
                    history = load_history()

                    history.insert(0, {
                        "filename": original_filename,
                        "prediction": prediction,
                        "date": datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")
                    })

                    save_history(history)

                except Exception as e:
                    error = "Unable to process this audio. Details: " + str(e)

                    prediction = None
                    probabilities = None
                    waveform = False
                    spectrogram = False

                finally:
                    if os.path.exists(audio_path):
                        os.remove(audio_path)

    history = load_history()

    return render_template(
        "index.html",
        prediction=prediction,
        probabilities=probabilities,
        error=error,
        waveform=waveform,
        spectrogram=spectrogram,
        history=history
    )


if __name__ == "__main__":
    app.run(debug=True)
