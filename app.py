from fastapi import FastAPI, File, UploadFile
from pydub import AudioSegment
import speech_recognition as sr
import whisper
from vosk import Model, KaldiRecognizer
import json, wave, os

app = FastAPI()
# ----------------------
# Utility: save uploaded file
# ----------------------
def save_upload_file(upload_file: UploadFile, destination: str) -> str:
    with open(destination, "wb") as buffer:
        buffer.write(upload_file.file.read())
    return destination

# ----------------------
# 1️⃣ Google Speech Recognition
# ----------------------
@app.post("/transcribe/google")
async def transcribe_google_api(file: UploadFile = File(...)):
    filepath = save_upload_file(file, "google_input.wav")
    recognizer = sr.Recognizer()
    audio = AudioSegment.from_wav(filepath)
    chunk_length_ms = 30000  # 30 sec

    results = []
    for i, chunk in enumerate(audio[::chunk_length_ms]):
        start_time = i * (chunk_length_ms / 1000)
        end_time = start_time + (len(chunk) / 1000)
        chunk.export("temp.wav", format="wav")
        with sr.AudioFile("temp.wav") as source:
            audio_data = recognizer.record(source)
            try:
                text = recognizer.recognize_google(audio_data)
            except sr.UnknownValueError:
                text = ""
        results.append({
            "start": round(start_time, 2),
            "end": round(end_time, 2),
            "text": text
        })

    with open("google_result.txt", "w") as f:
        f.write(json.dumps(results, indent=2))

    return {"message": "Google transcription complete", "output_file": "google_result.txt"}

# ----------------------
# 2️⃣ Whisper (local model)
# ----------------------
@app.post("/transcribe/whisper")
async def transcribe_whisper_api(file: UploadFile = File(...)):
    filepath = save_upload_file(file, "whisper_input.wav")
    model = whisper.load_model("base")
    audio = whisper.load_audio(filepath)
    duration = len(audio) / 16000  # seconds
    chunk_length_sec = 30
    results = []

    for i in range(0, int(duration), chunk_length_sec):
        segment = audio[i*16000:(i+chunk_length_sec)*16000]
        result = model.transcribe(segment)
        results.append({
            "start": i,
            "end": i + chunk_length_sec,
            "text": result["text"].strip()
        })

    with open("whisper_result.txt", "w") as f:
        f.write(json.dumps(results, indent=2))

    return {"message": "Whisper transcription complete", "output_file": "whisper_result.txt"}

# ----------------------
# 3️⃣ VOSK (offline)
# ----------------------
@app.post("/transcribe/vosk")
async def transcribe_vosk_api(file: UploadFile = File(...)):
    filepath = save_upload_file(file, "vosk_input.wav")
    model_path = "vosk-model-small-en-us-0.15"
    if not os.path.exists(model_path):
        return {"error": "Please download and unzip VOSK model first."}

    wf = wave.open(filepath, "rb")
    model = Model(model_path)
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)
    chunk_frames = int(30 * wf.getframerate())  # 30s chunks

    results = []
    start_time = 0.0
    while True:
        data = wf.readframes(chunk_frames)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            text = result.get("text", "")
        else:
            partial = json.loads(rec.PartialResult())
            text = partial.get("partial", "")
        end_time = start_time + 30
        results.append({
            "start": round(start_time, 2),
            "end": round(end_time, 2),
            "text": text.strip()
        })
        start_time = end_time

    with open("vosk_result.txt", "w") as f:
        f.write(json.dumps(results, indent=2))

    return {"message": "VOSK transcription complete", "output_file": "vosk_result.txt"}
