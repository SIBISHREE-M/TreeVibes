import numpy as np
import librosa
from keras.models import load_model
from pushbullet import Pushbullet, PushError
import sounddevice as sd
import soundfile as sf
import csv
import os
from datetime import datetime
import time
import winsound
from termcolor import colored
import pyttsx3

MODEL_PATH = "TreeVibe_model_final.keras"
API_KEY = "o.7ifZYV3QbvQF9mJ284AvG2I7lp0DearM"
SYSTEM_ID = "SystemA"          
TREE_ID = "Tree01"             
RECORD_DURATION = 20
SAMPLE_RATE = 8000
THRESHOLD = 0.7
LOG_FILE = f"treevibes_log_{SYSTEM_ID}.csv"
MONITOR_INTERVAL = 1800
RECORDINGS_DIR = "recordings"
ADAPTIVE_THRESHOLD = True

os.makedirs(RECORDINGS_DIR, exist_ok=True)

print(f"🔧 Loading model for {SYSTEM_ID}...")
model = load_model(MODEL_PATH)

pb = Pushbullet(API_KEY)
engine = pyttsx3.init()
engine.setProperty("rate", 150)

def preprocess_audio_from_array(audio_array, sr=SAMPLE_RATE, n_fft=256, hop_length=128):
    if len(audio_array) < 20 * sr:
        audio_array = np.repeat(audio_array, int(20 * sr / len(audio_array) + 1))
    data = librosa.stft(audio_array, n_fft=n_fft, hop_length=hop_length)
    data = librosa.amplitude_to_db(abs(data))
    data = data[:, :1251]
    data = np.flipud(data)
    data = np.expand_dims(data, axis=-1)
    data = np.repeat(data, 3, axis=-1)
    return data

def send_push_notification(result, prob_infested):
    msg = f"⚠️ TreeVibes Alert!\nSystem: {SYSTEM_ID}\nTree: {TREE_ID}\nDetected: {result.upper()}\nSeverity Prob: {prob_infested:.3f}\nTime: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    try:
        pb.push_note("⚠️ TreeVibes Alert", msg)
        print("📩 Push notification sent successfully!")
    except PushError as e:
        print(f"⚠️ Pushbullet Error: {e}")

def record_audio(duration=RECORD_DURATION, sr=SAMPLE_RATE):
    try:
        print(f"\n🎤 Recording for {duration} seconds for {TREE_ID} on {SYSTEM_ID}...")
        audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
        sd.wait()
        audio = audio.flatten()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{SYSTEM_ID}_{TREE_ID}_{timestamp}.wav"
        filepath = os.path.join(RECORDINGS_DIR, filename)
        sf.write(filepath, audio, sr)
        print(f"✅ Recording finished: {filepath}")
        return audio, sr, filepath
    except Exception as e:
        print(f"❌ Recording failed: {e}")
        return None, sr, None

def play_alert_sound():
    try:
        winsound.Beep(1200, 800)
        engine.say("Infestation detected!")
        engine.runAndWait()
        print("🔔 Alert played (beep + voice).")
    except Exception as e:
        print(f"⚠️ Could not play alert: {e}")

def log_detection(result, prob_clean, prob_infested, filepath):
    severity = "Low"
    if prob_infested >= 0.9:
        severity = "High"
    elif prob_infested >= 0.75:
        severity = "Medium"

    color = "green" if severity=="Low" else "yellow" if severity=="Medium" else "red"
    print(colored(f"{SYSTEM_ID} | {TREE_ID} | {result.upper()} | Severity: {severity} | Prob Infested: {prob_infested:.3f}", color))

    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Timestamp","System_ID","Tree_ID","Result","Severity","Prob_Clean","Prob_Infested","Audio_File"])
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), SYSTEM_ID, TREE_ID, result, severity,
                         f"{prob_clean:.3f}", f"{prob_infested:.3f}", filepath])

def run_pipeline():
    audio, sr, filepath = record_audio()
    if audio is None:
        print(f"⚠️ Skipping detection for {TREE_ID}.")
        return
    processed = preprocess_audio_from_array(audio)
    prediction = model.predict(np.expand_dims(processed, axis=0))[0]
    prob_clean, prob_infested = prediction

    threshold = max(THRESHOLD, prob_infested-0.1) if ADAPTIVE_THRESHOLD else THRESHOLD
    result = "infested" if prob_infested >= threshold else "clean"

    log_detection(result, prob_clean, prob_infested, filepath)
    if result=="infested":
        play_alert_sound()
        send_push_notification(result, prob_infested)

if __name__=="__main__":
    print(f"🌳 TreeVibes System {SYSTEM_ID} - Monitoring {TREE_ID}\n")
    while True:
        run_pipeline()
        print(f"\n🕒 Waiting {MONITOR_INTERVAL/60:.1f} minutes until next cycle...\n")
        time.sleep(MONITOR_INTERVAL)
