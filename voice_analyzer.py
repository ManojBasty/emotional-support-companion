import speech_recognition as sr
from transformers import pipeline
import numpy as np
import librosa

# --- Load Models (Done once at the start) ---
print("Loading speech-to-text model...")
recognizer = sr.Recognizer()

print("Loading voice emotion model...")
# This pipeline is specifically for audio classification
voice_emotion_classifier = pipeline("audio-classification", model="superb/wav2vec2-base-superb-er")
print("All models loaded!")


def analyze_voice_emotion(audio_data, sample_rate):
    """
    Analyzes the emotion from raw audio data.
    """
    try:
        # The model expects a 1D array (waveform) and a sampling rate
        # We need to convert the raw audio bytes to a NumPy array of floats
        y = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)

        # The model was trained on audio with a 16kHz sample rate.
        # We must resample our audio to match this.
        if sample_rate != 16000:
            y = librosa.resample(y=y, orig_sr=sample_rate, target_sr=16000)

        # Pass the audio array to the classifier
        predictions = voice_emotion_classifier(y, sampling_rate=16000)
        
        # The output is a list of dictionaries. Let's find the one with the highest score.
        primary_emotion = max(predictions, key=lambda x: x['score'])
        
        return primary_emotion['label'], primary_emotion['score']

    except Exception as e:
        print(f"Error in voice emotion analysis: {e}")
        return "error", 0.0


def listen_and_process():
    """
    Listens, transcribes text, and analyzes voice emotion.
    """
    with sr.Microphone() as source:
        print("\nListening...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        recognizer.pause_threshold = 1.5
        
        try:
            # We've added a 5-second timeout to the listener.
            audio = recognizer.listen(source, timeout=5)
        except sr.WaitTimeoutError:
            # This code runs if no speech is detected within 5 seconds.
            print("DEBUG: Listening timed out while waiting for phrase to start.")
            return None, None, None # Return nothing to the main loop.

    # (The rest of the function stays exactly the same)
    # Get the raw audio data and sample rate
    raw_audio_data = audio.get_raw_data()
    sample_rate = audio.sample_rate

    # --- Part 1: Transcribe Speech to Text ---
    transcribed_text = None
    try:
        print("Transcribing text...")
        transcribed_text = recognizer.recognize_google(audio)
        print(f"You said: {transcribed_text}")
    except sr.UnknownValueError:
        print("Sorry, I did not understand the words.")
    except sr.RequestError as e:
        print(f"Could not request results from Google; {e}")

    # --- Part 2: Analyze Voice Emotion ---
    voice_emotion, confidence = analyze_voice_emotion(raw_audio_data, sample_rate)

    return transcribed_text, voice_emotion, confidence


# --- Test Block ---
if __name__ == "__main__":
    # The first time you run this, it will download the Wav2Vec2 model (it's large!)
    text, emotion, score = listen_and_process()
    
    print("\n--- Analysis Complete ---")
    if text:
        print(f"Transcribed Text: {text}")
    if emotion:
        print(f"Detected Voice Emotion: {emotion} (Confidence: {score:.2f})")