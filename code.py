# ================= IMPORTS =================
from gtts import gTTS
import os
import speech_recognition as sr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ================= DATA =================
texts = [
    "network slow", "no signal", "internet not working",
    "bill amount wrong", "extra charges", "incorrect bill",
    "sim not activated", "need sim activation", "sim issue"
]

labels = [
    "network_issue", "network_issue", "network_issue",
    "billing_issue", "billing_issue", "billing_issue",
    "sim_issue", "sim_issue", "sim_issue"
]

# ================= MODEL =================
vec = TfidfVectorizer()
X = vec.fit_transform(texts)

model = LogisticRegression(max_iter=200)
model.fit(X, labels)

# ================= TEXT TO SPEECH =================
def speak(text):
    print("🤖:", text)
    try:
        tts = gTTS(text=text, lang='en')
        tts.save("voice.mp3")
        os.system("start voice.mp3")  # works on Windows
    except Exception as e:
        print("TTS Error:", e)

# ================= SPEECH TO TEXT =================
def listen():
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            print("🎤 Listening...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source)
    except Exception as e:
        print("Mic Error:", e)
        speak("Microphone not working.")
        return ""

    try:
        text = recognizer.recognize_google(audio)
        print("🧑 You:", text)
        return text.lower()
    except sr.UnknownValueError:
        return ""
    except sr.RequestError:
        speak("Network error with speech service.")
        return ""

# ================= RESPONSE SYSTEM =================
def get_response(issue):
    responses = {
        "network_issue": "Please check your network or restart your router.",
        "billing_issue": "Please verify your bill or contact billing support.",
        "sim_issue": "Please reinsert your SIM or visit a service center."
    }
    return responses.get(issue, "Sorry, I could not understand your issue.")

# ================= MAIN =================
if __name__ == "__main__":
    speak("Hello! Please describe your problem.")

    user_input = listen()

    if user_input:
        vec_input = vec.transform([user_input])
        prediction = model.predict(vec_input)[0]

        speak(f"I detected a {prediction.replace('_', ' ')}")
        response = get_response(prediction)
        speak(response)
    else:
        speak("Sorry, I did not catch that. Please try again.")
