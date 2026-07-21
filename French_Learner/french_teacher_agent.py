import os
import random
import sys
import tempfile
import time
import speech_recognition as sr
from gtts import gTTS
import pygame
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
pygame.mixer.init()


# -------------------------
# CONFIG
# -------------------------

WHISPER_MODEL = "medium"              # "small" = faster first run, "medium" = better accuracy
CLAUDE_MODEL = "claude-haiku-4-5-20251001"
MIC_DEVICE_INDEX = None               # None = system default input device; set to an int from --list-mics to force a specific one
EXCHANGES_PER_TOPIC = 4              # turns before steering to a new topic

TOPICS = [
    "the weather and seasons in France",
    "French cuisine and food culture",
    "family and relationships",
    "work, study, and daily routines",
    "hobbies, sports, and free time",
    "travel and dream destinations",
    "French culture and traditions",
    "movies, music, and entertainment",
    "shopping and city life",
    "nature and the environment",
    "technology and social media",
    "childhood memories and growing up",
]

ASSESSMENT_QUESTIONS = [
    {
        "english": "Please introduce yourself in French -- your name, where you're from, and something you like.",
        "french": "Presentez-vous en francais : votre nom, d'ou vous venez, et quelque chose que vous aimez."
    },
    {
        "english": "In French, describe what you did last weekend or yesterday.",
        "french": "En francais, decrivez ce que vous avez fait le week-end dernier ou hier."
    },
    {
        "english": "If you could live anywhere in the world, where would it be and why? Answer in French.",
        "french": "Si vous pouviez vivre n'importe ou dans le monde, ou serait-ce et pourquoi ? Repondez en francais."
    },
]


# -------------------------
# SPEECH TO TEXT (Whisper -- local)
# -------------------------

def list_microphones():
    for i, name in enumerate(sr.Microphone.list_microphone_names()):
        print(f"  [{i}] {name}")


def listen_to_french(prompt="Speak in French now..."):
    recognizer = sr.Recognizer()

    with sr.Microphone(device_index=MIC_DEVICE_INDEX) as source:
        if source.device_index is not None:
            device_name = sr.Microphone.list_microphone_names()[source.device_index]
        else:
            pa = sr.Microphone.get_pyaudio().PyAudio()
            device_name = pa.get_default_input_device_info()["name"]
            pa.terminate()
        print(f"\n[MIC] Using device: {device_name}")
        print("[MIC] Adjusting for background noise...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        print(f"[MIC] Energy threshold after calibration: {recognizer.energy_threshold:.1f}")
        print(f"[MIC] {prompt}")

        try:
            audio = recognizer.listen(source, timeout=8, phrase_time_limit=20)
        except sr.WaitTimeoutError:
            print("No speech detected. Please try again.")
            return None

    print("Processing...")

    try:
        text = recognizer.recognize_whisper(audio, language="french", model=WHISPER_MODEL)
        return text.strip()
    except sr.UnknownValueError:
        print("Could not understand -- please try again.")
        return None
    except Exception as e:
        print(f"STT error: {e}")
        return None


# -------------------------
# TEXT TO SPEECH (gTTS)
# -------------------------

def speak(text, lang="fr"):
    speech = gTTS(text=text, lang=lang)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        mp3_path = f.name
    try:
        speech.save(mp3_path)
        pygame.mixer.music.load(mp3_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
        pygame.mixer.music.unload()
    finally:
        try:
            os.unlink(mp3_path)
        except OSError:
            pass


def speak_en(text):
    speak(text, lang="en")


def speak_fr(text):
    speak(text, lang="fr")


# -------------------------
# LEVEL ASSESSMENT
# -------------------------

def run_level_assessment(client):
    print("\n" + "=" * 60)
    print("  LEVEL ASSESSMENT")
    print("=" * 60)
    print("Marie will ask you 3 questions to understand your level.")
    print("Speak naturally in French -- there are no wrong answers!\n")

    responses = []

    for i, q in enumerate(ASSESSMENT_QUESTIONS, 1):
        print(f"\nQuestion {i} of {len(ASSESSMENT_QUESTIONS)}:")
        print(f"  {q['english']}")
        print(f"  ({q['french']})")

        speak_en(q["english"])
        time.sleep(0.4)
        speak_fr(q["french"])

        answer = listen_to_french("Your answer in French:")
        if answer is None:
            answer = listen_to_french("Please try again in French:")

        if answer:
            print(f"  -> You said: {answer}")
            responses.append(answer)
        else:
            responses.append("[no response]")

    assessment_text = "\n\n".join([
        f"Q{i+1}: {ASSESSMENT_QUESTIONS[i]['english']}\nStudent: {r}"
        for i, r in enumerate(responses)
    ])

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=150,
        messages=[{
            "role": "user",
            "content": (
                "You are a French language expert. Assess this student's CEFR level (A1/A2/B1/B2/C1/C2) "
                "based on their spoken responses. Consider vocabulary range, grammar accuracy, sentence "
                "complexity, and tense usage.\n\n"
                f"{assessment_text}\n\n"
                "Reply with ONLY:\n"
                "LEVEL: [A1/A2/B1/B2/C1/C2]\n"
                "REASON: [one sentence]"
            )
        }]
    )

    result = message.content[0].text.strip()

    level = "B1"
    reason = ""
    for line in result.splitlines():
        if line.startswith("LEVEL:"):
            level = line.replace("LEVEL:", "").strip()
        elif line.startswith("REASON:"):
            reason = line.replace("REASON:", "").strip()

    print(f"\n{'='*60}")
    print(f"  Your level: {level}")
    if reason:
        print(f"  {reason}")
    print("=" * 60)

    speak_en(f"Great! I have assessed your level as {level}. Let's start our conversation!")
    return level


# -------------------------
# MENTOR RESPONSE (Claude)
# -------------------------

LEVEL_GUIDANCE = {
    "A1": "Use very simple sentences and present tense only. Correct all grammar errors gently. Use the most common vocabulary only.",
    "A2": "Use simple sentences, present and past tense. Correct major grammar errors. Introduce common set phrases naturally.",
    "B1": "Use varied tenses and moderate vocabulary. Correct significant errors. Occasionally introduce idiomatic expressions.",
    "B2": "Use complex structures and rich vocabulary. Only correct notable errors. Use natural conversational French.",
    "C1": "Use sophisticated language, subjunctive, and idiomatic expressions. Focus on nuance and style rather than basic errors.",
    "C2": "Treat the student as near-native. Only note very subtle errors. Use full natural French including register and nuance.",
}


def build_system_prompt(level, current_topic, exchange_count):
    steer_note = ""
    if exchange_count > 0 and exchange_count % EXCHANGES_PER_TOPIC == 0:
        steer_note = (
            f"\n\nTOPIC CHANGE: Naturally steer the conversation toward a new subject at the end of your "
            f"<<REPLY>>. The current topic has been '{current_topic}'. Transition as a real conversation would."
        )

    return (
        f"You are Marie, a warm and encouraging private French tutor. "
        f"You are having a real spoken conversation with a student at CEFR level {level}.\n\n"
        f"Level guidance: {LEVEL_GUIDANCE.get(level, LEVEL_GUIDANCE['B1'])}\n\n"
        f"Current conversation topic: {current_topic}{steer_note}\n\n"
        "Your role:\n"
        "- Be a real conversation partner, not just a corrector\n"
        "- After any correction, ALWAYS continue the conversation naturally\n"
        "- Ask follow-up questions to keep the student talking\n"
        "- Introduce vocabulary appropriate to the student's level inline when natural\n"
        "- Celebrate what they got right before correcting\n"
        "- Guide toward the current topic but respond naturally to what they actually say\n\n"
        "RESPOND USING EXACTLY THESE FOUR DELIMITERS IN ORDER:\n\n"
        "<<HEARD>>\n"
        "[Write exactly what the student said, with corrected spelling/accents if needed -- do NOT change the meaning or add words]\n"
        "<<ENGLISH>>\n"
        "[Natural English translation of what they said]\n"
        "<<NOTE>>\n"
        "[One short line: gentle correction if needed, or encouragement like 'Parfait !' or 'Tres bien !'. Be specific but brief.]\n"
        "<<REPLY>>\n"
        "[Your French response -- natural, conversational, appropriate to their level. End with a question or prompt to keep them talking.]\n\n"
        "Use ONLY these four sections. Do not add any other text outside these delimiters."
    )


conversation_history = []


def get_mentor_response(client, french_text, level, current_topic, exchange_count):
    global conversation_history

    system_prompt = build_system_prompt(level, current_topic, exchange_count)
    conversation_history.append({"role": "user", "content": french_text})

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=600,
        system=system_prompt,
        messages=conversation_history,
    )

    response = message.content[0].text.strip()
    conversation_history.append({"role": "assistant", "content": response})
    return response


def parse_response(response):
    sections = {"HEARD": "", "ENGLISH": "", "NOTE": "", "REPLY": ""}
    current_key = None
    lines = []

    for line in response.splitlines():
        stripped = line.strip()
        if stripped in ("<<HEARD>>", "<<ENGLISH>>", "<<NOTE>>", "<<REPLY>>"):
            if current_key and lines:
                sections[current_key] = " ".join(lines).strip()
            current_key = stripped.strip("<>")
            lines = []
        elif current_key and stripped:
            lines.append(stripped)

    if current_key and lines:
        sections[current_key] = " ".join(lines).strip()

    return sections


# -------------------------
# MAIN
# -------------------------

def main():
    if "--list-mics" in sys.argv:
        print("\nAvailable input devices:")
        list_microphones()
        return

    client = Anthropic()

    topics = TOPICS.copy()
    random.shuffle(topics)
    topic_index = 0
    current_topic = topics[topic_index]
    exchange_count = 0

    print("""
============================================
  French Mentor -- Marie
  Your private French tutor
============================================

Say "au revoir" at any time to end the session.
Note: First run downloads the Whisper model (~460MB for "small", ~1.5GB for "medium").
""")

    level = run_level_assessment(client)

    print(f"\nLevel set to {level}. Starting conversation!")
    print(f"First topic: {current_topic}\n")
    speak_fr(f"Parfait ! Commencons. Aujourd'hui, parlons de {current_topic}.")

    while True:
        spoken = listen_to_french("Your turn -- speak in French:")

        if spoken is None:
            spoken = listen_to_french("Please try again in French:")
        if spoken is None:
            print("Couldn't hear you -- skipping this turn.")
            continue

        print(f"\nYou said: {spoken}")

        if any(phrase in spoken.lower() for phrase in ["au revoir", "aurevoir", "bye"]):
            farewell = "Au revoir ! C'etait un plaisir de parler avec vous. A bientot !"
            print(f"\nMarie: {farewell}")
            speak_fr(farewell)
            break

        response = get_mentor_response(client, spoken, level, current_topic, exchange_count)
        sections = parse_response(response)

        print("\n" + "-" * 52)
        print(f"  Heard:    {sections['HEARD']}")
        print(f"  English:  {sections['ENGLISH']}")
        if sections["NOTE"]:
            print(f"  Note:     {sections['NOTE']}")
        print(f"\n  Marie:")
        print(f"     {sections['REPLY']}")
        print("-" * 52)

        if sections["REPLY"]:
            speak_fr(sections["REPLY"])

        exchange_count += 1

        if exchange_count % EXCHANGES_PER_TOPIC == 0:
            topic_index = (topic_index + 1) % len(topics)
            current_topic = topics[topic_index]
            print(f"\n  [New topic: {current_topic}]")


if __name__ == "__main__":
    main()
