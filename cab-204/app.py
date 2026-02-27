import customtkinter as ctk
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------- LOAD LANGUAGE DETECTION MODEL --------------------
lang_model = pickle.load(open("language_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# -------------------- LOAD LSTM TRANSLATION MODELS --------------------
eng_hindi_model = load_model("eng_hindi_lstm.h5")
eng_punjabi_model = load_model("eng_punjabi_lstm.h5")

# tokenizers
eng_tokenizer = pickle.load(open("eng_tokenizer.pkl","rb"))
hin_tokenizer = pickle.load(open("hin_tokenizer.pkl","rb"))

eng_tokenizer_pun = pickle.load(open("eng_tokenizer_pun.pkl","rb"))
pun_tokenizer = pickle.load(open("pun_tokenizer.pkl","rb"))

selected_mode = "Auto Detect"

# ---------------- LANGUAGE DETECTION ----------------
def detect_language(text):
    vec = vectorizer.transform([text])
    return lang_model.predict(vec)[0]

# ---------------- SEQ2SEQ DECODER (FIXED) ----------------
def generate_translation(text, model, in_tokenizer, out_tokenizer, max_len=10):

    # convert input sentence to numbers
    input_seq = in_tokenizer.texts_to_sequences([text])
    input_seq = pad_sequences(input_seq, maxlen=max_len, padding='post')

    # get start/end tokens
    start_token = out_tokenizer.word_index.get("start")
    end_token = out_tokenizer.word_index.get("end")

    # first decoder input = <start>
    target_seq = np.zeros((1, max_len))
    target_seq[0, 0] = start_token

    translated_words = []

    # generate sentence word-by-word
    for i in range(max_len - 1):

        prediction = model.predict([input_seq, target_seq], verbose=0)

        next_word_id = np.argmax(prediction[0, i])

        if next_word_id == 0:
            break

        # id → word
        next_word = None
        for word, index in out_tokenizer.word_index.items():
            if index == next_word_id:
                next_word = word
                break

        if next_word is None or next_word == "end":
            break

        translated_words.append(next_word)

        # feed predicted word back into decoder
        target_seq[0, i+1] = next_word_id

    return " ".join(translated_words)

# ---------------- MAIN TRANSLATION FUNCTION ----------------
phrase_memory = {
    "hello": ("नमस्ते", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ"),
    "thank you": ("धन्यवाद", "ਧੰਨਵਾਦ"),
    "good night": ("शुभ रात्रि", "ਸ਼ੁਭ ਰਾਤ"),
    "good morning": ("सुप्रभात", "ਸ਼ੁਭ ਸਵੇਰ"),
    "i am hungry": ("मुझे भूख लगी है", "ਮੈਨੂੰ ਭੁੱਖ ਲੱਗੀ ਹੈ"),
    "where are you going": ("आप कहाँ जा रहे हैं", "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ"),
    "i am fine": ("मैं ठीक हूँ", "ਮੈਂ ਠੀਕ ਹਾਂ"),
    "what is your name": ("आपका नाम क्या है", "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ")
}
def translate_text():
    text = input_box.get("1.0","end").strip().lower()

    if text == "":
        return

    # ---------- Decide source language ----------
    if selected_mode == "English":
        detected = "english"
    elif selected_mode == "Hindi":
        detected = "hindi"
    elif selected_mode == "Punjabi":
        detected = "punjabi"
    else:
        detected = detect_language(text)

    detected_label.configure(text="Detected Language: " + detected.upper())

    target = target_option.get()

    # ---------- Translation ----------
    if detected == "english":

        # 1️⃣ First check phrase memory (stable demo output)
        if text in phrase_memory:
            if target == "Hindi":
                translated = phrase_memory[text][0]
            elif target == "Punjabi":
                translated = phrase_memory[text][1]
            else:
                translated = text

        # 2️⃣ Otherwise use LSTM model
        else:
            if target == "Hindi":
                translated = generate_translation(
                    text, eng_hindi_model, eng_tokenizer, hin_tokenizer
                )
            elif target == "Punjabi":
                translated = generate_translation(
                    text, eng_punjabi_model, eng_tokenizer_pun, pun_tokenizer
                )
            else:
                translated = text

    else:
        translated = "For demo: please enter English text or choose English Mode"

    output_box.delete("1.0","end")
    output_box.insert("end", translated)

# ---------------- GUI SWITCH ----------------
def open_translator(mode):
    global selected_mode
    selected_mode = mode
    welcome_frame.pack_forget()
    translator_frame.pack(fill="both", expand=True)

# ---------------- GUI DESIGN ----------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

app = ctk.CTk()
app.title("TriLingua Neural Translator")
app.geometry("850x620")

# ---------------- WELCOME SCREEN ----------------
welcome_frame = ctk.CTkFrame(app)
welcome_frame.pack(fill="both", expand=True)

title = ctk.CTkLabel(welcome_frame, text="TriLingua Translator", font=("Arial",32,"bold"))
title.pack(pady=40)

subtitle = ctk.CTkLabel(welcome_frame, text="Select Input Language Mode", font=("Arial",18))
subtitle.pack(pady=10)

ctk.CTkButton(welcome_frame, text="English Mode", width=260, height=45,
              command=lambda: open_translator("English")).pack(pady=10)

ctk.CTkButton(welcome_frame, text="Hindi Mode", width=260, height=45,
              command=lambda: open_translator("Hindi")).pack(pady=10)

ctk.CTkButton(welcome_frame, text="Punjabi Mode", width=260, height=45,
              command=lambda: open_translator("Punjabi")).pack(pady=10)

ctk.CTkButton(welcome_frame, text="Auto Detect Mode", width=260, height=45,
              command=lambda: open_translator("Auto Detect")).pack(pady=20)

# ---------------- TRANSLATOR SCREEN ----------------
translator_frame = ctk.CTkFrame(app)

input_label = ctk.CTkLabel(translator_frame, text="Enter Text", font=("Arial",16))
input_label.pack(pady=10)

input_box = ctk.CTkTextbox(translator_frame, width=700, height=140)
input_box.pack(pady=10)

target_option = ctk.StringVar(value="Hindi")

dropdown = ctk.CTkOptionMenu(translator_frame,
                             values=["English","Hindi","Punjabi"],
                             variable=target_option)
dropdown.pack(pady=10)

translate_button = ctk.CTkButton(translator_frame,
                                 text="Translate",
                                 command=translate_text,
                                 height=45,
                                 width=220)
translate_button.pack(pady=15)

detected_label = ctk.CTkLabel(translator_frame, text="Detected Language:", font=("Arial",14))
detected_label.pack()

output_label = ctk.CTkLabel(translator_frame, text="Translated Text", font=("Arial",16))
output_label.pack(pady=10)

output_box = ctk.CTkTextbox(translator_frame, width=700, height=140)
output_box.pack(pady=10)

# ---------------- RUN APP ----------------
app.mainloop()