# 🌐 TriLingua Neural Translator

### English • Hindi • Punjabi | Neural Machine Translation using LSTM

TriLingua is a multilingual AI translator that supports **English, Hindi, and Punjabi**.
The system uses **Natural Language Processing and Deep Learning techniques** to detect the input language and generate translations using a **Sequence-to-Sequence LSTM model**.

Unlike many translation projects, this system **does not rely on external translation APIs**. Instead, it performs translation using **locally trained neural network models**.

---

# 🚀 Features

* 🔍 **Automatic Language Detection**
  Detects whether the input text is **English, Hindi, or Punjabi** using a machine learning classifier.

* 🧠 **Neural Machine Translation**
  Implements a **Seq2Seq Encoder-Decoder LSTM architecture** to generate translations.

* 🖥 **Interactive GUI Application**
  Built using **CustomTkinter** to provide a clean and user-friendly interface.

* ⚡ **Offline Translation**
  Works without internet connectivity because the translation model runs locally.

---

# 🧠 System Architecture

```
User Input
     ↓
Language Detection Model
(TF-IDF + Logistic Regression)
     ↓
Neural Translation Model
(Seq2Seq LSTM Encoder-Decoder)
     ↓
Translated Output
```

---

# ⚙️ Technologies Used

* **Python**
* **TensorFlow / Keras**
* **Scikit-learn**
* **NumPy**
* **CustomTkinter (GUI Framework)**
* **Natural Language Processing**

---

# 📂 Project Structure

```
TriLingua-Translator
│
├── app.py
├── language_model.pkl
├── vectorizer.pkl
│
├── eng_hindi_lstm.h5
├── eng_punjabi_lstm.h5
│
├── eng_tokenizer.pkl
├── hin_tokenizer.pkl
├── eng_tokenizer_pun.pkl
├── pun_tokenizer.pkl
│
├── eng_hin_parallel.csv
├── eng_pun_parallel.csv
│
├── lstm_eng_hindi.ipynb
├── lstm_eng_punjabi.ipynb
│
└── README.md
```

---

# ▶️ Running the Project

### 1️⃣ Install Dependencies

```bash
pip install tensorflow numpy scikit-learn customtkinter
```

---

### 2️⃣ Run the Application

```bash
python app.py
```

The GUI window will open and allow you to translate text.

---

# 💡 Example Translation

| Input      | Target Language | Output   |
| ---------- | --------------- | -------- |
| hello      | Hindi           | नमस्ते   |
| thank you  | Hindi           | धन्यवाद  |
| good night | Punjabi         | ਸ਼ੁਭ ਰਾਤ |

---

# 📚 What I Learned

This project helped me understand:

* Neural Machine Translation
* Sequence-to-Sequence models
* Encoder-Decoder architecture
* NLP preprocessing and tokenization
* Integrating AI models into real applications

---

# 🔮 Future Improvements

* Add **Transformer-based translation models**
* Improve dataset size for better translation accuracy
* Add **speech-to-text and text-to-speech support**
* Deploy the translator as a **web application**

---

# 👨‍💻 Author

**Gargi Sharma**
BCA (Artificial Intelligence & Machine Learning)
Lovely Professional University

---

# ⭐ If you like this project

Consider giving the repository a **star** and sharing feedback!
