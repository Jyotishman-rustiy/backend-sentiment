from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re

app = FastAPI()

# Enable CORS (Allows Next.js on port 3000 to talk to Python on port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 1. SETUP & LOADING ---
print("Loading Model, Tokenizer, and Stopwords...")

# Load Model
model = tf.keras.models.load_model('hybrid_sentiment_model.h5')

# Load Tokenizer
with open('tokenizer.pkl', 'rb') as handle:
    tokenizer = pickle.load(handle)

# Load Stopwords
with open('stopwords-as.txt', 'r', encoding='utf-8') as f:
    stopwords_list = f.read().split()
stopwords_set = set(stopwords_list) # Faster lookup

MAX_LENGTH = 100 # Must match your notebook

# --- 2. CLEANING FUNCTION (Replicating your notebook logic) ---
def clean_text(text):
    # Simple cleaning (add more regex if your notebook had it)
    text = str(text).strip()
    
    # Stopword Removal
    words = text.split()
    filtered_words = [w for w in words if w not in stopwords_set]
    return " ".join(filtered_words)

class SentimentRequest(BaseModel):
    text: str

# --- 3. THE API ENDPOINT ---
@app.post("/predict")
def predict_sentiment(req: SentimentRequest):
    try:
        # 1. Print Original Text
        print(f"\n--- DEBUG START ---")
        print(f"Original Input: {req.text}")

        # 2. Clean Text
        cleaned_text = clean_text(req.text)
        print(f"Cleaned Text: {cleaned_text}") # <-- Is this empty?
        
        # 3. Tokenize
        # This converts words to numbers. 
        # If this prints an empty list [] or mostly 0s, your Tokenizer is failing.
        seq = tokenizer.texts_to_sequences([cleaned_text])
        print(f"Tokenized Sequence: {seq}") 

        padded = pad_sequences(seq, maxlen=MAX_LENGTH, padding='pre', truncating='pre')
        
        # 4. Predict
        prediction = model.predict(padded)
        score = float(prediction[0][0])
        print(f"Raw Model Score: {score}")  # <-- Is this always 0.1 or 0.4?
        print(f"--- DEBUG END ---\n")
        
        # Logic
        if score > 0.5:
            sentiment = "Positive"
            confidence = score
        else:
            sentiment = "Negative"
            confidence = 1 - score

        return {
            "original_text": req.text,
            "cleaned_text": cleaned_text,
            "sentiment": sentiment,
            "confidence": f"{confidence*100:.2f}%",
            "score": score
        }
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
# Run with: uvicorn main:app --reload