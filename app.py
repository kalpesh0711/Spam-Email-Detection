import streamlit as st
import pickle
import string
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Load model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf.pkl", "rb"))

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))


def remove_stopwords(text):
    words = word_tokenize(text)
    return " ".join([word for word in words if word not in stop_words])


def apply_stemming(text):
    words = word_tokenize(text)
    return " ".join([stemmer.stem(word) for word in words])


def preprocess(text):
    text = text.lower()
    text = remove_punctuation(text)
    text = remove_stopwords(text)
    text = apply_stemming(text)
    return text


st.title("📧 Spam Email Detection")
st.write("Enter an email message below.")

email = st.text_area("Email")

if st.button("Predict"):

    clean_email = preprocess(email)

    vector = vectorizer.transform([clean_email])

    prediction = model.predict(vector)

    if prediction[0] == 1:
        st.error("🚨 Spam Email")
    else:
        st.success("✅ Not Spam")