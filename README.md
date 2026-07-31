# 📧 Spam Email Detection

A machine learning classifier that detects spam emails with **87.17% accuracy**, using classical NLP preprocessing and a Multinomial Naive Bayes model.

## 🚀 Demo

>https://kalpesh0711-spam-email-detection-app-ooxlkr.streamlit.app
<img width="1652" height="733" alt="image" src="https://github.com/user-attachments/assets/a46a573c-9ccd-4092-bbad-d871da6d5f2b" />
<img width="1638" height="736" alt="image" src="https://github.com/user-attachments/assets/2534ec94-6832-4aa7-81d9-a8bd87eddeb1" />




## 🧠 How It Works

1. **Preprocess** — Raw email text is tokenized, stopwords are removed, and words are stemmed.
2. **Vectorize** — Cleaned text is converted into numerical features using **TF-IDF**.
3. **Classify** — A **Multinomial Naive Bayes** model predicts spam vs. not-spam.
4. **Evaluate** — Model performance is measured with a confusion matrix, precision, recall, and F1-score.

```
Raw Email → Tokenize → Remove Stopwords → Stem → TF-IDF Vectorization
    → Multinomial Naive Bayes → Spam / Not Spam
```

## 📊 Results

| Metric | Score |
|---|---|
| Accuracy | 87.17% |
| Vectorization | TF-IDF |
| Model | Multinomial Naive Bayes |

*(Add your actual precision/recall/F1 numbers here if you have them — recruiters like seeing the full picture, not just accuracy.)*

## 🛠️ Tech Stack

Python · Scikit-learn · Pandas · NumPy · TF-IDF · Multinomial Naive Bayes · Streamlit

## ⚙️ Setup

```bash
git clone https://github.com/kalpesh0711/Spam-Email-Detection.git
cd Spam-Email-Detection
pip install -r requirements.txt
streamlit run app.py
```


## 👤 Author

**Kalpesh Choudhary** — [LinkedIn](https://www.linkedin.com/in/kalpesh-choudhary-984053345) · [GitHub](https://github.com/kalpesh0711)
