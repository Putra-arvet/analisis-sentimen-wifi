import pandas as pd
import re
from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

# ============================
# 1. Baca dataset
# ============================
df = pd.read_csv("Wi-Fi.csv")

# Normalisasi label menjadi huruf kecil
df["label"] = df["label"].str.lower()

# ============================
# 1.1 Hitung presentase label
# ============================
label_counts = df["label"].value_counts()
total = len(df)

presentase = (label_counts / total) * 100
print("=== Presentase Sentimen ===")
for label, value in presentase.items():
    print(f"{label.capitalize()}: {value:.2f}%")

# ============================
# Pie Chart
# ============================
plt.figure(figsize=(6, 6))
plt.pie(
    presentase,
    labels=[l.capitalize() for l in presentase.index],
    autopct='%1.1f%%',
    startangle=140,
    colors=['#4CAF50', '#F44336', '#FFC107']  # hijau, merah, kuning
)
plt.title("Presentase Sentimen (Baik / Buruk / Biasa)")
plt.axis('equal')
plt.show()

# ============================
# Diagram Batang Jumlah Komentar
# ============================
plt.figure(figsize=(8, 5))
plt.bar(
    label_counts.index.map(str.capitalize),
    label_counts.values,
    color=['#4CAF50', '#F44336', '#FFC107']
)
plt.xlabel("Label Sentimen")
plt.ylabel("Jumlah Komentar")
plt.title("Diagram Batang Jumlah Komentar per Sentimen")
for i, v in enumerate(label_counts.values):
    plt.text(i, v + 0.5, str(v), ha='center', fontsize=10)
plt.show()

# ============================
# 2. Tokenisasi & Hitung Frekuensi Kata
# ============================
def tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())

# Gabungkan semua teks per kategori
positive_texts = " ".join(df[df["label"] == "baik"]["text"].tolist())
negative_texts = " ".join(df[df["label"] == "buruk"]["text"].tolist())
neutral_texts  = " ".join(df[df["label"] == "biasa"]["text"].tolist())

# Hitung frekuensi kata
positive_counts = Counter(tokenize(positive_texts))
negative_counts = Counter(tokenize(negative_texts))
neutral_counts  = Counter(tokenize(neutral_texts))

print("Top 5 kata positif:", positive_counts.most_common(5))
print("Top 5 kata negatif:", negative_counts.most_common(5))
print("Top 5 kata biasa:", neutral_counts.most_common(5))

# ============================
# 3. WordCloud Visualisasi
# ============================
font_path = r"C:\Windows\Fonts\arial.ttf"  # pastikan font ini ada di komputermu
if not os.path.exists(font_path):
    print("⚠️ Font tidak ditemukan, pakai default font.")
    font_path = None

def generate_wordcloud(frequencies, fallback_text):
    if len(frequencies) > 0:
        return WordCloud(
            font_path=font_path,
            width=800,
            height=400,
            background_color='white'
        ).generate_from_frequencies(frequencies)
    else:
        return WordCloud(width=800, height=400, background_color='white').generate(fallback_text)

pos_wc = generate_wordcloud(positive_counts, "tidak ada kata positif")
neg_wc = generate_wordcloud(negative_counts, "tidak ada kata negatif")
neu_wc = generate_wordcloud(neutral_counts, "tidak ada kata biasa")

plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plt.imshow(pos_wc, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud - Positive Comments")

plt.subplot(1, 3, 2)
plt.imshow(neg_wc, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud - Negative Comments")

plt.subplot(1, 3, 3)
plt.imshow(neu_wc, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud - Neutral Comments")

plt.show()

# ============================
# 4. Model Machine Learning (Naive Bayes)
# ============================
X = df["text"]
y = df["label"]

# Split data latih & uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=22
)

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Model Naive Bayes
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Prediksi
y_pred = model.predict(X_test_tfidf)

# Evaluasi
print("\n=== Laporan Evaluasi Model ===")
print(classification_report(y_test, y_pred))

# ============================
# 5. Tambahkan QR Code ke Link Source Code
# ============================
import qrcode
from PIL import Image

# Ganti link ini dengan link source code kamu
link_source = "https://github.com/username/proyek-wifi"

qr = qrcode.QRCode(
    version=1,
    error_correction=qrcode.constants.ERROR_CORRECT_H,
    box_size=10,
    border=4,
)
qr.add_data(link_source)
qr.make(fit=True)

img_qr = qr.make_image(fill_color="black", back_color="white")

plt.figure(figsize=(4, 4))
plt.imshow(img_qr, cmap="gray")
plt.axis("off")
plt.title("📎 Source Code", fontsize=14)
plt.show()

# Simpan QR code jika mau
img_qr.save("qr_source_code.png")
