# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

print("Memulai proses training model...")

# --- 1. Muat Dataset ---
try:
    # Dataset ini menggunakan Tab sebagai pemisah, bukan koma
    df = pd.read_csv('data.csv', sep='\t')
    print("Dataset berhasil dimuat.")
except FileNotFoundError:
    print("Error: Pastikan file 'data.csv' berada di folder yang sama dengan script ini.")
    exit()

# --- 2. Persiapan dan Pembersihan Data ---

# Daftar 42 pertanyaan untuk fitur (X)
# Kolom 'Q_A' (Answer) adalah jawaban pengguna (skor 1-4)
# Kita akan mengubahnya menjadi 0-3 agar sesuai standar DASS
feature_cols = [f'Q{i}A' for i in range(1, 43)]

# Filter data:
# 1. Hanya gunakan baris dimana semua 42 jawaban valid (bukan 0)
# DASS skor asli adalah 1, 2, 3, 4. Kita ubah ke 0, 1, 2, 3.
# Jawaban '0' pada dataset ini tampaknya menandakan data tidak valid/kosong.
for col in feature_cols:
    df = df[df[col] != 0]

# 2. Konversi skor dari 1-4 menjadi 0-3
for col in feature_cols:
    df[col] = df[col] - 1
    
print(f"Jumlah data valid setelah pembersihan: {len(df)} baris.")

# --- 3. Hitung Skor Klinis dan Tentukan Level ---

# Definisikan pertanyaan untuk setiap kategori
stress_questions = [f'Q{i}A' for i in [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39]]
anxiety_questions = [f'Q{i}A' for i in [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41]]
depression_questions = [f'Q{i}A' for i in [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]]

# Fungsi untuk menghitung skor dan menentukan level
def get_levels(row):
    # Hitung total skor mentah
    stress_score = sum(row[q] for q in stress_questions)
    anxiety_score = sum(row[q] for q in anxiety_questions)
    depression_score = sum(row[q] for q in depression_questions)
    
    # Kalikan 2 sesuai manual DASS
    stress_score *= 2
    anxiety_score *= 2
    depression_score *= 2
    
    # Tentukan level STRES
    if stress_score <= 14: level_s = 'Normal'
    elif stress_score <= 18: level_s = 'Ringan'
    elif stress_score <= 25: level_s = 'Sedang'
    elif stress_score <= 33: level_s = 'Parah'
    else: level_s = 'Sangat Parah'

    # Tentukan level KECEMASAN
    if anxiety_score <= 7: level_a = 'Normal'
    elif anxiety_score <= 9: level_a = 'Ringan'
    elif anxiety_score <= 14: level_a = 'Sedang'
    elif anxiety_score <= 19: level_a = 'Parah'
    else: level_a = 'Sangat Parah'

    # Tentukan level DEPRESI
    if depression_score <= 9: level_d = 'Normal'
    elif depression_score <= 13: level_d = 'Ringan'
    elif depression_score <= 20: level_d = 'Sedang'
    elif depression_score <= 27: level_d = 'Parah'
    else: level_d = 'Sangat Parah'
    
    return level_s, level_a, level_d

# Buat kolom baru untuk setiap level
df['Stress_Level'], df['Anxiety_Level'], df['Depression_Level'] = zip(*df.apply(get_levels, axis=1))
print("Skor dan level klinis berhasil dihitung.")

# --- 4. Latih Model Machine Learning ---

# Kita akan fokus membuat model untuk memprediksi TINGKAT STRES
# Anda bisa mengganti 'Stress_Level' menjadi 'Anxiety_Level' atau 'Depression_Level' jika mau

X = df[feature_cols]  # Fitur: 42 jawaban kuesioner
y = df['Stress_Level'] # Target: Tingkat Stres

print(f"\nDistribusi data target (Stress_Level):\n{y.value_counts()}\n")

# Bagi data untuk training dan testing
# stratify=y penting agar proporsi setiap level di data training dan testing sama
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Memulai training model RandomForestClassifier...")
# RandomForest adalah pilihan yang solid untuk jenis data ini
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Training model selesai.")

# (Opsional) Evaluasi akurasi model pada data testing
y_pred = model.predict(X_test)
print(f"\nAkurasi Model: {accuracy_score(y_test, y_pred):.4f}")

# --- 5. Simpan Model dan Nama Kolom ---
joblib.dump(model, 'dass_stress_model.pkl')
joblib.dump(feature_cols, 'dass_model_columns.pkl')

print("\nProses selesai!")
print("Model berhasil dilatih dan disimpan sebagai 'dass_stress_model.pkl'")
print("Nama kolom fitur disimpan sebagai 'dass_model_columns.pkl'")
print("\nAnda sekarang siap menggunakan kedua file ini di dalam aplikasi Flask Anda.")