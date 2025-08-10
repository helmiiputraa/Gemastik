import base64
import numpy as np
import cv2
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from flask_cors import CORS

# Inisialisasi aplikasi Flask
app = Flask(__name__)
CORS(app)  # Mengizinkan request dari Laravel

# 1. MUAT MODEL & LABEL EMOSI ANDA
print("Memuat model...")
# Menggunakan nama model dari file Anda
model = load_model('emotion_detector_model_augmented.h5')

# Menggunakan label emosi dari file Anda
emotion_labels = ['Marah', 'Jijik', 'Takut', 'Senang', 'Netral', 'Sedih', 'Terkejut']
print(f"Model dimuat. Urutan emosi: {emotion_labels}")


# 2. ENDPOINT UNTUK DETEKSI (NAMA DISESUAIKAN MENJADI /detect)
@app.route('/detect', methods=['POST'])
def detect_emotion():
    # Pastikan request berisi JSON
    if not request.is_json:
        return jsonify({'error': 'Request harus dalam format JSON'}), 400

    data = request.get_json()

    # Pastikan ada key 'image' di dalam JSON
    if 'image' not in data:
        return jsonify({'error': "Key 'image' tidak ditemukan dalam request"}), 400

    try:
        # =================================================================
        # BAGIAN INI MENGAMBIL LOGIKA DARI KODE SAYA
        # Decode gambar dari format base64 yang dikirim Laravel
        # =================================================================
        base64_image = data['image'].split(',')[1]
        image_bytes = base64.b64decode(base64_image)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        # Decode gambar menjadi grayscale (hitam-putih) sesuai kode Anda
        img = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)
        # =================================================================

        # =================================================================
        # BAGIAN INI MENGAMBIL LOGIKA DARI KODE ANDA
        # Pra-pemrosesan gambar agar sesuai dengan input model
        # =================================================================
        # 1. Ubah ukuran menjadi 48x48 piksel
        resized_img = cv2.resize(img, (48, 48))
        # 2. Ubah menjadi array numpy dan tambahkan dimensi batch & channel
        reshaped_img = np.reshape(resized_img, (1, 48, 48, 1))

        # Lakukan prediksi
        prediction = model.predict(reshaped_img)
        
        # Dapatkan label emosi dengan probabilitas tertinggi
        emotion_index = np.argmax(prediction)
        predicted_emotion = emotion_labels[emotion_index]

        print(f"Prediksi diterima: {predicted_emotion}")
        # Kembalikan hasil dalam format JSON
        return jsonify({'emotion': predicted_emotion})

    except Exception as e:
        print(f"Error processing image: {e}")
        return jsonify({'error': 'Gagal memproses gambar'}), 500

# Rute untuk halaman utama (opsional, untuk testing)
@app.route('/')
def index():
    return "Server Analisis Emosi (Flask) Aktif!"

if __name__ == '__main__':
    # Jalankan server Flask di port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)