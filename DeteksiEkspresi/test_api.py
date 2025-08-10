import requests

# URL tempat API Flask Anda berjalan
API_URL = "http://127.0.0.1:5000/predict"

# Nama file gambar yang ingin Anda tes
IMAGE_PATH = "wajah_nangis.jpg"

try:
    # Buka file gambar dalam mode binary ('rb')
    with open(IMAGE_PATH, 'rb') as image_file:
        # Siapkan file untuk dikirim dalam format multipart/form-data
        files = {'image': image_file}

        # Kirim POST request ke API
        response = requests.post(API_URL, files=files)

        # Cek apakah request berhasil (status code 200)
        if response.status_code == 200:
            # Tampilkan hasil prediksi dari JSON response
            print("🎉 Prediksi Berhasil!")
            print(f"   Hasil Deteksi: {response.json()['emotion']}")
        else:
            print(f"😭 Gagal melakukan prediksi. Status Code: {response.status_code}")
            print(f"   Pesan Error: {response.text}")

except FileNotFoundError:
    print(f"❌ Error: File '{IMAGE_PATH}' tidak ditemukan. Pastikan nama filenya benar.")
except requests.exceptions.ConnectionError:
    print("❌ Error: Tidak bisa terhubung ke API. Pastikan app.py sudah berjalan.")