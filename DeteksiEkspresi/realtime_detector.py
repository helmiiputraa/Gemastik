import cv2
import requests
import numpy as np

# URL API Flask yang sedang berjalan
API_URL = "http://127.0.0.1:5000/predict"

# Inisialisasi kamera (0 biasanya adalah kamera internal laptop)
cap = cv2.VideoCapture(0)

# Cek apakah kamera berhasil dibuka
if not cap.isOpened():
    print("❌ Error: Tidak bisa membuka kamera.")
    exit()

print("✅ Kamera berhasil diakses. Tekan 'q' untuk keluar.")

while True:
    # Ambil frame demi frame dari kamera
    ret, frame = cap.read()
    if not ret:
        print("Gagal mengambil frame, keluar...")
        break

    # Encode frame menjadi format JPG di memori
    # Ini diperlukan untuk mengirim gambar melalui HTTP request
    is_success, im_buf_arr = cv2.imencode(".jpg", frame)
    if not is_success:
        continue # Lanjut ke frame berikutnya jika encoding gagal

    byte_im = im_buf_arr.tobytes()

    # Siapkan file untuk dikirim
    files = {'image': ('image.jpg', byte_im, 'image/jpeg')}

    try:
        # Kirim request ke API dan dapatkan hasilnya
        response = requests.post(API_URL, files=files, timeout=1) # timeout 1 detik
        if response.status_code == 200:
            emotion = response.json().get('emotion', 'Mendeteksi...')
        else:
            emotion = "Error API"
    except requests.exceptions.RequestException:
        emotion = "API Tidak Terhubung"

    # Tampilkan teks hasil prediksi di pojok kiri atas frame
    cv2.putText(
        frame,
        emotion,
        (10, 40), # Posisi teks
        cv2.FONT_HERSHEY_SIMPLEX,
        1, # Ukuran font
        (255, 255, 255), # Warna teks (putih)
        2, # Ketebalan garis
        cv2.LINE_AA
    )

    # Tampilkan frame yang sudah diberi teks
    cv2.imshow('Calmind - Real-time Emotion Detector', frame)

    # Berhenti jika tombol 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Lepaskan kamera dan tutup semua jendela OpenCV
cap.release()
cv2.destroyAllWindows()
print("Program dihentikan.")