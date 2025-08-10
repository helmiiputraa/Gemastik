# app.py (Versi Final & Fleksibel)

from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# --- Memuat model saat server start ---
try:
    model = joblib.load('dass_stress_model.pkl')
    model_columns = joblib.load('dass_model_columns.pkl')
    print("* Model dan kolom berhasil dimuat. Server siap.")
except FileNotFoundError:
    print("* KRITIKAL: File 'dass_stress_model.pkl' atau 'dass_model_columns.pkl' tidak ditemukan.")
    model = None

@app.route('/analyze', methods=['POST'])
def analyze():
    if model is None:
        return jsonify({'error': 'Model tidak tersedia di server, periksa log flask.'}), 500

    try:
        json_data = request.get_json()
        print(f"DEBUG: Data mentah diterima -> {json_data}") # Log untuk melihat data mentah

        # --- Logika Cerdas untuk Menemukan Data Jawaban ---
        answers = None
        if isinstance(json_data, dict):
            # Cek apakah datanya ada di dalam kunci 'answers'
            if 'answers' in json_data and isinstance(json_data['answers'], dict):
                answers = json_data['answers']
                print("DEBUG: Menemukan data di dalam kunci 'answers'.")
            # Jika tidak, asumsikan seluruh data adalah jawabannya
            else:
                answers = json_data
                print("DEBUG: Menggunakan seluruh JSON sebagai data jawaban.")

        # --- Validasi Data Jawaban ---
        if not isinstance(answers, dict) or len(answers) != 42:
            error_msg = f"Input tidak valid. Diharapkan 42 jawaban, tetapi diterima {len(answers) if answers else 0}."
            print(f"ERROR: {error_msg}")
            return jsonify({'error': error_msg}), 400

        # --- Proses Prediksi ---
        query_df = pd.DataFrame([answers])
        query = query_df.reindex(columns=model_columns, fill_value=0)

        prediction = model.predict(query)
        probabilities = model.predict_proba(query)
        confidence_scores = {model.classes_[i]: prob for i, prob in enumerate(probabilities[0])}

        result = prediction[0]
        recommendation = "Tetap jaga pola hidup sehat dan kelola stres dengan baik. Jika Anda merasa butuh teman cerita, fitur Chatbot AI kami selalu tersedia."
        if result == 'Sedang':
            recommendation = "Anda menunjukkan tingkat stres sedang. Cobalah fitur Journaling di Calmind untuk mencatat apa yang Anda rasakan, atau jelajahi artikel edukasi kami tentang teknik relaksasi."
        elif result == 'Parah' or result == 'Sangat Parah':
            recommendation = "Tingkat stres Anda terdeteksi cukup tinggi. Kami sangat menyarankan untuk tidak menahannya sendirian. Manfaatkan fitur Ruang Cerita Anonim untuk berbagi atau pertimbangkan untuk menjadwalkan sesi konsultasi dengan psikolog terverifikasi kami."
        
        print(f"SUCCESS: Prediksi berhasil -> {result}")
        return jsonify({
            'prediction': result,
            'confidence': confidence_scores,
            'recommendation': recommendation
        })

    except Exception as e:
        error_msg = f"Terjadi error internal di server Flask: {str(e)}"
        print(f"ERROR: {error_msg}")
        return jsonify({'error': error_msg}), 500

if __name__ == '__main__':
    app.run(port=5000, debug=True)