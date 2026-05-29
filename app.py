from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# 1. Load model .pkl (Otak AI)
model = joblib.load('model_harga_rumah.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # 2. TANGKAP SEMUA 10 INPUT DARI HTML BARU
        luas = float(request.form['luas_rumah'])
        jarak_cbd = float(request.form['jarak_cbd'])
        usia = int(request.form['usia_bangunan'])
        pasar = int(request.form['permintaan_pasar'])
        tol = float(request.form['jarak_tol'])
        shm = int(request.form['sertifikat_shm'])
        keamanan = int(request.form['skor_keamanan'])
        tren = int(request.form['tren_minimalis'])
        lrt = int(request.form['potensi_lrt'])
        bunga = float(request.form['suku_bunga'])
        
        # 3. SUSUN MENJADI ARRAY 2D (Urutan HARUS PERSIS seperti saat training di Colab)
        # [Luas, Jarak_CBD, Usia, Pasar, Tol, SHM, Keamanan, Tren, LRT, Bunga]
        input_data = np.array([[luas, jarak_cbd, usia, pasar, tol, shm, keamanan, tren, lrt, bunga]])
        
        # 4. Prediksi harga menggunakan model .pkl
        prediksi = model.predict(input_data)[0]
        
        # 5. Buka kembali halaman web sambil menampilkan hasil prediksinya
        return render_template('index.html', hasil_prediksi=f"{prediksi:.2f}")

if __name__ == '__main__':
    app.run(debug=True)