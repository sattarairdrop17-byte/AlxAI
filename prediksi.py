import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

def proses_satu_koin(simbol_koin, nama_koin, period_data, interval_data, shift_target, label_waktu):
    # 1. Ambil data historis
    data = yf.download(simbol_koin, period=period_data, interval=interval_data, progress=False)
    if data.empty or len(data) < 60:
        return None

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # 2. Hitung Indikator Teknikal
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    data['RSI_14'] = 100 - (100 / (1 + rs))

    data['Return_1'] = data['Close'].pct_change()
    data['SMA_7_Ratio'] = data['Close'] / data['Close'].rolling(window=7).mean()
    data['SMA_30_Ratio'] = data['Close'] / data['Close'].rolling(window=30).mean()
    data['Range_HL'] = (data['High'] - data['Low']) / data['Close']

    # Target: Persentase perubahan harga
    data['Target_Return'] = data['Close'].pct_change(periods=shift_target).shift(-shift_target)
    data_siap = data.dropna()

    if len(data_siap) < 40:
        return None

    fitur = ['Return_1', 'RSI_14', 'SMA_7_Ratio', 'SMA_30_Ratio', 'Range_HL', 'Volume']
    X = data_siap[fitur]
    y = data_siap['Target_Return']

    # 3. UJI AKURASI HISTORIS (80% Latih, 20% Uji)
    batas = int(len(data_siap) * 0.8)
    X_train, X_test = X.iloc[:batas], X.iloc[batas:]
    y_train, y_test = y.iloc[:batas], y.iloc[batas:]

    model_uji = XGBRegressor(n_estimators=150, learning_rate=0.03, max_depth=4, random_state=42)
    model_uji.fit(X_train, y_train)
    pred_test = model_uji.predict(X_test)

    # Hitung persentase ketepatan arah (Naik/Turun) pada masa ujian
    arah_benar = np.sign(pred_test) == np.sign(y_test)
    akurasi_arah = np.mean(arah_benar) * 100

    # 4. LATIH ULANG DENGAN 100% DATA UNTUK PREDIKSI TERBARU
    model_final = XGBRegressor(n_estimators=150, learning_rate=0.03, max_depth=4, random_state=42)
    model_final.fit(X, y)

    data_terbaru = data[fitur].iloc[[-1]]
    harga_sekarang = float(data['Close'].iloc[-1])
    prediksi_persen = float(model_final.predict(data_terbaru)[0])
    estimasi_harga = harga_sekarang * (1 + prediksi_persen)
    arah = "NAIK" if prediksi_persen > 0 else "TURUN"

    return {
        'Koin': f"{nama_koin} ({simbol_koin})",
        'Harga Saat Ini': f"${harga_sekarang:,.4f}",
        'Sinyal': arah,
        'Perubahan': f"{prediksi_persen * 100:+.2f}%",
        f'Estimasi ({label_waktu})': f"${estimasi_harga:,.4f}",
        'Akurasi Arah': f"{akurasi_arah:.1f}%",
        'nilai_persen': prediksi_persen
    }

def jalankan_aplikasi_ai():
    # Anda bebas mengubah atau menambah daftar koin di bawah ini
    daftar_koin = {
        '1': ('BTC-USD', 'Bitcoin'),
        '2': ('ETH-USD', 'Ethereum'),
        '3': ('SOL-USD', 'Solana'),
        '4': ('BNB-USD', 'Binance Coin'),
        '5': ('XRP-USD', 'Ripple'),
        '6': ('DOGE-USD', 'Dogecoin')
    }

    print("=== LANGKAH 1: PILIH JANGKA WAKTU PREDIKSI ===")
    print("1. 1 Jam ke depan")
    print("2. 1 Hari ke depan")
    print("3. 7 Hari ke depan")
   # pilih_waktu = input("Masukkan pilihan waktu (1-3): ").strip()

    if pilih_waktu == '1':
        period_data, interval_data, shift_target, label_waktu = '60d', '1h', 1, '1 Jam'
    elif pilih_waktu == '3':
        period_data, interval_data, shift_target, label_waktu = '2y', '1d', 7, '7 Hari'
    else:
        period_data, interval_data, shift_target, label_waktu = '2y', '1d', 1, '1 Hari'

    print("\n=== LANGKAH 2: PILIH KOIN ATAU MODE SCANNER ===")
    for kunci, (simbol, nama) in daftar_koin.items():
        print(f"{kunci}. {nama} ({simbol})")
    print("7. Input simbol koin lain secara manual")
    print("8. SCAN SEMUA KOIN (1-6) SEKALIGUS")

    # pilih_koin = input("\nMasukkan pilihan koin (1-8): ").strip()
    print(f"\nMemproses prediksi & menghitung akurasi historis ({label_waktu})...\n")

    if pilih_koin == '8':
        hasil_semua = []
        for kunci, (simbol, nama) in daftar_koin.items():
            res = proses_satu_koin(simbol, nama, period_data, interval_data, shift_target, label_waktu)
            if res:
                hasil_semua.append(res)

        hasil_semua.sort(key=lambda x: x['nilai_persen'], reverse=True)
        df_hasil = pd.DataFrame(hasil_semua).drop(columns=['nilai_persen'])

        print("=" * 88)
        print(f"TABEL PREDIKSI AI & SKOR AKURASI ({label_waktu.upper()} KE DEPAN)")
        print("=" * 88)
        print(df_hasil.to_string(index=False))
        print("=" * 88)

    else:
        if pilih_koin in daftar_koin:
            simbol_koin, nama_koin = daftar_koin[pilih_koin]
        elif pilih_koin == '7':
            simbol_koin = input("Masukkan simbol Yahoo Finance (contoh: SUI20947-USD): ").strip().upper()
            nama_koin = simbol_koin
        else:
            simbol_koin, nama_koin = 'BTC-USD', 'Bitcoin'

        res = proses_satu_koin(simbol_koin, nama_koin, period_data, interval_data, shift_target, label_waktu)
        if res:
            print("=" * 55)
            print(f"HASIL PREDIKSI: {res['Koin']} ({label_waktu} ke depan)")
            print("=" * 55)
            print(f"Harga Saat Ini        : {res['Harga Saat Ini']}")
            print(f"Sinyal Arah           : {res['Sinyal']} ({res['Perubahan']})")
            print(f"Estimasi Harga        : {res[f'Estimasi ({label_waktu})']}")
            print(f"Akurasi Arah Historis : {res['Akurasi Arah']}")
            print("=" * 55)
        else:
            print("Gagal memproses data. Periksa kembali simbol koin atau koneksi internet.")

jalankan_aplikasi_ai()
