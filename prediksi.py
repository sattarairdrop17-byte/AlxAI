import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

# Mengambil Token & Chat ID dari pengaturan rahasia GitHub
BOT_TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

# Daftar koin permanen (Silakan tambah/ubah sesuai keinginan)
DAFTAR_KOIN = [
    ('BTC-USD', 'Bitcoin'),
    ('ETH-USD', 'Ethereum'),
    ('SOL-USD', 'Solana'),
    ('BNB-USD', 'Binance Coin'),
    ('XRP-USD', 'Ripple'),
    ('DOGE-USD', 'Dogecoin')
]

def analisis_koin(simbol, nama):
    data = yf.download(simbol, period='2y', interval='1d', progress=False)
    if data.empty or len(data) < 60:
        return None

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Indikator Teknikal
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    data['RSI_14'] = 100 - (100 / (1 + (gain / loss)))

    data['Return_1'] = data['Close'].pct_change()
    data['SMA_7_Ratio'] = data['Close'] / data['Close'].rolling(window=7).mean()
    data['SMA_30_Ratio'] = data['Close'] / data['Close'].rolling(window=30).mean()
    data['Range_HL'] = (data['High'] - data['Low']) / data['Close']
    data['Target_Return'] = data['Close'].pct_change().shift(-1)

    data_siap = data.dropna()
    fitur = ['Return_1', 'RSI_14', 'SMA_7_Ratio', 'SMA_30_Ratio', 'Range_HL', 'Volume']
    X, y = data_siap[fitur], data_siap['Target_Return']

    # Uji Akurasi
    batas = int(len(data_siap) * 0.8)
    model_uji = XGBRegressor(n_estimators=150, learning_rate=0.03, max_depth=4, random_state=42)
    model_uji.fit(X.iloc[:batas], y.iloc[:batas])
    akurasi = np.mean(np.sign(model_uji.predict(X.iloc[batas:])) == np.sign(y.iloc[batas:])) * 100

    # Prediksi Besok
    model_final = XGBRegressor(n_estimators=150, learning_rate=0.03, max_depth=4, random_state=42)
    model_final.fit(X, y)

    harga_now = float(data['Close'].iloc[-1])
    pred_persen = float(model_final.predict(data[fitur].iloc[[-1]])[0])
    estimasi = harga_now * (1 + pred_persen)
    ikon = "🟢 NAIK" if pred_persen > 0 else "🔴 TURUN"

    return (
        f"*{nama} ({simbol})*\n"
        f"• Harga: `${harga_now:,.4f}`\n"
        f"• Sinyal Besok: {ikon} (`{pred_persen*100:+.2f}%`)\n"
        f"• Target: `${estimasi:,.4f}` | Akurasi: `{akurasi:.1f}%`\n"
    )

def kirim_telegram(pesan):
    url = f"https://telegram.org{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": pesan, "parse_mode": "Markdown"}
    requests.post(url, json=payload)

if __name__ == "__main__":
    laporan = ["📊 *LAPORAN PREDIKSI AI KRIPTO (1 HARI)*\n"]
    for simbol, nama in DAFTAR_KOIN:
        hasil = analisis_koin(simbol, nama)
        if hasil:
            laporan.append(hasil)

    kirim_telegram("\n".join(laporan))
    print("Laporan berhasil dikirim ke Telegram!")
