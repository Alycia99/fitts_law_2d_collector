import glob
import os
import pandas as pd

# --- AYARLAR ---
RAW_DATA_DIR = "data"
OUTPUT_DIR = "processed"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "01_extracted_standardized.csv")

EXPECTED_COLUMNS = [
    "trial_no", "is_practice", "participant_id", "device_type",
    "screen_w", "screen_h",
    "start_x", "start_y", "target_x", "target_y",
    "target_w", "target_h", "click_x", "click_y",
    "distance_D", "angle_deg", "w_along", "h_perp",
    "id_smaller_of", "id_w_prime", "id_accot_zhai",
    "foreperiod_ms", "rt_ms", "mt_ms", "total_time_ms",
    "is_error", "timestamp",
]

INT_COLS = ["trial_no", "is_practice", "screen_w", "screen_h", "target_w", "target_h", "foreperiod_ms", "is_error"]
FLOAT_COLS = [
    "start_x", "start_y", "target_x", "target_y", "click_x", "click_y",
    "distance_D", "angle_deg", "w_along", "h_perp",
    "id_smaller_of", "id_w_prime", "id_accot_zhai",
    "rt_ms", "mt_ms", "total_time_ms",
]


def extract_and_standardize():
    csv_files = sorted(glob.glob(os.path.join(RAW_DATA_DIR, "fitts2d_*.csv")))

    if not csv_files:
        print(f"HATA: '{RAW_DATA_DIR}/' klasöründe 'fitts2d_*.csv' dosyası bulunamadı.")
        return

    dataframes = []
    print(f"Bulunan dosya sayısı: {len(csv_files)}\n")

    for idx, file_path in enumerate(csv_files, start=1):
        df = pd.read_csv(file_path, encoding="utf-8")

        # 1. Şema (sütun) kontrolü
        missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
        if missing_cols:
            print(f"[UYARI] {os.path.basename(file_path)} dosyasında eksik sütunlar var: {missing_cols}")
            continue

        # Sütun sırasını standartlaştır ve oturum kimliği ekle
        df = df[EXPECTED_COLUMNS].copy()
        df["session_id"] = f"S{idx:02d}"
        df["source_file"] = os.path.basename(file_path)

        print(f"  [{idx}] {os.path.basename(file_path)} -> {len(df)} satır okundu.")
        dataframes.append(df)

    if not dataframes:
        print("Birleştirilecek geçerli veri bulunamadı.")
        return

    # 2. Tüm oturumları tek tabloda birleştir
    master_df = pd.concat(dataframes, ignore_index=True)

    # 3. Metin ve tarih standartlaştırma
    master_df["participant_id"] = master_df["participant_id"].astype(str).str.strip().str.upper()
    master_df["device_type"] = master_df["device_type"].astype(str).str.strip().str.lower()
    master_df["timestamp"] = pd.to_datetime(master_df["timestamp"], errors="coerce")

    # 4. Sayısal veri tiplerini zorunlu standart hale getir
    for col in INT_COLS:
        master_df[col] = pd.to_numeric(master_df[col], errors="coerce").astype("Int64")
    for col in FLOAT_COLS:
        master_df[col] = pd.to_numeric(master_df[col], errors="coerce").astype("float64")

    # 5. Zaman sırasına göre düzenle ve kaydet
    master_df = master_df.sort_values(by=["participant_id", "session_id", "trial_no"]).reset_index(drop=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    master_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    # 6. Özet Rapor
    print("\n" + "=" * 55)
    print("AŞAMA 2: DATA EXTRACTION ÖZETİ")
    print("=" * 55)
    print(f"Toplam satır sayısı       : {len(master_df)}")
    print(f"Toplam sütun sayısı       : {master_df.shape[1]}")
    print(f"Katılımcı sayısı          : {master_df['participant_id'].nunique()}")
    print(f"Cihaz dağılımı            : {master_df['device_type'].value_counts().to_dict()}")
    print(f"Alıştırma / Ana deneme    : {master_df['is_practice'].value_counts().to_dict()} (1=Alıştırma, 0=Ana)")
    print(f"Ekran çözünürlükleri      : {master_df[['screen_w', 'screen_h']].drop_duplicates().values.tolist()}")
    print("\nKatılımcı bazlı satır sayıları:")
    print(master_df.groupby(["participant_id", "is_practice"]).size().unstack(fill_value=0))
    print(f"\nStandartlaştırılmış veri kaydedildi -> {OUTPUT_FILE}")


if __name__ == "__main__":
    extract_and_standardize()