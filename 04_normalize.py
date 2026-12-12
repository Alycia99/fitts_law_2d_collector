import os
import numpy as np
import pandas as pd

INPUT_FILE = os.path.join("processed", "02_cleaned_imputed.csv")
OUTPUT_FILE = os.path.join("processed", "03_normalized.csv")


def normalize_data():
    df = pd.read_csv(INPUT_FILE, sep=";", decimal=",", encoding="utf-8-sig")

    # 1. Konumsal Normalizasyon (Ekran çözünürlüğüne göre [0, 1] aralığı)
    df["start_x_norm"] = df["start_x"] / df["screen_w"]
    df["start_y_norm"] = df["start_y"] / df["screen_h"]
    df["target_x_norm"] = df["target_x"] / df["screen_w"]
    df["target_y_norm"] = df["target_y"] / df["screen_h"]
    df["target_w_norm"] = df["target_w"] / df["screen_w"]
    df["target_h_norm"] = df["target_h"] / df["screen_h"]

    screen_diag = np.hypot(df["screen_w"], df["screen_h"])
    df["distance_D_norm"] = df["distance_D"] / screen_diag

    # 2. İstatistiksel Min-Max Normalizasyonu [0, 1]
    minmax_cols = ["distance_D", "w_along", "h_perp", "id_smaller_of", "id_accot_zhai", "foreperiod_ms"]
    for col in minmax_cols:
        c_min, c_max = df[col].min(), df[col].max()
        if c_max > c_min:
            df[f"{col}_minmax"] = (df[col] - c_min) / (c_max - c_min)
        else:
            df[f"{col}_minmax"] = 0.0

    # 3. Z-Score Standartlaştırması (Ortalama=0, Std=1)
    zscore_cols = ["distance_D", "id_accot_zhai", "rt_ms", "mt_ms"]
    for col in zscore_cols:
        c_std = df[col].std(ddof=0)
        if c_std > 0:
            df[f"{col}_zscore"] = (df[col] - df[col].mean()) / c_std
        else:
            df[f"{col}_zscore"] = 0.0

    df.reset_index(drop=True).to_csv(OUTPUT_FILE, index=False, sep=";", decimal=",", encoding="utf-8-sig")

    print("=" * 60)
    print("AŞAMA 4: NORMALIZE DATA ÖZETİ")
    print("=" * 60)
    print(f"Satır sayısı : {len(df)} | Yeni sütun sayısı : {df.shape[1]}")
    print("\nKonumsal normalize sütun özetleri ([0, 1] aralığı):")
    norm_preview = ["target_x_norm", "target_y_norm", "distance_D_norm", "id_accot_zhai_minmax"]
    print(df[norm_preview].describe().loc[["min", "mean", "max"]].round(3))
    print(f"\nKaydedilen dosya -> {OUTPUT_FILE}")


if __name__ == "__main__":
    normalize_data()
