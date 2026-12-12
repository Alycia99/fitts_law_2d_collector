import os
import numpy as np
import pandas as pd

INPUT_FILE = os.path.join("processed", "03_normalized.csv")
OUTPUT_FILE = os.path.join("processed", "04_features_extracted.csv")


def extract_features():
    df = pd.read_csv(INPUT_FILE, sep=";", decimal=",", encoding="utf-8-sig")

    # 1. Konumsal / Ekran Yerleşimi Öznitelikleri
    # Hedefin ekran merkezine (0.5, 0.5) olan Öklid uzaklığı
    df["target_dist_center"] = np.hypot(df["target_x_norm"] - 0.5, df["target_y_norm"] - 0.5)
    df["start_dist_center"] = np.hypot(df["start_x_norm"] - 0.5, df["start_y_norm"] - 0.5)

    # Hedefin en yakın ekran kenarına olan normalize uzaklığı (kenar/köşe etkisi)
    df["target_dist_edge"] = np.minimum.reduce([
        df["target_x_norm"],
        1.0 - df["target_x_norm"],
        df["target_y_norm"],
        1.0 - df["target_y_norm"],
    ])

    # Normalize yer değiştirme bileşenleri
    df["dx_norm"] = df["target_x_norm"] - df["start_x_norm"]
    df["dy_norm"] = df["target_y_norm"] - df["start_y_norm"]
    df["abs_dx_norm"] = df["dx_norm"].abs()
    df["abs_dy_norm"] = df["dy_norm"].abs()

    # 2. Yön ve Açı Öznitelikleri (Döngüsel kodlama + Çaprazlık)
    angle_rad = np.radians(df["angle_deg"])
    df["sin_angle"] = np.sin(angle_rad)
    df["cos_angle"] = np.cos(angle_rad)
    # 0° ve 90°'de 0, 45° çapraz hareketlerde 1 değerini alır
    df["diagonality"] = np.abs(np.sin(2.0 * angle_rad))

    # 3. Buton Geometrisi ve Etkileşim Öznitelikleri
    df["min_dim"] = np.minimum(df["target_w"], df["target_h"])
    df["max_dim"] = np.maximum(df["target_w"], df["target_h"])
    df["aspect_ratio"] = df["target_w"] / df["target_h"]
    df["eff_aspect_ratio"] = df["w_along"] / df["h_perp"]
    df["target_area_norm"] = df["target_w_norm"] * df["target_h_norm"]
    df["log2_distance_D"] = np.log2(df["distance_D"] + 1.0)

    # 4. Hedef Bölge (Quadrant: 0=Sol-Üst, 1=Sağ-Üst, 2=Sol-Alt, 3=Sağ-Alt)
    df["target_quadrant"] = (
        (df["target_x_norm"] >= 0.5).astype(int) +
        (df["target_y_norm"] >= 0.5).astype(int) * 2
    )

    df.to_csv(OUTPUT_FILE, index=False, sep=";", decimal=",", encoding="utf-8-sig")

    new_features = [
        "target_dist_center", "start_dist_center", "target_dist_edge",
        "dx_norm", "dy_norm", "abs_dx_norm", "abs_dy_norm",
        "sin_angle", "cos_angle", "diagonality",
        "min_dim", "max_dim", "aspect_ratio", "eff_aspect_ratio",
        "target_area_norm", "log2_distance_D", "target_quadrant"
    ]

    print("=" * 60)
    print("AŞAMA 7: FEATURE EXTRACTION ÖZETİ")
    print("=" * 60)
    print(f"Eklenen yeni öznitelik sayısı : {len(new_features)}")
    print(f"Toplam sütun sayısı           : {df.shape[1]}")
    print("\nYeni özniteliklerin MT (mt_ms) ile korelasyonları:")
    corrs = df[new_features].corrwith(df["mt_ms"]).sort_values(key=abs, ascending=False)
    for feat, val in corrs.items():
        print(f"  {feat:<22}: {val:+.3f}")
    print(f"\nKaydedilen dosya -> {OUTPUT_FILE}")


if __name__ == "__main__":
    extract_features()
