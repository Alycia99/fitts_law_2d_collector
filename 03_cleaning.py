import os
import numpy as np
import pandas as pd

INPUT_FILE = os.path.join("processed", "01_extracted_standardized.csv")
OUTPUT_FILE = os.path.join("processed", "02_cleaned_imputed.csv")

# Temizlik eşikleri
RT_MIN_MS = 150.0     # Tahmini/erken tepki alt sınırı
RT_MAX_MS = 1500.0    # Aşırı dikkat dağılması üst sınırı
MT_MIN_MS = 100.0     # Fiziksel olarak imkansız tıklama alt sınırı
MT_MAX_MS = 3000.0    # Duraksama üst sınırı
Z_THRESHOLD = 3.0     # 3-sigma uç değer eşiği


def clean_and_handle_missing():
    df = pd.read_csv(INPUT_FILE, encoding="utf-8")
    initial_rows = len(df)

    print("=" * 60)
    print("AŞAMA 3: DATA CLEANING (VERİ TEMİZLEME)")
    print("=" * 60)

    # 1. Alıştırma satırlarını çıkar
    practice_count = (df["is_practice"] == 1).sum()
    df = df[df["is_practice"] == 0].copy()
    print(f"1. Alıştırma satırları çıkarıldı      : -{practice_count} (Kalan: {len(df)})")

    # 2. Hatalı tıklamaları çıkar
    error_count = (df["is_error"] == 1).sum()
    df = df[df["is_error"] == 0].copy()
    print(f"2. Hatalı tıklamalar çıkarıldı        : -{error_count} (Kalan: {len(df)})")

    # 3. Tekrarlı satır (duplicate) kontrolü
    dup_count = df.duplicated().sum()
    df = df.drop_duplicates().copy()
    print(f"3. Tekrarlı satırlar çıkarıldı        : -{dup_count} (Kalan: {len(df)})")

    print("\n" + "=" * 60)
    print("AŞAMA 4: FIND AND REPLACE MISSING VALUES (EKSİK DEĞERLER)")
    print("=" * 60)

    # 4. Gerçek NaN ve gizli eksik (mt_ms <= 0 veya rt_ms <= 0) tespiti
    zero_mt_mask = df["mt_ms"] <= 0
    zero_rt_mask = df["rt_ms"] <= 0
    if zero_mt_mask.any():
        df.loc[zero_mt_mask, "mt_ms"] = np.nan
    if zero_rt_mask.any():
        df.loc[zero_rt_mask, "rt_ms"] = np.nan

    missing_summary = df.isnull().sum()
    missing_cols = missing_summary[missing_summary > 0]

    if missing_cols.empty:
        print("Eksik (NaN) veya gizli sıfır değer bulunmadı.")
    else:
        print("Tespit edilen eksik değerler:\n", missing_cols)
        # Sayısal sütunlarda katılımcı medyanı (yoksa genel medyan) ile doldurma
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in missing_cols.index:
            if col in num_cols:
                df[col] = df.groupby("participant_id")[col].transform(
                    lambda s: s.fillna(s.median())
                )
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
        print("Eksik değerler medyan/mod stratejisiyle dolduruldu.")

    # 5. Fizyolojik sınır ve 3-sigma uç değer (outlier) temizliği
    print("\n" + "=" * 60)
    print("UÇ DEĞER (OUTLIER) FİLTRELEME")
    print("=" * 60)

    before_phys = len(df)
    df = df[
        (df["rt_ms"].between(RT_MIN_MS, RT_MAX_MS)) &
        (df["mt_ms"].between(MT_MIN_MS, MT_MAX_MS))
    ].copy()
    print(f"4. Fizyolojik sınır dışı çıkarıldı    : -{before_phys - len(df)} (Kalan: {len(df)})")

    before_z = len(df)
    rt_z = (df["rt_ms"] - df["rt_ms"].mean()).abs() / df["rt_ms"].std(ddof=0)
    mt_z = (df["mt_ms"] - df["mt_ms"].mean()).abs() / df["mt_ms"].std(ddof=0)
    df = df[(rt_z <= Z_THRESHOLD) & (mt_z <= Z_THRESHOLD)].copy()
    print(f"5. 3-Sigma uç değerler çıkarıldı      : -{before_z - len(df)} (Kalan: {len(df)})")

    # Temiz dosyayı kaydet
    df.reset_index(drop=True).to_csv(OUTPUT_FILE, index=False, sep=";", decimal=",", encoding="utf-8-sig")

    print("\n" + "-" * 60)
    print(f"Başlangıç satır sayısı : {initial_rows}")
    print(f"Temizlenmiş son satır  : {len(df)}")
    print(f"Kaydedilen dosya       : {OUTPUT_FILE}")


if __name__ == "__main__":
    clean_and_handle_missing()
