import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_FILE = os.path.join("processed", "03_normalized.csv")
FIG_DIR = "figures"


def plot_visualizations():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = pd.read_csv(INPUT_FILE, sep=";", decimal=",", encoding="utf-8-sig")

    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25

    # ------------------------------------------------------------------
    # GRAFİK 1: RT ve MT Dağılımları (Histogram)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, col, title, color in [
        (axes[0], "rt_ms", "Reaction Time (RT) Distribution", "#4C78A8"),
        (axes[1], "mt_ms", "Movement Time (MT) Distribution", "#54A24B"),
    ]:
        ax.hist(df[col], bins=15, color=color, edgecolor="white", alpha=0.85)
        mean_val = df[col].mean()
        med_val = df[col].median()
        ax.axvline(mean_val, color="#E45756", linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.1f} ms")
        ax.axvline(med_val, color="#222222", linestyle=":", linewidth=1.8, label=f"Median: {med_val:.1f} ms")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Duration (ms)")
        ax.set_ylabel("Frequency")
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "01_rt_mt_distributions.png"))
    plt.close()

    # ------------------------------------------------------------------
    # GRAFİK 2: 2B Fitts Yasası Doğrulaması (ID vs MT)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, col, label in [
        (axes[0], "id_smaller_of", "ID (MacKenzie & Buxton - SMALLER-OF)"),
        (axes[1], "id_accot_zhai", "ID (Accot & Zhai - Öklid)"),
    ]:
        x = df[col].values
        y = df["mt_ms"].values
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        ax.scatter(x, y, alpha=0.75, color="#4C78A8", edgecolors="white", s=45)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(
            x_line, slope * x_line + intercept, color="#E45756", linewidth=2,
            label=f"MT = {intercept:.1f} + {slope:.1f}·ID\n$R^2$ = {r2:.3f}"
        )
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Index of Difficulty (bits)")
        ax.legend()

    axes[0].set_ylabel("Movement Time - MT (ms)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "02_fitts_id_vs_mt.png"))
    plt.close()

    # ------------------------------------------------------------------
    # GRAFİK 3: Ekran Koordinatlarına Göre Erişim Süresi Haritası
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sc = ax.scatter(
        df["target_x_norm"], df["target_y_norm"],
        c=df["mt_ms"], cmap="viridis", s=70, edgecolors="black", linewidth=0.5, alpha=0.9
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)  # Ekran koordinat sistemi (sol-üst = 0,0)
    ax.set_title("Movement Time (MT) by Target Screen Position", fontweight="bold")
    ax.set_xlabel("Normalized X Coordinate (Left → Right)")
    ax.set_ylabel("Normalized Y Coordinate (Top → Bottom)")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Movement Time (ms)")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "03_screen_spatial_map.png"))
    plt.close()

    # ------------------------------------------------------------------
    # GRAFİK 4: Korelasyon Matrisi
    # ------------------------------------------------------------------
    corr_cols = [
        "target_x_norm", "target_y_norm", "distance_D",
        "target_w", "target_h", "w_along", "h_perp",
        "id_smaller_of", "id_accot_zhai", "rt_ms", "mt_ms"
    ]
    corr = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(corr_cols, fontsize=9)

    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8)

    ax.set_title("Feature Correlation Matrix", fontweight="bold", pad=12)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "04_correlation_heatmap.png"))
    plt.close()

    print("=" * 60)
    print("AŞAMA 6: DATA VISUALIZATION TAMAMLANDI")
    print("=" * 60)
    print(f"4 grafik '{FIG_DIR}/' klasörüne kaydedildi:")
    for fname in sorted(os.listdir(FIG_DIR)):
        print(f"  - {fname}")


if __name__ == "__main__":
    plot_visualizations()
