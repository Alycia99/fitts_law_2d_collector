import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

INPUT_FILE = os.path.join("processed", "04_features_extracted.csv")
OUTPUT_DIR = "processed"
FIG_DIR = "figures"
TARGET_COL = "mt_ms"

# Modellemede kullanılacak öznitelikler (yerleşim, mesafe, açı ve geometri)
FEATURE_COLS = [
    "start_x_norm", "start_y_norm", "target_x_norm", "target_y_norm",
    "target_dist_center", "target_dist_edge",
    "abs_dx_norm", "abs_dy_norm",
    "distance_D_norm", "log2_distance_D",
    "sin_angle", "cos_angle", "diagonality",
    "target_w_norm", "target_h_norm", "min_dim", "aspect_ratio", "eff_aspect_ratio",
    "id_smaller_of", "id_w_prime", "id_accot_zhai",
]


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def run_ml_pipeline():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_FILE, sep=";", decimal=",", encoding="utf-8-sig")
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    # Eğitim (%80) ve Test (%20) ayrımı
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    n_splits = min(5, len(X_train))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    print("=" * 72)
    print(f"VERİ BÖLÜNÜŞÜ -> Toplam: {len(df)} | Eğitim: {len(X_train)} | Test: {len(X_test)} | CV: {n_splits}-Fold")
    print("=" * 72)

    # ------------------------------------------------------------------
    # AŞAMA 8 & 9: TRAINING + VALIDATION (5-FOLD CV)
    # ------------------------------------------------------------------
    candidate_models = {
        "Baseline (Fitts SMALLER-OF)": (
            Pipeline([("lr", LinearRegression())]),
            ["id_smaller_of"],
        ),
        "Baseline (Fitts Accot-Zhai)": (
            Pipeline([("lr", LinearRegression())]),
            ["id_accot_zhai"],
        ),
        "Linear Regression": (
            Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())]),
            FEATURE_COLS,
        ),
        "Ridge Regression": (
            Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))]),
            FEATURE_COLS,
        ),
        "Lasso Regression": (
            Pipeline([("scaler", StandardScaler()), ("lasso", Lasso(alpha=5.0, max_iter=5000))]),
            FEATURE_COLS,
        ),
        "Random Forest": (
            RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42),
            FEATURE_COLS,
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42),
            FEATURE_COLS,
        ),
    }

    print("\nAŞAMA 8 & 9: ÇAPRAZ DOĞRULAMA (VALIDATION) KARŞILAŞTIRMASI")
    print("-" * 72)
    cv_rows = []
    for name, (model, cols) in candidate_models.items():
        scores = cross_validate(
            model, X_train[cols], y_train, cv=cv,
            scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
        )
        cv_r2 = scores["test_r2"].mean()
        cv_mae = -scores["test_neg_mean_absolute_error"].mean()
        cv_rmse = -scores["test_neg_root_mean_squared_error"].mean()
        cv_rows.append({"Model": name, "CV_R2": cv_r2, "CV_MAE_ms": cv_mae, "CV_RMSE_ms": cv_rmse})
        print(f"{name:<30} | CV R2: {cv_r2:+.3f} | CV MAE: {cv_mae:6.1f} ms | CV RMSE: {cv_rmse:6.1f} ms")

    # ------------------------------------------------------------------
    # HİPERPARAMETRE OPTİMİZASYONU (GRIDSEARCHCV)
    # ------------------------------------------------------------------
    print("\nHİPERPARAMETRE OPTİMİZASYONU (GridSearchCV - En Düşük MAE)")
    print("-" * 72)

    tuned_specs = {
        "Ridge (Tuned)": (
            Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
            {"model__alpha": [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]},
        ),
        "Random Forest (Tuned)": (
            RandomForestRegressor(random_state=42),
            {
                "n_estimators": [100, 200],
                "max_depth": [3, 5, 8, None],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        "Gradient Boosting (Tuned)": (
            GradientBoostingRegressor(random_state=42),
            {
                "n_estimators": [50, 100, 150],
                "max_depth": [2, 3, 4],
                "learning_rate": [0.03, 0.05, 0.1],
            },
        ),
    }

    best_estimators = {}
    for name, (pipe, grid) in tuned_specs.items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
        gs.fit(X_train, y_train)
        best_estimators[name] = gs.best_estimator_
        print(f"{name:<28} | En iyi CV MAE: {-gs.best_score_:6.1f} ms | Parametreler: {gs.best_params_}")

    # ------------------------------------------------------------------
    # AŞAMA 10: TESTING (GÖRÜLMEMİŞ TEST SETİ DEĞERLENDİRMESİ)
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("AŞAMA 10: NİHAİ TEST SETİ SONUÇLARI")
    print("=" * 72)

    test_results = []
    predictions_map = {}

    # Baseline + Optimize Edilmiş Modelleri Test Et
    final_eval_list = [
        ("Baseline (Fitts SMALLER-OF)", Pipeline([("lr", LinearRegression())]), ["id_smaller_of"]),
        ("Baseline (Fitts Accot-Zhai)", Pipeline([("lr", LinearRegression())]), ["id_accot_zhai"]),
    ] + [(name, est, FEATURE_COLS) for name, est in best_estimators.items()]

    for name, model, cols in final_eval_list:
        model.fit(X_train[cols], y_train)
        y_pred = model.predict(X_test[cols])
        predictions_map[name] = y_pred

        t_r2 = r2_score(y_test, y_pred)
        t_mae = mean_absolute_error(y_test, y_pred)
        t_rmse = rmse(y_test, y_pred)

        test_results.append({
            "Model": name,
            "Test_R2": round(t_r2, 4),
            "Test_MAE_ms": round(t_mae, 2),
            "Test_RMSE_ms": round(t_rmse, 2),
        })
        print(f"{name:<30} | Test R2: {t_r2:+.3f} | Test MAE: {t_mae:6.1f} ms | Test RMSE: {t_rmse:6.1f} ms")

    results_df = pd.DataFrame(test_results).sort_values("Test_MAE_ms").reset_index(drop=True)
    results_csv = os.path.join(OUTPUT_DIR, "05_model_test_results.csv")
    results_df.to_csv(results_csv, index=False, sep=";", decimal=",", encoding="utf-8-sig")

    best_model_name = results_df.iloc[0]["Model"]
    best_preds = predictions_map[best_model_name]
    print(f"\nEn düşük test hatasına (MAE) sahip model: {best_model_name}")
    print(f"Sonuç tablosu kaydedildi -> {results_csv}")

    # ------------------------------------------------------------------
    # RAPOR GRAFİKLERİ
    # ------------------------------------------------------------------
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25

    # Grafik 5: Model Karşılaştırması (Test MAE)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(results_df["Model"], results_df["Test_MAE_ms"], color="#4C78A8", edgecolor="white")
    ax.invert_yaxis()
    ax.set_xlabel("Test MAE (ms) — Düşük olan daha iyidir")
    ax.set_title("Modellerin Test Seti Hata Karşılaştırması (MAE)", fontweight="bold")
    for idx, val in enumerate(results_df["Test_MAE_ms"]):
        ax.text(val + 1.5, idx, f"{val:.1f} ms", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "05_model_comparison_mae.png"))
    plt.close()

    # Grafik 6: En İyi Model İçin Gerçek vs Tahmin ve Artıklar (Residuals)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    min_v = min(y_test.min(), best_preds.min()) * 0.95
    max_v = max(y_test.max(), best_preds.max()) * 1.05
    axes[0].scatter(y_test, best_preds, color="#54A24B", edgecolors="white", s=65)
    axes[0].plot([min_v, max_v], [min_v, max_v], "r--", linewidth=1.6, label="İdeal Tahmin (y = x)")
    axes[0].set_title(f"Gerçek vs Tahmin ({best_model_name})", fontweight="bold")
    axes[0].set_xlabel("Gerçek MT (ms)")
    axes[0].set_ylabel("Tahmin Edilen MT (ms)")
    axes[0].legend()

    residuals = y_test - best_preds
    axes[1].scatter(best_preds, residuals, color="#E45756", edgecolors="white", s=65)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1.4)
    axes[1].set_title("Artık (Residual) Analizi", fontweight="bold")
    axes[1].set_xlabel("Tahmin Edilen MT (ms)")
    axes[1].set_ylabel("Hata (Gerçek - Tahmin, ms)")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "06_actual_vs_predicted.png"))
    plt.close()

    # Grafik 7: Öznitelik Önemi (Random Forest)
    rf_model = best_estimators["Random Forest (Tuned)"]
    rf_model.fit(X_train, y_train)
    importances = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    importances.tail(12).plot(kind="barh", ax=ax, color="#F58518", edgecolor="white")
    ax.set_title("En Önemli 12 Öznitelik (Random Forest Feature Importance)", fontweight="bold")
    ax.set_xlabel("Önem Skoru")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "07_feature_importance.png"))
    plt.close()

    print(f"3 yeni grafik '{FIG_DIR}/' klasörüne kaydedildi (05, 06, 07).")


if __name__ == "__main__":
    run_ml_pipeline()
