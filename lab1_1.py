import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize

# =====================================================================
# 1. Загрузка реального несбалансированного датасета (7 классов, 0.5% - 48.8%)
# =====================================================================
cov = fetch_covtype()
X_raw, _, y_raw, _ = train_test_split(
    cov.data, cov.target - 1, train_size=30000, random_state=42, stratify=cov.target
)
X = StandardScaler().fit_transform(X_raw)
y = y_raw
classes = np.unique(y)
n_classes = len(classes)

# Честное разбиение 70% / 15% / 15% (train / val / test)
X_tr, X_temp, y_tr, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_te, y_val, y_te = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
y_te_bin = label_binarize(y_te, classes=classes)

# =====================================================================
# 2. Сравнение методов борьбы с дисбалансом + Регуляризация (L1, L2, ElasticNet)
# =====================================================================
models = {
    "1. OvA SGD (L2, базовый)": SGDClassifier(
        loss="log_loss", penalty="l2", alpha=0.001, max_iter=2000, tol=1e-4, random_state=42
    ),
    "2. OvA SGD (L1, отбор фичей)": SGDClassifier(
        loss="log_loss", penalty="l1", alpha=0.001, max_iter=3000, tol=1e-4, random_state=42
    ),
    "3. OvA SGD (ElasticNet)": SGDClassifier(
        loss="log_loss", penalty="elasticnet", l1_ratio=0.5, alpha=0.001, max_iter=2000, tol=1e-4, random_state=42
    ),
    "4. OvA SGD (L2 + balanced)": SGDClassifier(
        loss="log_loss", penalty="l2", alpha=0.001, class_weight="balanced", max_iter=2000, tol=1e-4, random_state=42
    ),
    "5. Softmax (Multinomial L2)": LogisticRegression(
        alpha=1.0, max_iter=1000, random_state=42
    ),
}

results = []
preds_store = {}
scores_store = {}
weights_store = {}

for name, clf in models.items():
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    dt_ms = (time.perf_counter() - t0) * 1000

    y_pred = clf.predict(X_te)
    scores = clf.decision_function(X_te)

    preds_store[name] = y_pred
    scores_store[name] = scores
    weights_store[name] = clf.coef_

    n_iter = getattr(clf, "n_iter_", np.array([0]))
    epochs = int(np.max(n_iter)) if isinstance(n_iter, np.ndarray) else int(n_iter)
    zero_pct = np.mean(np.abs(clf.coef_) < 1e-4) * 100

    results.append({
        "Модель / Регуляризация": name,
        "Эпох": epochs,
        "Время (мс)": round(dt_ms, 1),
        "Нулей W (%)": round(zero_pct, 1),
        "Accuracy (=Micro)": round(accuracy_score(y_te, y_pred), 4),
        "Macro-Prec": round(precision_score(y_te, y_pred, average="macro", zero_division=0), 4),
        "Macro-Rec": round(recall_score(y_te, y_pred, average="macro", zero_division=0), 4),
        "Macro-F1": round(f1_score(y_te, y_pred, average="macro", zero_division=0), 4),
        "Micro-PR-AUC": round(average_precision_score(y_te_bin, scores, average="micro"), 4),
        "Macro-PR-AUC": round(average_precision_score(y_te_bin, scores, average="macro"), 4),
    })

# --- Метод 6: Подбор индивидуальных сдвигов theta_y на VAL для лучшей L2-модели ---
base_sgd = models["1. OvA SGD (L2, базовый)"]
val_scores = base_sgd.decision_function(X_val)
test_scores = base_sgd.decision_function(X_te)

thetas = np.zeros(n_classes)
for _ in range(3):
    for c in range(n_classes):
        best_t, best_f1 = thetas[c], -1.0
        for cand in np.linspace(-2.5, 3.5, 61):
            temp_thetas = thetas.copy()
            temp_thetas[c] = cand
            val_pred = np.argmax(val_scores + temp_thetas, axis=1)
            score_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
            if score_f1 > best_f1:
                best_f1 = score_f1
                best_t = cand
        thetas[c] = best_t

y_pred_tuned = np.argmax(test_scores + thetas, axis=1)
preds_store["6. OvA SGD (L2 + Сдвиг порогов)"] = y_pred_tuned
scores_store["6. OvA SGD (L2 + Сдвиг порогов)"] = test_scores + thetas

results.append({
    "Модель / Регуляризация": "6. OvA SGD (L2 + Сдвиг порогов)",
    "Эпох": results[0]["Эпох"],
    "Время (мс)": results[0]["Время (мс)"],
    "Нулей W (%)": results[0]["Нулей W (%)"],
    "Accuracy (=Micro)": round(accuracy_score(y_te, y_pred_tuned), 4),
    "Macro-Prec": round(precision_score(y_te, y_pred_tuned, average="macro", zero_division=0), 4),
    "Macro-Rec": round(recall_score(y_te, y_pred_tuned, average="macro", zero_division=0), 4),
    "Macro-F1": round(f1_score(y_te, y_pred_tuned, average="macro", zero_division=0), 4),
    "Micro-PR-AUC": round(average_precision_score(y_te_bin, test_scores + thetas, average="micro"), 4),
    "Macro-PR-AUC": round(average_precision_score(y_te_bin, test_scores + thetas, average="macro"), 4),
})

df_res = pd.DataFrame(results)
print("=== Сравнение регуляризаций и методов борьбы с дисбалансом (Test 15%) ===")
print(df_res.to_string(index=False))

# =====================================================================
# 3. Путь регуляризации: зависимость Macro-F1 и разреженности от силы alpha
# =====================================================================
alphas = np.logspace(-5, -1, 12)
l1_macro_f1, l2_macro_f1 = [], []
l1_sparsity = []

for a in alphas:
    m_l1 = SGDClassifier(loss="log_loss", penalty="l1", alpha=a, max_iter=2000, tol=1e-4, random_state=42).fit(X_tr, y_tr)
    m_l2 = SGDClassifier(loss="log_loss", penalty="l2", alpha=a, max_iter=2000, tol=1e-4, random_state=42).fit(X_tr, y_tr)

    l1_macro_f1.append(f1_score(y_te, m_l1.predict(X_te), average="macro", zero_division=0))
    l2_macro_f1.append(f1_score(y_te, m_l2.predict(X_te), average="macro", zero_division=0))
    l1_sparsity.append(np.mean(np.abs(m_l1.coef_) < 1e-4) * 100)

# =====================================================================
# 4. Визуализация: 2 ряда x 3 колонки
# =====================================================================
fig, axes = plt.subplots(2, 3, figsize=(21, 10))
fig.suptitle(
    "Многоклассовая классификация на дисбалансе (Covtype): Регуляризация L1/L2 и сдвиг порогов",
    fontsize=14,
    fontweight="bold",
)

# --- График 1: Сравнение Micro-F1 и Macro-F1 по всем моделям ---
ax = axes[0, 0]
labels_short = ["1. L2\nбаза", "2. L1\nотбор", "3. Elastic\nNet", "4. L2 +\nbalanced", "5. Softmax\nL2", "6. L2 +\nпороги"]
x = np.arange(len(labels_short))
w = 0.35

ax.bar(x - w / 2, df_res["Accuracy (=Micro)"], w, label="Micro-F1 (=Accuracy)", color="#1f77b4")
ax.bar(x + w / 2, df_res["Macro-F1"], w, label="Macro-F1 (честный)", color="#d62728")
ax.set_title("Micro-F1 vs Macro-F1 по видам регуляризации")
ax.set_xticks(x)
ax.set_xticklabels(labels_short, fontsize=8)
ax.set_ylim(0, 1.0)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

# --- График 2: Путь регуляризации (влияние alpha на Macro-F1 и долю нулей) ---
ax = axes[0, 1]
ax_twin = ax.twinx()

p1, = ax.semilogx(alphas, l2_macro_f1, "b-o", markersize=4, lw=2, label="Macro-F1 (L2)")
p2, = ax.semilogx(alphas, l1_macro_f1, "r-s", markersize=4, lw=2, label="Macro-F1 (L1)")
p3, = ax_twin.semilogx(alphas, l1_sparsity, "r--", alpha=0.6, lw=1.8, label="Нулевых весов L1 (%)")

ax.set_title("Влияние коэффициента регуляризации alpha")
ax.set_xlabel("Сила регуляризации alpha (лог. шкала)")
ax.set_ylabel("Macro-F1 на тесте")
ax_twin.set_ylabel("Доля обнулённых весов L1 (%)", color="red")
ax.legend(handles=[p1, p2, p3], fontsize=8, loc="center left")
ax.grid(True, alpha=0.3)

# Единый верхний порог цветовой шкалы (95-й перцентиль L2), чтобы выбросы не "засвечивали" карту
vmax_shared = np.percentile(np.abs(weights_store["1. OvA SGD (L2, базовый)"]), 95)

# --- График 3: Тепловая карта весов W для L1-регуляризации ---
ax = axes[0, 2]
W_l1 = np.abs(weights_store["2. OvA SGD (L1, отбор фичей)"])
im = ax.imshow(W_l1, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax_shared)
ax.set_title("Карта |W| для L1 (обрезано по 95% перцентилю)")
ax.set_xlabel("Номер признака (0..53)")
ax.set_ylabel("Класс (0..6)")
ax.set_yticks(range(n_classes))
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|w_{y,j}|")

# --- График 4: Тепловая карта весов W для L2-регуляризации ---
ax = axes[1, 0]
W_l2 = np.abs(weights_store["1. OvA SGD (L2, базовый)"])
im2 = ax.imshow(W_l2, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax_shared)
ax.set_title("Карта |W| для L2 (единый масштаб с L1)")
ax.set_xlabel("Номер признака (0..53)")
ax.set_ylabel("Класс (0..6)")
ax.set_yticks(range(n_classes))
plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="|w_{y,j}|")


# --- График 5: F1-score по каждому классу (L1 vs L2 vs L2+пороги) ---
ax = axes[1, 1]
class_shares = [np.mean(y_te == c) * 100 for c in classes]
f1_l2 = f1_score(y_te, preds_store["1. OvA SGD (L2, базовый)"], average=None, zero_division=0)
f1_l1 = f1_score(y_te, preds_store["2. OvA SGD (L1, отбор фичей)"], average=None, zero_division=0)
f1_tun = f1_score(y_te, preds_store["6. OvA SGD (L2 + Сдвиг порогов)"], average=None, zero_division=0)

xc = np.arange(n_classes)
w3 = 0.25
ax.bar(xc - w3, f1_l2, w3, label="OvA L2 (база)", color="#1f77b4")
ax.bar(xc, f1_l1, w3, label="OvA L1 (отбор)", color="#ff7f0e")
ax.bar(xc + w3, f1_tun, w3, label="OvA L2 + пороги", color="#2ca02c")
ax.set_title("F1 по классам: L2 vs L1 vs Сдвиг порогов")
ax.set_xticks(xc)
ax.set_xticklabels([f"Кл.{c}\n({s:.1f}%)" for c, s in zip(classes, class_shares)], fontsize=8)
ax.set_ylim(0, 1.0)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

# --- График 6: Матрица ошибок лучшего решения (OvA L2 + Сдвиг порогов) ---
ax = axes[1, 2]
ConfusionMatrixDisplay.from_predictions(
    y_te,
    preds_store["6. OvA SGD (L2 + Сдвиг порогов)"],
    normalize="true",
    values_format=".2f",
    ax=ax,
    cmap="Blues",
    colorbar=False,
    )
ax.set_title("Матрица ошибок: OvA L2 + Сдвиг порогов")
plt.tight_layout(pad=2.2, w_pad=2.5, h_pad=2.2)
plt.show()