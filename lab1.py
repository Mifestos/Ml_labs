import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype, load_breast_cancer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =====================================================================
# 1. Подготовка двух реальных датасетов
# =====================================================================
cancer = load_breast_cancer()
X_bal = StandardScaler().fit_transform(cancer.data)
y_bal_01 = cancer.target
y_bal_pm = np.where(y_bal_01 == 1, 1, -1)

cov = fetch_covtype()
X_imb = StandardScaler().fit_transform(cov.data[:20000])
y_imb_01 = (cov.target[:20000] == 7).astype(int)
y_imb_pm = np.where(y_imb_01 == 1, 1, -1)

datasets = {
    f"1. Баланс: Рак груди ({np.mean(y_bal_01):.1%} класса 1)": (X_bal, y_bal_01, y_bal_pm),
    f"2. Дисбаланс: Лес Covtype ({np.mean(y_imb_01):.1%} класса 1)": (X_imb, y_imb_01, y_imb_pm),
}

# Оставляем только монотонные рабочие функции потерь
losses = {
    "V = (1-M)+ [hinge]": "hinge",
    "H = (-M)+ [perceptron]": "perceptron",
    "L = log(1+e^-M) [log_loss]": "log_loss",
}

# =====================================================================
# 2. Реализация оптимизаторов (SGD, Momentum, NAG) и регуляризации (L1/L2)
# =====================================================================
def loss_and_grad(M, loss_type):
    if loss_type == "log_loss":
        loss = np.logaddexp(0.0, -M)
        grad = -1.0 / (1.0 + np.exp(np.clip(M, -30, 30)))
    elif loss_type == "hinge":
        loss = np.maximum(0.0, 1.0 - M)
        grad = np.where(M < 1.0, -1.0, 0.0)
    elif loss_type == "perceptron":
        loss = np.maximum(0.0, -M)
        grad = np.where(M < 0.0, -1.0, 0.0)
    return loss, grad

def train_custom_sgd(
    X_tr, y_tr_pm, X_te, y_te_01,
    loss_type="log_loss", optimizer="sgd", penalty="l2",
    epochs=30, h=0.05, gamma=0.9, alpha=0.01, batch_size=64, seed=42
):
    rng = np.random.default_rng(seed)
    n_samples, n_features = X_tr.shape
    w = np.zeros(n_features)
    w0 = 0.0
    v = np.zeros(n_features)
    v0 = 0.0

    history = {"epoch": [], "train_loss": [], "pr_auc": [], "roc_auc": []}

    for ep in range(1, epochs + 1):
        idx = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch = idx[start : start + batch_size]
            Xb, yb = X_tr[batch], y_tr_pm[batch]

            if optimizer == "nag":
                w_eval = w - h * gamma * v
                w0_eval = w0 - h * gamma * v0
            else:
                w_eval, w0_eval = w, w0

            M = yb * (Xb @ w_eval + w0_eval)
            _, dL_dM = loss_and_grad(M, loss_type)

            if penalty == "l2":
                reg_grad = alpha * w_eval
            elif penalty == "l1":
                reg_grad = alpha * np.sign(w_eval)
            else:
                reg_grad = 0.0

            grad_w = (Xb.T @ (dL_dM * yb)) / len(yb) + reg_grad
            grad_w0 = np.mean(dL_dM * yb)

            if optimizer == "sgd":
                w -= h * grad_w
                w0 -= h * grad_w0
            elif optimizer in ("momentum", "nag"):
                v = gamma * v + (1.0 - gamma) * grad_w
                v0 = gamma * v0 + (1.0 - gamma) * grad_w0
                w -= h * v
                w0 -= h * v0

        M_tr = y_tr_pm * (X_tr @ w + w0)
        ep_loss, _ = loss_and_grad(M_tr, loss_type)
        scores_te = X_te @ w + w0

        history["epoch"].append(ep)
        history["train_loss"].append(np.mean(ep_loss))
        history["pr_auc"].append(average_precision_score(y_te_01, scores_te))
        history["roc_auc"].append(roc_auc_score(y_te_01, scores_te))

    history["final_w"] = w
    return history

# =====================================================================
# 3. Прогон экспериментов на обоих датасетах
# =====================================================================
summary_rows = []
curves_data = {ds: {} for ds in datasets}
opt_results = {ds: {} for ds in datasets}
reg_results = {ds: {} for ds in datasets}
thresh_results = {}

for ds_name, (X, y_01, y_pm) in datasets.items():
    X_tr, X_te, y_tr_01, y_te_01, y_tr_pm, y_te_pm = train_test_split(
        X, y_01, y_pm, test_size=0.25, random_state=42, stratify=y_01
    )

    # А) Встроенный SGDClassifier: функции потерь + L1/L2 + кривые ROC и PR
    for loss_label, loss_code in losses.items():
        for pen in ["l2", "l1"]:
            clf = SGDClassifier(
                loss=loss_code, penalty=pen, alpha=0.01, max_iter=1000, tol=1e-4, random_state=42
            )
            t0 = time.perf_counter()
            clf.fit(X_tr, y_tr_01)
            dt_ms = (time.perf_counter() - t0) * 1000

            scores = clf.decision_function(X_te)
            y_pred = clf.predict(X_te)
            tn, fp, fn, tp = confusion_matrix(y_te_01, y_pred).ravel()
            roc_auc = roc_auc_score(y_te_01, scores)
            pr_auc = average_precision_score(y_te_01, scores)

            summary_rows.append({
                "Датасет": ds_name.split(":")[0],
                "Loss": loss_code,
                "Регул.": pen.upper(),
                "Эпох": clf.n_iter_,
                "Время (мс)": round(dt_ms, 2),
                "Accuracy": round((tp + tn) / len(y_te_01), 4),
                "Precision": round(tp / (tp + fp) if (tp + fp) > 0 else 0.0, 4),
                "Recall": round(tp / (tp + fn) if (tp + fn) > 0 else 0.0, 4),
                "Specificity": round(tn / (tn + fp) if (tn + fp) > 0 else 0.0, 4),
                "ROC-AUC": round(roc_auc, 4),
                "PR-AUC": round(pr_auc, 4),
                "Нулей (%)": round(np.mean(np.abs(clf.coef_) < 1e-4) * 100, 1),
            })

            # Сохраняем ROC и PR кривые для L2-моделей
            if pen == "l2":
                fpr, tpr, _ = roc_curve(y_te_01, scores)
                prec_c, rec_c, _ = precision_recall_curve(y_te_01, scores)
                curves_data[ds_name][loss_label] = (fpr, tpr, roc_auc, prec_c, rec_c, pr_auc, np.mean(y_te_01))

    # Б) Сдвиг порога вероятности w_0 на лучшей модели (log_loss + L2)
    best_clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=0.01, max_iter=1000, random_state=42)
    best_clf.fit(X_tr, y_tr_01)
    probas = best_clf.predict_proba(X_te)[:, 1]

    ths = np.linspace(0.05, 0.95, 100)
    precs = [precision_score(y_te_01, probas >= t, zero_division=0) for t in ths]
    recs = [recall_score(y_te_01, probas >= t) for t in ths]
    f1s = [f1_score(y_te_01, probas >= t) for t in ths]
    best_idx = int(np.argmax(f1s))
    thresh_results[ds_name] = (ths, precs, recs, f1s, ths[best_idx], f1s[best_idx])

    # В) Сходимость оптимизаторов (SGD vs Momentum vs NAG)
    b_size = 32 if len(X_tr) < 1000 else 128
    for opt_name, opt_code in [("SGD", "sgd"), ("Momentum", "momentum"), ("NAG", "nag")]:
        opt_results[ds_name][opt_name] = train_custom_sgd(
            X_tr, y_tr_pm, X_te, y_te_01,
            loss_type="log_loss", optimizer=opt_code, penalty="l2",
            epochs=30, h=0.12, gamma=0.9, alpha=0.01, batch_size=b_size
        )

    # Г) Сравнение весов при L1 и L2 регуляризации
    for pen_label, pen_code in [("L2 (Ridge)", "l2"), ("L1 (Lasso)", "l1")]:
        reg_results[ds_name][pen_label] = train_custom_sgd(
            X_tr, y_tr_pm, X_te, y_te_01,
            loss_type="log_loss", optimizer="nag", penalty=pen_code,
            epochs=30, h=0.08, gamma=0.9, alpha=0.02, batch_size=b_size
        )

print("=== Сводная таблица: функции потерь, сходимость и L1 vs L2 ===")
print(pd.DataFrame(summary_rows).to_string(index=False))

# =====================================================================
# 4. Визуализация: 2 ряда (датасеты) x 5 колонок (все аспекты анализа)
# =====================================================================
fig, axes = plt.subplots(2, 5, figsize=(24, 9))
fig.suptitle(
    "Комплексный анализ SGD: ROC-AUC, PR-AUC, сдвиг порога, сходимость и L1/L2 регуляризация",
    fontsize=14,
    fontweight="bold",
)

loss_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
opt_colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]
reg_colors = ["#1f77b4", "#d62728"]

for row, ds_name in enumerate(datasets.keys()):
    short_ds = ds_name.split(":")[0]

    # --- 1. ROC-кривая ---
    ax = axes[row, 0]
    for i, (loss_label, (fpr, tpr, roc_auc, _, _, _, _)) in enumerate(curves_data[ds_name].items()):
        ax.plot(fpr, tpr, lw=2, color=loss_colors[i], label=f"{loss_label.split('[')[1][:-1]} ({roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title(f"{short_ds}: ROC-кривая")
    ax.set_xlabel("FPR (1 - Specificity)")
    ax.set_ylabel("TPR (Recall)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    # --- 2. Precision-Recall кривая ---
    ax = axes[row, 1]
    for i, (loss_label, (_, _, _, prec_c, rec_c, pr_auc, base)) in enumerate(curves_data[ds_name].items()):
        ax.plot(rec_c, prec_c, lw=2, color=loss_colors[i], label=f"{loss_label.split('[')[1][:-1]} ({pr_auc:.3f})")
    ax.axhline(base, color="k", linestyle=":", alpha=0.6, label=f"Baseline ({base:.2f})")
    ax.set_title(f"{short_ds}: PR-кривая")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)

    # --- 3. Сдвиг порога вероятности w_0 ---
    ax = axes[row, 2]
    ths, precs, recs, f1s, best_th, best_f1 = thresh_results[ds_name]
    ax.plot(ths, precs, lw=1.8, color="#1f77b4", label="Precision")
    ax.plot(ths, recs, lw=1.8, color="#2ca02c", label="Recall")
    ax.plot(ths, f1s, lw=2.2, color="#d62728", label="F1-score")
    ax.axvline(0.50, color="k", linestyle=":", label="Порог 0.50")
    ax.axvline(best_th, color="#d62728", linestyle="--", label=f"Опт. ({best_th:.2f}, F1={best_f1:.2f})")
    ax.set_title(f"{short_ds}: Сдвиг порога")
    ax.set_xlabel("Порог вероятности")
    ax.set_ylabel("Метрика")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)

    # --- 4. Скорость сходимости (SGD vs Momentum vs NAG) ---
    ax = axes[row, 3]
    for i, (opt_name, hist) in enumerate(opt_results[ds_name].items()):
        ax.plot(hist["epoch"], hist["pr_auc"], marker="o", markersize=2.5, lw=1.8, color=opt_colors[i], label=opt_name)
    ax.set_title(f"{short_ds}: Сходимость PR-AUC")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("PR-AUC на тесте")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    # --- 5. Отбор признаков: L1 vs L2 ---
    ax = axes[row, 4]
    for i, (pen_label, hist) in enumerate(reg_results[ds_name].items()):
        w_abs = np.sort(np.abs(hist["final_w"]))[::-1]
        zero_pct = np.mean(np.abs(hist["final_w"]) < 1e-2) * 100
        ax.plot(
            range(1, len(w_abs) + 1), w_abs,
            marker="s", markersize=2.5, lw=1.8, color=reg_colors[i],
            label=f"{pen_label} (0: {zero_pct:.0f}%)"
        )
    ax.set_title(f"{short_ds}: Веса |w_j| (L1 vs L2)")
    ax.set_xlabel("Признаки (по важности)")
    ax.set_ylabel("|w_j|")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
