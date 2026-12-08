"""Pipeline de Modelos (PMS): experimentos, modelo campeao e binario.

O que este script faz:
  1. Le data/dataset.csv (gerado por extract_dataset.py).
  2. Split TEMPORAL por snapshot: teste = ultimos 20% dos snapshots; o treino
     termina `--gap-months` antes do teste (folga que evita vazamento, porque o
     rotulo de um snapshot olha ate 3 meses a frente).
  3. Validacao cruzada temporal (janela expansiva, por snapshot) DENTRO do
     treino para comparar os candidatos. O teste nao e usado para escolher nada.
  4. Escolhe o campeao pela media do CV (padrao: AUC-PR).
  5. Avalia UMA vez no teste: campeao + baselines (baselines nao sao "escolhidos").
  6. Retreina o campeao com todos os dados e salva o binario (Pipeline do
     scikit-learn, entra DataFrame com as 11 features) em models/model.joblib.

Uso:
  python train_models.py --data data/dataset.csv
Saidas (pasta models/): model.joblib, metadata.json, cv_results.csv,
  test_metrics.json e figures/*.png
"""
import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# "file" (identificador) e "snapshot" (chave do split) NAO sao features.
FEATURES = [
    "total_changes_history",
    "complexity",
    "nloc",
    "n_changes",
    "lines_added",
    "lines_deleted",
    "n_authors",
    "changes_last_30d",
    "lines_churn",
    "days_since_last_change",
    "file_age_days",
]
TARGET = "label"
METRICS = ["f1", "mcc", "roc_auc", "pr_auc", "acc"]


# ----------------------------------------------------------------- modelos
def _log_scale(cols):
    """log1p (as variaveis tem cauda pesada) + padronizacao, so nas colunas dadas."""
    return ColumnTransformer(
        [("num", Pipeline([("log", FunctionTransformer(np.log1p)),
                           ("sc", StandardScaler())]), cols)],
        remainder="drop",
    )


def make_logreg(C):
    # lines_churn = lines_added + lines_deleted (redundante): fora da regressao.
    cols = [f for f in FEATURES if f != "lines_churn"]
    return Pipeline([("pre", _log_scale(cols)),
                     ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=2000))])


def make_rf(n, depth, seed):
    return Pipeline([("clf", RandomForestClassifier(
        n_estimators=n, max_depth=depth, min_samples_leaf=5,
        class_weight="balanced_subsample", n_jobs=-1, random_state=seed))])


def make_hgb(lr, depth, seed):
    return Pipeline([("clf", HistGradientBoostingClassifier(
        learning_rate=lr, max_depth=depth, max_iter=200, min_samples_leaf=20,
        class_weight="balanced", random_state=seed))])


def candidates(seed):
    c = {}
    for C in (0.1, 1.0, 10.0):
        c[f"LogReg C={C}"] = make_logreg(C)
    for n, d in ((200, 5), (300, 10), (300, None)):
        c[f"RandomForest n={n} depth={d}"] = make_rf(n, d, seed)
    for lr, d in ((0.05, 3), (0.1, 3), (0.05, None)):
        c[f"GradBoosting lr={lr} depth={d}"] = make_hgb(lr, d, seed)
    return c


def baselines():
    return {
        "Baseline: classe majoritaria": Pipeline([("clf", DummyClassifier(strategy="prior"))]),
        "Baseline: so days_since_last_change": Pipeline([
            ("pre", _log_scale(["days_since_last_change"])),
            ("clf", LogisticRegression(class_weight="balanced"))]),
    }


# ----------------------------------------------------------------- metricas
def compute_metrics(y, proba, thr=0.5):
    y = np.asarray(y)
    pred = (proba >= thr).astype(int)
    two = len(np.unique(y)) > 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "f1": f1_score(y, pred, zero_division=0),
            "mcc": matthews_corrcoef(y, pred),
            "roc_auc": roc_auc_score(y, proba) if two else np.nan,
            "pr_auc": average_precision_score(y, proba) if two else np.nan,
            "acc": accuracy_score(y, pred),
        }


# ------------------------------------------------------------------- splits
def temporal_split(df, test_frac, gap_months):
    snaps = sorted(df["snapshot"].unique())
    n_test = max(1, round(test_frac * len(snaps)))
    test_snaps = snaps[-n_test:]
    test_start = pd.Timestamp(test_snaps[0])
    cutoff = test_start - pd.DateOffset(months=gap_months)
    train = df[df["snapshot"] <= cutoff]
    test = df[df["snapshot"].isin(test_snaps)]
    return train, test, cutoff


def temporal_folds(train, n_splits, gap_months):
    """Janela expansiva por snapshot: valida no bloco i, treina so no que veio
    antes dele (menos a folga de `gap_months`)."""
    snaps = np.array(sorted(train["snapshot"].unique()))
    blocks = np.array_split(snaps, n_splits + 1)
    for i in range(1, n_splits + 1):
        val_snaps = blocks[i]
        cutoff = pd.Timestamp(val_snaps[0]) - pd.DateOffset(months=gap_months)
        tr_idx = train.index[train["snapshot"] <= cutoff]
        va_idx = train.index[train["snapshot"].isin(val_snaps)]
        if len(tr_idx) > 50 and len(va_idx) > 0:
            yield tr_idx, va_idx


def cross_validate(models, train, n_splits, gap_months):
    X, y = train[FEATURES], train[TARGET]
    rows = []
    for name, model in models.items():
        fold_scores = []
        for tr, va in temporal_folds(train, n_splits, gap_months):
            m = clone(model).fit(X.loc[tr], y.loc[tr])
            fold_scores.append(compute_metrics(y.loc[va], m.predict_proba(X.loc[va])[:, 1]))
        fs = pd.DataFrame(fold_scores)
        row = {"model": name, "n_folds": len(fs)}
        for k in METRICS:
            row[f"{k}_mean"] = fs[k].mean()
            row[f"{k}_std"] = fs[k].std()
        rows.append(row)
        print(f"  {name:36s} pr_auc={row['pr_auc_mean']:.3f}  roc_auc={row['roc_auc_mean']:.3f}  "
              f"f1={row['f1_mean']:.3f}  mcc={row['mcc_mean']:.3f}", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- graficos
def plot_curves(results, y_test, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, proba in results.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        pr, rc, _ = precision_recall_curve(y_test, proba)
        ax[0].plot(fpr, tpr, label=name)
        ax[1].plot(rc, pr, label=name)
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set(title="Curva ROC (teste)", xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos")
    ax[1].axhline(np.mean(y_test), color="k", ls=":", lw=1)
    ax[1].set(title="Curva Precisao-Recall (teste)", xlabel="Recall", ylabel="Precisao")
    ax[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "curvas_roc_pr.png", dpi=150)
    plt.close(fig)


def plot_confusion(y_test, proba, out):
    cm = confusion_matrix(y_test, (proba >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=13)
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Previsto", ylabel="Real",
           title="Matriz de confusao (teste)")
    fig.tight_layout()
    fig.savefig(out / "matriz_confusao.png", dpi=150)
    plt.close(fig)


def plot_importance(model, X_test, y_test, out, seed):
    r = permutation_importance(model, X_test, y_test, scoring="average_precision",
                               n_repeats=20, random_state=seed, n_jobs=-1)
    imp = pd.Series(r.importances_mean, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, xerr=pd.Series(r.importances_std, index=FEATURES)[imp.index].values)
    ax.set(title="Importancia por permutacao (queda no AUC-PR, teste)", xlabel="Queda no AUC-PR")
    fig.tight_layout()
    fig.savefig(out / "importancia_features.png", dpi=150)
    plt.close(fig)
    return imp.sort_values(ascending=False)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--test-frac", type=float, default=0.2, help="fracao dos snapshots finais usada como teste")
    ap.add_argument("--gap-months", type=int, default=3, help="folga treino/teste (= janela de rotulo)")
    ap.add_argument("--cv-splits", type=int, default=5)
    ap.add_argument("--select-metric", default="pr_auc", choices=["pr_auc", "roc_auc", "f1", "mcc"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data, parse_dates=["snapshot"])
    missing = [c for c in FEATURES + [TARGET, "snapshot"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Colunas ausentes no dataset: {missing}")
    df = df.sort_values("snapshot").reset_index(drop=True)

    train, test, cutoff = temporal_split(df, args.test_frac, args.gap_months)
    print(f"Dataset: {len(df)} linhas | treino: {len(train)} (snapshots ate {cutoff.date()}) | "
          f"teste: {len(test)} (a partir de {test['snapshot'].min().date()})")
    print(f"Classe positiva: treino {train[TARGET].mean():.1%} | teste {test[TARGET].mean():.1%}\n")

    # 1) Experimentos: CV temporal no treino
    print(f"Validacao cruzada temporal ({args.cv_splits} folds) no TREINO:")
    cands = candidates(args.seed)
    cv = cross_validate({**baselines(), **cands}, train, args.cv_splits, args.gap_months)
    cv.to_csv(out / "cv_results.csv", index=False)

    # 2) Campeao: so entre os candidatos reais (baselines nao concorrem)
    key = f"{args.select_metric}_mean"
    cv_c = cv[cv["model"].isin(cands)].sort_values(key, ascending=False)
    champ_name = cv_c.iloc[0]["model"]
    print(f"\nCampeao (maior {args.select_metric} medio no CV): {champ_name} "
          f"({cv_c.iloc[0][key]:.3f})")

    # 3) Teste: uma unica vez, campeao + baselines
    Xtr, ytr, Xte, yte = train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]
    final = {champ_name: cands[champ_name], **baselines()}
    probas, test_metrics = {}, {}
    for name, model in final.items():
        m = clone(model).fit(Xtr, ytr)
        probas[name] = m.predict_proba(Xte)[:, 1]
        test_metrics[name] = compute_metrics(yte, probas[name])
        if name == champ_name:
            champ_train_only = m

    print("\nResultados no TESTE (periodo mais recente, nunca visto):")
    tm = pd.DataFrame(test_metrics).T[METRICS]
    print(tm.to_string(float_format=lambda v: f"{v:.3f}"))

    plot_curves(probas, yte, out / "figures")
    plot_confusion(yte, probas[champ_name], out / "figures")
    imp = plot_importance(champ_train_only, Xte, yte, out / "figures", args.seed)
    print("\nImportancia das features (permutacao, teste):")
    print(imp.to_string(float_format=lambda v: f"{v:.4f}"))

    # 4) Binario: campeao retreinado com TODOS os dados
    champion = clone(cands[champ_name]).fit(df[FEATURES], df[TARGET])
    joblib.dump(champion, out / "model.joblib")
    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": "Predicao de Mudanca de Software (label=1: arquivo sera alterado no proximo trimestre)",
        "champion": champ_name,
        "selection_metric": args.select_metric,
        "features": FEATURES,
        "threshold": 0.5,
        "train_rows_final": int(len(df)),
        "split": {"train_rows": int(len(train)), "test_rows": int(len(test)),
                  "train_until": str(cutoff.date()), "test_from": str(test["snapshot"].min().date()),
                  "gap_months": args.gap_months},
        "test_metrics": {k: {m: float(v) for m, v in d.items()} for k, d in test_metrics.items()},
        "note": "As metricas de teste vem do campeao treinado so com o treino; "
                "model.joblib foi retreinado com todos os dados.",
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "test_metrics.json").write_text(json.dumps(meta["test_metrics"], indent=2), encoding="utf-8")

    # 5) Checagem: recarrega o binario e preve uma linha
    loaded = joblib.load(out / "model.joblib")
    p = loaded.predict_proba(df[FEATURES].tail(1))[0, 1]
    print(f"\nBinario salvo em {out / 'model.joblib'} (checagem: p(mudanca) = {p:.3f} para uma linha de exemplo)")
    print(f"Tabelas e graficos em {out}/")


if __name__ == "__main__":
    main()
