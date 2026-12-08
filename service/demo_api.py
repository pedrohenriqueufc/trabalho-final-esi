"""Demonstracao do servico PMS.

1) Em um terminal, na raiz do projeto:   uvicorn service.app:app
2) Em OUTRO terminal, na raiz do projeto: python service/demo_api.py

Pega arquivos reais do periodo mais recente do dataset, consulta a API e compara
a previsao com o que de fato aconteceu (coluna label). Tambem mostra a validacao
de entradas invalidas. Usa so a biblioteca padrao + pandas.
"""
import argparse
import json
import urllib.error
import urllib.request

import pandas as pd

FEATURES = [
    "total_changes_history", "complexity", "nloc", "n_changes", "lines_added",
    "lines_deleted", "n_authors", "changes_last_30d", "lines_churn",
    "days_since_last_change", "file_age_days",
]


def call(method, url, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--n", type=int, default=6, help="quantos arquivos consultar")
    args = ap.parse_args()

    print("=== 1) Saude do servico ===")
    status, body = call("GET", f"{args.url}/health")
    print(status, body)
    if status != 200:
        raise SystemExit("Servico indisponivel. Ele esta rodando? (uvicorn service.app:app)")

    status, info = call("GET", f"{args.url}/model-info")
    print(f"\nModelo campeao: {info['champion']} | limiar: {info['threshold']}")

    print("\n=== 2) Previsoes para arquivos reais do periodo mais recente ===")
    df = pd.read_csv(args.data, parse_dates=["snapshot"])
    last = df[df["snapshot"] >= df["snapshot"].max() - pd.DateOffset(months=6)]
    sample = last.sample(n=min(args.n, len(last)), random_state=7)
    hits = 0
    for _, row in sample.iterrows():
        payload = {f: (int(row[f]) if f in ("total_changes_history", "days_since_last_change", "file_age_days")
                       else float(row[f])) for f in FEATURES}
        status, out = call("POST", f"{args.url}/predict", payload)
        ok = out["will_change"] == bool(row["label"])
        hits += ok
        print(f"{row['file']:28s} snapshot {row['snapshot'].date()} | "
              f"p(mudanca)={out['probability_change']:.2f} -> previsto {int(out['will_change'])} | "
              f"real {int(row['label'])} {'OK' if ok else 'ERRO'}")
    print(f"Acertos nesta amostra: {hits}/{len(sample)} (amostra pequena, so ilustrativa)")

    print("\n=== 3) Previsao em lote ===")
    batch = {"files": [{f: (int(r[f]) if f in ("total_changes_history", "days_since_last_change", "file_age_days")
                            else float(r[f])) for f in FEATURES} for _, r in sample.iterrows()]}
    status, out = call("POST", f"{args.url}/predict/batch", batch)
    print(status, [p["probability_change"] for p in out["predictions"]])

    print("\n=== 4) Entrada invalida (nloc negativo, campo faltando) ===")
    bad = {f: 1 for f in FEATURES if f != "complexity"}
    bad["nloc"] = -5
    status, out = call("POST", f"{args.url}/predict", bad)
    print(status, "-> rejeitada pela validacao" if status == 422 else out)


if __name__ == "__main__":
    main()
