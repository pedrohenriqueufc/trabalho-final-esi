"""Pipeline de Dados (PMS): extrai metricas de mudanca de um repositorio Git.

Etapas:
  1. Percorre o historico com PyDriller e grava um evento por (commit, arquivo)
     em events.csv (etapa lenta; so roda uma vez, depois use --reuse-events).
  2. Resolve renomeacoes (ex.: flask/ -> src/flask/).
  3. Gera "snapshots" temporais. Em cada data T:
       - janela de observacao: [T - obs_months, T)  -> features
       - janela de rotulo:     [T, T + label_months) -> label (arquivo mudou?)
     So entram arquivos que existem em T (evita rotular arquivos deletados).
  4. Salva dataset.csv com a coluna `snapshot` (usada no split temporal)
     e imprime um relatorio com as metas de tamanho do dataset.

Uso:
  git clone https://github.com/pallets/flask.git
  python extract_dataset.py --repo ./flask                  # rodada completa
  python extract_dataset.py --repo ./flask --reuse-events   # so refaz os snapshots

Teste rapido (alguns minutos), antes da rodada completa:
  python extract_dataset.py --repo ./flask --since 2025-01-01 \
      --obs-months 3 --label-months 1 --step-months 1 --out-dir data_teste
"""
import argparse
from datetime import datetime
from pathlib import Path, PurePosixPath

import pandas as pd

# Qualquer parte do caminho nesta lista exclui o arquivo (inclui flask/testsuite
# das versoes antigas, que ficava dentro do pacote).
EXCLUDED_PARTS = {"tests", "test", "testsuite", "docs", "examples", "artwork", "scripts"}
EXCLUDED_FILES = {"setup.py", "conftest.py"}


def is_candidate(path):
    """Arquivos .py de codigo-fonte (fora de testes, docs, exemplos e scripts)."""
    if not path or not path.endswith(".py"):
        return False
    p = PurePosixPath(path)
    return not (set(p.parts) & EXCLUDED_PARTS) and p.name not in EXCLUDED_FILES


def extract_events(repo_path, since=None):
    # Import aqui dentro para a logica dos snapshots poder ser testada sem PyDriller.
    from pydriller import Repository
    from pydriller.domain.commit import ModificationType

    kwargs = {"only_no_merge": True}
    if since is not None:
        kwargs["since"] = since
    events = []
    repo = Repository(repo_path, **kwargs)
    for i, commit in enumerate(repo.traverse_commits(), 1):
        if i % 250 == 0:
            print(f"  {i} commits processados...", flush=True)
        for mf in commit.modified_files:
            deleted = mf.change_type == ModificationType.DELETE
            path = mf.old_path if deleted else mf.new_path
            if not is_candidate(path):
                continue
            complexity, nloc = None, None
            if not deleted:
                try:
                    complexity, nloc = mf.complexity, mf.nloc
                except Exception:
                    pass
            events.append(
                {
                    "hash": commit.hash,
                    "date": commit.committer_date.isoformat(),
                    "author": commit.author.email,
                    "path": path,
                    "old_path": mf.old_path,
                    "change_type": mf.change_type.name,
                    "added": mf.added_lines,
                    "deleted": mf.deleted_lines,
                    "complexity": complexity,
                    "nloc": nloc,
                }
            )
    return pd.DataFrame(events)


def canonicalize(ev):
    """Mapeia nomes antigos de arquivos renomeados para o nome mais recente.

    Limitacao: se um nome antigo for reutilizado depois por outro arquivo,
    os dois serao tratados como o mesmo (caso raro; documentar no DECISOES.md).
    """
    ev = ev.copy()
    ev["date"] = pd.to_datetime(ev["date"], utc=True)
    ev = ev.sort_values("date").reset_index(drop=True)
    canon = {}
    for r in ev[ev["change_type"] == "RENAME"].itertuples():
        for k, v in list(canon.items()):
            if v == r.old_path:
                canon[k] = r.path
        canon[r.old_path] = r.path
    ev["file"] = ev["path"].map(lambda p: canon.get(p, p))
    return ev


def build_snapshot(ev, T, obs_months, label_months):
    obs_start = T - pd.DateOffset(months=obs_months)
    label_end = T + pd.DateOffset(months=label_months)

    before = ev[ev["date"] < T]
    if before.empty:
        return pd.DataFrame()
    last_event = before.groupby("file").tail(1)
    alive = last_event.loc[last_event["change_type"] != "DELETE", "file"]
    if alive.empty:
        return pd.DataFrame()

    obs = before[before["date"] >= obs_start]
    recent = obs[obs["date"] >= T - pd.Timedelta(days=30)]
    label_window = ev[(ev["date"] >= T) & (ev["date"] < label_end)]
    changed = set(label_window["file"])

    base = pd.DataFrame({"file": alive.values})

    hist = before.groupby("file").agg(
        first_date=("date", "min"),
        last_date=("date", "max"),
        total_changes_history=("hash", "nunique"),
    )
    last_metrics = (
        before.dropna(subset=["complexity"])
        .groupby("file")
        .tail(1)
        .set_index("file")[["complexity", "nloc"]]
    )
    obs_agg = obs.groupby("file").agg(
        n_changes=("hash", "nunique"),
        lines_added=("added", "sum"),
        lines_deleted=("deleted", "sum"),
        n_authors=("author", "nunique"),
    )
    recent_agg = recent.groupby("file").agg(changes_last_30d=("hash", "nunique"))

    df = (
        base.merge(hist, left_on="file", right_index=True, how="left")
        .merge(last_metrics, left_on="file", right_index=True, how="left")
        .merge(obs_agg, left_on="file", right_index=True, how="left")
        .merge(recent_agg, left_on="file", right_index=True, how="left")
    )
    for col in ["n_changes", "lines_added", "lines_deleted", "n_authors",
                "changes_last_30d", "complexity", "nloc"]:
        df[col] = df[col].fillna(0)

    df["lines_churn"] = df["lines_added"] + df["lines_deleted"]
    df["days_since_last_change"] = (T - df["last_date"]).dt.days
    df["file_age_days"] = (T - df["first_date"]).dt.days
    df["snapshot"] = T.date().isoformat()
    df["label"] = df["file"].isin(changed).astype(int)
    return df.drop(columns=["first_date", "last_date"])


def build_dataset(ev, obs_months, label_months, step_months):
    first, last = ev["date"].min(), ev["date"].max()
    T = first + pd.DateOffset(months=obs_months)
    parts = []
    while T + pd.DateOffset(months=label_months) <= last:
        snap = build_snapshot(ev, T, obs_months, label_months)
        if not snap.empty:
            parts.append(snap)
            print(f"  snapshot {T.date()}: {len(snap)} arquivos, "
                  f"{snap['label'].mean():.1%} com mudanca")
        T = T + pd.DateOffset(months=step_months)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def report(ds, label_months):
    """Relatorio final: confere as metas de tamanho com um split temporal."""
    n = len(ds)
    snaps = sorted(ds["snapshot"].unique())
    print("\n" + "=" * 60)
    print("RELATORIO DO DATASET")
    print("=" * 60)
    print(f"Linhas totais:        {n}")
    print(f"Arquivos distintos:   {ds['file'].nunique()}")
    print(f"Snapshots:            {len(snaps)} ({snaps[0]} a {snaps[-1]})")
    print(f"Classe positiva:      {ds['label'].mean():.1%}")

    # Split temporal: ultimos 20% dos snapshots = teste; folga = label_months.
    n_test = max(1, round(0.2 * len(snaps)))
    test_snaps = snaps[-n_test:]
    test_start = pd.Timestamp(test_snaps[0])
    cutoff = test_start - pd.DateOffset(months=label_months)
    train = ds[pd.to_datetime(ds["snapshot"]) <= cutoff]
    test = ds[ds["snapshot"].isin(test_snaps)]
    print(f"\nSplit temporal sugerido (teste = ultimos {n_test} snapshots, "
          f"folga de {label_months} meses):")
    for name, part in (("treino", train), ("teste", test)):
        pos = int(part["label"].sum())
        print(f"  {name:7s} {len(part):5d} linhas | positivos: {pos} | "
              f"negativos: {len(part) - pos}")

    min_test = int(min(test["label"].sum(), len(test) - test["label"].sum())) if len(test) else 0
    min_train = int(min(train["label"].sum(), len(train) - train["label"].sum())) if len(train) else 0
    print("\nMetas:")
    print(f"  [{'OK' if n >= 1500 else 'ABAIXO'}] >= 1500 linhas totais")
    print(f"  [{'OK' if min_train >= 100 else 'ABAIXO'}] >= 100 exemplos de cada classe no treino")
    print(f"  [{'OK' if min_test >= 30 else 'ABAIXO'}] >= 30 exemplos da classe minoritaria no teste")
    rate = ds["label"].mean()
    print(f"  [{'OK' if 0.15 <= rate <= 0.85 else 'ATENCAO'}] classe positiva entre 15% e 85%")
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="caminho local do repositorio clonado")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--obs-months", type=int, default=6)
    ap.add_argument("--label-months", type=int, default=3)
    ap.add_argument("--step-months", type=int, default=1)
    ap.add_argument("--since", default=None,
                    help="AAAA-MM-DD: so le commits a partir dessa data (usar so no teste rapido)")
    ap.add_argument("--reuse-events", action="store_true",
                    help="reaproveita events.csv e so refaz os snapshots")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    events_path = out / "events.csv"

    if args.reuse_events and events_path.exists():
        print("Lendo events.csv existente...")
        events = pd.read_csv(events_path)
    else:
        since = datetime.strptime(args.since, "%Y-%m-%d") if args.since else None
        print("Extraindo eventos do historico (pode demorar)...")
        events = extract_events(args.repo, since)
        events.to_csv(events_path, index=False)
        print(f"{len(events)} eventos salvos em {events_path}")

    if events.empty:
        print("Nenhum evento encontrado. Confira o caminho do --repo e os filtros.")
        return

    ev = canonicalize(events)
    print("Gerando snapshots...")
    dataset = build_dataset(ev, args.obs_months, args.label_months, args.step_months)
    if dataset.empty:
        print("Nenhum snapshot gerado: o historico lido e curto demais para as janelas "
              "escolhidas. No teste rapido, use janelas menores (veja o topo do arquivo).")
        return
    dataset.to_csv(out / "dataset.csv", index=False)
    print(f"\nSalvo em {out / 'dataset.csv'}")
    report(dataset, args.label_months)


if __name__ == "__main__":
    main()
