
# ============================================================
# AED - ANALISE EXPLORATORIA DE DADOS
# Dataset: Flask
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuracoes gerais
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# ------------------------------------------------------------
# 1. CARREGAMENTO DOS DADOS
# ------------------------------------------------------------

df = pd.read_csv("data/dataset.csv")

df["snapshot"] = pd.to_datetime(df["snapshot"])

print("=" * 60)
print("DIMENSOES DO DATASET")
print("=" * 60)
print(f"Registros: {df.shape[0]}")
print(f"Colunas: {df.shape[1]}")

print("\nPRIMEIROS REGISTROS")
print(df.head())

# ------------------------------------------------------------
# 2. ESTRUTURA E TIPOS DE DADOS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("INFORMACOES DO DATASET")
print("=" * 60)

print(df.info())

print("\nTIPOS DE DADOS")
print(df.dtypes)

print("\nESTATISTICAS DESCRITIVAS")
print(df.describe().T)

# ------------------------------------------------------------
# 3. QUALIDADE DOS DADOS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("QUALIDADE DOS DADOS")
print("=" * 60)

print("\nValores ausentes:")
print(df.isnull().sum())

print("\nQuantidade de registros duplicados:")
print(df.duplicated().sum())

print("\nQuantidade de arquivos distintos:")
print(df["file"].nunique())

print("\nQuantidade de snapshots distintos:")
print(df["snapshot"].nunique())

print("\nDuplicatas de arquivo e snapshot:")
print(df.duplicated(subset=["file", "snapshot"]).sum())

print("\nRegistros com complexity = 0:")
print((df["complexity"] == 0).sum())
print("\nRegistros com nloc = 0:")
print((df["nloc"] == 0).sum())

# ------------------------------------------------------------
# 4. DISTRIBUICAO DA VARIAVEL TARGET
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DISTRIBUICAO DA LABEL")
print("=" * 60)

print(df["label"].value_counts())
print("\nProporcao percentual:")
print(df["label"].value_counts(normalize=True) * 100)

plt.figure()
sns.countplot(data=df, x="label")
plt.title("Distribuicao das classes da variavel label")
plt.xlabel("Label")
plt.ylabel("Quantidade de registros")
plt.show()

# ------------------------------------------------------------
# 5. DISTRIBUICAO DAS VARIAVEIS NUMERICAS
# ------------------------------------------------------------

colunas_numericas = df.select_dtypes(
    include=["int64", "float64"]
).columns.drop("label")

# Histogramas
df[colunas_numericas].hist(
    figsize=(16, 12),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Distribuicao das variaveis numericas")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6. ANALISE DE OUTLIERS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("ANALISE DE OUTLIERS PELO METODO IQR")
print("=" * 60)

for coluna in colunas_numericas:

    q1 = df[coluna].quantile(0.25)
    q3 = df[coluna].quantile(0.75)

    iqr = q3 - q1

    limite_inferior = q1 - 1.5 * iqr
    limite_superior = q3 + 1.5 * iqr

    outliers = df[
        (df[coluna] < limite_inferior) |
        (df[coluna] > limite_superior)
    ]

    print(f"\n{coluna}")
    print(f"Quantidade de outliers: {len(outliers)}")
    print(f"Limite inferior: {limite_inferior:.2f}")
    print(f"Limite superior: {limite_superior:.2f}")

# Boxplots
for coluna in colunas_numericas:

    plt.figure(figsize=(9, 4))

    sns.boxplot(data=df, x=coluna)

    plt.title(f"Boxplot - {coluna}")
    plt.xlabel(coluna)

    plt.show()

# ------------------------------------------------------------
# 7. MATRIZ DE CORRELACAO
# ------------------------------------------------------------

correlacao = df.select_dtypes(
    include=["int64", "float64"]
).corr()

plt.figure(figsize=(13, 9))

sns.heatmap(
    correlacao,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Matriz de correlacao das variaveis numericas")
plt.tight_layout()
plt.show()

print("\nCorrelacoes com label:")
print(correlacao["label"].sort_values(ascending=False))

# ------------------------------------------------------------
# 8. RELACAO ENTRE VARIAVEIS E LABEL
# ------------------------------------------------------------

for coluna in colunas_numericas:

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x="label",
        y=coluna
    )

    plt.title(f"{coluna} em relacao a label")
    plt.xlabel("Label")
    plt.ylabel(coluna)

    plt.show()

# ------------------------------------------------------------
# 9. ANALISE DOS ARQUIVOS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("ANALISE DOS ARQUIVOS")
print("=" * 60)

arquivos = df.groupby("file").agg(
    quantidade_registros=("label", "count"),
    proporcao_label_1=("label", "mean"),
    total_label_1=("label", "sum")
).sort_values("proporcao_label_1", ascending=False)

print(arquivos)

# Arquivos com maior proporcao de label 1
plt.figure(figsize=(12, 7))

arquivos["proporcao_label_1"].sort_values().plot(
    kind="barh"
)

plt.title("Proporcao de label 1 por arquivo")
plt.xlabel("Proporcao de label 1")
plt.ylabel("Arquivo")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 10. ANALISE TEMPORAL
# ------------------------------------------------------------

df["ano"] = df["snapshot"].dt.year

# Quantidade de registros por ano
registros_ano = df.groupby("ano").size()

plt.figure(figsize=(12, 5))

registros_ano.plot(kind="line", marker="o")

plt.title("Quantidade de registros por ano")
plt.xlabel("Ano")
plt.ylabel("Quantidade de registros")
plt.grid(True)

plt.show()

# Proporcao de label 1 por ano
label_ano = df.groupby("ano")["label"].mean()

plt.figure(figsize=(12, 5))

label_ano.plot(kind="line", marker="o")

plt.title("Proporcao de label 1 ao longo dos anos")
plt.xlabel("Ano")
plt.ylabel("Proporcao de label 1")
plt.ylim(0, 1)
plt.grid(True)

plt.show()

# ------------------------------------------------------------
# 11. EVOLUCAO DAS METRICAS AO LONGO DO TEMPO
# ------------------------------------------------------------

metricas_temporais = ["complexity", "nloc", "n_changes", "lines_churn",
                      "n_authors", "changes_last_30d",
                      "total_changes_history", "file_age_days"]

evolucao = df.groupby("snapshot")[metricas_temporais].mean()

for coluna in metricas_temporais:

    plt.figure(figsize=(12, 5))

    plt.plot(
        evolucao.index,
        evolucao[coluna]
    )

    plt.title(f"Evolucao temporal de {coluna}")
    plt.xlabel("Snapshot")
    plt.ylabel(f"Media de {coluna}")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.show()

# ------------------------------------------------------------
# 12. ANALISE DE ATIVIDADE RECENTE
# ------------------------------------------------------------

plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=df,
    x="days_since_last_change",
    y="changes_last_30d",
    hue="label",
    alpha=0.6
)

plt.title("Atividade recente dos arquivos")
plt.xlabel("Dias desde a ultima alteracao")
plt.ylabel("Alteracoes nos ultimos 30 dias")

plt.show()

# ------------------------------------------------------------
# 13. RESUMO FINAL
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("RESUMO FINAL DA AED")
print("=" * 60)

print(f"Total de registros: {len(df)}")
print(f"Total de variaveis: {df.shape[1]}")
print(f"Arquivos distintos: {df['file'].nunique()}")
print(f"Snapshots distintos: {df['snapshot'].nunique()}")

print(f"\nPeriodo analisado:")
print(f"{df['snapshot'].min()} ate {df['snapshot'].max()}")

print("\nDistribuicao da label:")
print(df["label"].value_counts(normalize=True) * 100)

print("\nCorrelacoes mais fortes com label:")
print(
    correlacao["label"]
    .drop("label")
    .abs()
    .sort_values(ascending=False)
    .head(5)
)

print("\nAED CONCLUIDA!")
