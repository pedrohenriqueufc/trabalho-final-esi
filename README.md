# PMS: Predição de Mudança de Software (projeto Flask)

Trabalho final de Engenharia de Sistemas Inteligentes (CK0444, UFC).

**Tarefa:** prever se um arquivo de código-fonte será **modificado** no próximo trimestre, a partir de métricas de mudança extraídas do histórico Git do projeto [pallets/flask](https://github.com/pallets/flask).

> **Atenção ao significado do rótulo:** `label = 1` quer dizer "o arquivo **será alterado**" no período seguinte. **Não** significa "o arquivo tem defeito". É Predição de Mudança, não de Defeitos.

**Grupo:** Fernando Cleyber(564872) e Pedro Henrique(581125)

> O racional do recorte dos dados, as escolhas de modelagem, os resultados completos e as limitações estão em **[DECISOES.md](DECISOES.md)**.

## Estrutura

```
.
├── extract_dataset.py   # Módulo 1: pipeline de dados
├── aed.py               # análise exploratória do dataset
├── train_models.py      # Módulo 2: pipeline de modelos
├── service/             # Módulo 3: serviço (API)
│   ├── app.py           #   endpoints FastAPI e validação de entrada
│   ├── predictor.py     #   carrega o modelo e calcula as previsões
│   └── demo_api.py      #   roteiro de demonstração
├── data/
│   └── dataset.csv      # dataset final
├── models/              # saídas do treino: model.joblib, metadata.json, métricas e gráficos
├── DECISOES.md          # racional, resultados e limitações
├── requirements.txt
└── README.md
```

## Como rodar

Testado com Python 3.14. Na raiz do projeto:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 1. Pipeline de dados (opcional: o `data/dataset.csv` já está no repositório)
```bash
git clone https://github.com/pallets/flask.git
python extract_dataset.py --repo ./flask
```
Gera `data/events.csv` (bruto, não versionado) e `data/dataset.csv`, e imprime um relatório com o tamanho e o balanceamento das classes.

### 2. Análise exploratória
```bash
python aed.py
```

### 3. Pipeline de modelos
```bash
python train_models.py --data data/dataset.csv
```
Compara 9 configurações com validação cruzada temporal, avalia o campeão uma vez no teste e salva `models/model.joblib`.

### 4. Serviço (API)
```bash
python -m uvicorn service.app:app
```
Documentação interativa em http://127.0.0.1:8000/docs

| Endpoint | Método | Função |
|---|---|---|
| `/predict` | POST | probabilidade de mudança de um arquivo |
| `/predict/batch` | POST | o mesmo, para vários arquivos |
| `/health` | GET | estado do serviço e do modelo |
| `/model-info` | GET | campeão, features, limiar e métricas de teste |

Exemplo:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "total_changes_history": 120, "complexity": 85, "nloc": 410, "n_changes": 6,
  "lines_added": 90, "lines_deleted": 40, "n_authors": 3, "changes_last_30d": 1,
  "days_since_last_change": 12, "file_age_days": 2500
}'
```

### 5. Demonstração
Com a API rodando, em outro terminal (ambiente ativo):
```bash
python service/demo_api.py
```
A demonstração ilustra o funcionamento do serviço; **não é uma avaliação do modelo**, porque o binário foi retreinado com todos os dados. A avaliação está no conjunto de teste, descrita em `DECISOES.md`.

## Resumo

- **Dados:** 4.098 linhas (arquivo × mês) de 30 arquivos `.py` do código-fonte do Flask, com features dos 6 meses anteriores e rótulo dos 3 meses seguintes.
- **Modelo:** Gradient Boosting, escolhido por validação cruzada temporal. Split treino/teste sempre **temporal**, para evitar vazamento.
- **Resultado:** há sinal real, porém modesto. O modelo supera o piso e a regra simples de recência em AUC-PR e F1 no teste, mas não em todas as métricas. Detalhes e limitações em [DECISOES.md](DECISOES.md).
- O binário foi gerado com scikit-learn 1.9.1; versões muito diferentes podem não carregá-lo.
