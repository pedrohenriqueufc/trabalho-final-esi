# Decisões do projeto: Predição de Mudança de Software (PMS)

Documento de apoio à arguição: registra o racional do recorte dos dados e das escolhas de modelagem.

## Tarefa
Prever se um arquivo de código será **alterado** no período seguinte (classificação binária), a partir de métricas de mudança extraídas do histórico Git.

**Significado do rótulo:** `label = 1` quer dizer "o arquivo foi modificado em algum commit da janela seguinte". **Não** indica defeito. É Predição de Mudança, não de Defeitos.

## Repositório
- **pallets/flask** (GitHub), código Python. O repositório tem **5.566 commits** (`git rev-list --count HEAD`, incluindo merges; os commits de merge são ignorados na extração).
- Por que este repositório:
  - histórico suficiente para estudar a evolução dos arquivos (de 2010 a 2026, com atividade contínua);
  - código predominantemente Python (linguagem única, o que simplifica a limpeza);
  - estrutura relativamente simples;
  - projeto conhecido, o que facilita a contextualização na apresentação;
  - histórico Git público, acessível por clone;
  - licença BSD.
- Alternativas previstas, mas não utilizadas: Werkzeug, Jinja e Click (mesma organização, `pallets`) estavam previstos como reforço caso o dataset do Flask ficasse abaixo das metas de tamanho. As metas foram atingidas com o Flask sozinho, então não foram necessários.

## Recorte dos dados
- Análise delimitada ao **código-fonte**: somente arquivos `.py`. Excluídos testes, documentação, exemplos, scripts auxiliares e arquivos de configuração (`tests/`, `test/`, `testsuite/`, `docs/`, `examples/`, `artwork/`, `scripts/`, `setup.py`, `conftest.py`). Esses arquivos mudam por motivos diferentes dos do código de produção e adicionariam ruído ao que o modelo tenta prever. Um experimento incluindo testes fica como trabalho futuro.
- Commits de merge ignorados (`only_no_merge=True`), para não contar a mesma mudança duas vezes.
- Renomeações resolvidas (ex.: `flask/` virou `src/flask/`), para que o histórico do arquivo não seja quebrado em dois.
- Limitação conhecida: se um nome antigo for reutilizado por outro arquivo, os dois são tratados como um só.

## Janelas de tempo
- Observação: 6 meses (features). Rótulo: 3 meses seguintes. Passo entre snapshots: 1 mês.
- Vários snapshots dão mais exemplos e permitem split temporal. Como os snapshots se sobrepõem, o split deixa uma folga de 3 meses entre treino e teste.
- Só entram arquivos que existem na data T do snapshot (arquivos já deletados não são rotulados).

## Features (11)
`total_changes_history`, `complexity` (ciclomática, último valor conhecido), `nloc`, `n_changes`, `lines_added`, `lines_deleted`, `n_authors`, `changes_last_30d`, `lines_churn`, `days_since_last_change`, `file_age_days`.

`file` (identificador) e `snapshot` (chave do split) **não** são usadas como features.

## Rótulo
1 se o arquivo foi modificado em algum commit na janela de rótulo (3 meses seguintes), 0 caso contrário.

## Prevenção de vazamento
- As features usam só commits anteriores à data T; o rótulo usa só commits a partir de T.
- Split treino/teste **por snapshot** (treino nos mais antigos, teste nos mais recentes), nunca aleatório, com folga de 3 meses entre os dois. Um split por arquivo mediria generalização para arquivos nunca vistos, que não é o objetivo (e com 30 arquivos não seria viável).
- A validação cruzada também é temporal (janela expansiva por snapshot, com a mesma folga).

## Tamanho do dataset
- **4.098 linhas**, **30 arquivos distintos**, **190 snapshots** (2010-10-06 a 2026-07-06), 14 colunas.
- Classe positiva: **46,2%** (1.893 positivos e 2.205 negativos).
- Treino: 3.178 linhas (snapshots até 2023-03-06), 49,2% de positivos. Teste: 874 linhas (a partir de 2023-06-06), 34,9% de positivos.
- Limitação: o Flask é pequeno, então o volume é modesto; as linhas do mesmo arquivo em snapshots vizinhos são correlacionadas, e a quantidade efetiva de informação é menor que 4.098.

## Análise exploratória (resumo)
- Sem valores ausentes, sem registros duplicados e sem duplicatas de (arquivo, snapshot).
- Correlações (Pearson) com o rótulo, todas fracas: `n_authors` 0,26; `total_changes_history` 0,23; `n_changes` 0,22; `nloc` 0,19; `changes_last_30d` 0,17; `complexity` 0,17; `lines_added` 0,16; `lines_churn` 0,15; `lines_deleted` 0,12; `file_age_days` −0,08; `days_since_last_change` −0,22.
- **Outliers (IQR) não foram removidos.** Em `changes_last_30d`, os 889 "outliers" são um artefato do método (a variável tem quase só zeros, então Q1 = Q3 = 0). Nas demais variáveis, os valores extremos são cauda pesada real (arquivos grandes, rajadas de commits), não erro de dado. Árvores toleram isso; na Regressão Logística usamos `log1p` + padronização.
- `lines_churn = lines_added + lines_deleted` é redundante; fica fora da Regressão Logística.
- Há **deriva temporal**: 49% de positivos no treino contra 35% no teste.

## Modelagem
- **Candidatos:** Regressão Logística (C = 0,1; 1; 10), Random Forest (200 árvores/prof. 5; 300/prof. 10; 300/sem limite) e Gradient Boosting (lr 0,05/prof. 3; lr 0,1/prof. 3; lr 0,05/sem limite). `class_weight` balanceado em todos.
- **Baselines:** (1) classe majoritária; (2) regra simples só com `days_since_last_change`.
- **Métricas:** AUC-PR, AUC-ROC, F1, MCC e acurácia (esta só como referência, por ser enganosa com a mudança de proporção entre treino e teste). F1 e MCC usam limiar 0,5. A **seleção do campeão** é feita pelo AUC-PR médio na validação cruzada temporal, que não depende de limiar.
- **Uso do teste:** o conjunto de teste é avaliado uma única vez, só para o campeão e os baselines, e não participa da escolha do modelo. Os resultados de teste foram consultados uma vez antes de qualquer ajuste; não houve ajuste posterior guiado por eles.

## Resultados

### Validação cruzada temporal (5 folds, no treino)

| Modelo | AUC-PR | AUC-ROC | F1 | MCC |
|---|---|---|---|---|
| Baseline: classe majoritária | 0,492 | 0,500 | 0,115 | 0,000 |
| Baseline: só `days_since_last_change` | 0,608 | 0,618 | 0,546 | 0,160 |
| LogReg C=0,1 | 0,677 | 0,662 | 0,616 | 0,226 |
| LogReg C=1 | 0,672 | 0,658 | 0,614 | 0,220 |
| LogReg C=10 | 0,671 | 0,657 | 0,613 | 0,220 |
| RandomForest 200 / prof. 5 | 0,698 | 0,708 | 0,604 | 0,262 |
| RandomForest 300 / prof. 10 | 0,696 | 0,704 | 0,611 | 0,268 |
| RandomForest 300 / sem limite | 0,696 | 0,705 | 0,619 | 0,274 |
| **GradBoosting lr 0,05 / prof. 3 (campeão)** | **0,705** | 0,713 | 0,599 | 0,269 |
| GradBoosting lr 0,1 / prof. 3 | 0,686 | 0,700 | 0,602 | 0,253 |
| GradBoosting lr 0,05 / sem limite | 0,673 | 0,695 | 0,626 | 0,279 |

As diferenças entre os melhores modelos (Gradient Boosting e Random Forest) são pequenas; a escolha do campeão é quase um empate.

### Teste (período mais recente, nunca visto)

| Modelo | AUC-PR | AUC-ROC | F1 | MCC | Acurácia |
|---|---|---|---|---|---|
| Gradient Boosting (campeão) | 0,526 | 0,661 | 0,551 | 0,196 | 0,470 |
| Baseline: só `days_since_last_change` | 0,490 | 0,700 | 0,478 | 0,213 | 0,648 |
| Baseline: classe majoritária | 0,349 | 0,500 | 0,000 | 0,000 | 0,651 |

### Leitura dos resultados
- O campeão supera o piso (classe majoritária) com folga e ganha do baseline simples em AUC-PR e F1, mas **perde em AUC-ROC e MCC**. Conclusão: há sinal real, porém modesto, e o modelo não supera com clareza uma regra simples de recência.
- A acurácia do campeão no teste (0,47) fica abaixo da do baseline majoritário (0,65): com `class_weight` balanceado e limiar 0,5, o modelo prevê "vai mudar" mais do que deveria num período em que só 35% dos arquivos mudam (efeito da deriva temporal).
- **Importância das features** (permutação, teste): `total_changes_history` (0,151) e `nloc` (0,046) dominam; `lines_churn` (0,009) e `complexity` (0,006) contribuem pouco; as demais ficam em zero ou negativas (ex.: `file_age_days` −0,018), sinal de ruído nesse período. `total_changes_history` e `file_age_days` só crescem com o tempo, então podem ser proxy de época; com apenas 30 arquivos, `nloc` e `complexity` podem funcionar como identificadores do arquivo. São hipóteses, não verificadas.

## Binário e serviço
- O modelo campeão foi **retreinado com todos os dados** (treino + teste) e salvo em `models/model.joblib` (Pipeline do scikit-learn, entrada: DataFrame com as 11 features). As métricas de teste acima são do campeão treinado só com o treino.
- Por isso, a demonstração da API (que consulta arquivos do período recente) **não é uma avaliação** do modelo: o modelo servido já viu esses dados. A avaliação é a do conjunto de teste.
- API FastAPI com `POST /predict`, `POST /predict/batch`, `GET /health` e `GET /model-info`; entrada validada com Pydantic (valores negativos ou campos ausentes retornam 422). Limiar de decisão: 0,5.

## Limitações e trabalhos futuros
- Apenas 30 arquivos e deriva temporal entre treino e teste.
- Correlações fracas com o rótulo; o modelo não supera com clareza a regra simples de recência.
- Possíveis proxies de tempo e de identidade do arquivo (`total_changes_history`, `file_age_days`, `nloc`, `complexity`).
- 458 registros (11,2%) têm complexity = 0, e nenhum tem nloc = 0. Isso indica que são arquivos reais sem funções (por exemplo, módulos só com imports ou constantes), e não valores preenchidos por falta de medição.
- Trabalhos futuros: mais repositórios (Werkzeug, Jinja, Click), validação do efeito de remover as features monotônicas, escolha do limiar por validação cruzada, inclusão de testes no recorte.
