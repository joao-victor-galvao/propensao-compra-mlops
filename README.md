# Purchase propensity: end-to-end MLOps

[![CI](https://github.com/joao-victor-galvao/propensao-compra-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/joao-victor-galvao/propensao-compra-mlops/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-Hugging%20Face%20Spaces-FFD21E?logo=huggingface)](https://huggingface.co/spaces/HF_USER/purchase-propensity)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Poetry](https://img.shields.io/badge/deps-poetry-60A5FA)
![DVC](https://img.shields.io/badge/data-DVC-945DD6)
![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2)

> 🇧🇷 [Versão em português](#-em-português) no fim da página.

Predicts how likely an e-commerce session is to end in a purchase, from browsing behaviour alone. The
project covers the whole model lifecycle: versioned data, tracked training, governed model promotion and
serving through an API, all reproducible with a few commands.

Online stores convert a small fraction of their visits. Spotting purchase intent early lets the business
spend incentives (coupons, free shipping, live support) where they change the outcome, instead of giving
them to everyone.

**Model in production:** HistGradientBoosting, with **ROC-AUC 0.93** and **PR-AUC 0.74** on the test set
(a random classifier scores 0.16).

**[▶ Try the live demo](https://huggingface.co/spaces/HF_USER/purchase-propensity)**: fill in a session and get the purchase probability from the same
champion model the API serves.

## Highlights

- **Reproducible on any machine.** Dependencies locked in `poetry.lock`, data and pipeline in DVC, a single
  seed and Docker. The same commit gives the same metrics on Windows and Linux.
- **End-to-end lineage.** Every MLflow run stores parameters, metrics, plots and the model, plus the git
  commit and the hash of the data that produced it.
- **Governed promotion.** The selection rule (test PR-AUC) is versioned in `params.yaml`. The winner gets a
  new Model Registry version with a description, tags and the `champion` alias.
- **Ready to serve.** FastAPI with input validation and a healthcheck, in a multi-stage, non-root image built
  from the same Dockerfile as training, plus a public Gradio demo.
- **Continuous quality.** Lint, strict typing, automated tests and an image build on every pull request.

---

## Contents

- [Dataset](#dataset)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [DVC pipeline](#dvc-pipeline)
- [MLflow and Model Registry](#mlflow-and-model-registry)
- [Results](#results)
- [Inference API](#inference-api)
- [Live demo](#live-demo)
- [Quality and CI](#quality-and-ci)
- [Repository layout](#repository-layout)
- [Engineering decisions](#engineering-decisions)
- [Context](#context)

## Dataset

[Online Shoppers Purchasing Intention](https://www.kaggle.com/datasets/henrysue/online-shoppers-intention)
(UCI ML Repository #468): **12,330 sessions** from one online store, each from a different user, over one year.

- **Target:** `Revenue`, whether the session ended in a purchase (**15.6% positives**, imbalanced classes)
- **10 numeric:** pages and time per page type (administrative, informational, product), `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`
- **7 categorical/boolean:** `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, `Weekend`

After dropping 125 duplicates, 12,205 sessions remain, split 80/20 with stratification (9,764 train / 2,441 test).

## Architecture

```mermaid
flowchart LR
    K[(Kaggle)] -->|scripts/download_data| R[data/raw<br/>.csv.dvc]
    R <-->|dvc push/pull| D[(DagsHub<br/>S3 remote)]

    subgraph DVC["dvc repro (pipeline container)"]
        P[preprocess<br/>validate + clean + split] --> T[train<br/>3 models + CV]
        T --> E[evaluate<br/>test metrics + plots]
        E --> G[register<br/>best PR-AUC]
    end

    R --> P
    T -->|params, metrics,<br/>models| M[(MLflow Tracking)]
    E -->|test metrics,<br/>plots| M
    G -->|version + champion alias| MR[(MLflow<br/>Model Registry)]
    G --> C[models/champion]
    C --> A[FastAPI<br/>/predict]
    C --> HF[Gradio demo<br/>Hugging Face Spaces]
```

## Getting started

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with Docker Compose 2.24 or later
- To run outside Docker: Python 3.12 and [Poetry](https://python-poetry.org/docs/#installation) 2.x
- To pull the versioned data: a DagsHub token (*Your Settings → Tokens → Default Access Token*)

### 1. Clone and configure

```bash
git clone https://github.com/joao-victor-galvao/propensao-compra-mlops.git
cd propensao-compra-mlops
cp .env.example .env   # fill in DAGSHUB_USER and DAGSHUB_TOKEN (PowerShell: Copy-Item .env.example .env)
```

### 2. Install dependencies (from the lock)

```bash
poetry install                     # production + dev
poetry install --only main         # production only
```

### 3. Pull the versioned data

```bash
poetry run dvc remote modify --local origin access_key_id <DAGSHUB_TOKEN>
poetry run dvc remote modify --local origin secret_access_key <DAGSHUB_TOKEN>
poetry run dvc pull
```

> Without DagsHub: `scripts/download_data.sh` (or `.ps1` on Windows) downloads the original CSV with the
> Kaggle CLI (`pip install kaggle` and credentials in `~/.kaggle`). The file is identical, so DVC recognises it
> by its hash.

### 4a. Run everything with Docker (recommended)

```bash
docker compose up -d mlflow                                                          # MLflow at http://localhost:5000
docker compose run --rm pipeline dvc repro -f -s preprocess train evaluate register   # train and register
docker compose up -d --build api                                                     # API at http://localhost:8000/docs
```

> **Why force (`-f`) on the first run?** After `dvc pull`, DVC already has the results recorded in `dvc.lock`
> and would report everything as up to date without running anything. The MLflow server, however, starts
> empty. Forcing the four stages (`-s` leaves out the versioned raw file) recreates the runs and the Model
> Registry. After that, `docker compose run --rm pipeline` runs only what changed.

The `pipeline` container mounts the repository at `/app`, so `dvc.lock`, `reports/` and `models/` are updated
in your working copy.

### 4b. Run locally with Poetry

```bash
docker compose up -d mlflow           # or drop MLFLOW_TRACKING_URI from .env to use sqlite:///mlflow.db
poetry run dvc repro -f -s preprocess train evaluate register
poetry run uvicorn purchase_propensity.api.main:app --reload
```

### Useful commands

| Goal | Command |
|---|---|
| Show the pipeline graph | `poetry run dvc dag` |
| See what changed | `poetry run dvc status` |
| Compare metrics with the last commit | `poetry run dvc metrics diff` |
| Run an experiment with a different parameter | `poetry run dvc exp run -S train.models.random_forest.max_depth=8` |
| Push data and model to the remote | `poetry run dvc push` |
| Tests, lint and types | `poetry run pytest`, `poetry run ruff check .`, `poetry run mypy src` |

## DVC pipeline

Defined in [`dvc.yaml`](dvc.yaml) and parameterised by [`params.yaml`](params.yaml). Each stage declares its
**data, code and parameter** dependencies, so changing a Random Forest hyperparameter only re-runs
`train → evaluate → register`.

| Stage | Input | Output | What it does |
|---|---|---|---|
| `preprocess` | `data/raw/*.csv`, `params.data` | `data/processed/{train,test}.parquet` | validates the schema (fails fast), drops duplicates, casts booleans, stratified split |
| `train` | `train.parquet`, `params.train` | `reports/train_runs.json` | trains each candidate with 5-fold CV and creates one MLflow run per model |
| `evaluate` | `test.parquet`, runs | `reports/metrics.json`, `reports/plots/` | scores the test set and logs metrics and plots to the same run |
| `register` | `metrics.json`, `params.registry` | `models/champion/`, `reports/champion.json` | picks the best PR-AUC, registers a version, sets the `champion` alias and exports it |

## MLflow and Model Registry

- **Experiment** `purchase-propensity`: one run per candidate model, with:
  - **params:** model, seed, folds and hyperparameters
  - **metrics:** `cv_*` (cross-validation mean) and `test_*` (test set)
  - **artifacts:** the model (MLflow format + `skops`, with *signature* and *input example*) and plots under `evaluation/`
  - **lineage tags:** `data_version` (MD5 of the dataset in DVC), git commit and model type
- **Model Registry:** `purchase-propensity-model`. Every `register` run gives the winner a new version and
  moves the **`champion`** alias to it. Aliases replace *stages*, which are deprecated in MLflow 3. The version
  carries the tags `model_type`, `selection_metric` and `selection_score`.
- The model loads from `models:/purchase-propensity-model@champion` or, offline, from `models/champion/`
  (tracked by DVC).

## Results

Test set (2,441 sessions never seen in training), threshold 0.5:

| Model | ROC-AUC | **PR-AUC** | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.910 | 0.663 | 0.620 | 0.508 | 0.796 | 0.848 |
| Random Forest | 0.929 | 0.722 | 0.661 | 0.554 | 0.819 | 0.868 |
| **HistGradientBoosting** 🏆 | **0.929** | **0.740** | **0.667** | **0.588** | 0.772 | **0.880** |

- **Why PR-AUC?** With 15.6% purchases, a model that always says "no purchase" is 84% accurate. PR-AUC
  measures how well the minority class is ranked. A random classifier scores 0.156; the champion reaches 0.740.
- Cross-validation and test ROC-AUC and PR-AUC differ by less than 0.02 for every model: no sign of overfitting.
- Metrics are **identical** on Windows (local Poetry) and Linux (container), thanks to the single seed and the lock.
- Plots in [`reports/plots/`](reports/plots/) and in each run's *Artifacts* tab (`evaluation/` folder).

![Model comparison](reports/plots/comparison_metrics.png)

| Precision-Recall curves | Champion confusion matrix |
|---|---|
| ![PR curves](reports/plots/comparison_pr_curves.png) | ![Confusion matrix](reports/plots/hist_gradient_boosting/confusion_matrix.png) |

At the 0.5 threshold the champion catches **77% of the sessions that buy** (295 of 382) and wrongly flags 10%
of those that don't (207 of 2,059).

## Inference API

FastAPI serving the `champion` model. Interactive docs at `/docs`.

| Method | Route | Description |
|---|---|---|
| GET | `/health` | status and version of the loaded model |
| POST | `/predict` | purchase propensity of one session |
| POST | `/predict/batch` | up to 1,000 sessions per call |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "Administrative": 3, "Administrative_Duration": 80.5, "Informational": 0,
  "Informational_Duration": 0.0, "ProductRelated": 42, "ProductRelated_Duration": 1650.3,
  "BounceRates": 0.004, "ExitRates": 0.018, "PageValues": 25.7, "SpecialDay": 0.0,
  "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2,
  "VisitorType": "Returning_Visitor", "Weekend": false
}'
# {"purchase_probability":0.820458,"will_purchase":true,"threshold":0.5}
```

Inputs are validated by Pydantic (ranges and categories); invalid values return `422`. The decision threshold
is set by `DECISION_THRESHOLD`.

## Live demo

**[huggingface.co/spaces/HF_USER/purchase-propensity](https://huggingface.co/spaces/HF_USER/purchase-propensity)**

A Gradio app ([`space/app.py`](space/app.py)) on the free CPU tier of Hugging Face Spaces. It wraps the same
`PurchasePredictor` and Pydantic schema as the API, so the demo and the service cannot drift apart. It opens
with two example sessions (a high-intent returning visitor and a quick bounce) and also exposes a `/predict`
endpoint through `gradio_client`.

To publish or update it (needs `HF_USER` and a write `HF_TOKEN` in `.env`, and the model in `models/champion`):

```bash
poetry run python scripts/deploy_hf_space.py
```

The script uploads only what inference needs: the app, its pinned `requirements.txt`, the
`purchase_propensity` package and the exported model. To run it locally:
`pip install gradio` and then `PYTHONPATH=src python space/app.py`.

## Quality and CI

GitHub Actions ([`ci.yml`](.github/workflows/ci.yml)) runs on every PR and push to `main`:

1. `poetry check --lock` + clean install from the lock
2. `ruff check` and `ruff format --check`
3. `mypy --strict`
4. `pytest` with coverage: data, features, models, plots, MLflow (isolated SQLite), Registry and API
5. `dvc dag` (validates `dvc.yaml`)
6. Docker image build

Locally, [`pre-commit`](.pre-commit-config.yaml) enforces the same rules: `poetry run pre-commit install`.

## Repository layout

```
├── src/purchase_propensity/
│   ├── config.py               # Settings (.env) and Params (params.yaml) validated with Pydantic
│   ├── io.py                   # JSON exchanged between stages
│   ├── data/                   # schema, validation, read/write, cleaning and split
│   ├── features/               # ColumnTransformer (scaling + one-hot)
│   ├── models/                 # model factory, trainer, metrics, plots, tracking, registry
│   ├── pipelines/              # entrypoint of each DVC stage
│   └── api/                    # FastAPI: schemas, predictor and routes
├── space/                      # Gradio demo for Hugging Face Spaces
├── tests/                      # pytest
├── data/raw/                   # dataset (tracked by DVC)
├── data/processed/             # splits (DVC output)
├── models/champion/            # exported champion model (DVC output)
├── reports/                    # metrics, runs, champion and plots
├── scripts/                    # Kaggle download and Hugging Face Spaces deploy
├── dvc.yaml / dvc.lock / params.yaml
├── Dockerfile / docker-compose.yml / .dockerignore
├── pyproject.toml / poetry.lock
└── .env.example / .gitignore / .pre-commit-config.yaml
```

## Engineering decisions

- **Preprocessing inside the Scikit-Learn `Pipeline`:** the same object is trained, logged and served. No
  training/serving skew and no test-set leakage into the scaler.
- **Code organised by responsibility:** one module per step (data, features, models, pipelines, API), with
  short, typed, documented functions. Ruff and strict mypy block regressions in CI.
- **Classes where there is state, pure functions where there isn't:** `ModelTrainer`, `ChampionRegistry` and
  `PurchasePredictor` hold configuration and resources; cleaning, splitting, metrics and champion selection are
  pure functions, tested in isolation.
- **`class_weight="balanced"`** in all three models instead of oversampling: simple, no synthetic data and no
  leakage risk inside cross-validation.
- **Selection by test PR-AUC, recorded as a parameter:** the promotion rule is versioned in `params.yaml`,
  not hard-coded.
- **`skops` instead of pickle:** MLflow 3 serialises sklearn models with `skops`, which only loads audited
  types. The trees' internal types are allowed explicitly in `SKOPS_TRUSTED_TYPES`.
- **Multi-stage Docker:** Poetry and the build cache stay in the `builder` stage. The final image holds only
  the venv, runs as a non-root user and has a healthcheck. The same Dockerfile builds the pipeline and API
  containers.
- **Demo on Gradio, not on the API image:** Docker Spaces need a paid Hugging Face plan, while Gradio Spaces
  run for free. The demo reuses the API's predictor, so it shows the real champion without a second codebase.
- **Secrets:** only in `.env` and `.dvc/config.local`, both ignored by Git and Docker.
- **Fixed LF line endings** (`.gitattributes` and JSON writing): DVC hashes match on Windows and Linux.

## Context

Built for the Phase 2 Tech Challenge of the Postgraduate program in Machine Learning Engineering (FIAP).

---

## 🇧🇷 Em português

<details>
<summary>Clique para ler a versão completa em português</summary>

### Propensão de compra: MLOps de ponta a ponta

Previsão da probabilidade de uma sessão de e-commerce terminar em compra, a partir do comportamento de
navegação. O projeto cobre o ciclo completo: dados versionados, treino rastreado, promoção governada do modelo
e serviço por API, tudo reproduzível com poucos comandos.

Lojas virtuais convertem uma fração pequena das visitas. Identificar cedo as sessões com intenção de compra
permite concentrar incentivos (cupom, frete, atendimento) onde eles mudam o resultado, em vez de
distribuí-los a todos.

**Modelo em produção:** HistGradientBoosting, com ROC-AUC de 0,93 e PR-AUC de 0,74 no conjunto de teste
(a linha de base aleatória é 0,16).

**[▶ Teste a demo](https://huggingface.co/spaces/HF_USER/purchase-propensity)**: preencha uma sessão e veja a probabilidade de compra calculada pelo mesmo
modelo campeão que a API serve.

### Destaques

- **Reproduzível em qualquer máquina.** Dependências travadas no `poetry.lock`, dados e pipeline no DVC, semente
  única e execução em Docker. O mesmo commit produz as mesmas métricas no Windows e no Linux.
- **Rastreabilidade de ponta a ponta.** Cada run do MLflow guarda parâmetros, métricas, gráficos e modelo, além
  do commit do código e do hash dos dados que a originaram.
- **Promoção governada.** O critério de escolha (PR-AUC no teste) é versionado no `params.yaml`. O vencedor ganha
  uma nova versão no Model Registry, com descrição, tags e o alias `champion`.
- **Pronto para servir.** API FastAPI com validação de entrada e healthcheck, numa imagem multi-stage e
  não-root gerada pelo mesmo Dockerfile do treino, e uma demo pública em Gradio.
- **Qualidade contínua.** Lint, tipagem estrita, testes automatizados e build da imagem a cada pull request.

### Dataset

[Online Shoppers Purchasing Intention](https://www.kaggle.com/datasets/henrysue/online-shoppers-intention)
(UCI ML Repository #468): **12.330 sessões** de um e-commerce, cada uma de um usuário diferente, ao longo de um ano.

- **Alvo:** `Revenue`, ou seja, se a sessão terminou em compra (**15,6% positivos**, classes desbalanceadas)
- **10 numéricas:** páginas e tempo por tipo (administrativa, informativa, produto), `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`
- **7 categóricas/booleanas:** `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, `Weekend`

Após remover 125 duplicatas, restam 12.205 sessões, divididas em 80/20 de forma estratificada (9.764 treino / 2.441 teste).

### Arquitetura

O diagrama está na [versão em inglês](#architecture).

### Como rodar

#### Pré-requisitos

- [Docker](https://docs.docker.com/get-docker/) com Docker Compose 2.24 ou superior
- Para rodar fora do Docker: Python 3.12 e [Poetry](https://python-poetry.org/docs/#installation) 2.x
- Para baixar os dados versionados: token do DagsHub (*Your Settings → Tokens → Default Access Token*)

#### 1. Clonar e configurar

```bash
git clone https://github.com/joao-victor-galvao/propensao-compra-mlops.git
cd propensao-compra-mlops
cp .env.example .env   # preencha DAGSHUB_USER e DAGSHUB_TOKEN (no PowerShell: Copy-Item .env.example .env)
```

#### 2. Instalar as dependências (do zero, a partir do lock)

```bash
poetry install                     # produção + dev
poetry install --only main         # só produção
```

#### 3. Baixar os dados versionados

```bash
poetry run dvc remote modify --local origin access_key_id <DAGSHUB_TOKEN>
poetry run dvc remote modify --local origin secret_access_key <DAGSHUB_TOKEN>
poetry run dvc pull
```

> Alternativa sem DagsHub: `scripts/download_data.sh` (ou `.ps1` no Windows) baixa o CSV original pelo
> Kaggle CLI (`pip install kaggle` e credenciais em `~/.kaggle`). O arquivo é idêntico, então o DVC o reconhece
> pelo hash.

#### 4a. Rodar tudo com Docker (recomendado)

```bash
docker compose up -d mlflow                                                       # MLflow em http://localhost:5000
docker compose run --rm pipeline dvc repro -f -s preprocess train evaluate register   # treina e registra
docker compose up -d --build api                                                  # API em http://localhost:8000/docs
```

> **Por que forçar (`-f`) na primeira execução?** Depois do `dvc pull`, o DVC já tem os resultados do
> `dvc.lock` e diria que está tudo em dia, sem executar nada. O servidor MLflow, porém, começa vazio. Forçar os
> quatro estágios (`-s` deixa de fora o arquivo bruto versionado) recria as runs e o Model Registry. Nas
> execuções seguintes basta `docker compose run --rm pipeline`, que roda só o que mudou.

O container `pipeline` monta o repositório em `/app`, então `dvc.lock`, `reports/` e `models/` são atualizados
no seu diretório.

#### 4b. Rodar localmente com Poetry

```bash
docker compose up -d mlflow           # ou remova MLFLOW_TRACKING_URI do .env para usar sqlite:///mlflow.db
poetry run dvc repro -f -s preprocess train evaluate register
poetry run uvicorn purchase_propensity.api.main:app --reload
```

#### Comandos úteis

| Objetivo | Comando |
|---|---|
| Ver o grafo do pipeline | `poetry run dvc dag` |
| Ver o que mudou | `poetry run dvc status` |
| Comparar métricas com o último commit | `poetry run dvc metrics diff` |
| Rodar um experimento alterando um parâmetro | `poetry run dvc exp run -S train.models.random_forest.max_depth=8` |
| Enviar dados e modelo ao remote | `poetry run dvc push` |
| Testes, lint e tipos | `poetry run pytest`, `poetry run ruff check .`, `poetry run mypy src` |

### Pipeline DVC

Definido em [`dvc.yaml`](dvc.yaml) e parametrizado por [`params.yaml`](params.yaml). Cada estágio declara
dependências de **dados, código e parâmetros**, então mudar um hiperparâmetro do Random Forest reexecuta só
`train → evaluate → register`.

| Estágio | Entrada | Saída | O que faz |
|---|---|---|---|
| `preprocess` | `data/raw/*.csv`, `params.data` | `data/processed/{train,test}.parquet` | valida o schema (falha cedo), remove duplicatas, converte booleanos, split estratificado |
| `train` | `train.parquet`, `params.train` | `reports/train_runs.json` | treina cada candidato com CV de 5 folds e cria uma run no MLflow por modelo |
| `evaluate` | `test.parquet`, runs | `reports/metrics.json`, `reports/plots/` | mede no teste e loga métricas e gráficos na mesma run |
| `register` | `metrics.json`, `params.registry` | `models/champion/`, `reports/champion.json` | escolhe o melhor por PR-AUC, registra versão, aplica alias `champion` e exporta |

### MLflow e Model Registry

- **Experimento** `purchase-propensity`: uma run por modelo candidato, contendo:
  - **params:** modelo, seed, folds e hiperparâmetros
  - **métricas:** `cv_*` (média da validação cruzada) e `test_*` (conjunto de teste)
  - **artefatos:** modelo (formato MLflow + `skops`, com *signature* e *input example*) e gráficos em `evaluation/`
  - **tags de linhagem:** `data_version` (MD5 do dataset no DVC), commit git e tipo de modelo
- **Model Registry:** `purchase-propensity-model`. A cada execução do `register`, o vencedor ganha uma nova versão
  e o alias **`champion`** passa a apontar para ela. Aliases substituem os *stages*, descontinuados
  (*deprecated*) no MLflow 3. A versão recebe as tags `model_type`, `selection_metric` e `selection_score`.
- O modelo é carregável por `models:/purchase-propensity-model@champion` ou, offline, por `models/champion/`
  (rastreado pelo DVC).

### Resultados

Conjunto de teste (2.441 sessões, nunca vistas no treino), limiar 0,5:

| Modelo | ROC-AUC | **PR-AUC** | F1 | Precisão | Recall | Acurácia |
|---|---|---|---|---|---|---|
| Regressão Logística | 0,910 | 0,663 | 0,620 | 0,508 | 0,796 | 0,848 |
| Random Forest | 0,929 | 0,722 | 0,661 | 0,554 | 0,819 | 0,868 |
| **HistGradientBoosting** 🏆 | **0,929** | **0,740** | **0,667** | **0,588** | 0,772 | **0,880** |

- **Por que PR-AUC?** Com 15,6% de compras, um modelo que sempre diz "não compra" acerta 84%. A PR-AUC mede a
  qualidade do ranking da classe minoritária. A linha de base de um classificador aleatório é 0,156, e o
  campeão chega a 0,740.
- ROC-AUC e PR-AUC de validação cruzada e de teste diferem menos de 0,02 em todos os modelos: sem sinal de overfitting.
- As métricas são **idênticas** entre Windows (Poetry local) e Linux (container), graças à seed única e ao lock.
- Gráficos em [`reports/plots/`](reports/plots/) e na aba *Artifacts* de cada run (pasta `evaluation/`).

![Comparação dos modelos](reports/plots/comparison_metrics.png)

| Curvas Precision-Recall | Matriz de confusão do campeão |
|---|---|
| ![Curvas PR](reports/plots/comparison_pr_curves.png) | ![Matriz de confusão](reports/plots/hist_gradient_boosting/confusion_matrix.png) |

Com o limiar de 0,5, o campeão identifica **77% das sessões que compram** (295 de 382) e erra em 10% das que
não compram (207 de 2.059).

### API de inferência

FastAPI servindo o modelo `champion`. A documentação interativa fica em `/docs`.

| Método | Rota | Descrição |
|---|---|---|
| GET | `/health` | status e versão do modelo carregado |
| POST | `/predict` | propensão de compra de uma sessão |
| POST | `/predict/batch` | até 1.000 sessões por chamada |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "Administrative": 3, "Administrative_Duration": 80.5, "Informational": 0,
  "Informational_Duration": 0.0, "ProductRelated": 42, "ProductRelated_Duration": 1650.3,
  "BounceRates": 0.004, "ExitRates": 0.018, "PageValues": 25.7, "SpecialDay": 0.0,
  "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2,
  "VisitorType": "Returning_Visitor", "Weekend": false
}'
# {"purchase_probability":0.820458,"will_purchase":true,"threshold":0.5}
```

As entradas são validadas pelo Pydantic (faixas e categorias); valores inválidos retornam `422`. O limiar de
decisão é configurável por `DECISION_THRESHOLD`.

### Demo

**[huggingface.co/spaces/HF_USER/purchase-propensity](https://huggingface.co/spaces/HF_USER/purchase-propensity)**

App Gradio ([`space/app.py`](space/app.py)) no plano gratuito (CPU) do Hugging Face Spaces. Usa o mesmo
`PurchasePredictor` e o mesmo schema Pydantic da API, então demo e serviço não divergem. Para publicar ou
atualizar (com `HF_USER` e `HF_TOKEN` de escrita no `.env` e o modelo em `models/champion`):
`poetry run python scripts/deploy_hf_space.py`.

### Qualidade e CI

O GitHub Actions ([`ci.yml`](.github/workflows/ci.yml)) roda em todo PR e push na `main`:

1. `poetry check --lock` + instalação limpa a partir do lock
2. `ruff check` e `ruff format --check`
3. `mypy --strict`
4. `pytest` com cobertura: dados, features, modelos, gráficos, MLflow (SQLite isolado), Registry e API
5. `dvc dag` (valida o `dvc.yaml`)
6. Build da imagem Docker

Localmente, o [`pre-commit`](.pre-commit-config.yaml) aplica as mesmas regras: `poetry run pre-commit install`.

### Estrutura do repositório

```
├── src/purchase_propensity/
│   ├── config.py               # Settings (.env) e Params (params.yaml) validados com Pydantic
│   ├── io.py                   # JSON trocado entre estágios
│   ├── data/                   # schema, validação, leitura/escrita, limpeza e split
│   ├── features/               # ColumnTransformer (escala + one-hot)
│   ├── models/                 # fábrica de modelos, trainer, métricas, gráficos, tracking, registry
│   ├── pipelines/              # entrypoints de cada estágio do DVC
│   └── api/                    # FastAPI: schemas, predictor e rotas
├── space/                      # demo Gradio para o Hugging Face Spaces
├── tests/                      # pytest
├── data/raw/                   # dataset (rastreado pelo DVC)
├── data/processed/             # splits (saída do DVC)
├── models/champion/            # modelo campeão exportado (saída do DVC)
├── reports/                    # métricas, runs, campeão e gráficos
├── scripts/                    # download do Kaggle e deploy no HF Spaces
├── dvc.yaml / dvc.lock / params.yaml
├── Dockerfile / docker-compose.yml / .dockerignore
├── pyproject.toml / poetry.lock
└── .env.example / .gitignore / .pre-commit-config.yaml
```

### Decisões de engenharia

- **Pré-processamento dentro do `Pipeline` do Scikit-Learn:** o mesmo objeto é treinado, logado e servido. Sem
  divergência entre treino e inferência e sem vazamento do teste para o scaler.
- **Código organizado por responsabilidade:** um módulo por etapa (dados, features, modelos, pipelines, API), com
  funções curtas, tipadas e documentadas. Ruff e mypy em modo estrito barram regressões no CI.
- **POO onde há estado, funções puras onde não há:** `ModelTrainer`, `ChampionRegistry` e `PurchasePredictor`
  encapsulam configuração e recursos; limpeza, split, métricas e seleção do campeão são funções puras e
  testáveis isoladamente.
- **`class_weight="balanced"`** nos três modelos em vez de oversampling: simples, sem dado sintético e sem risco
  de vazamento na validação cruzada.
- **Seleção por PR-AUC no teste, registrada como parâmetro:** o critério de promoção é versionado no
  `params.yaml`, não está hard-coded.
- **`skops` em vez de pickle:** o MLflow 3 serializa modelos sklearn com `skops`, que só carrega tipos auditados.
  Os tipos internos das árvores são liberados explicitamente em `SKOPS_TRUSTED_TYPES`.
- **Docker multi-stage:** Poetry e o cache de build ficam no estágio `builder`. A imagem final tem só o venv,
  roda como usuário não-root e tem healthcheck. O mesmo Dockerfile gera o container do pipeline e o da API.
- **Demo em Gradio, não na imagem da API:** Spaces com Docker exigem plano pago no Hugging Face; com
  Gradio rodam de graça. A demo reaproveita o predictor da API e mostra o campeão real sem um segundo código.
- **Segredos:** só no `.env` e no `.dvc/config.local`, ambos ignorados pelo Git e pelo Docker.
- **Finais de linha LF fixos** (`.gitattributes` e escrita de JSON): os hashes do DVC são os mesmos no Windows e
  no Linux.

### Contexto

Projeto desenvolvido no Tech Challenge da Fase 2 da Pós Tech em Machine Learning Engineering (FIAP).

</details>
