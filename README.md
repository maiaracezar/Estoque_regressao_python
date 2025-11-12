# Regressão para Otimização de Estoque (Python)  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME/blob/main/notebooks/quickstart.ipynb)

> Substitua `YOUR_GITHUB_USERNAME/YOUR_REPO_NAME` no badge acima após subir para o GitHub.

Este projeto demonstra um fluxo completo de **previsão de demanda com regressão** e **otimização de estoque** (EOQ e Ponto de Ressuprimento). Inclui dados sintéticos, scripts de treino/avaliação/otimização, testes e CI via GitHub Actions.

## Sumário
- [Como funciona](#como-funciona)
- [Estrutura de Pastas](#estrutura-de-pastas)
- [Como rodar](#como-rodar)
- [Executar no Colab](#executar-no-colab)
- [Parâmetros de Otimização](#parâmetros-de-otimização)
- [Roadmap](#roadmap)
- [English](#english)

## Como funciona
1. **Dados** em `data/sample_sales.csv` (vendas diárias por SKU + preço/promo).
2. **Treino**: regressão Ridge por SKU (`src/train_model.py`).
3. **Avaliação**: métricas por SKU (`src/evaluate.py`).
4. **Otimização**: calcula **EOQ**, **Estoque de Segurança** e **ROP** (`src/optimize_inventory.py`).

### Fórmulas
- EOQ: \( Q^* = \sqrt{\frac{2 D K}{h}} \)
- Estoque de Segurança: \( SS = z \cdot \sigma_L \), com \( \sigma_L = \sigma_d \sqrt{L} \)
- ROP: \( ROP = d \cdot L + SS \)

## Estrutura de Pastas
```
estoque_regressao_python/
├── data/
│   └── sample_sales.csv
├── models/
├── notebooks/
│   └── quickstart.ipynb
├── src/
│   ├── train_model.py
│   ├── evaluate.py
│   ├── optimize_inventory.py
│   └── utils.py
├── tests/
│   └── test_utils.py
├── .github/workflows/python-ci.yml
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

## Como rodar
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

python src/train_model.py --data data/sample_sales.csv --models_dir models
python src/evaluate.py --data data/sample_sales.csv --models_dir models --out data/eval_metrics.csv
python src/optimize_inventory.py --data data/sample_sales.csv --models_dir models --out data/inventory_plan.csv --ordering_cost 120 --holding_rate 0.25 --lead_time_days 7 --service_level 0.95
```

## Executar no Colab
- Clique no badge no topo (após trocar o link).
- O notebook `notebooks/quickstart.ipynb` carrega `data/sample_sales.csv` do repositório, treina e roda a otimização end-to-end.

## Parâmetros de Otimização
- `--ordering_cost` (**K**): custo fixo por pedido (R$).
- `--holding_rate`: taxa anual de posse (0-1), multiplica o preço médio do SKU para estimar **h**.
- `--lead_time_days` (**L**): dias.
- `--service_level`: nível de serviço (0-1), convertido para *z-score*.

## Roadmap
- [ ] Incluir sazonalidade mensal explícita por SKU
- [ ] Suporte a múltiplos CDs/lojas
- [ ] Substituir Ridge por *stacking* (XGBoost/LightGBM)
- [ ] Restrições de capital para otimizar política de pedidos por portfólio

---

## English

# Inventory Optimization with Regression (Python)  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME/blob/main/notebooks/quickstart.ipynb)

This repository shows an end‑to‑end **demand forecasting** (Ridge regression) and **inventory optimization** pipeline (EOQ & Reorder Point). It ships with synthetic data, training/evaluation/optimization scripts, basic tests, and GitHub Actions CI.

### Quick Start
```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

python src/train_model.py --data data/sample_sales.csv --models_dir models
python src/evaluate.py --data data/sample_sales.csv --models_dir models --out data/eval_metrics.csv
python src/optimize_inventory.py --data data/sample_sales.csv --models_dir models --out data/inventory_plan.csv --ordering_cost 120 --holding_rate 0.25 --lead_time_days 7 --service_level 0.95
```

### Colab
Open `notebooks/quickstart.ipynb` via the badge (update the link once pushed to GitHub).

### Formulas
EOQ: \( Q^* = \sqrt{\frac{2 D K}{h}} \) · Safety Stock: \( SS = z \cdot \sigma_L \) · ROP: \( ROP = d L + SS \)
