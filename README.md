# Analytics with Machine Learning

Practical, notebook-first examples of applying machine learning to analytical tasks. The repository follows complete workflows: loading and validating data, feature engineering, modeling, interpretation, and exporting artifacts for an application or a scheduled pipeline.

The notebooks are available in **English and Polish**. Both language versions use the same code, variable names, datasets, and cell order; only the explanations, comments, chart labels, messages, and prompts are translated.

## Notebooks

| # | Workflow | English | Polish | Topics |
|---|---|---|---|---|
| 1 | Online Retail customer analysis | [Open notebook](notebooks/en/01_online_retail_ml_analysis.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/analytics-with-machine-learning/blob/main/notebooks/en/01_online_retail_ml_analysis.ipynb) | [Otwórz notebook](notebooks/pl/01_online_retail_ml_analysis.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/analytics-with-machine-learning/blob/main/notebooks/pl/01_online_retail_ml_analysis.ipynb) | Polars, data quality, RFM features, K-Means, DBSCAN, PCA, anomaly heuristics |
| 2 | NASA Asteroids ML pipeline | [Open notebook](notebooks/en/02_nasa_asteroids_ml_pipeline.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/analytics-with-machine-learning/blob/main/notebooks/en/02_nasa_asteroids_ml_pipeline.ipynb) | [Otwórz notebook](notebooks/pl/02_nasa_asteroids_ml_pipeline.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/analytics-with-machine-learning/blob/main/notebooks/pl/02_nasa_asteroids_ml_pipeline.ipynb) | missing data, SimpleImputer, KNNImputer, scaling, anomaly detection, classification |
| 3 | Product text and consumer complaints | [Open notebook](notebooks/en/03_consumer_complaints_nlp.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/analytics-with-machine-learning/blob/main/notebooks/en/03_consumer_complaints_nlp.ipynb) | [Otwórz notebook](notebooks/pl/03_consumer_complaints_nlp.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mzarnecki/analytics-with-machine-learning/blob/main/notebooks/pl/03_consumer_complaints_nlp.ipynb) | TF-IDF, NMF, embeddings, semantic search, clustering, BERTopic, LLM summaries |

## Google Colab

Every notebook has an **Open in Colab** button. In Colab its first cell clones the repository, downloads the datasets from Kaggle (`kagglehub`) and installs missing libraries, so *Runtime → Run all* is enough.

## Quick start

Clone the repository, create a virtual environment, and install the dependencies:

```bash
git clone https://github.com/mzarnecki/analytics-with-machine-learning.git
cd analytics-with-machine-learning

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start JupyterLab from the directory for your preferred language. This is important because the notebooks use paths relative to that directory.

```bash
# Run one of these commands from the repository root:
cd notebooks/en  # English
# cd notebooks/pl  # Polish

jupyter lab
```

Run the notebooks in numeric order. Generated artifacts are written to the repository-level `outputs/` directory.

## Data

Datasets are not included in the repository. Create a `data/` directory inside the selected language directory and add the files below.

| Notebook | Expected file | Source |
|---|---|---|
| Online Retail | `data/online_retail_II.csv` | [Online Retail II (UCI) on Kaggle](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) |
| NASA Asteroids | `data/nasa.csv` | [NASA Asteroids Classification](https://data.nasa.gov/Asteroids/NASA-Asteroids-Classification/gh4g-9sfh) |
| Consumer Complaints | `data/consumer_complaints.csv` | [Consumer Complaints on Kaggle](https://www.kaggle.com/datasets/dushyantv/consumer_complaints) |

Notebook 1 converts the Online Retail CSV file to `data/online_retail.parquet`. Notebook 3 can reuse that Parquet file for its product-text examples.

Expected layout for the English version:

```text
notebooks/en/
├── 01_online_retail_ml_analysis.ipynb
├── 02_nasa_asteroids_ml_pipeline.ipynb
├── 03_consumer_complaints_nlp.ipynb
└── data/
    ├── online_retail_II.csv
    ├── nasa.csv
    └── consumer_complaints.csv
```

## Additional components

### Streamlit proof of concept

After generating the notebook artifacts, start the analytical application from the repository root:

```bash
streamlit run streamlit-poc/app.py
```

If an artifact is unavailable, the corresponding application tab uses clearly marked demonstration data. See [the Streamlit PoC documentation](streamlit-poc/README.md) for expected files and path overrides.

### Airflow pipeline

The example DAG is located at:

```text
airflow-analytical-ml-pipeline/airflow/dags/analytical_ml_pipeline.py
```

It demonstrates how the analytical steps can be organized as a scheduled workflow after the notebook-based exploration is complete.

## Repository structure

```text
.
├── notebooks/
│   ├── en/                     # English notebooks
│   └── pl/                     # Polish notebooks
├── streamlit-poc/              # Interactive analytical application
├── airflow-analytical-ml-pipeline/
│   └── airflow/dags/           # Example Airflow DAG
├── outputs/                    # Generated artifacts (not committed)
└── requirements.txt
```

## License

This project is available under the terms of the [MIT License](LICENSE).
