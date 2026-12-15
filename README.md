# Tweets Sentiment Pipeline

An end-to-end pipeline for tweet sentiment classification (**negative / neutral / positive**): loading and labeling raw tweet files, cleaning and deduplicating text, NLP preprocessing, TF-IDF vectorization, and training three classifiers (Logistic Regression, Random Forest, XGBoost).

- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [Pipeline overview](#pipeline-overview)
- [Step by step](#step-by-step)
- [NLP details](#nlp-details)
- [Models and results](#models-and-results)
- [Running the steps](#running-the-steps)
- [Data and labels](#data-and-labels)

---

## Quick start

```bash
source setup.sh        # creates .venv, activates it, installs requirements.txt and the package
```

`setup.sh` must be run with `source` so the virtual environment stays active in your shell.

**One-time system and data setup**

| What | Why | Command |
|---|---|---|
| OpenMP (macOS, for XGBoost) | `xgboost` needs `libomp` | `brew install libomp` |
| NLTK data | tokenizer, stopwords, lemmatizer | `python -m nltk.downloader punkt_tab stopwords wordnet omw-1.4` |

Downloaded NLTK data is stored in `~/nltk_data`.

---

## Project structure

```
Tweets/
├── data/                        # raw class files (processedNegative/Neutral/Positive.csv)
├── enrich_data/                 # enrichment training + validation files (no header)
├── setup.sh                     # venv + install script
├── requirements.txt
├── pyproject.toml
└── pipeline/
    ├── config.py                # file paths and regex patterns
    ├── load/
    │   └── load_dataset.py      # read a CSV into a DataFrame (extra args go to pd.read_csv)
    ├── prepare/
    │   ├── prepare_datasets.py  # class files → labeled DataFrames
    │   └── prepare_enrich.py    # enrich train/validation → cleaned, labeled DataFrames
    ├── concat/
    │   └── concat_dataset.py    # concat_dataset() and concat_enrich()
    ├── clean/
    │   ├── clean_dataset.py     # URLs, non-ASCII, punctuation, lowercase, spaces
    │   └── check_cleaning.py    # counts how many tweets each cleaning rule changes
    ├── dedupe/
    │   └── remove_empty_duplicates.py
    ├── eda/
    │   └── eda.py               # dataset summary and duplicates per label
    ├── split/
    │   └── train_test_split.py  # shuffled, stratified 80/20 split
    ├── nlp/
    │   ├── nlp_process.py       # tokenize → stopwords → rejoin → stem
    │   ├── tokenizer.py         # NLTK word_tokenize → 'tokens' column
    │   ├── stop_words_remover.py# NLTK stopwords minus negations
    │   ├── stemming.py          # Porter stemmer
    │   ├── lemmatizer.py        # WordNet lemmatizer
    │   └── misspellings.py      # spelling correction (pyspellchecker)
    ├── vectorize/
    │   └── vectorization.py     # TF-IDF fit on train, transform test
    └── ml/
        ├── logistic_regression.py
        ├── random_forest.py
        └── xgboost_model.py
```

---

## Pipeline overview

```mermaid
flowchart LR
    A[data/*.csv<br/>3 class files] --> B[prepare_datasets]
    C[enrich_data/*.csv<br/>train + validation] --> D[prepare_enrich]
    B --> E[concat_dataset]
    D --> F[concat_enrich]
    E --> G[clean_dataset]
    G --> H[remove_empty_and_duplicates]
    H --> I[nlp_process]
    I --> J[split_dataset<br/>80 / 20 stratified]
    J --> K[fit_tfidf<br/>on train]
    K --> L[transform_tfidf<br/>on test]
    L --> M1[Logistic Regression]
    L --> M2[Random Forest]
    L --> M3[XGBoost]
    M1 --> R[test accuracy]
    M2 --> R
    M3 --> R
```

The class-file path (`data/`) is the main dataset. The enrichment path (`enrich_data/`) is prepared and combined separately with `concat_enrich()`.

---

## Step by step

### 1. Load and prepare

```mermaid
flowchart TD
    subgraph DATA["data/"]
      N[processedNegative.csv]
      P[processedPositive.csv]
      U[processedNeutral.csv]
    end
    N -->|target 0, label negative| PD[prepare_datasets]
    U -->|target 1, label neutral| PD
    P -->|target 2, label positive| PD
    PD --> OUT1[3 DataFrames: tweets, target, label]
```

Each class file is a single CSV row whose fields are tweets. `load_dataset` splits those fields into rows, strips them, and drops blanks.

```mermaid
flowchart TD
    E[twitter_training.csv / twitter_validation.csv<br/>id, entity, sentiment, text] --> LD[load_dataset<br/>header=None, names=...]
    LD --> F1[keep Negative / Neutral / Positive<br/>drop Irrelevant and missing text]
    F1 --> F2[clean_text]
    F2 --> F3[drop empty tweets]
    F3 --> F4[drop duplicate tweets]
    F4 --> OUT2[tweets, target, label]
```

### 2. Clean, deduplicate, explore

```mermaid
flowchart LR
    C0[raw tweets] --> C1[remove URLs]
    C1 --> C2[remove non-ASCII / emoji]
    C2 --> C3[lowercase]
    C3 --> C4[remove ASCII punctuation]
    C4 --> C5[collapse and trim spaces]
    C5 --> D1[drop empty tweets]
    D1 --> D2[drop duplicates, keep first]
    D2 --> EDA[eda.py: summary, duplicates per label]
```

`check_cleaning.py` counts how many tweets each rule would change, so you can verify the cleaning before it runs.

### 3. Split and vectorize

```mermaid
flowchart LR
    DF[cleaned + NLP tweets] --> SPLIT{train_test_split<br/>test_size=0.2<br/>shuffle=True<br/>stratify=target<br/>random_state=42}
    SPLIT -->|80%| TR[train texts]
    SPLIT -->|20%| TE[test texts]
    TR --> FIT[TfidfVectorizer.fit_transform]
    FIT --> VOC[vocabulary learned on train only]
    VOC --> TFT[TfidfVectorizer.transform]
    TE --> TFT
    TFT --> XTE[X_test]
    FIT --> XTR[X_train]
```

The vectorizer is fitted on the training split only, so no information from the test split leaks into the vocabulary or IDF weights.

---

## NLP details

```mermaid
flowchart LR
    T0[cleaned tweet] --> TK[tokenize<br/>word_tokenize]
    TK --> SW[remove stopwords<br/>keep negations]
    SW --> RJ[rejoin tokens]
    RJ --> ST[Porter stemmer]
    ST --> OUTNLP[processed tweet]
```

| Module | What it does | Library |
|---|---|---|
| `tokenizer.py` | Splits text into tokens, stored in `tokens` | NLTK `word_tokenize` |
| `stop_words_remover.py` | Removes English stopwords, **keeps negations** (`not`, `never`, `none`, `without`, ...) because they flip sentiment | NLTK stopwords, `vaderSentiment` `NEGATE` list |
| `stemming.py` | Reduces words to stems (`running` → `run`) | NLTK `PorterStemmer` |
| `lemmatizer.py` | Reduces words to dictionary forms (`dogs` → `dog`) | NLTK `WordNetLemmatizer` (WordNet) |
| `misspellings.py` | Corrects unknown alphabetic words (`unhapy` → `unhappy`) | `pyspellchecker` |
| `nlp_process.py` | Runs tokenize → stopwords → rejoin → stem | — |

Notes:
- Stemming is aggressive (`unhappy` → `unhappi`). Lemmatization is gentler but assumes nouns by default.
- The spelling corrector changes slang and unusual words, and it is slow on the full dataset (about 5 minutes). It is not part of the default `nlp_process` run.

---

## Models and results

All three models use the same features: TF-IDF fitted on the training split, after cleaning, deduplication and `nlp_process`. Each model is trained on the 80% split and evaluated on the 20% test split.

```mermaid
flowchart LR
    X[TF-IDF features] --> LR[LogisticRegression<br/>max_iter=1000]
    X --> RF[RandomForestClassifier<br/>200 trees]
    X --> XG[XGBClassifier<br/>300 trees, depth 6, lr 0.1]
    LR --> A1[accuracy]
    RF --> A2[accuracy]
    XG --> A3[accuracy]
```

| Model | Test accuracy |
|---|---|
| Logistic Regression | **0.8954** |
| Random Forest | 0.8889 |
| XGBoost | 0.8810 |

Results are on the 765-row test split (`random_state=42`).

---

## Running the steps

Run every module as a package module from the project root, for example:

```bash
python -m pipeline.prepare.prepare_datasets
python -m pipeline.clean.clean_dataset
python -m pipeline.clean.check_cleaning
python -m pipeline.dedupe.remove_empty_duplicates
python -m pipeline.eda.eda
python -m pipeline.split.train_test_split
python -m pipeline.nlp.nlp_process
python -m pipeline.vectorize.vectorization
python -m pipeline.ml.logistic_regression
python -m pipeline.ml.random_forest
python -m pipeline.ml.xgboost_model
```

Running a file directly, such as `python pipeline/eda/eda.py`, does not work, because the imports use the package path.

Functions can be used from Python too:

```python
from pipeline.concat.concat_dataset import concat_dataset
from pipeline.clean.clean_dataset import clean_dataset
from pipeline.dedupe.remove_empty_duplicates import remove_empty_and_duplicates
from pipeline.nlp.nlp_process import nlp_process
from pipeline.split.train_test_split import split_dataset

df = nlp_process(remove_empty_and_duplicates(clean_dataset(concat_dataset())))
X_train, X_test, y_train, y_test = split_dataset(df)
```

---

## Data and labels

| Label | Target | Source |
|---|---|---|
| negative | 0 | `data/processedNegative.csv`, `enrich_data` sentiment `Negative` |
| neutral | 1 | `data/processedNeutral.csv`, `enrich_data` sentiment `Neutral` |
| positive | 2 | `data/processedPositive.csv`, `enrich_data` sentiment `Positive` |

The enrichment data's `Irrelevant` rows are dropped. The files in `data/` and `enrich_data/` are never modified by the pipeline. Prepared data is kept in memory and is not written to disk.
