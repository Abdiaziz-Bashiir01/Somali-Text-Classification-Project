# Somali Text Classification

A reproducible baseline project for **Somali news-topic classification** using the published MasakhaNEWS benchmark.

The project currently provides a TF-IDF + Logistic Regression baseline. It is an experimental research starting point, not a claim of state-of-the-art performance.

## Dataset

This project uses the Somali (`som`) portion of [MasakhaNEWS](https://huggingface.co/datasets/masakhane/masakhanews), a published news-topic classification benchmark covering 16 African languages.

| Official split | Records |
|---|---:|
| Training | 1,021 |
| Validation | 148 |
| Test | 294 |
| **Total** | **1,463** |

The seven topic labels are business, entertainment, health, politics, religion, sports and technology.

The loader downloads the official TSV split files when you run the training script. Dataset files are not copied into this Git repository.

**Scope and licensing note:** this is a news-domain dataset; results should not be generalized to all Somali writing or other domains. The Hugging Face dataset metadata and dataset-card licensing text have shown different license designations. Review the current dataset terms and obtain clarification from the dataset maintainers before redistributing the data or using it in a commercial setting.

## Project structure

```text
.
├── notebooks/
│   └── somali_text_classification.ipynb
├── src/
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── preprocess.py
│   ├── train.py
│   └── train_masakhanews.py
├── requirements.txt
└── README.md
```

The original `src/train.py` five-example demonstration is preserved and must not be treated as research evidence. Use `src/train_masakhanews.py` for the published benchmark.

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/Abdiaziz-Bashiir01/Somali-Text-Classification-Project.git
cd Somali-Text-Classification-Project
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the MasakhaNEWS baseline

From the repository root:

```bash
python src/train_masakhanews.py
```

The first run requires an internet connection to download the dataset files. The script fits TF-IDF on the training split only, then reports validation and held-out test metrics. No performance result is claimed until the code has been run and the output has been reviewed.

## Research protocol

- Keep the official train, validation and test splits unchanged.
- Fit text vectorizers on training data only.
- Use validation results for model and hyperparameter decisions.
- Reserve the test split for final evaluation.
- Record software versions, preprocessing decisions and experiment settings.
- Report per-class precision, recall and F1, as well as overall accuracy and macro-F1; discuss dataset size, class distribution and news-domain scope.

## Dataset and paper references

Adelani, D. I., et al. (2023). *MasakhaNEWS: News Topic Classification for African languages*. Proceedings of IJCNLP-AACL 2023, 144–159. https://aclanthology.org/2023.ijcnlp-main.10/

Dataset: https://huggingface.co/datasets/masakhane/masakhanews

Original project: https://github.com/masakhane-io/masakhane-news
