# Projet NLP — Sentiment Analysis sur Avis Jumia (Français)

> **Module :** Deep Learning — NLP  
> **Année :** 2025-2026  
> **Groupe :** Abdou SALOU ABDOU · Kamara MACIRE · Nouredine SAWADOGO

---

## Objectif

Développer un modèle NLP capable de classifier le sentiment (positif / négatif / neutre) des avis produits **en français** publiés sur **Jumia.ma**. On compare plusieurs approches du plus simple au plus avancé :

1. **One-Hot Encoding** + réseau neuronal simple (PyTorch)
2. **TF-IDF** + classifieurs sklearn (SVM, Logistic Regression)
3. **CamemBERT** comme extracteur de features + classifieur classique
4. **Fine-tuning CamemBERT** avec Hugging Face Trainer

---

## Structure du projet

```
Projet_NLP_Sentiment_FR/
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/           # données brutes scrapées depuis Jumia
│   └── processed/     # données nettoyées prêtes à modéliser
│
├── notebooks/
│   ├── 01_scraping_jumia.ipynb       # collecte des avis
│   ├── 02_preprocessing.ipynb        # nettoyage + labellisation
│   ├── 03_eda.ipynb                  # analyse exploratoire
│   ├── 04_baseline_onehot.ipynb      # modèle One-Hot
│   ├── 05_baseline_tfidf.ipynb       # modèles TF-IDF
│   ├── 06_bert_features.ipynb        # CamemBERT + sklearn
│   └── 07_finetuning_camembert.ipynb # fine-tuning final
│
├── src/
│   ├── __init__.py
│   ├── scraper.py        # scraping Jumia
│   ├── preprocessing.py  # nettoyage texte FR
│   └── models.py         # définitions de modèles
│
├── models/               # modèles entraînés (sauvegardés)
└── reports/
    └── figures/          # graphes pour le rapport
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Utilisation

Exécuter les notebooks dans l'ordre `01` → `07`. Chaque notebook produit des sorties consommées par le suivant.

---

## Modèles utilisés

| Étape | Modèle | Rôle |
|---|---|---|
| Baseline | `CountVectorizer` + MLP PyTorch | One-Hot |
| Baseline | `TfidfVectorizer` + LogReg / SVM | TF-IDF |
| Avancé | `camembert-base` | Extraction features |
| Avancé | `camembert-base` | Fine-tuning classification |

---

## Répartition des rôles

- **Abdou SALOU ABDOU** — Data Engineer (scraping, preprocessing, EDA)
- **Kamara MACIRE** — ML Engineer Baseline (One-Hot, TF-IDF)
- **Nouredine SAWADOGO** — ML Engineer BERT (fine-tuning, rapport)
