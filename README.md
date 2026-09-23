# Projet NLP — Analyse de Sentiment d'Avis d'Applications (Français)

> **Module :** Deep Learning — NLP
> **Année :** 2025-2026
> **Groupe :** Abdou SALOU ABDOU · Kamara MACIRÉ · Nouredine SAWADOGO

> **En bref :** projet d'équipe (3 personnes) qui classe le sentiment d'avis Google Play en français sur des applications marocaines (banques, télécoms, livraison, e-commerce) et compare 4 approches, du One-Hot au fine-tuning de CamemBERT.
>
> **Ma contribution (Abdou SALOU ABDOU) :** collecte des avis (scraping), préparation des données et analyse exploratoire · **Portfolio :** [abdou-salou.github.io](https://abdou-salou.github.io/fr)

![Nombre d'avis et répartition des sentiments par application](figures/distribution_par_app.png)

---

## Objectif

Développer un système automatisé capable de classifier le sentiment (**positif / négatif / neutre**) d'avis utilisateurs **en français**, collectés sur le **Google Play Store** pour des applications mobiles marocaines et africaines (livraison, e-commerce, banques, télécoms).

On compare plusieurs approches, du plus simple au plus avancé :

1. **One-Hot Encoding** + réseau de neurones simple (PyTorch)
2. **TF-IDF** + classifieur SVM (scikit-learn)
3. **CamemBERT** comme extracteur de features (gelé) + classifieur classique
4. **Fine-tuning de CamemBERT** avec Hugging Face Trainer

Une **démo interactive Gradio** permet de tester le modèle final sur un avis saisi librement.

---

## Structure du projet

```
nlp-sentiment-fr-playstore/
├── README.md
├── requirements.txt
├── .gitignore
├── Rapport du projet NLP (1).pdf       # rapport complet
├── Rapport du projet NLP.docx
│
├── data/                               # CSV versionnés ; embeddings .npy ignorés (régénérables)
│   ├── dataset_avis_apps.csv           # corpus complet d'avis Play Store
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
├── notebooks/
│   ├── 01_EDA.ipynb                        # analyse exploratoire des avis
│   ├── 02_Preprocessing.ipynb              # nettoyage + split train/val/test
│   ├── 03a_Baseline_OneHot_NN.ipynb        # One-Hot + réseau de neurones (PyTorch)
│   ├── 03b_Baseline_TFIDF_SVM.ipynb        # TF-IDF + SVM
│   ├── 03c_Baseline_CamemBERT_Frozen.ipynb # CamemBERT (features gelées) + classifieur
│   ├── 04_FineTuning_CamemBERT.ipynb       # fine-tuning CamemBERT (HF Trainer)
│   ├── 05_Evaluation_Comparative.ipynb     # comparaison des 4 modèles
│   └── 06_Demo_Gradio.ipynb                # démo interactive Gradio
│
├── src/
│   ├── __init__.py
│   ├── scraper.py        # collecte des avis
│   ├── preprocessing.py  # nettoyage texte FR
│   └── models.py         # définitions de modèles
│
├── models/
│   └── best_camembert/   # CamemBERT fine-tuné : config + tokenizer
│                         #   (poids model.safetensors ignorés car volumineux)
│
└── figures/              # 15 visualisations (EDA + matrices de confusion + comparaisons)
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Utilisation

Exécuter les notebooks dans l'ordre `01` → `06`. Chaque notebook produit des sorties consommées par le suivant :

1. `01_EDA` — exploration du corpus (distributions, longueurs, nuages de mots)
2. `02_Preprocessing` — nettoyage du texte FR, labellisation, découpage train/val/test
3. `03a` / `03b` / `03c` — entraînement des trois baselines
4. `04_FineTuning_CamemBERT` — fine-tuning du modèle final
5. `05_Evaluation_Comparative` — comparaison des performances des 4 modèles
6. `06_Demo_Gradio` — interface de démonstration

> **Note :** les embeddings (`data/*_embeddings.npy`) et les poids du modèle
> (`models/best_camembert/model.safetensors`) ne sont pas versionnés car
> volumineux ; ils sont régénérés en exécutant les notebooks.

---

## Modèles comparés

| Catégorie | Modèle | Rôle |
|---|---|---|
| Baseline | `CountVectorizer` + MLP (PyTorch) | One-Hot |
| Baseline | `TfidfVectorizer` + SVM | TF-IDF |
| Avancé | `camembert-base` (gelé) | Extraction de features + classifieur |
| Avancé | `camembert-base` (fine-tuné) | Classification de bout en bout |

Les résultats détaillés (matrices de confusion, courbes d'entraînement,
comparaison des scores) sont dans `figures/`, le notebook
`05_Evaluation_Comparative.ipynb` et le rapport du projet.

---

## Répartition des rôles

- **Abdou SALOU ABDOU** — Data Engineer (scraping, preprocessing, EDA)
- **Kamara MACIRÉ** — ML Engineer Baseline (One-Hot, TF-IDF)
- **Nouredine SAWADOGO** — ML Engineer BERT (fine-tuning, rapport)
