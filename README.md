# Google Play Store Apps Analysis

**Business question:** What do highly rated Android apps have in common, and what should developers focus on to build a well-rated app?

## Overview
Cleaning, exploratory analysis, review sentiment analysis, and a classification model that predicts whether an app is highly rated (rating of 4.5 or higher), using the Google Play Store Apps dataset.

## Dataset
- **Source:** [Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps) (Kaggle), web-scraped public data
- `googleplaystore.csv`: 10,841 app listings, 13 columns
- `googleplaystore_user_reviews.csv`: 64,295 user reviews with sentiment scores
- After cleaning: **9,659 unique apps, 8,196 with a rating**

## Data cleaning
| Issue | Fix |
|---|---|
| One malformed row (rating 19, shifted columns) | Removed |
| `Reviews`, `Size`, `Price`, `Installs` stored as text (`"19M"`, `"$4.99"`, `"1,000+"`) | Converted to numbers |
| "Varies with device" in `Size` | Kept as missing, imputed in the model pipeline |
| 1,181 duplicate app listings | Kept one row per app (most reviews) |
| `Last Updated` stored as text | Converted to dates |

## Key findings
| Finding | Evidence |
|---|---|
| Ratings are high and bunched | Average 4.17; only 31.1% of rated apps reach 4.5+ |
| The market is almost all free | 92.2% free |
| Paid apps rate slightly higher but reach far fewer users | 4.26 vs 4.17 rating; median installs 5,000 vs 500,000 |
| Highest-rated categories | Art & Design 4.36, Education 4.35, Books & Reference 4.34 |
| Lowest-rated categories | Dating 3.98, Maps & Navigation 4.04, Tools 4.04 |
| Popular apps rate higher | 4.29 (1M+ installs) vs 4.03 (1K-10K installs) |
| Recently updated apps rate higher | 4.23 (updated 2018) vs 4.03-4.09 (2013-2017) |
| Review sentiment tracks rating | Correlation 0.26 across 816 apps with review data |

These are associations, not causes.

![EDA overview](images/eda_overview.png)

## Model: predicting highly rated apps (rating >= 4.5)
- One row per app, stratified 80/20 split, preprocessing inside the pipeline
- Missing sizes imputed (not dropped), reviews and installs log-transformed
- Features: reviews, installs, size, price, free/paid, category, content rating, days since last update
- Evaluated with 5-fold cross-validation and a hold-out test set

**Hold-out test set (1,640 apps, 31.1% highly rated; baseline accuracy 0.689)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.682 | 0.492 | 0.651 | 0.560 | 0.727 |
| Random Forest | 0.689 | 0.500 | 0.618 | 0.553 | 0.731 |
| Gradient Boosting | 0.717 | 0.612 | 0.247 | 0.352 | 0.733 |

The models have modest predictive power (ROC-AUC about 0.73). Top features: installs, number of reviews, and days since the last update.

![Feature importance](images/feature_importance.png)

## Recommendations
1. Keep apps updated.
2. Consider higher-rated, less crowded categories (Education, Art & Design, Books & Reference) over Tools.
3. Invest in reach and review volume.
4. Do not treat price as a quality signal.
5. Monitor review sentiment to find what to fix.

## Limitations
- Data is a snapshot from around 2018
- Ratings are averages and findings are associations
- Installs are ranges; review data covers only 816 rated apps
- No hyperparameter tuning; review text not used as a feature

## Methodology note
An earlier version reported 74.6% accuracy for a Random Forest. That figure was not a fair measure: baseline accuracy was 68.4%, duplicate app listings could appear in both training and test sets, and about 16% of apps were dropped for missing `Size`. These were fixed here.

## How to run
```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
jupyter notebook Google_Play_Store_Analysis.ipynb
```
Place `googleplaystore.csv` and `googleplaystore_user_reviews.csv` in the same folder as the notebook.

## Repository structure
```
├── Google_Play_Store_Analysis.ipynb
├── googleplaystore.csv
├── googleplaystore_user_reviews.csv
├── requirements.txt
├── images/
└── README.md
```

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Author
Anand Bhadade | [LinkedIn](https://www.linkedin.com/in/anandbhadade)
