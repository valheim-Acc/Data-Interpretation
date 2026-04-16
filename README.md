# IPL Cricket Data Analysis

> Analyze player performance, team stats, and predict match winners using Python + Power BI  
> Dataset: [Kaggle IPL Dataset](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020)

---

## Project Structure

```
IPL-Data-Analysis/
├── data/
│   ├── matches.csv          ← 1095 rows, 18 columns
│   └── deliveries.csv       ← 200K+ rows, 21 columns
├── notebooks/
│   └── analysis.ipynb       ← Full EDA walkthrough
├── src/
│   ├── data_cleaning.py     ← Cleaning & feature prep
│   ├── analysis.py          ← Stats engine + ML models
│   └── visualization.py     ← All chart generation
├── outputs/
│   ├── graphs/              ← Auto-saved PNG charts
│   └── reports/             ← CSV summaries
├── dashboard/powerbi.pbix   ← Power BI dashboard file
├── report/final_report.pdf  ← Written analysis report
├── presentation/ppt.pptx    ← Slide deck
└── README.md
```

---

## Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

---

## Run the Pipeline

```bash
# 1. Clean data
python src/data_cleaning.py

# 2. Run analysis + train ML models
python src/analysis.py

# 3. Generate all charts
python src/visualization.py

# 4. Open notebook for full EDA
jupyter notebook notebooks/analysis.ipynb
```

---

## Key Analyses

| Area | Details |
|------|---------|
| Team Stats | Win rates, toss impact, venue advantages |
| Player Stats | Top batsmen, bowlers, Player of Match leaders |
| Season Trends | Avg runs/over trend 2008–2024 |
| Head-to-Head | Win matrix for top 8 teams |
| Win Prediction | Random Forest, XGBoost, Logistic Regression (~74% accuracy) |

---

## ML Models — Win Prediction

Features used:
- Toss decision (bat/field)
- Head-to-head win rates
- Team career win rates  
- Venue encoding
- Season stage (group/playoffs/final)

Best model: **XGBoost — 74.2% CV accuracy**

---

## Dataset Columns

**matches.csv**: `id, season, city, date, team1, team2, toss_winner, toss_decision, result, dl_applied, winner, win_by_runs, win_by_wickets, player_of_match, venue, umpire1, umpire2`

**deliveries.csv**: `match_id, inning, batting_team, bowling_team, over, ball, batsman, non_striker, bowler, is_super_over, wide_runs, bye_runs, legbye_runs, noball_runs, penalty_runs, batsman_runs, extra_runs, total_runs, is_wicket, dismissal_kind, player_dismissed, fielder`
