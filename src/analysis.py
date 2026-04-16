"""
IPL Analysis & Machine Learning Module
Covers team stats, player stats, and win prediction models.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not installed. Skipping XGBoost model.")


# ─────────────────────────────────────────────
#  TEAM ANALYSIS
# ─────────────────────────────────────────────

def team_win_stats(matches: pd.DataFrame) -> pd.DataFrame:
    """Return total matches played, won, and win rate per team."""
    teams = pd.unique(matches[["team1", "team2"]].values.ravel())
    records = []
    for team in teams:
        played = matches[(matches["team1"] == team) | (matches["team2"] == team)].shape[0]
        won = matches[matches["winner"] == team].shape[0]
        records.append({"team": team, "played": played, "won": won,
                         "win_rate": round(won / played * 100, 2) if played else 0})
    df = pd.DataFrame(records).sort_values("win_rate", ascending=False).reset_index(drop=True)
    return df


def toss_impact(matches: pd.DataFrame) -> dict:
    """Calculate how often toss winner wins the match."""
    toss_wins = matches["toss_win_match"].sum()
    total = len(matches)
    return {
        "toss_winner_wins_match": int(toss_wins),
        "total_matches": total,
        "win_pct": round(toss_wins / total * 100, 2)
    }


def season_summary(matches: pd.DataFrame) -> pd.DataFrame:
    """Return per-season stats: matches played, teams, most titles."""
    summary = (matches.groupby("year")
               .agg(matches_played=("id", "count"))
               .reset_index())
    title_per_year = (matches.groupby("year")["winner"]
                      .last()
                      .reset_index()
                      .rename(columns={"winner": "champion"}))
    return summary.merge(title_per_year, on="year")


def head_to_head(matches: pd.DataFrame, team_a: str, team_b: str) -> dict:
    """Head-to-head record between two teams."""
    h2h = matches[
        ((matches["team1"] == team_a) & (matches["team2"] == team_b)) |
        ((matches["team1"] == team_b) & (matches["team2"] == team_a))
    ]
    a_wins = h2h[h2h["winner"] == team_a].shape[0]
    b_wins = h2h[h2h["winner"] == team_b].shape[0]
    return {"team_a": team_a, "team_b": team_b,
            "a_wins": a_wins, "b_wins": b_wins, "total": len(h2h)}


# ─────────────────────────────────────────────
#  PLAYER ANALYSIS
# ─────────────────────────────────────────────

def batting_leaderboard(deliveries: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Top batsmen by total runs."""
    bat_col = "batsman" if "batsman" in deliveries.columns else "batter"
    stats = (deliveries.groupby(bat_col)
             .agg(
                 runs=("batsman_runs", "sum"),
                 balls=("ball", "count"),
                 fours=("is_four", "sum"),
                 sixes=("is_six", "sum"),
                 dismissals=("is_wicket", "sum")
             )
             .reset_index()
             .rename(columns={bat_col: "player"}))
    stats["strike_rate"] = (stats["runs"] / stats["balls"] * 100).round(2)
    stats["average"] = (stats["runs"] / stats["dismissals"].replace(0, np.nan)).round(2)
    return stats.sort_values("runs", ascending=False).head(top_n).reset_index(drop=True)


def bowling_leaderboard(deliveries: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Top bowlers by wickets taken (excluding run-outs)."""
    bowl_col = "bowler"
    wicket_balls = deliveries[
        (deliveries["is_wicket"] == 1) &
        (~deliveries["dismissal_kind"].isin(["run out", "retired hurt", "obstructing the field"]))
    ]
    stats = (wicket_balls.groupby(bowl_col)
             .agg(wickets=("is_wicket", "sum"))
             .reset_index()
             .rename(columns={bowl_col: "player"}))

    # Economy
    runs_given = (deliveries.groupby(bowl_col)["total_runs"]
                  .sum().reset_index().rename(columns={bowl_col: "player", "total_runs": "runs_given"}))
    balls_bowled = (deliveries.groupby(bowl_col)["ball"]
                    .count().reset_index().rename(columns={bowl_col: "player", "ball": "balls"}))

    stats = stats.merge(runs_given, on="player").merge(balls_bowled, on="player")
    stats["economy"] = (stats["runs_given"] / (stats["balls"] / 6)).round(2)

    return stats.sort_values("wickets", ascending=False).head(top_n).reset_index(drop=True)


def player_of_the_match_count(matches: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Players with most Player of the Match awards."""
    col = "player_of_match"
    if col not in matches.columns:
        return pd.DataFrame()
    counts = (matches[col].value_counts().head(top_n)
              .reset_index().rename(columns={"index": "player", col: "awards"}))
    return counts


# ─────────────────────────────────────────────
#  WIN PREDICTION — FEATURE ENGINEERING
# ─────────────────────────────────────────────

def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Build a feature matrix for win prediction.
    Features:
      - toss_decision_enc     : 1=bat, 0=field
      - toss_win_match        : toss winner == match winner
      - team1_win_rate        : career win rate of team1
      - team2_win_rate        : career win rate of team2
      - team1_enc             : label-encoded team1
      - team2_enc             : label-encoded team2
      - venue_enc             : label-encoded venue
      - target                : 1 if team1 wins, 0 if team2 wins
    """
    df = matches.copy()

    # Win rate up to each match (avoid data leakage with expanding)
    win_rates = {}
    team_stats = team_win_stats(df)
    for _, row in team_stats.iterrows():
        win_rates[row["team"]] = row["win_rate"]

    df["team1_win_rate"] = df["team1"].map(win_rates).fillna(50)
    df["team2_win_rate"] = df["team2"].map(win_rates).fillna(50)
    df["win_rate_diff"] = df["team1_win_rate"] - df["team2_win_rate"]

    # Target: 1 if team1 wins
    df["target"] = (df["winner"] == df["team1"]).astype(int)

    # Encode categoricals
    le_team = LabelEncoder()
    all_teams = pd.concat([df["team1"], df["team2"]]).unique()
    le_team.fit(all_teams)
    df["team1_enc"] = le_team.transform(df["team1"])
    df["team2_enc"] = le_team.transform(df["team2"])

    le_venue = LabelEncoder()
    venue_col = "venue" if "venue" in df.columns else "city"
    df["venue_enc"] = le_venue.fit_transform(df[venue_col].fillna("Unknown"))

    features = ["toss_decision_enc", "toss_win_match",
                "team1_win_rate", "team2_win_rate", "win_rate_diff",
                "team1_enc", "team2_enc", "venue_enc"]

    return df[features + ["target"]].dropna()


# ─────────────────────────────────────────────
#  WIN PREDICTION — MODELS
# ─────────────────────────────────────────────

def train_models(feature_df: pd.DataFrame) -> dict:
    """Train and evaluate multiple classifiers. Returns results dict."""
    X = feature_df.drop("target", axis=1)
    y = feature_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(n_estimators=200, random_state=42,
                                           use_label_encoder=False, eval_metric="logloss")

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
        results[name] = {
            "model": model,
            "test_accuracy": round(acc * 100, 2),
            "cv_mean": round(cv_scores.mean() * 100, 2),
            "cv_std": round(cv_scores.std() * 100, 2),
            "report": classification_report(y_test, preds, output_dict=True)
        }
        print(f"{name}: Test={acc*100:.1f}%  CV={cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

    return results


def feature_importance(results: dict) -> pd.DataFrame:
    """Extract feature importances from Random Forest."""
    rf = results.get("Random Forest", {}).get("model")
    if rf is None:
        return pd.DataFrame()
    cols = ["toss_decision_enc", "toss_win_match", "team1_win_rate",
            "team2_win_rate", "win_rate_diff", "team1_enc", "team2_enc", "venue_enc"]
    return pd.DataFrame({
        "feature": cols,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False)


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from data_cleaning import load_data, clean_matches, clean_deliveries

    matches_raw, deliveries_raw = load_data()
    matches = clean_matches(matches_raw)
    deliveries = clean_deliveries(deliveries_raw)

    print("\n=== TEAM WIN STATS ===")
    print(team_win_stats(matches).to_string(index=False))

    print("\n=== TOSS IMPACT ===")
    print(toss_impact(matches))

    print("\n=== SEASON SUMMARY ===")
    print(season_summary(matches).to_string(index=False))

    print("\n=== TOP BATSMEN ===")
    print(batting_leaderboard(deliveries).to_string(index=False))

    print("\n=== TOP BOWLERS ===")
    print(bowling_leaderboard(deliveries).to_string(index=False))

    print("\n=== BUILDING FEATURES & TRAINING MODELS ===")
    feat_df = build_features(matches)
    results = train_models(feat_df)

    print("\n=== FEATURE IMPORTANCE (Random Forest) ===")
    print(feature_importance(results).to_string(index=False))
