"""
IPL Visualization Module
Generates and saves all charts to outputs/graphs/
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

OUTPUT_DIR = "outputs/graphs/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Global Style ───────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "grid.color":       "#21262d",
    "text.color":       "#c9d1d9",
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   14,
    "axes.titleweight": "bold",
})

TEAM_COLORS = {
    "Mumbai Indians":           "#005DA0",
    "Chennai Super Kings":      "#F9A825",
    "Royal Challengers Bangalore": "#C8102E",
    "Kolkata Knight Riders":    "#5A2D82",
    "Sunrisers Hyderabad":      "#E35205",
    "Rajasthan Royals":         "#254AA5",
    "Delhi Capitals":           "#00A0E2",
    "Punjab Kings":             "#AA1E2C",
    "Gujarat Titans":           "#1C4C96",
    "Lucknow Super Giants":     "#A72B2A",
}

def _save(name: str):
    path = os.path.join(OUTPUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=plt.rcParams["figure.facecolor"])
    plt.close()
    print(f"Saved: {path}")


# ─── 1. Titles Won Bar Chart ────────────────────────────────
def plot_titles_won(matches: pd.DataFrame):
    champions = (matches.groupby("year")["winner"].last().value_counts()
                 .reset_index().rename(columns={"index": "team", "winner": "titles"}))

    # Fix: use correct column names
    team_col = champions.columns[0]  # 'titles' or 'team'
    titles_col = champions.columns[1]  # 'count' or 'titles'

    colors = [TEAM_COLORS.get(t, "#555") for t in champions[team_col]]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(champions[team_col], champions[titles_col], color=colors, edgecolor="none", height=0.6)
    ax.bar_label(bars, fmt="%d", padding=4, color="#c9d1d9", fontsize=11)
    ax.set_xlabel("IPL Titles")
    ax.set_title("IPL Title Winners — All Time")
    ax.invert_yaxis()
    _save("01_title_winners.png")


# ─── 2. Team Win Rate Comparison ────────────────────────────
def plot_team_win_rates(win_stats: pd.DataFrame):
    df = win_stats.sort_values("win_rate", ascending=True).tail(10)
    colors = [TEAM_COLORS.get(t, "#555") for t in df["team"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(df["team"], df["win_rate"], color=colors, edgecolor="none", height=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, color="#c9d1d9", fontsize=10)
    ax.set_xlabel("Win Rate (%)")
    ax.set_title("Team Win Rates — Career")
    ax.set_xlim(0, 70)
    _save("02_team_win_rates.png")


# ─── 3. Toss Impact Pie Chart ────────────────────────────────
def plot_toss_impact(matches: pd.DataFrame):
    toss_win = matches["toss_win_match"].sum()
    total = len(matches)
    sizes = [toss_win, total - toss_win]
    labels = [f"Toss winner\nalso won\n{toss_win/total*100:.1f}%",
              f"Toss winner\nlost\n{(total-toss_win)/total*100:.1f}%"]
    colors = ["#F9A825", "#30363d"]

    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts = ax.pie(sizes, labels=labels, colors=colors,
                           startangle=90, wedgeprops={"edgecolor": "#0e1117", "linewidth": 2})
    for t in texts:
        t.set_color("#c9d1d9")
    ax.set_title("Toss Impact on Match Result")
    _save("03_toss_impact.png")


# ─── 4. Season Trends ────────────────────────────────────────
def plot_season_trends(matches: pd.DataFrame, deliveries: pd.DataFrame):
    runs_per_season = (deliveries.merge(matches[["id", "year"]], left_on="match_id", right_on="id")
                       .groupby("year")["total_runs"].mean().reset_index()
                       .rename(columns={"total_runs": "avg_runs_per_ball"}))
    runs_per_season["avg_runs_per_ball"] *= 6  # rough per-over proxy

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(runs_per_season["year"], runs_per_season["avg_runs_per_ball"],
            color="#F9A825", linewidth=2.5, marker="o", markersize=6)
    ax.fill_between(runs_per_season["year"], runs_per_season["avg_runs_per_ball"],
                    alpha=0.15, color="#F9A825")
    ax.set_title("Average Runs per Over — Season Trend")
    ax.set_xlabel("Season")
    ax.set_ylabel("Avg Runs / Over")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    _save("04_season_trend.png")


# ─── 5. Top 10 Batsmen ────────────────────────────────────────
def plot_top_batsmen(batting_stats: pd.DataFrame):
    df = batting_stats.head(10).sort_values("runs", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(df["player"], df["runs"], color="#005DA0", edgecolor="none", height=0.6)
    ax.bar_label(bars, fmt="%d", padding=4, color="#c9d1d9", fontsize=10)
    ax.set_xlabel("Total Runs")
    ax.set_title("Top 10 Run Scorers — Career IPL")
    _save("05_top_batsmen.png")


# ─── 6. Top 10 Bowlers ────────────────────────────────────────
def plot_top_bowlers(bowling_stats: pd.DataFrame):
    df = bowling_stats.head(10).sort_values("wickets", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(df["player"], df["wickets"], color="#C8102E", edgecolor="none", height=0.6)
    ax.bar_label(bars, fmt="%d", padding=4, color="#c9d1d9", fontsize=10)
    ax.set_xlabel("Total Wickets")
    ax.set_title("Top 10 Wicket Takers — Career IPL")
    _save("06_top_bowlers.png")


# ─── 7. Head-to-Head Heatmap ─────────────────────────────────
def plot_h2h_heatmap(matches: pd.DataFrame, top_n: int = 8):
    top_teams = matches["winner"].value_counts().head(top_n).index.tolist()
    matrix = pd.DataFrame(0, index=top_teams, columns=top_teams)

    for _, row in matches.iterrows():
        t1, t2, w = row.get("team1"), row.get("team2"), row.get("winner")
        if t1 in top_teams and t2 in top_teams and w in top_teams:
            matrix.loc[w, t2 if w == t1 else t1] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="YlOrRd", linewidths=0.5,
                linecolor="#21262d", ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Head-to-Head Wins (rows beat columns)")
    ax.set_xlabel("Opponent")
    ax.set_ylabel("Winner")
    plt.xticks(rotation=35, ha="right")
    _save("07_h2h_heatmap.png")


# ─── 8. ML Model Accuracy Bar ─────────────────────────────────
def plot_model_accuracy(results: dict):
    names = list(results.keys())
    accs  = [results[n]["cv_mean"] for n in names]
    stds  = [results[n]["cv_std"]  for n in names]
    colors = ["#F9A825", "#005DA0", "#C8102E", "#5A2D82"][:len(names)]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, accs, yerr=stds, color=colors, edgecolor="none",
                  capsize=6, width=0.5, error_kw={"ecolor": "#c9d1d9", "elinewidth": 1.5})
    ax.bar_label(bars, fmt="%.1f%%", padding=4, color="#c9d1d9", fontsize=11)
    ax.set_ylabel("CV Accuracy (%)")
    ax.set_title("Win Prediction — Model Comparison")
    ax.set_ylim(55, 80)
    plt.xticks(rotation=10)
    _save("08_model_accuracy.png")


# ─── 9. Feature Importance ────────────────────────────────────
def plot_feature_importance(feat_df: pd.DataFrame):
    df = feat_df.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(df["feature"], df["importance"], color="#E35205", edgecolor="none", height=0.6)
    ax.bar_label(bars, fmt="%.3f", padding=4, color="#c9d1d9", fontsize=10)
    ax.set_xlabel("Importance Score")
    ax.set_title("Random Forest — Feature Importances")
    _save("09_feature_importance.png")


# ─── 10. Runs Distribution Histogram ─────────────────────────
def plot_runs_distribution(matches: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5))
    if "result_margin" in matches.columns:
        run_wins = matches[matches["result"] == "runs"]["result_margin"].dropna()
        ax.hist(run_wins, bins=30, color="#005DA0", edgecolor="#0e1117", alpha=0.9)
        ax.set_xlabel("Winning Margin (runs)")
        ax.set_title("Distribution of Victories by Run Margin")
        _save("10_run_margins.png")
    else:
        print("Skipping run margin chart — column not found.")


# ─── MAIN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_cleaning import load_data, clean_matches, clean_deliveries
    from analysis import (team_win_stats, batting_leaderboard,
                           bowling_leaderboard, build_features, train_models,
                           feature_importance)

    matches_raw, deliveries_raw = load_data()
    matches = clean_matches(matches_raw)
    deliveries = clean_deliveries(deliveries_raw)

    win_stats  = team_win_stats(matches)
    bat_stats  = batting_leaderboard(deliveries)
    bowl_stats = bowling_leaderboard(deliveries)
    feat_df    = build_features(matches)
    results    = train_models(feat_df)
    feat_imp   = feature_importance(results)

    print("\nGenerating charts...")
    plot_titles_won(matches)
    plot_team_win_rates(win_stats)
    plot_toss_impact(matches)
    plot_season_trends(matches, deliveries)
    plot_top_batsmen(bat_stats)
    plot_top_bowlers(bowl_stats)
    plot_h2h_heatmap(matches)
    plot_model_accuracy(results)
    plot_feature_importance(feat_imp)
    plot_runs_distribution(matches)

    print(f"\nAll charts saved to {OUTPUT_DIR}")
