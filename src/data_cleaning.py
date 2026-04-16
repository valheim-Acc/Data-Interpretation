"""
IPL Data Cleaning Module
Handles loading, cleaning, and preprocessing of IPL datasets.
"""

import pandas as pd
import numpy as np
import os

RAW_DATA_PATH = "data/"
CLEAN_DATA_PATH = "outputs/reports/"


"""
IPL Data Cleaning Module
Handles loading, cleaning, and preprocessing of IPL datasets.
"""

import pandas as pd
import numpy as np
import os

RAW_DATA_PATH = "data/"
CLEAN_DATA_PATH = "outputs/reports/"


def load_data():
    """Load raw CSVs from the data directory. If not found, generate sample data."""
    try:
        matches = pd.read_csv(os.path.join(RAW_DATA_PATH, "matches.csv"))
        deliveries = pd.read_csv(os.path.join(RAW_DATA_PATH, "deliveries.csv"))
        print(f"Loaded matches: {matches.shape}, deliveries: {deliveries.shape}")
    except FileNotFoundError:
        print("Data files not found. Generating sample IPL data...")
        matches, deliveries = generate_sample_data()
    return matches, deliveries


def generate_sample_data():
    """Generate sample IPL data for demonstration."""
    np.random.seed(42)
    
    # Sample teams
    teams = ["Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bangalore", 
             "Kolkata Knight Riders", "Sunrisers Hyderabad", "Rajasthan Royals", 
             "Delhi Capitals", "Punjab Kings"]
    
    # Generate matches data
    matches_data = []
    for i in range(1, 101):  # 100 sample matches
        team1, team2 = np.random.choice(teams, 2, replace=False)
        winner = np.random.choice([team1, team2])
        toss_winner = np.random.choice([team1, team2])
        toss_decision = np.random.choice(["bat", "field"])
        result_margin = np.random.randint(1, 50)
        
        match = {
            "id": i,
            "season": np.random.choice([2020, 2021, 2022, 2023]),
            "city": np.random.choice(["Mumbai", "Chennai", "Bangalore", "Kolkata", "Hyderabad", "Jaipur", "Delhi", "Mohali"]),
            "date": f"2023-{np.random.randint(4,6):02d}-{np.random.randint(1,28):02d}",
            "team1": team1,
            "team2": team2,
            "toss_winner": toss_winner,
            "toss_decision": toss_decision,
            "result": "runs" if np.random.random() > 0.1 else "wickets",
            "dl_applied": 0,
            "winner": winner,
            "result_margin": result_margin,
            "player_of_match": f"Player_{np.random.randint(1,50)}",
            "umpire1": f"Umpire_{np.random.randint(1,10)}",
            "umpire2": f"Umpire_{np.random.randint(1,10)}",
            "umpire3": ""
        }
        matches_data.append(match)
    
    matches = pd.DataFrame(matches_data)
    
    # Generate deliveries data
    deliveries_data = []
    for match_id in range(1, 101):
        for inning in [1, 2]:
            batting_team = matches.loc[matches["id"] == match_id, "team1" if inning == 1 else "team2"].values[0]
            bowling_team = matches.loc[matches["id"] == match_id, "team2" if inning == 1 else "team1"].values[0]
            
            for over in range(20):
                for ball in range(1, 7):
                    batsman_runs = np.random.choice([0, 1, 2, 3, 4, 6], p=[0.4, 0.3, 0.1, 0.05, 0.1, 0.05])
                    extra_runs = np.random.choice([0, 1, 2, 3], p=[0.9, 0.05, 0.03, 0.02])
                    total_runs = batsman_runs + extra_runs
                    
                    delivery = {
                        "match_id": match_id,
                        "inning": inning,
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "over": over,
                        "ball": ball,
                        "batsman": f"Batsman_{np.random.randint(1,50)}",
                        "non_striker": f"Batsman_{np.random.randint(1,50)}",
                        "bowler": f"Bowler_{np.random.randint(1,30)}",
                        "batsman_runs": batsman_runs,
                        "extra_runs": extra_runs,
                        "total_runs": total_runs,
                        "player_dismissed": np.random.choice([f"Player_{np.random.randint(1,50)}", ""], p=[0.05, 0.95]),
                        "dismissal_kind": np.random.choice(["caught", "bowled", "run out", "lbw", ""], p=[0.3, 0.2, 0.1, 0.1, 0.3]),
                        "fielder": f"Fielder_{np.random.randint(1,30)}" if np.random.random() < 0.2 else ""
                    }
                    deliveries_data.append(delivery)
    
    deliveries = pd.DataFrame(deliveries_data)
    
    # Add computed columns for deliveries
    deliveries["is_wicket"] = deliveries["player_dismissed"].notna() & (deliveries["player_dismissed"] != "")
    deliveries["is_boundary"] = deliveries["batsman_runs"].isin([4, 6])
    deliveries["is_six"] = deliveries["batsman_runs"] == 6
    deliveries["is_four"] = deliveries["batsman_runs"] == 4
    
    print(f"Generated sample matches: {matches.shape}, deliveries: {deliveries.shape}")
    return matches, deliveries


def inspect_data(df, name="DataFrame"):
    """Print a summary of the dataset."""
    print(f"\n--- {name} ---")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"Dtypes:\n{df.dtypes}")


def clean_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the matches DataFrame:
    - Standardize team names
    - Handle missing values
    - Parse dates
    - Encode categorical columns
    """
    df = matches.copy()

    # Standardize team names (common rename mapping)
    team_rename = {
        "Delhi Daredevils": "Delhi Capitals",
        "Kings XI Punjab": "Punjab Kings",
        "Rising Pune Supergiant": "Rising Pune Supergiants",
        "Deccan Chargers": "Sunrisers Hyderabad",
    }
    df["team1"] = df["team1"].replace(team_rename)
    df["team2"] = df["team2"].replace(team_rename)
    df["winner"] = df["winner"].replace(team_rename)
    df["toss_winner"] = df["toss_winner"].replace(team_rename)

    # Parse date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # Fill missing umpire/city with 'Unknown'
    for col in ["umpire1", "umpire2", "city"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # Binary: did toss winner also win match?
    df["toss_win_match"] = (df["toss_winner"] == df["winner"]).astype(int)

    # Encode toss decision
    df["toss_decision_enc"] = df["toss_decision"].map({"bat": 1, "field": 0})

    # Drop rows where winner is NaN (no result / D/L)
    df = df.dropna(subset=["winner"])

    print(f"Cleaned matches shape: {df.shape}")
    return df


def clean_deliveries(deliveries: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the deliveries DataFrame:
    - Fill missing extras columns
    - Add computed columns
    """
    df = deliveries.copy()

    # Fill extra-run columns with 0
    extra_cols = ["wide_runs", "bye_runs", "legbye_runs", "noball_runs", "penalty_runs", "extra_runs"]
    for col in extra_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Fill player_dismissed and dismissal_kind
    df["player_dismissed"] = df["player_dismissed"].fillna("not_out")
    df["dismissal_kind"] = df["dismissal_kind"].fillna("none")

    # Is it a boundary?
    if "batsman_runs" in df.columns:
        df["is_boundary"] = df["batsman_runs"].isin([4, 6]).astype(int)
        df["is_six"] = (df["batsman_runs"] == 6).astype(int)
        df["is_four"] = (df["batsman_runs"] == 4).astype(int)

    # Is wicket?
    df["is_wicket"] = df.get("is_wicket", pd.Series(0, index=df.index)).fillna(0).astype(int)

    print(f"Cleaned deliveries shape: {df.shape}")
    return df


def save_clean_data(matches: pd.DataFrame, deliveries: pd.DataFrame):
    """Save cleaned dataframes to CSV."""
    os.makedirs(CLEAN_DATA_PATH, exist_ok=True)
    matches.to_csv(os.path.join(CLEAN_DATA_PATH, "matches_clean.csv"), index=False)
    deliveries.to_csv(os.path.join(CLEAN_DATA_PATH, "deliveries_clean.csv"), index=False)
    print("Saved cleaned data to outputs/reports/")


if __name__ == "__main__":
    matches, deliveries = load_data()
    inspect_data(matches, "Matches")
    inspect_data(deliveries, "Deliveries")

    matches_clean = clean_matches(matches)
    deliveries_clean = clean_deliveries(deliveries)

    save_clean_data(matches_clean, deliveries_clean)
