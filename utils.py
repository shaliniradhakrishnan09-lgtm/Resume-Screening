# utils.py
import pandas as pd
import os

def save_results_csv(candidates, outpath="uploads/candidate_ranking.csv"):
    """
    candidates: list of dicts. Each dict should have keys that match table columns.
    """
    df = pd.DataFrame(candidates)
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    df.to_csv(outpath, index=False)
    return outpath
