
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import ast

class SDGMatcher:
    def __init__(self, weights=None):
        # Default weights
        self.weights = weights or {
            "SDG 5": 2.0,
            "SDG 13": 2.0,
            "SDG 3": 1.5
        }
        self.all_sdgs = []

    def _parse_sdgs(self, sdg_str):
        if pd.isna(sdg_str):
            return []
        if isinstance(sdg_str, list):
            return sdg_str
        try:
            return ast.literal_eval(sdg_str) if isinstance(sdg_str, str) else []
        except:
            return []

    def _vectorize(self, sdgs):
        vec = np.zeros(len(self.all_sdgs))
        for sdg in sdgs:
            if sdg in self.all_sdgs:
                idx = self.all_sdgs.index(sdg)
                vec[idx] = self.weights.get(sdg, 1.0)
        return vec

    def fit(self, investors_df, entrepreneurs_df):
        # Extract all unique SDGs
        sdgs = set()
        investors_df["_sdgs"] = investors_df["_sdg_top3"].apply(self._parse_sdgs)
        entrepreneurs_df["_sdgs"] = entrepreneurs_df["_sdg_top3"].apply(self._parse_sdgs)
        for lst in investors_df["_sdgs"].tolist() + entrepreneurs_df["_sdgs"].tolist():
            sdgs.update(lst)
        self.all_sdgs = sorted(list(sdgs))
        self.investors_df = investors_df
        self.entrepreneurs_df = entrepreneurs_df

        # Vectorize
        investors_df["vec"] = investors_df["_sdgs"].apply(self._vectorize)
        entrepreneurs_df["vec"] = entrepreneurs_df["_sdgs"].apply(self._vectorize)

    def recommend(self, top_k=3):
        results = []
        for _, e_row in self.entrepreneurs_df.iterrows():
            e_vec = e_row["vec"].reshape(1, -1)
            sims = []
            for _, i_row in self.investors_df.iterrows():
                sim = cosine_similarity(e_vec, i_row["vec"].reshape(1, -1))[0][0]
                sims.append((i_row["NAME"], sim, i_row))
            sims = sorted(sims, key=lambda x: x[1], reverse=True)[:top_k]
            for rank, (name, score, i_row) in enumerate(sims, 1):
                results.append({
                    "entrepreneur": e_row["NAME"],
                    "entrepreneur_sdgs": e_row["_sdgs"],
                    "investor_rank": rank,
                    "investor_name": name,
                    "similarity": round(score, 3),
                    "stage": i_row.get("STAGE", ""),
                    "location": i_row.get("LOCATION", ""),
                    "market": i_row.get("MARKET", ""),
                    "investor_sdgs": i_row["_sdgs"]
                })
        return pd.DataFrame(results)
