# memory.py
import os
import pandas as pd
from typing import Optional, Dict, Any, List
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
# expected csv filenames (must exist)
FILES = {
    "leads": "leads.csv",
    "campaigns": "campaigns.csv",
    "campaign_daily": "campaign_daily.csv",
    "ab_variants": "ab_variants.csv",
    "interactions": "interactions.csv",
    "memory_short_term": "memory_short_term.csv",
    "memory_long_term": "memory_long_term.csv",
    "memory_episodic": "memory_episodic.csv",
    "semantic_kg_triples": "semantic_kg_triples.csv",
}

def _safe_read(fname):
    path = DATA_DIR / fname
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        # try a more permissive read
        return pd.read_csv(path, engine="python")

class Memory:
    def __init__(self):
        # load on init
        self.leads = _safe_read(FILES["leads"])
        self.campaigns = _safe_read(FILES["campaigns"])
        self.campaign_daily = _safe_read(FILES["campaign_daily"])
        self.variants = _safe_read(FILES["ab_variants"])
        self.interactions = _safe_read(FILES["interactions"])
        self.short_term = _safe_read(FILES["memory_short_term"])
        self.long_term = _safe_read(FILES["memory_long_term"])
        self.episodic = _safe_read(FILES["memory_episodic"])
        self.semantic_kg = _safe_read(FILES["semantic_kg_triples"])

    # Accessors
    def get_lead(self, lead_id: str) -> Optional[Dict[str, Any]]:
        if self.leads.empty:
            return None
        df = self.leads
        row = df[df["lead_id"] == lead_id]
        if row.empty:
            return None
        return row.iloc[0].to_dict()

    def get_campaign_performance(self, campaign_id: str) -> pd.DataFrame:
        if self.campaign_daily.empty:
            return pd.DataFrame()
        return self.campaign_daily[self.campaign_daily["campaign_id"] == campaign_id].copy()

    def get_variants_for_campaign(self, campaign_id:str) -> pd.DataFrame:
        if self.variants.empty:
            return pd.DataFrame()
        return self.variants[self.variants["campaign_id"] == campaign_id].copy()

    def get_long_term_prefs(self, lead_id: str) -> Optional[Dict[str, Any]]:
        if self.long_term.empty:
            return None
        row = self.long_term[self.long_term["lead_id"] == lead_id]
        if row.empty:
            return None
        return row.iloc[0].to_dict()

    def get_short_term_context(self, lead_id: str) -> Optional[Dict[str, Any]]:
        if self.short_term.empty:
            return None
        row = self.short_term[self.short_term["lead_id"] == lead_id]
        if row.empty:
            return None
        return row.iloc[0].to_dict()

    def get_interactions(self, lead_id: str) -> pd.DataFrame:
        if self.interactions.empty:
            return pd.DataFrame()
        return self.interactions[self.interactions["lead_id"] == lead_id].copy()

    # Mutators (append to csvs)
    def append_interaction(self, row: Dict[str, Any]):
        path = DATA_DIR / FILES["interactions"]
        df = self.interactions
        new_df = pd.DataFrame([row])
        # append both in-memory and to CSV
        try:
            if not path.exists():
                new_df.to_csv(path, index=False)
            else:
                new_df.to_csv(path, mode="a", header=False, index=False)
        except Exception:
            pass
        # refresh in-memory table
        self.interactions = _safe_read(FILES["interactions"])

    def append_episodic(self, row: Dict[str, Any]):
        path = DATA_DIR / FILES["memory_episodic"]
        new_df = pd.DataFrame([row])
        try:
            if not path.exists():
                new_df.to_csv(path, index=False)
            else:
                new_df.to_csv(path, mode="a", header=False, index=False)
        except Exception:
            pass
        self.episodic = _safe_read(FILES["memory_episodic"])

    def append_short_term(self, row: Dict[str, Any]):
        path = DATA_DIR / FILES["memory_short_term"]
        new_df = pd.DataFrame([row])
        try:
            if not path.exists():
                new_df.to_csv(path, index=False)
            else:
                new_df.to_csv(path, mode="a", header=False, index=False)
        except Exception:
            pass
        self.short_term = _safe_read(FILES["memory_short_term"])
