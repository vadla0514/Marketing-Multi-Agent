# campaign_agent.py
from typing import Dict
from llm_utils import generate_text, semantic_add
from memory import Memory
import pandas as pd

class CampaignOptimizationAgent:
    def __init__(self, memory: Memory):
        self.memory = memory

    def analyze_and_suggest(self, campaign_id: str) -> Dict:
        df = self.memory.get_campaign_performance(campaign_id)
        if df.empty:
            return {"campaign_id": campaign_id, "insights": [], "recommendation": "no data"}

        # Ensure numeric columns
        df = df.copy()
        for c in ["cpl_usd","roas","ctr","cost_usd","revenue_usd","leads_created"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

        avg_cpl = df["cpl_usd"].mean() if "cpl_usd" in df else None
        avg_roas = df["roas"].mean() if "roas" in df else None
        total_leads = df["leads_created"].sum() if "leads_created" in df else None

        # Build prompt for LLM to produce suggestions
        prompt = f"""
Campaign {campaign_id} performance summary:
Average CPL: {avg_cpl:.2f} | Average ROAS: {avg_roas:.2f} | Total Leads: {total_leads}
Given the channel mix and performance trends, suggest 3 concise optimization actions (channel focus, budget shift, creatives).
"""
        suggestion = generate_text(prompt, max_length=180).strip()
        semantic_add(f"Campaign {campaign_id} optimization suggestion: {suggestion[:200]}")
        # Return structured result
        return {
            "campaign_id": campaign_id,
            "avg_cpl": float(avg_cpl) if avg_cpl is not None else None,
            "avg_roas": float(avg_roas) if avg_roas is not None else None,
            "total_leads": int(total_leads) if total_leads is not None else None,
            "recommendation": suggestion
        }
