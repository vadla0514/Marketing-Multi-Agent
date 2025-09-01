# engagement_agent.py
from typing import Dict
from llm_utils import generate_text, semantic_search, semantic_add
from memory import Memory
import time
import uuid
import json

class EngagementAgent:
    def __init__(self, memory: Memory):
        self.memory = memory

    def create_personalized_message(self, lead_id: str) -> Dict:
        lead = self.memory.get_lead(lead_id)
        if not lead:
            return {"lead_id": lead_id, "message": "", "reason": "lead not found"}

        prefs = self.memory.get_long_term_prefs(lead_id) or {}
        short = self.memory.get_short_term_context(lead_id) or {}
        interactions = self.memory.get_interactions(lead_id)

        # gather context
        interests = prefs.get("preferences_json") if isinstance(prefs.get("preferences_json"), str) else prefs.get("preferences_json")
        if isinstance(interests, str):
            try:
                interests = json.loads(interests)
            except Exception:
                pass

        recent_events = []
        if not interactions.empty:
            # take last 3 interactions
            last = interactions.sort_values("timestamp", ascending=False).head(3)
            recent_events = last[["timestamp","channel","event_type","outcome"]].to_dict(orient="records")

        # semantic memory hints
        hints = semantic_search(f"lead {lead_id}", top_k=3)
        hint_texts = [h["text"] for h in hints] if hints else []

        prompt = f"""
Write a friendly, concise outreach email (3-5 sentences) to {lead.get('email') or lead.get('lead_id')}. 
Lead persona: {lead.get('persona')}, industry: {lead.get('industry')}, region: {lead.get('region')}.
Preferences: {interests}. Recent events: {recent_events}. Memory hints: {hint_texts}.
Include a clear CTA (book demo or ask best time to call).
"""
        message = generate_text(prompt, max_length=150).strip()
        # record as interaction (simulate sending email)
        interaction_record = {
            "interaction_id": f"INT-{uuid.uuid4().hex[:10]}",
            "conversation_id": lead.get("lead_id"),
            "lead_id": lead_id,
            "campaign_id": lead.get("campaign_id"),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "channel": "Email",
            "event_type": "email_sent",
            "agent_id": "EN-ENG",
            "variant_id": None,
            "outcome": "none",
            "metadata_json": "{}"
        }
        self.memory.append_interaction(interaction_record)
        # add to semantic memory
        semantic_add(f"Engagement sent to {lead_id}: {message[:200]}")
        return {"lead_id": lead_id, "message": message}
