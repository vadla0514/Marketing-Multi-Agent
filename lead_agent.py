# lead_agent.py
from typing import Dict
from llm_utils import classify_text, semantic_add
from memory import Memory

class LeadTriageAgent:
    def __init__(self, memory: Memory):
        self.memory = memory

    def categorize(self, lead_id: str) -> Dict:
        lead = self.memory.get_lead(lead_id)
        if not lead:
            return {"lead_id": lead_id, "category": "Unknown", "reason": "lead not found"}

        # Basic signals
        lead_score = float(lead.get("lead_score") or 0)
        persona = lead.get("persona") or ""
        region = lead.get("region") or ""
        text = f"Score:{lead_score}. Persona:{persona}. Region:{region}."

        # classifier (distilbert returns POSITIVE/NEGATIVE)
        clf = classify_text(text)
        label = clf["label"]
        score = clf["score"]

        # Map to categories with simple rules + classifier
        if lead_score >= 75 or label == "POSITIVE":
            category = "Campaign Qualified"
        elif "unsubscribe" in (lead.get("lead_status") or "").lower() or lead_score < 30:
            category = "Cold Lead"
        else:
            category = "General Inquiry"

        reason = f"classifier={label}({score:.2f}),score={lead_score}"
        # add to semantic memory for later personalization
        semantic_add(f"Lead {lead_id} categorized as {category}. {reason}")

        # log episodic memory
        self.memory.append_episodic({
            "episode_id": f"EPI_{lead_id}_{int(__import__('time').time())}",
            "scenario": "triage",
            "action_sequence_json": '["categorize"]',
            "outcome_score": lead_score,
            "notes": reason
        })

        return {"lead_id": lead_id, "category": category, "reason": reason}
