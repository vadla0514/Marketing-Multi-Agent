# main.py
from fastapi import FastAPI, Request, HTTPException
import uvicorn
from memory import Memory
from lead_agent import LeadTriageAgent
from engagement_agent import EngagementAgent
from campaign_agent import CampaignOptimizationAgent

app = FastAPI(title="Marketing Multi-Agent System - Free Stack")

# Initialize memory and agents
memory = Memory()
lead_agent = LeadTriageAgent(memory)
eng_agent = EngagementAgent(memory)
opt_agent = CampaignOptimizationAgent(memory)

@app.get("/")
def root():
    return {"service": "marketing-multi-agent", "status": "ok"}

@app.post("/agents/triage/{lead_id}")
def triage(lead_id: str):
    out = lead_agent.categorize(lead_id)
    return out

@app.post("/agents/engagement/{lead_id}")
def engage(lead_id: str):
    out = eng_agent.create_personalized_message(lead_id)
    return out

@app.post("/agents/optimize/{campaign_id}")
def optimize(campaign_id: str):
    out = opt_agent.analyze_and_suggest(campaign_id)
    return out

@app.post("/reload_data")
def reload_data():
    # reinitialize memory (reload CSVs) — useful during development
    global memory, lead_agent, eng_agent, opt_agent
    memory = Memory()
    lead_agent = LeadTriageAgent(memory)
    eng_agent = EngagementAgent(memory)
    opt_agent = CampaignOptimizationAgent(memory)
    return {"status":"reloaded"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
