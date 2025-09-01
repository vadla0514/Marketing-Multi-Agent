# example_client.py

import requests

BASE = "http://127.0.0.1:8000"

def triage(lead_id):
    r = requests.post(f"{BASE}/agents/triage/{lead_id}")
    print("\n--- Triage ---")
    print("Status:", r.status_code)
    try:
        print("JSON:", r.json())
    except Exception:
        print("Text:", r.text)

def engage(lead_id):
    r = requests.post(f"{BASE}/agents/engagement/{lead_id}")
    print("\n--- Engagement ---")
    print("Status:", r.status_code)
    try:
        print("JSON:", r.json())
    except Exception:
        print("Text:", r.text)

def optimize(campaign_id):
    
    r = requests.post(f"{BASE}/agents/optimize/{campaign_id}")
    print("\n--- Campaign Optimization ---")
    print("Status:", r.status_code)
    try:
        print("JSON:", r.json())
    except Exception:
        print("Text:", r.text)

if __name__ == "__main__":
    # Example runs (you can change IDs based on your dataset)
    triage("L0000001")
    engage("L0000001")
    optimize("CMP0001")
