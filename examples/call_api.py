"""Call the running API without any extra packages (works on Windows):  python examples/call_api.py"""
import json
import urllib.request

job = {"title": "Online Typing Job",
       "description": "URGENT! Earn $3000 per week. No experience needed. Pay a refundable registration fee."}
req = urllib.request.Request("http://127.0.0.1:8000/predict", data=json.dumps(job).encode("utf-8"),
                             headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=30) as resp:
    result = json.load(resp)
print(result["label"], result["fraud_probability"], result["risk_level"])
print([f["label"] for f in result["red_flags"]])
