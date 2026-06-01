import os
import requests
from dotenv import load_dotenv

load_dotenv('/home/ubuntu/vashu/.env')
endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

url = f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
headers = {"Content-Type": "application/json", "api-key": api_key}
payload = {"messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 10}

try:
    print(f"Calling {url}...")
    resp = requests.post(url, headers=headers, json=payload, timeout=10)
    print("Status:", resp.status_code)
    print("Body:", resp.text)
except Exception as e:
    print("Error:", str(e))
