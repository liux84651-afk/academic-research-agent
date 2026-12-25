import requests

url = "https://api.openalex.org/works"
params = {"search": "Agentic RAG", "per-page": 3}

resp = requests.get(url, params=params, timeout=15)
print("状态码:", resp.status_code)

data = resp.json()
for p in data["results"]:
    print("-", p["title"], "|", p["publication_year"], "| 引用:", p["cited_by_count"], "|", p["doi"])