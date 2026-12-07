import json, subprocess, urllib.request, urllib.parse, datetime

def get(url, n=4000):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.status, r.read(n).decode("utf-8", "replace")
    except Exception as e:
        return "ERR", str(e)[:200]

def head(url):
    out = subprocess.run(["curl", "-sIL", "-m", "40", url], capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l.lower().startswith(("http", "content-length"))][:3]

lines = [str(datetime.datetime.utcnow())]
lines.append("== HuggingFace datasets")
for q in ["ncmapss", "n-cmapss", "cmapss", "turbofan run-to-failure"]:
    st, body = get("https://huggingface.co/api/datasets?limit=15&search=" + urllib.parse.quote(q), 200000)
    lines.append(f"-- {q} [{st}]")
    try:
        for d in json.loads(body):
            lines.append(f"{d['id']} dl={d.get('downloads')}")
    except Exception:
        lines.append(body[:150])
lines.append("== catalog.data.gov")
st, body = get("https://catalog.data.gov/api/3/action/package_search?q=N-CMAPSS&rows=8", 300000)
lines.append(str(st))
try:
    for r in json.loads(body)["result"]["results"]:
        lines.append(r["title"] + " | " + str([x.get("url") for x in r.get("resources", [])][:3]))
except Exception:
    lines.append(body[:200])
lines.append("== S3 NASA objects")
for u in [
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
    "https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip",
    "https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip",
]:
    lines.append(u + " -> " + str(head(u)))
lines.append("== ETH search")
st, body = get("https://www.research-collection.ethz.ch/server/api/discover/search/objects?query=N-CMAPSS&size=5", 1500)
lines.append(str(st) + " " + body[:700])
open("ci_results/probe.txt", "w").write("\n".join(lines))
print("\n".join(lines))
