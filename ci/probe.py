import json, urllib.request, urllib.parse, datetime

def get(url, n=300000):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.status, r.read(n).decode("utf-8", "replace")
    except Exception as e:
        return "ERR", str(e)[:200]

lines = [str(datetime.datetime.utcnow())]
def show(title, url, n=300000, fmt=None):
    st, body = get(url, n)
    lines.append(f"== {title} [{st}]")
    if fmt and st == 200:
        try:
            lines.extend(fmt(json.loads(body)))
            return
        except Exception as e:
            lines.append("fmt err " + str(e))
    lines.append(body[:1500])

show("author NovaBenya", "https://huggingface.co/api/datasets?author=NovaBenya&limit=50", fmt=lambda d: [x["id"] for x in d])
show("tree DS02-006", "https://huggingface.co/api/datasets/NovaBenya/N-CMAPSS_DS02-006.h5/tree/main", fmt=lambda d: [f"{x['path']} {x.get('size')}" for x in d])
show("card DS02-006", "https://huggingface.co/datasets/NovaBenya/N-CMAPSS_DS02-006.h5/raw/main/README.md", 3000)
for q in ["N-CMAPSS_DS", "DS01-005", "DS03-012", "DS04", "phm 2021 data challenge", "turbofan engine degradation simulation data set 2", "NCMAPSS"]:
    show("search " + q, "https://huggingface.co/api/datasets?limit=20&search=" + urllib.parse.quote(q), fmt=lambda d: [x["id"] for x in d])
open("ci_results/probe.txt", "w").write("\n".join(lines))
print("\n".join(lines))
