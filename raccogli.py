"""Salva un campione dei collegamenti tra ripetitori (ultime 6 ore dello snapshot)."""
import datetime as dt, gzip, json, pathlib, sys
import requests

URL = "https://livemapnew.meshcoreitalia.it/snapshot"
DIR = pathlib.Path("traffico")
GIORNI = 30    # storico conservato

if len(sys.argv) > 1:    # per provare con un file locale: py raccogli.py nodi.json
    dati = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
else:
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    dati = r.json()

# solo estremi e conteggio: niente identificativi ne' dettagli dei pacchetti
archi = [[*e["a"], *e["b"], e["count"]] for e in dati.get("history_edges", []) if e.get("count")]
if not archi:
    raise SystemExit("Nessun collegamento nello snapshot: campione non salvato")

adesso = dt.datetime.now(dt.timezone.utc)
DIR.mkdir(exist_ok=True)
nome = DIR / f"{adesso:%Y%m%d-%H%M}.json.gz"
with gzip.open(nome, "wt", encoding="utf-8") as f:
    json.dump(archi, f, separators=(",", ":"))

limite = f"{adesso - dt.timedelta(days=GIORNI):%Y%m%d-%H%M}"
for vecchio in DIR.glob("*.json.gz"):
    if vecchio.name[:13] < limite:
        vecchio.unlink()
print(f"{len(archi)} collegamenti salvati in {nome} ({nome.stat().st_size // 1024} KB)")
