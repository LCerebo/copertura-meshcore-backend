#!/usr/bin/env python3
"""Simula un nuovo ripetitore MeshCore con una o piu' altezze d'antenna.

  py simula.py "45.54552367651256, 10.279795590132283"      (come le copia Google Maps)
  py simula.py "45.54552367651256, 10.279795590132283" --altezze 2 5 10 20 --nome "Colle"
  py simula.py --help

Confronta la copertura con quella della rete attuale e crea simulazione.html.
I parametri radio della rete sono quelli di CONFIG in copertura_meshcore_itm.py.
"""
import argparse, base64, ctypes, datetime as dt, hashlib, io, json, os, pathlib, re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from PIL import Image
import copertura_meshcore_itm as m

CACHE_SIM = pathlib.Path("cache_sim")    # separata: cache_rpt e' pubblicata e ripulita
MARGINE = 10.0    # dB sopra la soglia: sotto, il collegamento e' "al limite"


def argomenti():
    p = argparse.ArgumentParser(description="Simula un nuovo ripetitore MeshCore")
    p.add_argument("posizione", nargs="+",
                   help='"latitudine, longitudine", come le copia Google Maps')
    p.add_argument("--altezze", nargs="+", type=float, default=[2.0, 5.0, 10.0, 20.0], metavar="M",
                   help="altezze dell'antenna da terra, in metri (default 2 5 10 20)")
    p.add_argument("--nome", default="Nuovo ripetitore")
    p.add_argument("--ptx", type=float, default=m.CONFIG["ptx"],
                   help="dBm, potenza del nuovo ripetitore (default %(default)s)")
    p.add_argument("--g-tx", type=float, default=m.CONFIG["g_tx"],
                   help="dBi, antenna del nuovo ripetitore (default %(default)s)")
    p.add_argument("--itm", default=m.CONFIG["itm"], help="percorso a itm.dll o libitm.so")
    p.add_argument("--processi", type=int, default=max((os.cpu_count() or 2) // 2, 1),
                   help="(default %(default)s)")
    p.add_argument("--aggiorna", action="store_true", help="riscarica i nodi della rete")
    p.add_argument("--uscita", default="simulazione.html", help="(default %(default)s)")
    a = p.parse_args()
    # le virgolette sono facoltative: senza, la shell divide le coordinate in due
    numero = r"(-?\d+(?:\.\d+)?)"
    trovate = re.fullmatch(rf"\s*{numero}[\s,]+{numero}\s*", " ".join(a.posizione))
    if not trovate:
        p.error('posizione non valida: usa "latitudine, longitudine", per esempio "45.5455, 10.2798"')
    a.lat, a.lon = map(float, trovate.groups())
    s, w, n, e = m.CONFIG["bbox"]
    if not (s <= a.lat <= n and w <= a.lon <= e):
        p.error(f"posizione fuori dall'area: latitudine {s}-{n}, longitudine {w}-{e}")
    if not all(0.5 <= h <= 3000 for h in a.altezze):
        p.error("le altezze devono essere tra 0.5 e 3000 metri")
    a.lat, a.lon = round(a.lat, 4), round(a.lon, 4)    # come nei nomi dei file in cache
    a.altezze = sorted(set(a.altezze))
    return a


def copertura(lat, lon, c):
    """copertura_sito che scrive solo in cache_sim (gira nei processi figli)."""
    m.CACHE_RPT = CACHE_SIM
    return m.copertura_sito(lat, lon, c)


def copertura_rete(lat, lon, c):
    """Come sopra, ma riusa cache_rpt se il ripetitore e' gia' calcolato."""
    m.CACHE_RPT = pathlib.Path("cache_rpt")
    if not m.file_cache(lat, lon, c).exists():
        m.CACHE_RPT = CACHE_SIM
    return m.copertura_sito(lat, lon, c)


def incolla(zona, gx, gy, x0, y0, livello):
    """Accende in zona (origine gx, gy) i pixel coperti da livello."""
    xa, ya = max(x0, gx), max(y0, gy)
    xb = min(x0 + livello.shape[1], gx + zona.shape[1])
    yb = min(y0 + livello.shape[0], gy + zona.shape[0])
    if xa < xb and ya < yb:
        zona[ya - gy:yb - gy, xa - gx:xb - gx] |= livello[ya - y0:yb - y0, xa - x0:xb - x0] > 0


def rete_attuale(siti, c, pool):
    """(x0, y0, coperto) di tutta la rete: dalla cache o calcolata."""
    s, w, n, e = c["bbox"]
    gx0, gy0 = map(int, m.to_px(n, w, c["zoom"]))
    gx1, gy1 = map(int, m.to_px(s, e, c["zoom"]))
    chiavi = m.CHIAVI_ITM + ("ptx", "g_tx", "g_rx", "perdite", "ostacoli", "sens", "bbox")
    firma = repr([c[k] for k in chiavi] + sorted((x[1], x[2]) for x in siti))
    f = CACHE_SIM / f"rete_{hashlib.sha1(firma.encode()).hexdigest()[:10]}.npz"
    if f.exists():
        try:
            with np.load(f) as d:
                return gx0, gy0, np.unpackbits(d["rete"], axis=1, count=gx1 - gx0).astype(bool)
        except Exception:      # file rovinato (interruzione): si ricalcola
            pass
    print(f"Copertura della rete attuale ({len(siti)} siti), solo la prima volta...", flush=True)
    nuovi = [x for x in siti if not any((d / m.file_cache(x[1], x[2], c).name).exists()
                                        for d in (m.CACHE_RPT, CACHE_SIM))]
    if nuovi:
        print(f"{len(nuovi)} siti non ancora in cache", flush=True)
        m.precarica(nuovi, c["zoom"], c["raggio"] * 1000)
    rete = np.zeros((gy1 - gy0, gx1 - gx0), bool)
    for i in range(0, len(siti), 100):    # a blocchi: RAM limitata
        lavori = [pool.submit(copertura_rete, x[1], x[2], c) for x in siti[i:i + 100]]
        for lavoro in lavori:
            incolla(rete, gx0, gy0, *lavoro.result())
        print(f"  {min(i + 100, len(siti))}/{len(siti)}", flush=True)
    for vecchio in CACHE_SIM.glob("rete_*.npz"):
        vecchio.unlink()
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as out:
        np.savez_compressed(out, rete=np.packbits(rete, axis=1))
    os.replace(tmp, f)
    return gx0, gy0, rete


def collegamenti(a, siti, c):
    """Per ogni ripetitore raggiungibile: [nome, lat, lon, km, [dBm per ogni altezza]]."""
    z = c["zoom"]
    vicini = []
    for s in siti:
        d = m.dist_m(a.lat, a.lon, s[1], s[2])
        if c["unisci"] < d <= 2000 * c["raggio"]:
            n = max(round(d / c["profilo"]), 2)
            p, q = m.to_px(a.lat, a.lon, z), m.to_px(s[1], s[2], z)
            xs, ys = (np.floor(np.linspace(p[k], q[k], n + 1)).astype(np.int64) for k in (0, 1))
            vicini.append((s, d, n, xs, ys))
    tessere = {(z, int(x), int(y)) for *_, xs, ys in vicini for x, y in zip(xs // 256, ys // 256)}
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda t: m.file_tile(*t), tessere))

    itm = m.carica_itm(c["itm"])
    perdita, avvisi = ctypes.c_double(), ctypes.c_long()
    # conta la direzione piu' debole; il cavo c'e' a entrambi i capi
    bilancio = (min(a.ptx, c["ptx"]) + a.g_tx + c["g_tx"] - 2 * c["perdite"] - c["ostacoli"])
    out = []
    for s, d, n, xs, ys in vicini:
        profilo = (ctypes.c_double * (n + 3))(n, d / n, *m.quote(xs, ys, z))
        dbm = []
        for h in a.altezze:
            esito = itm(h, c["h_tx"], profilo, c["clima"], 301.0, c["freq"], 1, 15.0, 0.005, 12,
                        c["tempo"], c["luoghi"], c["situazioni"],
                        ctypes.byref(perdita), ctypes.byref(avvisi))
            if esito not in (0, 1):
                raise RuntimeError(f"ITM errore {esito}: controlla i parametri")
            dbm.append(round(bilancio - perdita.value, 1))
        if max(dbm) >= c["sens"]:
            out.append([s[0], round(s[1], 5), round(s[2], 5), round(d / 1000, 1), dbm])
    return sorted(out, key=lambda x: x[3])


def immagine(x0, y0, indici, colori, z):
    """[PNG come data URI, angoli] per L.imageOverlay; None se e' vuota."""
    righe, colonne = np.flatnonzero(indici.any(axis=1)), np.flatnonzero(indici.any(axis=0))
    if not len(righe):
        return None
    ya, yb, xa, xb = righe[0], righe[-1] + 1, colonne[0], colonne[-1] + 1
    img = Image.fromarray(np.ascontiguousarray(indici[ya:yb, xa:xb]).astype(np.uint8))
    img.putpalette(colori[:, :3].tobytes())
    buf = io.BytesIO()
    img.save(buf, "PNG", transparency=colori[:, 3].tobytes())
    return ["data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            [m.to_ll(x0 + int(xa), y0 + int(ya), z), m.to_ll(x0 + int(xb), y0 + int(yb), z)]]


def tinta(*rgba):
    return np.array([(0, 0, 0, 0), rgba], np.uint8)


def main():
    a = argomenti()
    c = dict(m.CONFIG, itm=a.itm, aggiorna=a.aggiorna)
    c["scala_min"] = max(c["scala_min"], c["sens"])
    m.carica_itm(c["itm"])
    CACHE_SIM.mkdir(exist_ok=True)
    z = c["zoom"]

    m.aggiorna_nodi(c)
    if not pathlib.Path(c["nodi"]).exists():
        raise SystemExit(f"Manca {c['nodi']} e non riesco a scaricarlo")
    nodes, _ = m.load_nodes(c["nodi"], c["h_tx"])
    visti = [n[4] for n in nodes if n[4]]
    if visti:
        print(f"Rete al {dt.datetime.fromtimestamp(max(visti)):%d/%m/%Y %H:%M} (--aggiorna per riscaricarla)")
    siti = m.unisci_siti(m.filtra_nodi(nodes, c), c["unisci"])

    m.precarica([(a.nome, a.lat, a.lon)], z, c["raggio"] * 1000)
    cx, cy = map(int, m.to_px(a.lat, a.lon, z))
    terreno = float(m.tile(z, cx // 256, cy // 256)[cy % 256, cx % 256])
    print(f"{a.nome}: {a.lat}, {a.lon}, terreno a {terreno:.0f} m", flush=True)
    with ProcessPoolExecutor(max(a.processi, 1)) as pool:
        lavori = [pool.submit(copertura, a.lat, a.lon, dict(c, h_tx=h, ptx=a.ptx, g_tx=a.g_tx))
                  for h in a.altezze]
        gx0, gy0, rete = rete_attuale(siti, c, pool)
        calcolate = [lavoro.result() for lavoro in lavori]
    link = collegamenti(a, siti, c)

    # riquadro attorno al nuovo ripetitore; le superfici contano solo la terra in Italia
    lato = int(c["raggio"] * 1000 / m.m_per_px(a.lat, z)) + 2
    x0, y0 = max(cx - lato, gx0), max(cy - lato, gy0)
    x1, y1 = min(cx + lato, gx0 + rete.shape[1]), min(cy + lato, gy0 + rete.shape[0])
    rete = rete[y0 - gy0:y1 - gy0, x0 - gx0:x1 - gx0]
    terra = m.maschera(m.carica_confini(), x0, y0, x1 - x0, y1 - y0, z, 0)
    terra = terra.repeat(8, axis=0).repeat(8, axis=1)[:y1 - y0, :x1 - x0] > 0
    km2 = np.array([(m.m_per_px(m.to_ll(0, y + 0.5, z)[0], z) / 1000) ** 2 for y in range(y0, y1)])

    risultati = []
    print("\n antenna   copertura       nuova   ripetitori")
    for i, (h, (sx, sy, livello)) in enumerate(zip(a.altezze, calcolate)):
        coperto = np.zeros_like(rete)
        incolla(coperto, x0, y0, sx, sy, livello)
        coperto &= terra
        nuova = coperto & ~rete
        totale, aggiunta = (float(x.sum(axis=1) @ km2) for x in (coperto, nuova))
        dbm = [x[4][i] for x in link if x[4][i] >= c["sens"]]
        limite = sum(x < c["sens"] + MARGINE for x in dbm)
        print(f"{h:6g} m {totale:7.0f} km2 {aggiunta:7.1f} km2   {len(dbm):4d}"
              + (f" ({limite} al limite)" if limite else ""))
        risultati.append(dict(h=h, totale=round(totale), nuova=round(aggiunta, 1),
                              ripetitori=len(dbm), limite=limite,
                              segnale=immagine(sx, sy, livello, m.colori_segnale(c), z),
                              aggiunta=immagine(x0, y0, nuova, tinta(22, 163, 74, 200), z)))

    salva_html(a, c, terreno, risultati, link, immagine(x0, y0, rete, tinta(75, 85, 99, 110), z))
    print(f"\nCreato {a.uscita}")


PAGINA = """<!DOCTYPE html>
<html lang="it"><head><meta charset="utf-8"><title>Simulazione MeshCore</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css">
<script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
__STILE__
<style>
html,body,#mappa{height:100%;margin:0}
.leaflet-image-layer{image-rendering:pixelated}
.mc{width:310px}
.mc table{width:100%;border-collapse:collapse;margin-top:8px}
.mc th{font-size:10px;font-weight:600;color:#6b7280;text-align:right;padding:3px 4px}
.mc td{text-align:right;padding:5px 4px;border-top:1px solid #e5e7eb;font-variant-numeric:tabular-nums}
.mc tbody tr{cursor:pointer}.mc tbody tr:hover{background:#f3f4f6}
.mc tbody tr.on{background:#dbeafe;font-weight:600}
</style></head><body><div id="mappa"></div>
<div class="mc" id="mc"><header><b id="nome"></b></header><main>
 <div class="op" id="dove"></div>
 <table><thead><tr><th>Antenna</th><th>Copertura</th><th>Nuova</th><th>Ripetitori</th></tr></thead>
  <tbody id="righe"></tbody></table>
 <label>Mostra</label>
 <div class="seg"><button data-v="segnale">Segnale</button><button data-v="aggiunta">Nuova</button>
  <button data-v="rete">Rete attuale</button><button data-v="link">Link</button></div>
 <div class="barra" style="background:linear-gradient(90deg,__GRAD__)"></div>
 <div class="tacche"><span>__MIN__ dBm</span><span>&ge; __MAX__</span></div>
 <div class="tacche"><span><i style="background:#16a34a"></i>nuova</span>
  <span><i style="background:#6b7280"></i>rete attuale</span></div>
 <div class="riga op"><span>Opacit&agrave;</span><input type="range" id="op" min="0" max="100" value="80"></div>
 <div class="nota">Tocca una riga per cambiare altezza. Superfici: solo terra in Italia.
  Link tratteggiati: meno di __MARGINE__ dB sopra la soglia. I ripetitori esistenti sono
  considerati a __HRETE__ m da terra. Stima, non garanzia di copertura.</div>
</main></div>
<script>
var dati = __DATI__, scelta = 0;
var acceso = {segnale: true, aggiunta: true, rete: false, link: true};
var mappa = L.map("mappa", {zoomControl: false}), strati = L.layerGroup().addTo(mappa);
function $(id) { return document.getElementById(id); }
L.control.zoom({position: "topright"}).addTo(mappa);
L.control.scale({imperial: false, position: "bottomright"}).addTo(mappa);
L.tileLayer("__SFONDO__", {maxZoom: 18, maxNativeZoom: 16,
  attribution: "Tiles &copy; Esri | ITM NTIA | Terrain Tiles AWS | MeshCore Italia"}).addTo(mappa);
L.DomEvent.disableClickPropagation($("mc"));
L.DomEvent.disableScrollPropagation($("mc"));

function testo(s) { var t = document.createElement("span"); t.textContent = s; return t; }
function numero(x, cifre) { return x.toLocaleString("it-IT", {maximumFractionDigits: cifre}); }
function disegna() {
  var r = dati.risultati[scelta];
  strati.clearLayers();
  [["rete", dati.rete], ["segnale", r.segnale], ["aggiunta", r.aggiunta]].forEach(function (v) {
    if (acceso[v[0]] && v[1])
      L.imageOverlay(v[1][0], v[1][1], {opacity: $("op").value / 100}).addTo(strati);
  });
  if (acceso.link) dati.link.forEach(function (l) {
    var dbm = l[4][scelta];
    if (dbm < dati.sens) return;
    var limite = dbm < dati.sens + dati.margine;
    var nota = testo(l[0] + " \\u00b7 " + numero(l[3], 1) + " km \\u00b7 " + numero(dbm, 0) + " dBm"
                     + (limite ? " (al limite)" : ""));
    L.polyline([dati.dove, [l[1], l[2]]], {color: limite ? "#d97706" : "#dc2626", weight: 2,
      dashArray: limite ? "5 6" : null}).bindTooltip(nota, {sticky: true}).addTo(strati);
    L.circleMarker([l[1], l[2]], {radius: 5, color: "#fff", weight: 1.5, fillColor: "#2563eb",
      fillOpacity: 1}).bindTooltip(nota.cloneNode(true)).addTo(strati);
  });
  L.circleMarker(dati.dove, {radius: 8, color: "#fff", weight: 2, fillColor: "#dc2626",
    fillOpacity: 1}).bindTooltip(testo(dati.nome)).addTo(strati);
  Array.prototype.forEach.call($("righe").rows, function (tr, i) { tr.className = i === scelta ? "on" : ""; });
  document.querySelectorAll(".seg button").forEach(function (b) {
    b.className = acceso[b.dataset.v] ? "on" : "";
  });
}
$("nome").textContent = dati.nome;
$("dove").textContent = dati.dove.join(", ") + " \\u00b7 terreno a " + dati.terreno + " m";
dati.risultati.forEach(function (r, i) {
  var tr = $("righe").insertRow();
  [numero(r.h, 1) + " m", numero(r.totale, 0) + " km\\u00b2", numero(r.nuova, 1) + " km\\u00b2",
   r.ripetitori + (r.limite ? " (" + r.limite + " al limite)" : "")].forEach(function (x) {
    tr.insertCell().textContent = x;
  });
  tr.onclick = function () { scelta = i; disegna(); };
});
document.querySelectorAll(".seg button").forEach(function (b) {
  b.onclick = function () { acceso[b.dataset.v] = !acceso[b.dataset.v]; disegna(); };
});
$("op").oninput = disegna;
var ultima = dati.risultati[dati.risultati.length - 1].segnale;
if (ultima) mappa.fitBounds(ultima[1]); else mappa.setView(dati.dove, 11);
disegna();
</script></body></html>
"""


def salva_html(a, c, terreno, risultati, link, rete):
    dati = dict(nome=a.nome, dove=[a.lat, a.lon], terreno=round(terreno), sens=c["sens"],
                margine=MARGINE, risultati=risultati, link=link, rete=rete)
    valori = {
        "__STILE__": m.STILE,
        "__GRAD__": ",".join("#%02x%02x%02x %.0f%%" % (*col, x * 100)
                             for col, x in zip(m.SCALA, m.POSIZIONI)),
        "__MIN__": f'{c["scala_min"]:.0f}', "__MAX__": f'{c["scala_max"]:.0f}',
        "__MARGINE__": f"{MARGINE:.0f}", "__HRETE__": f'{c["h_tx"]:g}',
        "__SFONDO__": m.ESRI.format("Canvas/World_Light_Gray_Base"),
        "__DATI__": json.dumps(dati).replace("<", "\\u003c"),    # per ultimo: contiene testo esterno
    }
    html = PAGINA
    for chiave, valore in valori.items():
        html = html.replace(chiave, valore)
    pathlib.Path(a.uscita).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
