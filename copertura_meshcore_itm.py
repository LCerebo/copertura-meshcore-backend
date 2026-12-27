#!/usr/bin/env python3
"""Copertura radio MeshCore con il modello ITM (Longley-Rice) della NTIA.

  py -m pip install numpy pillow requests folium
  Serve la DLL ITM (itm.dll, 64 bit) accanto allo script:
      https://github.com/NTIA/itm/releases

  py copertura_meshcore_itm.py                     (usa i valori di CONFIG)
  py copertura_meshcore_itm.py --raggio 50 --zoom 10
  py copertura_meshcore_itm.py --bbox 45 9 46 11
  py copertura_meshcore_itm.py --aggiorna          (riscarica i nodi)
  py copertura_meshcore_itm.py --help

Guida completa: LEGGIMI.md
"""
import argparse, csv, ctypes, faulthandler, functools, hashlib, io, json, math, os, pathlib, re, sys, threading, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import numpy as np
import requests
from PIL import Image

# ===== CONFIG: modifica qui, oppure usa le opzioni da riga di comando =====
CONFIG = dict(
    nodi="nodi.json",
    bbox=[35.5, 6.6, 47.1, 18.5],   # latmin lonmin latmax lonmax (Italia)
    raggio=75.0,        # km: distanza massima calcolata
    zoom=11,            # 10 = ~100 m, 11 = ~50 m, 12 = ~27 m (solo aree piccole)
    processi=3,
    freq=869.618,       # MHz default EU
    h_tx=2.0,           # m, antenna ripetitore
    h_rx=1.5,           # m, ricevitore
    ptx=20.0,           # dBm, potenza media dei ripetitori
    g_tx=2.0,          # dBi
    g_rx=2.0,          # dBi
    perdite=2.0,        # dB, cavo (come Site Planner)
    sens=-120.0,        # dBm, sotto non si colora nulla
    ostacoli=0.0,       # dB sottratti per alberi, edifici, evanescenze
    scala_min=-130.0,   # dBm, colore blu
    scala_max=-60.0,    # dBm, colore giallo
    azimut=0.5,         # gradi tra un raggio e l'altro
    passo=150.0,        # m tra due punti calcolati lungo il raggio
    profilo=75.0,      # m, campionamento del terreno
    clima=5,            # 5 = continentale temperato
    tempo=90.0, luoghi=50.0, situazioni=50.0,   # percentuali di affidabilita' ITM
    giorni=7.0,         # scarta i nodi non visti da N giorni (0 = tieni tutti)
    escludi="433",      # regex sui nomi da scartare
    unisci=100.0,       # m: apparati piu' vicini di cosi' contano come un solo sito
    itm="itm.dll",
    aggiorna=True,     # True/False = riscarica i nodi a ogni avvio
)
# ===========================================================================
TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
CACHE = pathlib.Path("dem_cache")
CACHE_RPT = pathlib.Path("cache_rpt")     # risultato ITM di ogni ripetitore
# parametri che, se cambiano, obbligano a rifare l'ITM (gli altri si applicano dopo)
CHIAVI_ITM = ("raggio", "zoom", "freq", "h_tx", "h_rx", "azimut", "passo", "profilo",
              "clima", "tempo", "luoghi", "situazioni")
R_TERRA = 6371000
SNAPSHOT = "https://livemapnew.meshcoreitalia.it/snapshot"
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"


def load_nodes(path, default_h):
    """Restituisce (lista di (nome, lat, lon, h, last_seen), collegamenti osservati)."""
    text = pathlib.Path(path).read_text(encoding="utf-8-sig")
    if path.lower().endswith(".csv"):
        return [(r["name"], float(r["lat"]), float(r["lon"]),
                 float(r.get("height") or default_h), None)
                for r in csv.DictReader(io.StringIO(text))], []
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"JSON incompleto o non valido ({e}). Scarica /snapshot per intero, "
                         "non copiarlo dall'inspector.")
    out = {}

    def walk(o, key=""):
        if isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, dict):
            loc = o.get("location") if isinstance(o.get("location"), dict) else o
            lat = loc.get("latitude", loc.get("lat"))
            lon = loc.get("longitude", loc.get("lon"))
            roles = data.get("roles", {}) if isinstance(data, dict) else {}
            role = str(o.get("device_role") or o.get("role")
                       or roles.get(o.get("device_id") or o.get("public_key") or key) or "").lower()
            if lat is not None and lon is not None:
                lat, lon = float(lat), float(lon)
                if role in ("2", "repeater") and (abs(lat) > 0.01 or abs(lon) > 0.01):
                    ident = o.get("public_key") or o.get("device_id") or key or (lat, lon)
                    out[ident] = (o.get("name") or str(ident)[:8], lat, lon, default_h,
                                  o.get("last_seen_ts") or o.get("ts"))
            else:
                for k, v in o.items():
                    walk(v, k)

    walk(data)
    edges = data.get("history_edges", []) if isinstance(data, dict) else []
    return list(out.values()), edges


def dist_m(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2)
    return 2 * R_TERRA * math.asin(math.sqrt(h))


def unisci_siti(nodes, soglia):
    """Più apparati sullo stesso traliccio contano come un solo sito."""
    siti = []
    for n in sorted(nodes, key=lambda r: -r[3]):
        if not any(dist_m(n[1], n[2], s[1], s[2]) <= soglia for s in siti):
            siti.append(n)
    return siti


def to_px(lat, lon, z):
    n = 256 * 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def to_ll(x, y, z):
    n = 256 * 2 ** z
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))), x / n * 360 - 180


def m_per_px(lat, z):
    return 40075016.7 * math.cos(math.radians(lat)) / (256 * 2 ** z)


_locale = threading.local()


def scarica(url):
    """GET con connessione riutilizzata e 4 tentativi."""
    if not hasattr(_locale, "s"):
        _locale.s = requests.Session()
    for prova in range(1, 5):
        try:
            r = _locale.s.get(url, timeout=(10, 20))
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            if prova == 4:
                raise
            print(f"  rete: {type(e).__name__}, riprovo ({prova}/3)", flush=True)
            time.sleep(2 * prova)


def file_tile(z, x, y):
    f = CACHE / f"{z}_{x}_{y}.png"
    if not f.exists():
        dati = scarica(TILES.format(z=z, x=x, y=y))
        CACHE.mkdir(exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")    # più processi: scrittura sicura
        tmp.write_bytes(dati)
        try:
            os.replace(tmp, f)
        except PermissionError:    # già creata da un altro processo
            tmp.unlink()
    return f


def precarica(siti, z, raggio):
    """Scarica in parallelo, prima del calcolo, tutte le tessere DEM che servono."""
    servono = set()
    for r in siti:
        cx, cy = to_px(r[1], r[2], z)
        n = int(raggio / m_per_px(r[1], z))
        x0, y0 = int(cx) - n, int(cy) - n
        for ty in range(y0 // 256, (y0 + 2 * n) // 256 + 1):
            for tx in range(x0 // 256, (x0 + 2 * n) // 256 + 1):
                servono.add((z, tx, ty))
    mancano = [t for t in sorted(servono) if not (CACHE / "{}_{}_{}.png".format(*t)).exists()]
    print(f"Terreno: {len(servono)} tessere, {len(mancano)} da scaricare", flush=True)
    inizio = time.monotonic()
    with ThreadPoolExecutor(8) as pool:
        lavori = [pool.submit(file_tile, *t) for t in mancano]
        for i, lavoro in enumerate(as_completed(lavori), 1):
            lavoro.result()
            if i % 50 == 0 or i == len(lavori):
                resto = (time.monotonic() - inizio) / i * (len(lavori) - i)
                print(f"  scaricate {i}/{len(lavori)} - restano circa {durata(resto)}", flush=True)


@functools.lru_cache(maxsize=512)
def tile(z, x, y):
    f = file_tile(z, x, y)
    a = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32)
    q = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    return np.maximum(q, 0)     # le tile hanno i fondali: il mare va a quota 0


_itm = None


def carica_itm(percorso):
    global _itm
    if _itm is None:
        p = pathlib.Path(percorso)
        if not p.exists():
            p = pathlib.Path(__file__).parent / percorso
        if not p.exists():
            raise SystemExit(f"Non trovo {percorso}: scaricala da https://github.com/NTIA/itm/releases")
        f = ctypes.CDLL(str(p.resolve())).ITM_P2P_TLS
        d, i = ctypes.c_double, ctypes.c_int
        f.restype = i
        f.argtypes = [d, d, ctypes.POINTER(d), i, d, d, i, d, d, i, d, d, d,
                      ctypes.POINTER(d), ctypes.POINTER(ctypes.c_long)]
        _itm = f
    return _itm


def quote(xs, ys, z):
    """Quote del terreno per matrici di pixel globali."""
    q = np.empty(xs.shape, np.float64)
    tx, ty = xs // 256, ys // 256
    chiave = tx * 1_000_000 + ty
    for k in np.unique(chiave):
        m = chiave == k
        t = tile(z, int(k) // 1_000_000, int(k) % 1_000_000)
        q[m] = t[ys[m] % 256, xs[m] % 256]
    return q


def posizione(lat, lon):
    return f"{lat:.4f}_{lon:.4f}"


def file_cache(lat, lon, c):
    firma = hashlib.sha1(repr([c[k] for k in CHIAVI_ITM]).encode()).hexdigest()[:10]
    return CACHE_RPT / f"{posizione(lat, lon)}_{firma}.npz"


def perdite_itm(lat, lon, c):
    """Attenuazione ITM (dB, 0-255) in coordinate polari: dalla cache o calcolata."""
    f = file_cache(lat, lon, c)
    if f.exists():
        try:
            with np.load(f) as d:
                return d["perdite"]
        except Exception:      # file rovinato (interruzione): si ricalcola
            pass
    itm = carica_itm(c["itm"])
    z, raggio = c["zoom"], c["raggio"] * 1000
    cx, cy = to_px(lat, lon, z)
    mpp = m_per_px(lat, z)
    ogni = max(1, round(c["passo"] / c["profilo"]))     # punti di profilo per risultato
    dp = c["passo"] / ogni
    nr = int(raggio // c["passo"])
    na = int(round(360 / c["azimut"]))
    ang = np.arange(na) * 2 * math.pi / na
    dist = np.arange(nr * ogni + 1) * dp / mpp          # in pixel
    xs = np.floor(cx + np.outer(np.cos(ang), dist)).astype(np.int64)
    ys = np.floor(cy + np.outer(np.sin(ang), dist)).astype(np.int64)
    terreno = quote(xs, ys, z)

    polare = np.zeros((na, nr + 1), np.uint8)
    buf = (ctypes.c_double * (terreno.shape[1] + 2))()
    vista = np.ctypeslib.as_array(buf)
    perdita, avvisi = ctypes.c_double(), ctypes.c_long()
    for a in range(na):
        vista[2:] = terreno[a]
        buf[1] = dp
        for r in range(1, nr + 1):
            buf[0] = r * ogni                           # ITM legge solo fin qui
            esito = itm(c["h_tx"], c["h_rx"], buf, c["clima"], 301.0, c["freq"],
                        1, 15.0, 0.005, 12, c["tempo"], c["luoghi"], c["situazioni"],
                        ctypes.byref(perdita), ctypes.byref(avvisi))
            if esito not in (0, 1):                     # 1 = riuscito con avvisi
                raise RuntimeError(f"ITM errore {esito}: controlla i parametri")
            polare[a, r] = min(max(int(round(perdita.value)), 0), 255)
    polare[:, 0] = polare[:, 1]

    CACHE_RPT.mkdir(exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as out:
        np.savez_compressed(out, perdite=polare)
    os.replace(tmp, f)
    return polare


def copertura_sito(lat, lon, c):
    """Restituisce (x0, y0, livello): livello = dBm + 200 (uint8), 0 = nessun segnale."""
    z, raggio = c["zoom"], c["raggio"] * 1000
    cx, cy = to_px(lat, lon, z)
    mpp = m_per_px(lat, z)
    n = int(raggio / mpp)
    x0, y0 = int(cx) - n, int(cy) - n
    nr = int(raggio // c["passo"])
    na = int(round(360 / c["azimut"]))
    bilancio = c["ptx"] + c["g_tx"] + c["g_rx"] - c["perdite"] - c["ostacoli"]
    minimo = c["sens"]
    polare = bilancio - perdite_itm(lat, lon, c).astype(np.float32)    # dBm

    # da coordinate polari ai pixel della mappa
    asse = np.arange(2 * n + 1, dtype=np.float32) + np.float32(x0 - cx + 0.5)
    assey = np.arange(2 * n + 1, dtype=np.float32) + np.float32(y0 - cy + 0.5)
    livello = np.zeros((2 * n + 1, 2 * n + 1), np.uint8)
    for i, dy in enumerate(assey):                      # riga per riga: poca RAM
        # interpolazione bilineare tra i raggi e i punti vicini: niente scacchi
        r = np.hypot(asse, dy) * np.float32(mpp / c["passo"])
        dentro = r <= nr
        r = r[dentro]
        t = (np.arctan2(dy, asse[dentro]) * np.float32(na / (2 * math.pi))) % na
        r0 = np.minimum(r.astype(np.int32), nr - 1)
        t0 = t.astype(np.int32)
        fr, ft = r - r0, t - t0
        t0 %= na
        t1 = (t0 + 1) % na
        dbm = ((polare[t0, r0] * (1 - fr) + polare[t0, r0 + 1] * fr) * (1 - ft)
               + (polare[t1, r0] * (1 - fr) + polare[t1, r0 + 1] * fr) * ft)
        livello[i, dentro] = np.where(dbm >= minimo,
                                      np.clip(np.rint(dbm) + 200, 1, 255), 0)
    return x0, y0, livello


def calcola(siti, c):
    args = [(s[1], s[2], c) for s in siti]
    if c["processi"] <= 1:
        for a in args:
            yield copertura_sito(*a)
        return
    with ProcessPoolExecutor(c["processi"]) as pool:
        passo = c["processi"] * 2
        for i in range(0, len(args), passo):
            yield from pool.map(copertura_sito, *zip(*args[i:i + passo]))


# palette "plasma" (matplotlib), la stessa indicata dal Meshtastic Site Planner
SCALA = tuple(tuple(bytes.fromhex(h)) for h in
              "0d0887 46039f 7201a8 9c179e bd3786 d8576b ed7953 fb9f3a fdca26 f0f921".split())
POSIZIONI = tuple(i / (len(SCALA) - 1) for i in range(len(SCALA)))    # passaggio graduale


def colori_segnale(c):
    """Tabella livello -> colore: blu (debole), viola, arancio, giallo (forte)."""
    tab = np.zeros((256, 4), np.uint8)
    t = np.clip((np.arange(256) - 200 - c["scala_min"]) / (c["scala_max"] - c["scala_min"]), 0, 1)
    for k in range(3):
        tab[:, k] = np.interp(t, POSIZIONI, [col[k] for col in SCALA])
    tab[1:, 3] = 160
    return tab


def colori_numero():
    tab = np.zeros((256, 4), np.uint8)
    tab[1] = (158, 202, 225, 150)
    tab[2] = (107, 174, 214, 160)
    tab[3:5] = (49, 130, 189, 170)
    tab[5:10] = (8, 81, 156, 180)
    tab[10:] = (84, 39, 143, 190)
    return tab


def durata(secondi):
    m, s = divmod(int(secondi), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


def salva_tessere(dati, gx0, gy0, z, colori, cartella):
    # niente cancellazione in blocco: si riscrive solo cio' che cambia
    create, scritte = set(), 0
    x0, y0 = gx0, gy0
    for liv in range(z, 4, -1):
        print(f"{cartella}: zoom {liv}", flush=True)
        h, w = dati.shape
        for ty in range(y0 // 256, (y0 + h - 1) // 256 + 1):
            for tx in range(x0 // 256, (x0 + w - 1) // 256 + 1):
                ox, oy = tx * 256 - x0, ty * 256 - y0
                xa, xb = max(ox, 0), min(ox + 256, w)
                ya, yb = max(oy, 0), min(oy + 256, h)
                blocco = np.zeros((256, 256), np.uint8)
                blocco[ya - oy:yb - oy, xa - ox:xb - ox] = dati[ya:yb, xa:xb]
                if blocco.any():
                    f = pathlib.Path(cartella, str(liv), str(tx), f"{ty}.png")
                    f.parent.mkdir(parents=True, exist_ok=True)
                    buf = io.BytesIO()
                    Image.fromarray(colori[blocco]).save(buf, "PNG")
                    nuovo = buf.getvalue()
                    create.add(f)
                    if not f.exists() or f.read_bytes() != nuovo:
                        f.write_bytes(nuovo)
                        scritte += 1
        # dimezza per il livello successivo, allineato alla griglia
        dati = np.pad(dati, ((y0 % 2, (y0 + h) % 2), (x0 % 2, (x0 + w) % 2)))
        dati = dati.reshape(dati.shape[0] // 2, 2, dati.shape[1] // 2, 2).max(axis=(1, 3))
        x0, y0 = x0 // 2, y0 // 2
    vecchie = [f for f in pathlib.Path(cartella).glob("*/*/*.png") if f not in create]
    print(f"{cartella}: {scritte} tessere scritte, {len(vecchie)} vecchie da eliminare", flush=True)
    bloccate = 0
    for i, f in enumerate(vecchie, 1):
        try:
            f.unlink()
        except OSError:
            bloccate += 1
        if i % 500 == 0:
            print(f"  eliminate {i}/{len(vecchie)}", flush=True)
    if bloccate:
        print(f"  ATTENZIONE: {bloccate} file bloccati, non eliminati")


def argomenti():
    p = argparse.ArgumentParser(description="Copertura MeshCore con ITM")
    p.add_argument("nodi", nargs="?", default=CONFIG["nodi"])
    p.add_argument("--bbox", nargs=4, type=float, default=CONFIG["bbox"],
                   metavar=("LATMIN", "LONMIN", "LATMAX", "LONMAX"))
    for nome, val in CONFIG.items():
        if nome not in ("nodi", "bbox", "aggiorna"):
            p.add_argument("--" + nome.replace("_", "-"), type=type(val), default=val,
                           help=f"(default {val})")
    p.add_argument("--aggiorna", action=argparse.BooleanOptionalAction, default=CONFIG["aggiorna"],
                   help="riscarica i nodi (--no-aggiorna per non farlo)")
    p.add_argument("--pulisci", action="store_true",
                   help="elimina dalla cache anche i calcoli fatti con parametri superati")
    return vars(p.parse_args())


def pulisci_cache(nodes, c):
    """Elimina i risultati dei ripetitori spariti (e, con --pulisci, quelli superati)."""
    if len(nodes) < 100 or not CACHE_RPT.exists():    # snapshot sospetto: non toccare
        return
    presenti = {posizione(n[1], n[2]) for n in nodes}
    firma = file_cache(0, 0, c).stem.rsplit("_", 1)[1]    # parametri attuali
    vecchi = []
    for f in CACHE_RPT.glob("*.npz"):
        dove, sua = f.stem.rsplit("_", 1)
        if dove not in presenti or (c["pulisci"] and sua != firma):
            vecchi.append(f)
    for f in vecchi:
        f.unlink()
    if vecchi:
        print(f"Cache: eliminati {len(vecchi)} file non piu' utili")


def main():
    c = argomenti()
    # la scala dei colori (e la legenda) non parte mai sotto la sensibilita'
    c["scala_min"] = max(c["scala_min"], c["sens"])
    path = pathlib.Path(c["nodi"])
    if c["aggiorna"] or not path.exists():
        try:
            dati = scarica(SNAPSHOT)
            json.loads(dati)
            path.write_bytes(dati)
            print("Nodi aggiornati")
        except (requests.RequestException, ValueError) as e:
            print(f"Aggiornamento non riuscito: {e}")

    nodes, _ = load_nodes(c["nodi"], c["h_tx"])
    pulisci_cache(nodes, c)
    visti = [r[4] for r in nodes if r[4]]
    if c["giorni"] and visti:
        limite = max(visti) - c["giorni"] * 86400
        nodes = [r for r in nodes if not r[4] or r[4] >= limite]
    if c["escludi"]:
        nodes = [r for r in nodes if not re.search(c["escludi"], r[0])]
    s, w, n_, e = c["bbox"]
    dlat = c["raggio"] / 111
    dlon = c["raggio"] / (111 * math.cos(math.radians(max(abs(s), abs(n_)))))
    nodes = [r for r in nodes if s - dlat <= r[1] <= n_ + dlat and w - dlon <= r[2] <= e + dlon]
    if not nodes:
        raise SystemExit("Nessun ripetitore trovato: controlla il file e --bbox")
    siti = unisci_siti(nodes, c["unisci"])
    print(f"{len(nodes)} apparati, {len(siti)} siti")

    z = c["zoom"]
    gx0, gy0 = map(int, to_px(n_, w, z))
    gx1, gy1 = map(int, to_px(s, e, z))
    if (gx1 - gx0) * (gy1 - gy0) > 450_000_000:
        raise SystemExit("Area troppo grande: riduci --bbox o --zoom")
    migliore = np.zeros((gy1 - gy0, gx1 - gx0), np.uint8)
    numero = np.zeros_like(migliore)

    nuovi = [x for x in siti if not file_cache(x[1], x[2], c).exists()]
    print(f"{len(nuovi)} ripetitori da calcolare, {len(siti) - len(nuovi)} gia' in cache")
    if nuovi:
        carica_itm(c["itm"])
        precarica(nuovi, z, c["raggio"] * 1000)
    print(f"Calcolo ITM su {c['processi']} processi", flush=True)
    inizio = time.monotonic()
    for i, (sito, (x0, y0, m)) in enumerate(zip(siti, calcola(siti, c)), 1):
        resto = (time.monotonic() - inizio) / i * (len(siti) - i)
        stima = f" - restano circa {durata(resto)}" if i >= min(c["processi"] * 2, len(siti)) else ""
        print(f"[{i}/{len(siti)}] {sito[0]}{stima}", flush=True)
        xa, ya = max(x0, gx0), max(y0, gy0)
        xb, yb = min(x0 + m.shape[1], gx1), min(y0 + m.shape[0], gy1)
        if xa < xb and ya < yb:
            pezzo = m[ya - y0:yb - y0, xa - x0:xb - x0]
            zona = (slice(ya - gy0, yb - gy0), slice(xa - gx0, xb - gx0))
            np.maximum(migliore[zona], pezzo, out=migliore[zona])
            numero[zona] += (pezzo > 0) & (numero[zona] < 255)

    # se la fase finale si blocca, ogni 60 s scrive dove si trova
    faulthandler.dump_traceback_later(60, repeat=True)
    print("Calcolo finito, preparo le tessere...", flush=True)
    salva_tessere(migliore, gx0, gy0, z, colori_segnale(c), "copertura_tiles/segnale")
    salva_tessere(numero, gx0, gy0, z, colori_numero(), "copertura_tiles/numero")
    print("Creo l'HTML...", flush=True)
    salva_html(siti, c, gx0, gy0, gx1, gy1)
    faulthandler.cancel_dump_traceback_later()
    print(f"Creato copertura.html in {durata(time.monotonic() - inizio)}")


def salva_html(siti, c, gx0, gy0, gx1, gy1):
    import folium
    z = c["zoom"]
    north, west = to_ll(gx0, gy0, z)
    south, east = to_ll(gx1, gy1, z)
    m = folium.Map(tiles=None)
    for nome, servizio, attivo in (("Stradale", "World_Street_Map", True),
                                   ("Rilievo", "World_Topo_Map", False)):
        folium.TileLayer(tiles=ESRI.format(servizio), attr="Tiles &copy; Esri",
                         name=nome, show=attivo).add_to(m)
    osm = folium.TileLayer("OpenStreetMap", name="OpenStreetMap (solo online)", show=False,
                           referrer_policy="strict-origin-when-cross-origin").add_to(m)
    coperture = []
    for cartella, nome, attivo in (("segnale", "Segnale migliore", True),
                                   ("numero", "Numero di ripetitori", False)):
        coperture.append(folium.TileLayer(
            tiles="copertura_tiles/" + cartella + "/{z}/{x}/{y}.png",
            attr="Stima ITM (NTIA) - terreno: Terrain Tiles (AWS) - nodi: MeshCore Italia",
            name=nome, overlay=True, show=attivo, max_zoom=18,
            min_native_zoom=5, max_native_zoom=z).add_to(m))
    layer = folium.FeatureGroup(name="Ripetitori").add_to(m)
    for nome, lat, lon, _, _ in siti:
        folium.CircleMarker(
            [lat, lon], radius=4, color="#ffffff", weight=1.5, fill=True,
            fill_color="#10b981", fill_opacity=1,
            tooltip=folium.Tooltip(nome.replace("<", "&lt;"))).add_to(layer)
    folium.LayerControl(collapsed=True).add_to(m)

    gradiente = ",".join("#%02x%02x%02x %.0f%%" % (*col, x * 100) for col, x in zip(SCALA, POSIZIONI))
    medio = (c["scala_min"] + c["scala_max"]) / 2
    numeri = "".join(
        f'<span class="mc-n"><i style="background:{col}"></i>{t}</span>' for col, t in
        (("#9ecae1", "1"), ("#6baed6", "2"), ("#3182bd", "3-4"), ("#08519c", "5-9"), ("#54278f", "10+")))
    stile = """<style>
.mc-box{position:fixed;left:12px;bottom:24px;z-index:9999;width:230px;padding:12px 14px;border-radius:12px;
 background:rgba(17,24,39,.9);color:#f3f4f6;font:12px system-ui,Segoe UI,sans-serif;
 box-shadow:0 6px 24px rgba(0,0,0,.35)}
.mc-box h4{margin:0 0 8px;font-size:13px;font-weight:600}
.mc-bar{height:10px;border-radius:5px}
.mc-tick{display:flex;justify-content:space-between;margin:4px 0 10px;color:#cbd5e1}
.mc-num{display:flex;justify-content:space-between;margin-bottom:10px}
.mc-n{display:flex;align-items:center;gap:4px}
.mc-n i{width:10px;height:10px;border-radius:50%;display:inline-block}
.mc-data{margin-top:8px;font-size:11px;color:#94a3b8}
.mc-box input{width:100%;accent-color:#10b981}
.leaflet-control-layers,.leaflet-tooltip{border-radius:10px!important;font:12px system-ui,Segoe UI,sans-serif}
.mc-btn{position:fixed;right:12px;bottom:36px;z-index:10000;border:0;border-radius:20px;padding:10px 16px;
 background:rgba(17,24,39,.9);color:#f3f4f6;font:13px system-ui,Segoe UI,sans-serif;cursor:pointer}
.mc-pulito .mc-box,.mc-pulito .leaflet-control-layers,.mc-pulito .leaflet-control-zoom{display:none}
@media (max-width:600px){.mc-box{width:180px;left:8px;padding:8px 10px;font-size:11px}}
</style>"""
    legenda = (
        '<div class="mc-box" id="mc-box"><h4>Segnale stimato (dBm)</h4>'
        f'<div class="mc-bar" style="background:linear-gradient(90deg,{gradiente})"></div>'
        f'<div class="mc-tick"><span>{c["scala_min"]:.0f}</span><span>{medio:.0f}</span>'
        f'<span>&ge; {c["scala_max"]:.0f}</span></div>'
        f'<h4>Numero di ripetitori</h4><div class="mc-num">{numeri}</div>'
        'Opacit&agrave; copertura<input type="range" id="mc-op" min="0" max="100" value="100">'
        f'<div class="mc-data">{len(siti)} ripetitori - aggiornata il '
        f'<span id="mc-data" data-t="{int(time.time() * 1000)}"></span></div></div>'
        '<button class="mc-btn" id="mc-btn">Nascondi pannelli</button>')
    mappa, gruppo, sfondo_osm = m.get_name(), layer.get_name(), osm.get_name()
    strati = ",".join(t.get_name() for t in coperture)
    script = f"""<script>
window.addEventListener("load", function () {{
  if (location.protocol === "https:") {{    // sito pubblicato: parte con OSM
    {mappa}.eachLayer(function (t) {{
      if (t._url && t._url.indexOf("arcgisonline") > -1) {mappa}.removeLayer(t);
    }});
    {sfondo_osm}.addTo({mappa});
  }}
  var box = document.getElementById("mc-box");
  L.DomEvent.disableClickPropagation(box);
  document.getElementById("mc-op").addEventListener("input", function () {{
    var v = this.value / 100;
    [{strati}].forEach(function (t) {{ t.setOpacity(v); }});
  }});
  var btn = document.getElementById("mc-btn");
  L.DomEvent.disableClickPropagation(btn);
  btn.addEventListener("click", function () {{
    var pulito = document.body.classList.toggle("mc-pulito");
    btn.textContent = pulito ? "Mostra pannelli" : "Nascondi pannelli";
  }});
  var d = document.getElementById("mc-data");    // ora italiana
  d.textContent = new Date(Number(d.dataset.t)).toLocaleString("it-IT",
    {{ timeZone: "Europe/Rome", dateStyle: "short", timeStyle: "short" }});
  function punti() {{    // puntini piccoli da lontano, grandi da vicino
    var r = Math.max(2, Math.min(7, {mappa}.getZoom() - 5));
    {gruppo}.eachLayer(function (p) {{ p.setRadius(r); p.setStyle({{weight: r < 4 ? 0.8 : 1.5}}); }});
  }}
  {mappa}.on("zoomend", punti);
  punti();
}});
</script>"""
    m.get_root().header.add_child(folium.Element(stile))
    m.get_root().html.add_child(folium.Element(legenda + script))
    m.fit_bounds([[south, west], [north, east]])
    m.save("copertura.html")


if __name__ == "__main__":
    main()
