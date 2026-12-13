#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dfs_evakuasi_gedung.py
Analisis Perbandingan Kompleksitas Algoritma Depth First Search (DFS) Iteratif
dan Rekursif dalam Traversal Graf: Pemeriksaan Jalur Evakuasi Gedung.

Model graf: ruangan = simpul (V), lorong terbuka = sisi (E).

Jalankan:  pip install matplotlib
           python dfs_evakuasi_gedung.py
Mode terminal saja: python dfs_evakuasi_gedung.py --terminal
"""

import gc
import math
import queue
import random
import statistics
import sys
import threading
import time

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:
    sys.exit("Tkinter belum terpasang. Linux: sudo apt install python3-tk")
try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
except ImportError:
    sys.exit("matplotlib belum terpasang. Jalankan: pip install matplotlib")

# --------------------------------------------------------------------------
# KONFIGURASI
# --------------------------------------------------------------------------
SEED = 42                       # seed tetap untuk pembangkit graf
REPEATS = 15                    # jumlah ulang per ukuran (minimal 5)
DEFAULT_SIZES = [1] + list(range(10, 1001, 10))   # 1,10,20,...,1000
WALL_PROB = 0.05                # peluang sisi labirin "dinding" (ditutup)
STACK_CANDIDATES_MB = (512, 256, 128, 64, 16)     # ukuran stack thread (dicoba berurutan)
BYTES_PER_FRAME = 1000          # perkiraan konservatif memori stack per pemanggilan rekursif

MAX_V = {"labirin": 200000, "linear": 200000, "kosong": 200000, "lengkap": 2000, "acak": 2000}


# --------------------------------------------------------------------------
# 1. PEMBANGKIT GRAF (adjacency list, simpul 0..V-1, tetangga terurut naik)
# --------------------------------------------------------------------------
def _finalize(adj):
    """Urutkan tetangga setiap simpul agar urutan DFS tetap dan deterministik."""
    for nb in adj:
        nb.sort()
    return adj


def count_edges(adj):
    """Hitung jumlah sisi graf tak berarah."""
    return sum(len(nb) for nb in adj) // 2


def gen_linear(V, seed=SEED):
    """Graf lorong linear 0-1-2-...-(V-1). Kedalaman DFS = V (kasus terburuk)."""
    adj = [[] for _ in range(V)]
    for i in range(V - 1):
        adj[i].append(i + 1)
        adj[i + 1].append(i)
    return _finalize(adj)


def gen_maze(V, seed=SEED):
    """Labirin grid acak: V sel pada grid; tiap sisi antar-sel tetangga
    menjadi dinding dengan peluang WALL_PROB. Hasilnya E mendekati 2V."""
    rng = random.Random(seed)
    cols = math.isqrt(V - 1) + 1 if V > 1 else 1      # = ceil(sqrt(V))
    adj = [[] for _ in range(V)]
    for u in range(V):
        c = u % cols
        if c + 1 < cols and u + 1 < V and rng.random() >= WALL_PROB:
            adj[u].append(u + 1)
            adj[u + 1].append(u)
        if u + cols < V and rng.random() >= WALL_PROB:
            adj[u].append(u + cols)
            adj[u + cols].append(u)
    return _finalize(adj)


def gen_empty(V, seed=SEED):
    """Semua lorong tertutup: E = 0 (kasus terbaik, Theta(V))."""
    return [[] for _ in range(V)]


def gen_complete(V, seed=SEED):
    """Semua ruangan saling terhubung: E = V(V-1)/2 (kasus terburuk, Theta(V^2))."""
    return [[j for j in range(V) if j != i] for i in range(V)]


def gen_random(V, seed=SEED):
    """Kasus rata-rata: tiap lorong terbuka dengan peluang 1/2, E[E] = V(V-1)/4."""
    rng = random.Random(seed)
    adj = [[] for _ in range(V)]
    for i in range(V):
        for j in range(i + 1, V):
            if rng.random() < 0.5:
                adj[i].append(j)
                adj[j].append(i)
    return adj


GENERATORS = {"acak": gen_random, "labirin": gen_maze, "linear": gen_linear, "kosong": gen_empty, "lengkap": gen_complete}


# --------------------------------------------------------------------------
# 2. ALGORITMA DFS (traversal seluruh graf; hasil = urutan kunjungan preorder)
# --------------------------------------------------------------------------
def dfs_recursive(adj, roots=None):
    """DFS rekursif murni. Mengembalikan (urutan_kunjungan, jumlah_pohon_DFS).
    roots=None -> mulai dari semua simpul 0..V-1 (menutup semua komponen)."""
    n = len(adj)
    visited = [False] * n
    order = []

    def visit(u):
        visited[u] = True
        order.append(u)
        for v in adj[u]:
            if not visited[v]:
                visit(v)

    trees = 0
    for r in (range(n) if roots is None else roots):
        if not visited[r]:
            trees += 1
            visit(r)
    return order, trees


def dfs_iterative(adj, roots=None):
    """DFS iteratif dengan stack eksplisit. Setiap elemen stack adalah iterator atas
    daftar tetangga sebuah simpul (menyimpan posisi pemindaian), sehingga urutan
    kunjungannya identik dengan versi rekursif."""
    n = len(adj)
    visited = [False] * n
    order = []
    trees = 0
    for r in (range(n) if roots is None else roots):
        if visited[r]:
            continue
        trees += 1
        visited[r] = True
        order.append(r)
        stack = [iter(adj[r])]
        while stack:
            for v in stack[-1]:             # lanjutkan pemindaian tetangga simpul teratas
                if not visited[v]:
                    visited[v] = True
                    order.append(v)
                    stack.append(iter(adj[v]))
                    break
            else:                           # tetangga habis: backtrack
                stack.pop()
    return order, trees


# Versi penghitung C(n): dipisah agar pencacah tidak ikut terukur waktunya.
# Operasi dasar: pemeriksaan "ruangan sudah dikunjungi?" (visited[x]).
def count_iterative(adj):
    visited, c = [False] * len(adj), 0
    for r in range(len(adj)):
        c += 1
        if visited[r]:
            continue
        visited[r] = True
        stack = [iter(adj[r])]
        while stack:
            for v in stack[-1]:
                c += 1
                if not visited[v]:
                    visited[v] = True
                    stack.append(iter(adj[v]))
                    break
            else:
                stack.pop()
    return c


def count_recursive(adj):
    visited, c = [False] * len(adj), 0

    def visit(u):
        nonlocal c
        visited[u] = True
        for v in adj[u]:
            c += 1
            if not visited[v]:
                visit(v)

    for r in range(len(adj)):
        c += 1
        if not visited[r]:
            visit(r)
    return c


def find_path_dfs(adj, start, targets):
    """Rute TERPENDEK ke pintu keluar dengan DFS iteratif + pemangkasan kedalaman:
    ruangan boleh dikunjungi ulang bila dicapai lewat rute yang lebih pendek.
    Terburuk O(V(V+E)), berbeda dengan traversal DFS biasa Theta(V+E)."""
    targets = set(targets)
    if start in targets:
        return [start]
    best = [len(adj)] * len(adj)
    best[start] = 0
    limit, result = len(adj), None
    stack = [(start, iter(adj[start]))]
    while stack:
        d = len(stack)                      # jarak tetangga dari ruangan asal
        for v in stack[-1][1]:
            if d < best[v] and d < limit:
                best[v] = d
                if v in targets:
                    limit, result = d, [u for u, _ in stack] + [v]
                else:
                    stack.append((v, iter(adj[v])))
                    break
        else:
            stack.pop()
    return result


def find_path_recursive(adj, start, targets):
    """Versi rekursif dari find_path_dfs; rute yang dihasilkan sama."""
    targets = set(targets)
    if start in targets:
        return [start]
    best = [len(adj)] * len(adj)
    best[start] = 0
    found = [len(adj), None]                # [panjang terbaik, rute]
    path = [start]

    def visit(u):
        d = len(path)
        for v in adj[u]:
            if d < best[v] and d < found[0]:
                best[v] = d
                path.append(v)
                if v in targets:
                    found[0], found[1] = d, list(path)
                else:
                    visit(v)
                path.pop()

    visit(start)
    return found[1]


# --------------------------------------------------------------------------
# 3. PENGUKURAN WAKTU + PENANGANAN RECURSIONERROR
# --------------------------------------------------------------------------
def run_in_big_stack(func, depth, *args):
    """Jalankan func(*args) di thread ber-stack besar dengan batas rekursi dinaikkan
    secukupnya (depth + 1000) bila stack cukup. Bila batas tidak aman dinaikkan,
    batas lama dipertahankan sehingga RecursionError muncul secara wajar (tidak crash).
    Bila thread gagal dibuat, func dijalankan di thread utama."""
    box = {}

    def target():
        try:
            box["value"] = func(*args)
        except BaseException as exc:      # diteruskan ke pemanggil
            box["error"] = exc

    old_limit = sys.getrecursionlimit()
    try:
        old_size = threading.stack_size()
    except (ValueError, RuntimeError):
        old_size = 0
    thread = None
    for mb in STACK_CANDIDATES_MB:
        size = mb * 1024 * 1024
        try:
            threading.stack_size(size)
        except (ValueError, RuntimeError):
            continue
        need = depth + 1000
        if need > old_limit and need * BYTES_PER_FRAME <= size:
            sys.setrecursionlimit(need)
        t = threading.Thread(target=target)
        try:
            t.start()
        except (RuntimeError, MemoryError):
            sys.setrecursionlimit(old_limit)
            continue
        thread = t
        break
    try:
        threading.stack_size(old_size)
    except (ValueError, RuntimeError):
        pass
    if thread is None:
        target()
    else:
        thread.join()
    sys.setrecursionlimit(old_limit)
    if "error" in box:
        raise box["error"]
    return box["value"]


def _best_time(func, adj, repeats):
    """Median waktu (detik) dari 'repeats' kali pemanggilan func(adj)."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func(adj)
        times.append(time.perf_counter() - t0)
    return min(times)      # minimum: paling sedikit terganggu proses lain


def _bench_worker(adj, do_it, do_rec, repeats):
    """Dijalankan di dalam thread ber-stack besar. 1x warm-up lalu 'repeats' kali ukur."""
    res = {"it": None, "rec": None, "rec_err": None, "order_it": None, "order_rec": None}
    gc.collect()
    gc_was_on = gc.isenabled()
    gc.disable()
    try:
        if do_it:
            res["order_it"] = dfs_iterative(adj)[0]          # warm-up
            res["it"] = _best_time(dfs_iterative, adj, repeats)
        if do_rec:
            try:
                res["order_rec"] = dfs_recursive(adj)[0]     # warm-up
                res["rec"] = _best_time(dfs_recursive, adj, repeats)
            except RecursionError:
                res["rec_err"] = "RecursionError"
            except MemoryError:
                res["rec_err"] = "MemoryError"
    finally:
        if gc_was_on:
            gc.enable()
    return res


def benchmark_graph(adj, algo, repeats=REPEATS):
    """Ukur DFS pada satu graf. algo: 'iteratif' | 'rekursif' | 'keduanya'.
    Waktu pembangkitan graf tidak termasuk."""
    do_it = algo in ("iteratif", "keduanya")
    do_rec = algo in ("rekursif", "keduanya")
    return run_in_big_stack(_bench_worker, len(adj), adj, do_it, do_rec, max(5, repeats))




def rows_to_series(rows, prefix=""):
    """Ubah baris hasil menjadi seri plot (iteratif dan/atau rekursif)."""
    out = []
    for key, name in (("it", "Iteratif"), ("rec", "Rekursif")):
        pts = [(r["V"], r[key] * 1000) for r in rows if r[key] is not None]
        if pts:
            out.append((prefix + name, [p[0] for p in pts], [p[1] for p in pts]))
    return out


# --------------------------------------------------------------------------
def parse_sizes(text, max_v):
    """Parse input size: satu angka ('100'), daftar ('1,10,20'), bentuk deret
    ('1,10,20,...,1000'), atau kosong/'default' untuk 1,10,20,...,1000.
    Melempar ValueError bila tidak valid."""
    text = text.strip().lower()
    if text in ("", "default"):
        sizes = list(DEFAULT_SIZES)
    else:
        tokens = [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]
        vals, step, ellipsis = [], None, False
        for idx, tok in enumerate(tokens):
            if tok in ("...", ".."):
                if ellipsis:
                    raise ValueError("Tanda '...' hanya boleh dipakai sekali.")
                if len(vals) < 2 or idx != len(tokens) - 2:
                    raise ValueError("Format deret: a,b,...,z (contoh 1,10,20,...,1000).")
                step = vals[-1] - vals[-2]
                if step <= 0:
                    raise ValueError("Selisih antar angka pada deret harus positif.")
                ellipsis = True
            else:
                try:
                    vals.append(int(tok))
                except ValueError:
                    raise ValueError("'%s' bukan bilangan bulat." % tok)
        if ellipsis:
            end = vals.pop()
            x = vals[-1] + step
            while x <= end:
                vals.append(x)
                x += step
        sizes = vals
    if not sizes:
        raise ValueError("Daftar ukuran kosong.")
    for v in sizes:
        if v < 1:
            raise ValueError("Ukuran V harus >= 1 (ditemukan %d)." % v)
        if v > max_v:
            raise ValueError("Ukuran V maksimum untuk jenis graf terpilih adalah %d (ditemukan %d)." % (max_v, v))
    return sorted(set(sizes))


# --------------------------------------------------------------------------
# 6. MODE STUDI KASUS: RUTE EVAKUASI PADA DENAH GRID 8x10
# --------------------------------------------------------------------------
# Legenda denah: '#' dinding, '.' ruangan/sel lorong, 'S' ruangan asal, 'E' pintu keluar.
CASE_LAYOUT = """
##########
#S.......#
#.##.###.#
#.#..#...#
#.#.##.#.#
#...#..#.#
#E#...##E#
##########
"""

# Skenario bawaan. Lorong dinyatakan sebagai pasangan sel ((baris,kolom),(baris,kolom)).
SCENARIOS = {
    "S1": {"nama": "S1 - semua lorong terbuka", "closed": []},
    "S2": {"nama": "S2 - beberapa lorong ditutup (terblokir kebakaran)",
           "closed": [((1, 4), (2, 4)), ((4, 3), (5, 3)), ((1, 7), (1, 8)), ((1, 8), (2, 8))]},
}
DIRS = ((-1, 0), (0, -1), (0, 1), (1, 0))


def parse_layout(text):
    """Ubah denah teks menjadi struktur: ukuran, matriks dinding, sel asal, pintu keluar."""
    lines = [ln for ln in text.strip().splitlines()]
    rows, cols = len(lines), len(lines[0])
    wall, start, exits = [], None, []
    for r, ln in enumerate(lines):
        if len(ln) != cols:
            raise ValueError("Denah harus berbentuk persegi panjang.")
        wall_row = []
        for c, ch in enumerate(ln):
            if ch not in "#.SE":
                raise ValueError("Karakter denah tidak dikenal: %r" % ch)
            wall_row.append(ch == "#")
            if ch == "S":
                start = (r, c)
            elif ch == "E":
                exits.append((r, c))
        wall.append(wall_row)
    if start is None or not exits:
        raise ValueError("Denah harus punya satu 'S' dan minimal satu 'E'.")
    return {"rows": rows, "cols": cols, "wall": wall, "start": start, "exits": exits}


def corridor_key(a, b):
    """Kunci lorong tak berarah antara dua sel."""
    return frozenset((a, b))


def closed_from_pairs(pairs):
    """Ubah daftar pasangan sel menjadi himpunan kunci lorong tertutup."""
    return {corridor_key(a, b) for a, b in pairs}


def build_case_graph(layout, closed):
    """Bangun graf dari denah: simpul = sel non-dinding, sisi = lorong terbuka
    antar sel bertetangga. Mengembalikan (adj, id_of, cell_of)."""
    wall, R, C = layout["wall"], layout["rows"], layout["cols"]
    cell_of = [(r, c) for r in range(R) for c in range(C) if not wall[r][c]]
    id_of = {cell: i for i, cell in enumerate(cell_of)}
    adj = [[] for _ in cell_of]
    for (r, c), u in id_of.items():
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and not wall[nr][nc]:
                if corridor_key((r, c), (nr, nc)) not in closed:
                    adj[u].append(id_of[(nr, nc)])
        adj[u].sort()
    return adj, id_of, cell_of


def analyze_scenario(layout, closed, start):
    """Jalankan DFS untuk satu keadaan denah. Menjawab: ada jalur ke pintu keluar?
    ruangan mana yang terisolasi? berapa komponen terhubung? Hasil DFS iteratif dan
    rekursif dibandingkan otomatis."""
    adj, id_of, cell_of = build_case_graph(layout, closed)
    s = id_of[start]
    exits = [id_of[e] for e in layout["exits"]]
    path = find_path_dfs(adj, s, exits)

    order_start_it, _ = dfs_iterative(adj, [s])
    reach_it, _ = dfs_iterative(adj, exits)
    full_it, comps = dfs_iterative(adj)

    identical, note = None, ""
    try:
        order_start_rec, _ = run_in_big_stack(dfs_recursive, len(adj), adj, [s])
        reach_rec, _ = run_in_big_stack(dfs_recursive, len(adj), adj, exits)
        full_rec, comps_rec = run_in_big_stack(dfs_recursive, len(adj), adj)
        identical = (order_start_it == order_start_rec and reach_it == reach_rec
                     and full_it == full_rec and comps == comps_rec)
    except RecursionError:
        note = "RecursionError pada DFS rekursif"

    reachable = set(reach_it)
    isolated = [cell_of[i] for i in range(len(adj)) if i not in reachable]
    return {
        "start": start, "exits": list(layout["exits"]),
        "path": [cell_of[i] for i in path] if path else None,
        "visit_order": [cell_of[i] for i in order_start_it],
        "isolated": isolated, "components": comps, "rooms": len(adj),
        "edges": count_edges(adj), "identical": identical, "note": note,
    }


# --------------------------------------------------------------------------
# 7. LOGIKA PENDUKUNG GUI
# --------------------------------------------------------------------------
ALGO_LABELS = {"Keduanya (iteratif & rekursif)": "keduanya",
               "Iteratif saja": "iteratif",
               "Rekursif saja": "rekursif"}
TYPE_LABELS = {
    "Semua skenario": ["labirin", "linear", "kosong", "acak", "lengkap"],
    "Gedung biasa (grid acak)": ["labirin"],
    "Koridor panjang (rekursi terdalam)": ["linear"],
    "Lorong terbuka acak 50% (rata-rata)": ["acak"],
    "Semua lorong tertutup (terbaik)": ["kosong"],
    "Semua ruangan terhubung (terburuk)": ["lengkap"],
}
TYPE_SHORT = {"acak": "Acak", "labirin": "Gedung", "linear": "Koridor", "kosong": "Tertutup", "lengkap": "Terhubung"}


def measure_one(graph_type, V, algo):
    """Bangkitkan graf (tidak diukur), ukur DFS, kembalikan satu baris hasil."""
    adj = GENERATORS[graph_type](V, SEED)
    E = count_edges(adj)
    res = benchmark_graph(adj, algo)
    same = None
    if res["order_it"] is not None and res["order_rec"] is not None:
        same = res["order_it"] == res["order_rec"]
    c_it = count_iterative(adj) if res["it"] is not None else None
    c_rec = run_in_big_stack(count_recursive, V, adj) if res["rec"] is not None else None
    ratio = res["rec"] / res["it"] if (res["it"] and res["rec"]) else None
    return {"type": graph_type, "V": V, "E": E, "C": c_it or c_rec, "c_it": c_it, "c_rec": c_rec, "it": res["it"], "rec": res["rec"],
            "rec_err": res["rec_err"], "ratio": ratio, "same": same}


def verification_text(all_rows):
    """Ringkasan verifikasi iteratif vs rekursif dan kegagalan rekursif."""
    checked = [r for r in all_rows if r["same"] is not None]
    parts = []
    if checked:
        bad = [r for r in checked if not r["same"]]
        if bad:
            parts.append("Verifikasi iteratif vs rekursif: ADA PERBEDAAN pada %s" %
                         ", ".join("%s V=%d" % (r["type"], r["V"]) for r in bad))
        else:
            parts.append("Verifikasi iteratif vs rekursif: IDENTIK pada semua %d pengukuran." % len(checked))
    failed = [r for r in all_rows if r["rec_err"]]
    if failed:
        parts.append("Rekursif gagal: " + ", ".join("%s V=%d (%s)" % (r["type"], r["V"], r["rec_err"])
                                                     for r in failed))
    return "  |  ".join(parts)


def complexity_text(rows_by_type):
    """Bandingkan C(n) terhitung dengan rumus V+2E, lalu c_op = T(n)/C(n)."""
    rows = [r for rs in rows_by_type.values() for r in rs]
    ok = all(c in (None, r["V"] + 2 * r["E"]) for r in rows for c in (r["c_it"], r["c_rec"]))
    out = ["C(n) hasil hitung = V + 2E pada semua pengukuran: %s" % ("YA" if ok else "TIDAK")]
    for key, name in (("it", "iteratif"), ("rec", "rekursif")):
        big = [r[key] / r["C"] * 1e9 for r in rows if r[key] and r["V"] >= 100]
        if big:
            out.append("c_op %s (median T/C, V>=100): %.1f ns" % (name, statistics.median(big)))
    return "\n".join(out)


ANALISIS = """ANALISIS MATEMATIS (langkah sesuai materi kuliah)

1. Ukuran input : V (ruangan) dan E (lorong terbuka).
2. Operasi dasar: perbandingan visited[x] (ruangan sudah dikunjungi?).
3. C(n) bergantung pada susunan lorong, jadi ada kasus terbaik, terburuk, rata-rata.

ITERATIF (notasi penjumlahan)
   C = SUM(r=0..V-1) 1 + SUM(u=0..V-1) SUM(j=1..deg(u)) 1
     = V + SUM deg(u) = V + 2E

REKURSIF (relasi rekurensi, solusi dengan substitusi)
   R(k) = R(k-1) + deg(u_k),  R(0) = 0
        = R(k-2) + deg(u_(k-1)) + deg(u_k) = ... = SUM deg(u_i)
   C = V (loop luar) + R(V) = V + 2E
   Contoh koridor, mulai dari ujung: R(V) = 1 + 2(V-2) + 1 = 2V-2, C = 3V-2.

KASUS
   Terbaik  (E = 0)          : C = V            Theta(V)
   Terburuk (E = V(V-1)/2)   : C = V^2          Theta(V^2)
   Rata-rata (peluang 1/2)   : C = V(V+1)/2     Theta(V^2)

PEMBUKTIAN c1.g(n) <= C <= c2.g(n), untuk n >= n0
   Terbaik  : c1 = c2 = 1, g = V,   n0 = 1
   Terburuk : c1 = c2 = 1, g = V^2, n0 = 1
   Rata-rata: c1 = 1/2, c2 = 1, g = V^2, n0 = 1
   Koridor  : c1 = 2, c2 = 3, g = V, n0 = 2
   Gedung   : 0 <= E <= 2V, jadi c1 = 1, c2 = 5, g = V, n0 = 1

Semua skenario: C(n) sama untuk iteratif dan rekursif, T(n) ~ c_op . C(n).
Yang berbeda hanya c_op. Secara umum DFS: Theta(V+E).
"""


def summary_text(name, closed, res):
    """Ringkasan teks hasil DFS untuk panel studi kasus."""
    L = [name, ""]
    cl = sorted(tuple(sorted(k)) for k in closed)
    L.append("Lorong ditutup (%d):" % len(cl))
    L.append("  " + (", ".join("(%d,%d)-(%d,%d)" % (a + b) for a, b in cl) if cl else "tidak ada"))
    L.append("")
    L.append("Ruangan asal : (%d,%d)" % res["start"])
    L.append("Pintu keluar : " + ", ".join("(%d,%d)" % e for e in res["exits"]))
    L.append("Jumlah ruangan: %d, lorong terbuka: %d" % (res["rooms"], res["edges"]))
    L.append("")
    if res["path"]:
        p = res["path"]
        L.append("Jalur ke keluar: DITEMUKAN")
        L.append("  %d ruangan (%d langkah), tiba di (%d,%d)" % (len(p), len(p) - 1, p[-1][0], p[-1][1]))
        L.append("  " + " > ".join("(%d,%d)" % c for c in p))
    else:
        L.append("Jalur ke keluar: TIDAK ADA")
        L.append("  (ruangan asal terisolasi dari semua pintu keluar)")
    L.append("")
    iso = res["isolated"]
    L.append("Ruangan terisolasi: %d" % len(iso))
    if iso:
        L.append("  " + ", ".join("(%d,%d)" % c for c in iso))
    L.append("Komponen terhubung: %d" % res["components"])
    if res["identical"] is None:
        L.append("Iteratif vs rekursif: tidak dapat diverifikasi (%s)" % res["note"])
    else:
        L.append("Iteratif vs rekursif: %s" % ("IDENTIK" if res["identical"] else "BERBEDA"))
    L.append("")
    L.append("Catatan: rute terpendek dicari dengan DFS + pemangkasan kedalaman (terburuk O(V(V+E))).")
    return "\n".join(L)


# --------------------------------------------------------------------------
# 8. APLIKASI GUI
# --------------------------------------------------------------------------
CELL, GAP, PAD = 46, 16, 24            # ukuran sel, lebar lorong, margin kanvas (piksel)
COLORS = {
    "bg": "#eceff1", "wall": "#37474f", "room": "#ffffff", "start": "#42a5f5",
    "exit": "#66bb6a", "path": "#ffd54f", "isolated": "#ef9a9a",
    "corr_open": "#90a4ae", "corr_closed": "#d32f2f", "corr_path": "#ff8f00",
}


class App(tk.Tk):
    """Jendela utama: tab Benchmark dan tab Studi Kasus."""

    def __init__(self):
        super().__init__()
        self.title("Pemeriksaan Jalur Evakuasi Gedung: DFS Iteratif vs Rekursif")
        self.geometry("1180x760")
        self.minsize(980, 640)
        nb = self.nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.tab_bench = ttk.Frame(nb)
        self.tab_case = ttk.Frame(nb)
        nb.add(self.tab_bench, text="  Benchmark  ")
        nb.add(self.tab_case, text="  Studi Kasus: Rute Evakuasi  ")
        self._build_bench()
        self._build_case()
        tab = ttk.Frame(nb, padding=8)
        nb.add(tab, text="  Analisis Matematis  ")
        box = tk.Text(tab, wrap="word", font=("Courier New", 10))
        box.insert("1.0", ANALISIS)
        box.config(state="disabled")
        box.pack(fill="both", expand=True)

    # ------------------------- TAB BENCHMARK -------------------------
    def _build_bench(self):
        """Susun widget tab benchmark: kontrol, Treeview, dan grafik matplotlib."""
        self.rows = {}                 # jenis graf -> list baris hasil
        self.running = False
        self.queue = queue.Queue()
        self.total = 0

        top = ttk.Frame(self.tab_bench, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Algoritma:").grid(row=0, column=0, sticky="w")
        self.cb_algo = ttk.Combobox(top, values=list(ALGO_LABELS), state="readonly", width=30)
        self.cb_algo.current(0)
        self.cb_algo.grid(row=0, column=1, padx=(4, 14))
        ttk.Label(top, text="Skenario gedung:").grid(row=0, column=2, sticky="w")
        self.cb_type = ttk.Combobox(top, values=list(TYPE_LABELS), state="readonly", width=28)
        self.cb_type.current(0)
        self.cb_type.grid(row=0, column=3, padx=(4, 14))
        ttk.Label(top, text="Jumlah ruangan (V):").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.ent_sizes = ttk.Entry(top, width=34)
        self.ent_sizes.insert(0, "1,10,20,...,1000")
        self.ent_sizes.grid(row=1, column=1, padx=(4, 14), pady=(6, 0), sticky="w")
        ttk.Label(top, text="(satu angka, daftar 1,10,50, atau deret 1,10,20,...,1000)").grid(
            row=1, column=2, columnspan=2, sticky="w", pady=(6, 0))
        self.btn_run = ttk.Button(top, text="Jalankan benchmark", command=self.on_run)
        self.btn_run.grid(row=0, column=4, padx=6)
        self.btn_save = ttk.Button(top, text="Simpan grafik PNG", command=self.on_save_png)
        self.btn_save.grid(row=1, column=4, padx=6, pady=(6, 0))

        stat = ttk.Frame(self.tab_bench, padding=(8, 0))
        stat.pack(fill="x")
        self.progress = ttk.Progressbar(stat, mode="determinate", length=300)
        self.progress.pack(side="left")
        self.lbl_status = ttk.Label(stat, text="Siap.")
        self.lbl_status.pack(side="left", padx=10)

        self.lbl_verify = ttk.Label(self.tab_bench, text="", padding=(8, 0, 8, 8), wraplength=1100)
        self.lbl_verify.pack(side="bottom", fill="x")

        body = ttk.PanedWindow(self.tab_bench, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=8)

        left = ttk.Frame(body)
        cols = ("jenis", "V", "E", "C", "it", "rec", "ratio")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=16)
        heads = {"jenis": ("Skenario", 95), "V": ("V", 55), "E": ("E", 70), "C": ("C(n)", 75),
                 "it": ("Iteratif (ms)", 100), "rec": ("Rekursif (ms)", 110), "ratio": ("Rasio R/I", 70)}
        for c in cols:
            self.tree.heading(c, text=heads[c][0])
            self.tree.column(c, width=heads[c][1], anchor="e" if c != "jenis" else "w")
        self.tree.tag_configure("err", foreground="#c62828")
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        body.add(left, weight=1)

        right = ttk.Frame(body)
        self.fig = Figure(figsize=(11, 6.2), dpi=100)
        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas_plot.get_tk_widget().pack(fill="both", expand=True)
        body.add(right, weight=2)
        self._draw_chart()


    def on_run(self):
        """Validasi input lalu mulai benchmark di thread terpisah (GUI tetap responsif)."""
        if self.running:
            return
        algo = ALGO_LABELS[self.cb_algo.get()]
        types = TYPE_LABELS[self.cb_type.get()]
        max_v = min(MAX_V[t] for t in types)
        try:
            sizes = parse_sizes(self.ent_sizes.get(), max_v)
        except ValueError as exc:
            messagebox.showerror("Input tidak valid", "%s\n\nMaksimum V untuk pilihan ini: %d." % (exc, max_v))
            return
        self.rows = {}
        self.tree.delete(*self.tree.get_children())
        self.lbl_verify.config(text="")
        self.total = len(types) * len(sizes)
        self.progress.config(maximum=self.total, value=0)
        self.lbl_status.config(text="Berjalan... (0/%d)" % self.total)
        self.btn_run.state(["disabled"])
        self.running = True
        self.nb.tab(1, state="disabled")     # cegah studi kasus mengganggu pengukuran
        self._draw_chart()
        print("\n%-10s %7s %9s %9s %12s %15s %7s" % ("Skenario", "V", "E", "C(n)", "Iteratif(ms)", "Rekursif(ms)", "R/I"))
        threading.Thread(target=self._bench_thread, args=(types, sizes, algo), daemon=True).start()
        self.after(100, self._poll)

    def _bench_thread(self, types, sizes, algo):
        """Thread kerja: kirim tiap baris hasil lewat queue."""
        try:
            for t in types:
                for V in sizes:
                    self.queue.put(("row", measure_one(t, V, algo)))
            self.queue.put(("done", None))
        except Exception as exc:               # jangan biarkan thread mati diam-diam
            self.queue.put(("error", "%s: %s" % (type(exc).__name__, exc)))

    def _poll(self):
        """Ambil hasil dari queue (dipanggil berkala lewat after) dan perbarui tampilan."""
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "row":
                    self._add_row(payload)
                elif kind == "done":
                    self._finish(None)
                elif kind == "error":
                    self._finish(payload)
        except queue.Empty:
            pass
        if self.running:
            self.after(100, self._poll)

    def _add_row(self, r):
        """Masukkan satu baris hasil ke Treeview dan ke penyimpanan data."""
        self.rows.setdefault(r["type"], []).append(r)
        it = "%.4f" % (r["it"] * 1000) if r["it"] is not None else "-"
        if r["rec_err"]:
            rec = r["rec_err"]
        else:
            rec = "%.4f" % (r["rec"] * 1000) if r["rec"] is not None else "-"
        ratio = "%.2fx" % r["ratio"] if r["ratio"] is not None else "-"
        print("%-10s %7d %9d %9s %12s %15s %7s" % (TYPE_SHORT[r["type"]], r["V"], r["E"], r["C"], it, rec, ratio), flush=True)
        self.tree.insert("", "end", values=(TYPE_SHORT[r["type"]], r["V"], r["E"], r["C"], it, rec, ratio),
                         tags=("err",) if r["rec_err"] else ())
        self.tree.yview_moveto(1.0)
        done = sum(len(v) for v in self.rows.values())
        self.progress.config(value=done)
        self.lbl_status.config(text="Berjalan... (%d/%d)" % (done, self.total))

    def _finish(self, error):
        """Akhiri benchmark: aktifkan tombol, tampilkan ringkasan verifikasi."""
        self.running = False
        self.nb.tab(1, state="normal")
        self._draw_chart()
        self.btn_run.state(["!disabled"])
        if error:
            self.lbl_status.config(text="Gagal: %s" % error)
            return
        self.lbl_status.config(text="Selesai (%d pengukuran)." % self.total)
        allrows = [r for rows in self.rows.values() for r in rows]
        report = verification_text(allrows) + "\n" + complexity_text(self.rows)
        print(report)
        self.lbl_verify.config(text=report)

    def _draw_chart(self):
        """Satu subplot per skenario, skala linear."""
        self.fig.clear()
        if self.running or not self.rows:
            self.fig.text(0.5, 0.5, "Mengukur..." if self.running else "Jalankan benchmark untuk melihat grafik",
                          ha="center")
        else:
            n = len(self.rows)
            for i, (t, rows) in enumerate(self.rows.items(), 1):
                ax = self.fig.add_subplot(2 if n > 1 else 1, 3 if n > 1 else 1, i)
                for label, xs, ys in rows_to_series(rows):
                    ax.plot(xs, ys, marker="o", markersize=2, linewidth=1, label=label)
                est = [r[k] / r["C"] for r in rows for k in ("it", "rec") if r[k] and r["V"] >= 100]
                if est:
                    cop = statistics.median(est) * 1000
                    ax.plot([r["V"] for r in rows], [cop * r["C"] for r in rows], "k--", linewidth=1, label="c_op x C(n)")
                ax.set_title(TYPE_SHORT[t], fontsize=10)
                ax.set_xlabel("V (ruangan)", fontsize=8)
                ax.set_ylabel("Waktu minimum (ms)", fontsize=8)
                ax.tick_params(labelsize=7)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=7)
            self.fig.tight_layout()
        self.canvas_plot.draw_idle()

    def on_save_png(self):
        """Simpan grafik yang sedang tampil ke file PNG."""
        if not self.rows:
            messagebox.showinfo("Belum ada data", "Jalankan benchmark terlebih dahulu.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")],
                                            initialfile="grafik_running_time.png")
        if path:
            try:
                self.fig.savefig(path, dpi=150)
                self.lbl_status.config(text="Grafik disimpan: %s" % path)
            except Exception as exc:
                messagebox.showerror("Gagal menyimpan", str(exc))

    # ------------------------- TAB STUDI KASUS -------------------------
    def _build_case(self):
        """Susun tab studi kasus: kanvas denah, tombol skenario, panel hasil."""
        self.layout = parse_layout(CASE_LAYOUT)
        self.closed = set()
        self.start = self.layout["start"]
        self.scenario_name = "S1 - semua lorong terbuka"
        self.items = {}

        R, C = self.layout["rows"], self.layout["cols"]
        w = 2 * PAD + C * CELL + (C - 1) * GAP
        h = 2 * PAD + R * CELL + (R - 1) * GAP

        left = ttk.Frame(self.tab_case, padding=8)
        left.pack(side="left", fill="y")
        self.cv = tk.Canvas(left, width=w, height=h, bg=COLORS["bg"], highlightthickness=1,
                            highlightbackground="#90a4ae")
        self.cv.pack()
        self.cv.bind("<Button-1>", self._on_click)
        ttk.Label(left, text="Klik balok lorong di antara dua ruangan untuk menutup/membuka.\n"
                             "Klik sebuah ruangan untuk menjadikannya ruangan asal.\n"
                             "DFS dijalankan ulang setiap kali ada perubahan.",
                  justify="left", wraplength=w).pack(anchor="w", pady=(8, 4))
        leg = ttk.Frame(left)
        leg.pack(anchor="w", pady=4)
        for i, (txt, col) in enumerate([("Dinding", COLORS["wall"]), ("Ruangan", COLORS["room"]),
                                        ("Asal", COLORS["start"]), ("Pintu keluar", COLORS["exit"]),
                                        ("Rute terpendek", COLORS["path"]), ("Terisolasi", COLORS["isolated"]),
                                        ("Lorong terbuka", COLORS["corr_open"]),
                                        ("Lorong tertutup", COLORS["corr_closed"])]):
            tk.Label(leg, text="  ", bg=col, relief="solid", borderwidth=1).grid(row=i // 4, column=(i % 4) * 2,
                                                                                   padx=(0, 3), pady=2)
            ttk.Label(leg, text=txt).grid(row=i // 4, column=(i % 4) * 2 + 1, padx=(0, 10), sticky="w")

        right = ttk.Frame(self.tab_case, padding=8)
        right.pack(side="left", fill="both", expand=True)
        btns = ttk.Frame(right)
        btns.pack(fill="x")
        ttk.Button(btns, text="S1 (semua terbuka)", command=lambda: self.load_scenario("S1")).pack(side="left")
        ttk.Button(btns, text="S2 (beberapa ditutup)", command=lambda: self.load_scenario("S2")).pack(
            side="left", padx=6)
        ttk.Button(btns, text="Buka semua", command=self.open_all).pack(side="left")
        pick = ttk.Frame(right)
        pick.pack(fill="x", pady=(8, 0))
        ttk.Label(pick, text="Cari jalur dengan:").pack(side="left")
        self.cb_case = ttk.Combobox(pick, values=["Iteratif", "Rekursif"], state="readonly", width=12)
        self.cb_case.current(0)
        self.cb_case.pack(side="left", padx=6)
        self.cb_case.bind("<<ComboboxSelected>>", lambda e: self.refresh_case())
        self.txt = tk.Text(right, wrap="word", width=50, height=30, font=("Courier New", 10), state="disabled")
        self.txt.pack(fill="both", expand=True, pady=(8, 0))
        self.refresh_case()

    def load_scenario(self, key):
        """Muat skenario bawaan S1/S2 dan jalankan DFS."""
        sc = SCENARIOS[key]
        self.closed = closed_from_pairs(sc["closed"])
        self.start = self.layout["start"]
        self.scenario_name = sc["nama"]
        self.refresh_case()

    def open_all(self):
        """Buka semua lorong (kembali seperti S1) tanpa mengubah ruangan asal."""
        self.closed = set()
        self.scenario_name = "Manual - semua lorong terbuka"
        self.refresh_case()

    def refresh_case(self):
        """Jalankan ulang DFS pada keadaan denah saat ini lalu gambar ulang."""
        self.result = analyze_scenario(self.layout, self.closed, self.start)
        self._draw_map()
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        adj, id_of, _ = build_case_graph(self.layout, self.closed)
        start, exits = id_of[self.start], [id_of[e] for e in self.layout["exits"]]
        algo = self.cb_case.get()
        finder = find_path_dfs if algo == "Iteratif" else find_path_recursive
        ms = run_in_big_stack(_best_time, len(adj), lambda a: finder(a, start, exits), adj, REPEATS) * 1000
        self.txt.insert("1.0", "Pencarian jalur %s: %.4f ms\n\n" % (algo.lower(), ms)
                        + summary_text(self.scenario_name, self.closed, self.result))
        self.txt.config(state="disabled")

    def _px(self, c):
        return PAD + c * (CELL + GAP)

    def _draw_map(self):
        """Gambar denah sebagai grid berwarna: lorong = balok di antara dua ruangan."""
        cv, lay, res = self.cv, self.layout, self.result
        R, C, wall = lay["rows"], lay["cols"], lay["wall"]
        cv.delete("all")
        self.items = {}
        path = res["path"] or []
        path_set, iso_set = set(path), set(res["isolated"])
        path_edges = {corridor_key(a, b) for a, b in zip(path, path[1:])}

        for c in range(C):
            cv.create_text(self._px(c) + CELL / 2, PAD / 2, text=str(c), fill="#546e7a")
        for r in range(R):
            cv.create_text(PAD / 2, self._px(r) + CELL / 2, text=str(r), fill="#546e7a")

        # lorong (digambar dahulu agar sel menimpa ujungnya)
        for r in range(R):
            for c in range(C):
                if wall[r][c]:
                    continue
                for dr, dc in ((0, 1), (1, 0)):
                    nr, nc = r + dr, c + dc
                    if nr >= R or nc >= C or wall[nr][nc]:
                        continue
                    key = corridor_key((r, c), (nr, nc))
                    col = (COLORS["corr_closed"] if key in self.closed else
                           COLORS["corr_path"] if key in path_edges else COLORS["corr_open"])
                    if dc:
                        x1, x2 = self._px(c) + CELL - 2, self._px(nc) + 2
                        y1, y2 = self._px(r) + CELL * 0.28, self._px(r) + CELL * 0.72
                    else:
                        y1, y2 = self._px(r) + CELL - 2, self._px(nr) + 2
                        x1, x2 = self._px(c) + CELL * 0.28, self._px(c) + CELL * 0.72
                    it = cv.create_rectangle(x1, y1, x2, y2, fill=col, outline="", tags=("conn",))
                    self.items[it] = ("conn", (r, c), (nr, nc))

        for r in range(R):
            for c in range(C):
                x, y = self._px(c), self._px(r)
                if wall[r][c]:
                    cv.create_rectangle(x, y, x + CELL, y + CELL, fill=COLORS["wall"], outline="")
                    continue
                cell = (r, c)
                if cell == self.start:
                    fill, label = COLORS["start"], "S"
                elif cell in lay["exits"]:
                    fill, label = COLORS["exit"], "E"
                elif cell in path_set:
                    fill, label = COLORS["path"], ""
                elif cell in iso_set:
                    fill, label = COLORS["isolated"], ""
                else:
                    fill, label = COLORS["room"], ""
                it = cv.create_rectangle(x, y, x + CELL, y + CELL, fill=fill, outline="#455a64", tags=("room",))
                self.items[it] = ("room", cell)
                if label:
                    cv.create_text(x + CELL / 2, y + CELL / 2, text=label, font=("Arial", 14, "bold"),
                                   fill="white", tags=("room",))
        for tag in ("conn", "room"):
            cv.tag_bind(tag, "<Enter>", lambda e: cv.config(cursor="hand2"))
            cv.tag_bind(tag, "<Leave>", lambda e: cv.config(cursor=""))

    def _on_click(self, event):
        """Tangani klik: lorong -> tutup/buka; ruangan -> jadikan ruangan asal."""
        x, y = self.cv.canvasx(event.x), self.cv.canvasy(event.y)
        hit = None
        for it in reversed(self.cv.find_overlapping(x, y, x, y)):
            if it in self.items:
                hit = self.items[it]
                break
        if hit is None:
            return
        if hit[0] == "conn":
            key = corridor_key(hit[1], hit[2])
            if key in self.closed:
                self.closed.discard(key)
            else:
                self.closed.add(key)
            self.scenario_name = "Manual (klik lorong)"
        else:
            self.start = hit[1]
            self.scenario_name = "Manual (ruangan asal diubah)"
        self.refresh_case()


def run_terminal():
    """Mode output terminal: pilih algoritma dan input size, cetak tabel."""
    print("PEMERIKSAAN JALUR EVAKUASI GEDUNG (DFS)")
    algo = {"1": "iteratif", "2": "rekursif"}.get(input("Algoritma [1] iteratif [2] rekursif [3] keduanya: ").strip(), "keduanya")
    while True:
        try:
            sizes = parse_sizes(input("Jumlah ruangan V (Enter = 1,10,...,1000): "), MAX_V["lengkap"])
            break
        except ValueError as exc:
            print("Input tidak valid:", exc)
    results = {}
    fmt = lambda x: "-" if x is None else "%.4f" % (x * 1000)
    for t in GENERATORS:
        print("\n%s\n%7s %9s %9s %14s %14s" % (TYPE_SHORT[t], "V", "E", "C(n)", "Iteratif (ms)", "Rekursif (ms)"))
        for V in sizes:
            r = measure_one(t, V, algo)
            results.setdefault(t, []).append(r)
            print("%7d %9d %9s %14s %14s" % (V, r["E"], r["C"], fmt(r["it"]), r["rec_err"] or fmt(r["rec"])))
    print()
    print(verification_text([r for rows in results.values() for r in rows]))
    print(complexity_text(results))
    print("\n" + ANALISIS)
    layout = parse_layout(CASE_LAYOUT)
    for sc in SCENARIOS.values():
        closed = closed_from_pairs(sc["closed"])
        print("\n" + summary_text(sc["nama"], closed, analyze_scenario(layout, closed, layout["start"])))


def main():
    """Jalankan aplikasi GUI."""
    if "--terminal" in sys.argv:
        run_terminal()
    else:
        App().mainloop()


if __name__ == "__main__":
    main()
