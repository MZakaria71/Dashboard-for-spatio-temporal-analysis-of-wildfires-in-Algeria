import json, io, math, urllib.request, os
import numpy as np
from PIL import Image
from shapely.geometry import shape
from shapely.ops import unary_union

OUT = os.path.dirname(os.path.abspath(__file__))
REPO = "/home/user/Dashboard-for-spatio-temporal-analysis-of-wildfires-in-Algeria"
Z = 6
LON0, LON1, LAT0, LAT1 = -9.0, 12.2, 18.8, 37.3
KX = math.cos(math.radians(28))     # equirectangular x squash
EXAG = 0.6 / 1000                   # units per metre (heavy vertical exaggeration)
BASE = 0.25
STEP = 0.1                         # grid step in degrees

def tile_xy(lon, lat):
    n = 2 ** Z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y

x0, y0 = tile_xy(LON0, LAT1); x1, y1 = tile_xy(LON1, LAT0)
tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
W = (tx1 - tx0 + 1) * 256; H = (ty1 - ty0 + 1) * 256
mosaic = np.zeros((H, W), np.float32)
for tx in range(tx0, tx1 + 1):
    for ty in range(ty0, ty1 + 1):
        url = f"https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{Z}/{tx}/{ty}.png"
        a = np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(url).read())).convert("RGB"), np.float32)
        e = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
        mosaic[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = e

lons = np.arange(LON0, LON1 + 1e-9, STEP); lats = np.arange(LAT0, LAT1 + 1e-9, STEP)
elev = np.zeros((len(lats), len(lons)), np.float32)
for j, la in enumerate(lats):
    for i, lo in enumerate(lons):
        px, py = tile_xy(lo, la)
        elev[j, i] = mosaic[min(H - 1, int((py - ty0) * 256)), min(W - 1, int((px - tx0) * 256))]
elev = np.clip(elev, 0, None)
print("elev max", elev.max())

# watertight heightfield block as OBJ
nx, ny = len(lons), len(lats)
X = (lons - lons.mean()) * KX; Y = lats - lats.mean()
v = []; f = []
idx = lambda i, j, k: k * nx * ny + j * nx + i + 1  # k=0 top, k=1 bottom
for k in (0, 1):
    for j in range(ny):
        for i in range(nx):
            v.append((X[i], Y[j], BASE + elev[j, i] * EXAG if k == 0 else 0.0))
for j in range(ny - 1):
    for i in range(nx - 1):
        a, b, c, d = idx(i, j, 0), idx(i + 1, j, 0), idx(i + 1, j + 1, 0), idx(i, j + 1, 0)
        f += [(a, b, c), (a, c, d)]
        a, b, c, d = idx(i, j, 1), idx(i + 1, j, 1), idx(i + 1, j + 1, 1), idx(i, j + 1, 1)
        f += [(a, c, b), (a, d, c)]
def wall(pts):  # pts: list of (i,j) along boundary, CCW seen from outside
    for (i, j), (i2, j2) in zip(pts, pts[1:]):
        t0, t1, b0, b1 = idx(i, j, 0), idx(i2, j2, 0), idx(i, j, 1), idx(i2, j2, 1)
        f.extend([(b0, b1, t1), (b0, t1, t0)])
wall([(i, 0) for i in range(nx)])
wall([(nx - 1, j) for j in range(ny)])
wall([(i, ny - 1) for i in range(nx - 1, -1, -1)])
wall([(0, j) for j in range(ny - 1, -1, -1)])
with open(f"{OUT}/block.obj", "w") as fh:
    fh.writelines(f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in v)
    fh.writelines(f"f {a} {b} {c}\n" for a, b, c in f)

# Algeria outline
gj = json.load(open(f"{REPO}/data/gaul_adm1.geojson"))
geom = unary_union([shape(ft["geometry"]) for ft in gj["features"]]).buffer(0.01).simplify(0.04)
if geom.geom_type == "MultiPolygon":
    geom = max(geom.geoms, key=lambda g: g.area)
pts = [((x - lons.mean()) * KX, y - lats.mean()) for x, y in list(geom.exterior.coords)[:-1]]
pts_s = ", ".join(f"({x:.4f},{y:.4f})" for x, y in pts)
print("outline pts", len(pts))

zt = lambda m: BASE + m * EXAG
bands = [  # (metres from, metres to, name, colour, roughness)
    (-1000, 300, "lowland", (0.42, 0.55, 0.30), 0.9),
    (300, 800, "plateau", (0.86, 0.72, 0.48), 0.9),
    (800, 1500, "highland", (0.68, 0.45, 0.28), 0.85),
    (1500, 9000, "summit", (0.93, 0.92, 0.90), 0.7),
]
ALG = f'load("{OUT}/block.obj") | intersect(extrude2d([{pts_s}], z0=-1, z1=6))'
lines = []
names = []
for lo, hi, n, col, r in bands:
    z0 = -1 if lo < 0 else zt(lo); z1 = zt(hi)
    lines.append(f"{n} = {ALG} | intersect(box(40, 40, {z1 - z0:.4f}) | move(0, 0, {(z0 + z1) / 2:.4f})) "
                 f'| mat("{n}", color=({col[0]},{col[1]},{col[2]}), roughness={r})')
    names.append(n)
open(f"{OUT}/algeria.sculta", "w").write("\n".join(lines) + "\n")
print("written")
