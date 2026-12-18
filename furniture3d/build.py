# Wall unit (TV cabinet) from photo. Units: metres. x = width, y = depth (front is -y), z = up.
import os
OUT = os.path.dirname(os.path.abspath(__file__))
WOOD = 'mat("ash", color=(0.80,0.74,0.66), roughness=0.7)'
CREAM = 'mat("cream", color=(0.95,0.93,0.85), roughness=0.5)'
GLASS = 'mat("glass", color=(0.70,0.74,0.78), metallic=0.1, roughness=0.15)'
METAL = 'mat("handle", color=(0.75,0.75,0.75), metallic=0.9, roughness=0.3)'
DARK = 'mat("back", color=(0.62,0.58,0.53), roughness=0.8)'

def bx(x0, x1, y0, y1, z0, z1):
    return f"box({x1-x0:.3f},{y1-y0:.3f},{z1-z0:.3f}) | move({(x0+x1)/2:.3f},{(y0+y1)/2:.3f},{(z0+z1)/2:.3f})"

L = []
def part(name, base, cuts=(), mat=WOOD):
    s = f"{name} = {base}"
    for c in cuts:
        s += f" | cut({c})"
    L.append(s + f" | {mat}")

H = 2.20; T = 0.02  # height, panel thickness
# left wardrobe
part("wardrobe", bx(0.00, 0.45, -0.55, 0, 0, 2.10))
part("wardrobe_handle", bx(0.40, 0.415, -0.57, -0.55, 0.95, 1.40), mat=METAL)
# TV section frame and back panel
part("tv_frame", bx(0.45, 1.40, -0.30, 0, 0.45, 2.15),
     [bx(0.47, 1.40, -0.31, -0.02, 0.45, 2.13)])
part("tv_back", bx(0.47, 1.40, -0.03, -0.02, 0.45, 2.13), mat=DARK)
part("top_shelf", bx(0.47, 1.40, -0.30, 0, 1.93, 1.95))
# glass wall cabinet
part("glass_cab", bx(0.47, 1.40, -0.32, -0.03, 1.50, 1.82),
     [bx(0.52, 1.35, -0.33, -0.30, 1.55, 1.77)])
part("glass_pane", bx(0.52, 1.35, -0.315, -0.305, 1.55, 1.77), mat=GLASS)
part("glass_handle", bx(0.80, 1.07, -0.34, -0.32, 1.52, 1.535), mat=METAL)
# low TV bench: two open niches above two drawers
part("bench", bx(0.45, 1.95, -0.55, 0, 0.02, 0.45),
     [bx(0.48, 1.18, -0.56, -0.02, 0.33, 0.43), bx(1.21, 1.92, -0.56, -0.02, 0.33, 0.43)])
for i, (a, b) in enumerate([(0.46, 1.195), (1.205, 1.94)]):
    part(f"drawer{i}", bx(a, b, -0.565, -0.55, 0.03, 0.32))
# right column A (sits on bench): 2 cream doors + open niche
part("colA", bx(1.40, 1.95, -0.40, 0, 0.45, H),
     [bx(1.42, 1.93, -0.41, -0.02, 0.47, 0.76)])
part("colA_door_lo", bx(1.405, 1.945, -0.42, -0.40, 0.77, 1.48), mat=CREAM)
part("colA_door_hi", bx(1.405, 1.945, -0.42, -0.40, 1.49, H - 0.03), mat=CREAM)
# right column B (floor standing): drawer, open niche, 2 cream doors
part("colB", bx(1.95, 2.50, -0.40, 0, 0, H),
     [bx(1.97, 2.48, -0.41, -0.02, 0.45, 0.70)])
part("colB_drawer", bx(1.955, 2.495, -0.42, -0.40, 0.03, 0.44))
part("colB_handle", bx(2.10, 2.35, -0.44, -0.42, 0.38, 0.395), mat=METAL)
part("colB_door_lo", bx(1.955, 2.495, -0.42, -0.40, 0.71, 1.46), mat=CREAM)
part("colB_door_hi", bx(1.955, 2.495, -0.42, -0.40, 1.47, H - 0.03), mat=CREAM)
# top cap over right columns
part("top_cap", bx(1.38, 2.52, -0.42, 0, H, H + 0.025))

open(f"{OUT}/meuble.sculta", "w").write("\n".join(L) + "\n")
