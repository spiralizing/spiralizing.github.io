import math, sys
out = sys.argv[1]
T, PK = "#1A9CA8", "#DA1884"
P, GAP, HALF = 10, 9, 400           # period, half-gap around the centre, half-width (units)
def fret(x):   return f"M{x:g},6H{x+1:g}V5H{x+2:g}V4H{x+3:g}V1H{x+8:g}V5H{x+5:g}V3H{x+6.5:g}"
def fretM(x):  return f"M{x+8:g},6H{x+7:g}V5H{x+6:g}V4H{x+5:g}V1H{x:g}V5H{x+3:g}V3H{x+1.5:g}"
def spiral(cx, cy, turns, k, ph=0, n=160):
    pts = []
    for i in range(n + 1):
        t = i / n * turns * 2 * math.pi; r = 0.25 + k * t
        pts.append(f"{cx + r*math.cos(t+math.pi+ph):.2f},{cy + r*math.sin(t+math.pi+ph):.2f}")
    return "M" + "L".join(pts)
teal, pink = [], []
j = 0; x = -GAP - P
while x > -HALF - P:
    (pink if j % 2 else teal).append(fret(x + 2)); x -= P; j += 1
j = 0; x = GAP
while x < HALF:
    (pink if j % 2 else teal).append(fretM(x)); x += P; j += 1
base = f"M{-HALF},6H-8.6M8.6,6H{HALF}"
header = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-HALF} -2.4 {2*HALF} 11.6" width="{4*HALF}" height="23.2">
<g fill="none" stroke-width=".6" stroke-linecap="square"><path stroke="{T}" d="{''.join(teal)}{base}"/><path stroke="{PK}" d="{''.join(pink)}"/></g>
<g fill="none" stroke-width=".55" stroke-linecap="round"><path stroke="{T}" d="{spiral(0,3.5,1.55,.55)}"/><path stroke="{PK}" d="{spiral(0,3.5,1.55,.55,math.pi)}"/></g>
</svg>'''
tile = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0.5 10 6.1" width="20" height="12.2"><g fill="none" stroke="{T}" stroke-width=".6" stroke-linecap="square"><path d="{fret(0)}"/><path d="M0,6H10"/></g></svg>'''
open(f"{out}/fret_e.svg", "w").write(header)
open(f"{out}/fret_line.svg", "w").write(tile)
