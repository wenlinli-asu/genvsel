"""Write structure-blind copies of instances for arm A6b.

Variables are renamed v0, v1, ... and constraints c0, c1, ... in order of first appearance, so
the column and row order SCIP sees is unchanged (only names differ). The .json is {} and the
.txt is empty, so neither the prompt nor the generated code gets any problem data.

python make_anon_lp.py instances/cflss_main instances/cflss_main_anon
"""
import glob
import json
import os
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
VAR = re.compile(r"\b[xy](?:_\d+)+\b")
CON = re.compile(r"^ ([A-Za-z_][A-Za-z0-9_]*):", re.M)
for lp in sorted(glob.glob(os.path.join(src, "*.lp"))):
    text = open(lp).read()
    vmap = {}
    text = VAR.sub(lambda m: vmap.setdefault(m.group(0), f"v{len(vmap)}"), text)
    cmap = {}
    text = CON.sub(lambda m: " " + cmap.setdefault(m.group(1), f"c{len(cmap)}") + ":"
                   if m.group(1) != "obj" else m.group(0), text)
    stem = os.path.join(dst, os.path.basename(lp)[:-3])
    open(stem + ".lp", "w").write(text)
    json.dump({}, open(stem + ".json", "w"))
    open(stem + ".txt", "w").write("")
    print(stem, len(vmap), "vars", len(cmap), "cons")
