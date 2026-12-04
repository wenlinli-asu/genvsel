"""Move runs disturbed by machine sleep (or overrunning the time limit) out of a results dir,
so the resumable runner re-does them. python move_disturbed.py results/main results/main_invalid_sleep"""
import glob, json, os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for f in glob.glob(os.path.join(src, "*.json")):
    r = json.load(open(f))
    if r.get("slept_s", 0) > 5 or r["wall"] > r["time_limit"] + 30:
        print("moving", os.path.basename(f), "slept", r.get("slept_s"), "wall", r["wall"])
        shutil.move(f, os.path.join(dst, os.path.basename(f)))
