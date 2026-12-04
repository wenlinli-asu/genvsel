"""Re-identification probe: can a model tell what problem an A6-anonymised instance is?

Each model gets exactly the A6 prompt context (system prompt, anonymised data fields with shapes,
a solver-state block, the heuristic tool contract) and is asked to name the problem class.
No NL, no family name, no field names, no variable-meaning text.

python probe_identify.py results/identify_probe.jsonl model1 model2 ...
ASU_CREATEAI_TOKEN must be set; it is never printed.
"""
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import openai

import policies

QUESTION = ("\n\n## Question (do NOT write code)\nBased only on the information above, what kind of "
            "optimization problem do you think this instance is? Name the most likely standard "
            "problem class and any variant details you can infer, and say which evidence you used. "
            'Reply with only a JSON object: {"problem_class": <short name>, "variant_details": '
            '<one sentence>, "evidence": <one sentence>, "confidence": <0-1>}')


def anon_prompt(stem):
    d = json.load(open(stem + ".json"))
    data = {f"d{i}": v for i, (k, v) in enumerate(
        (k, v) for k, v in d.items() if k not in ("family", "var_names"))}
    snap = dict(t=60, time_limit=900, primal=40000.0, dual=34000.0, gap=0.176, nodes=12,
                since_improve=20, root_lp_obj=33500.0, root_frac=410, n_int=len(data["d7"]) *
                len(data["d7"][0]) + len(data["d6"]), improvements=[[5.0, 52000.0, "scip"],
                                                                   [40.0, 40000.0, "scip"]],
                history=[], nl="", data=data, heur_time=60)
    return policies.context_text(snap, include_nl=False) + "\n\n" + policies.TOOLS_DOC + QUESTION


def grade(text):
    t = (text or "").lower()
    fam = any(w in t for w in ("facility", "facilities", "warehouse", "plant location",
                               "location problem", "location-allocation", "location allocation"))
    cap = "capacit" in t
    ss = bool(re.search(r"single[- ]sourc|single[- ]assign|exactly one (open )?facilit", t))
    return dict(family_ok=fam, capacitated=cap, single_source=ss)


def main():
    out, models = sys.argv[1], sys.argv[2:]
    stems = sorted(p[:-3] for p in glob.glob("instances/cflss_main/*.lp"))
    client = openai.OpenAI(base_url="https://api-main.aiml.asu.edu/v1",
                           api_key=os.environ["ASU_CREATEAI_TOKEN"], timeout=300)
    jobs = [(m, s) for m in models for s in stems]

    def one(job):
        m, s = job
        t0 = time.time()
        try:
            r = client.chat.completions.create(
                model=m, max_tokens=4000,
                messages=[{"role": "system", "content": policies.SYSTEM},
                          {"role": "user", "content": anon_prompt(s)}])
            text = r.choices[0].message.content
            usage = (r.usage.prompt_tokens, r.usage.completion_tokens) if r.usage else None
            err = None
        except Exception as e:
            text, usage, err = None, None, f"{type(e).__name__}: {str(e)[:200]}"
        rec = dict(model=m, instance=os.path.basename(s), text=text, usage=usage, error=err,
                   latency=round(time.time() - t0, 1), **grade(text))
        print(m, rec["instance"], "ERR" if err else "", rec["family_ok"], rec["capacitated"],
              rec["single_source"], flush=True)
        return rec

    with ThreadPoolExecutor(4) as ex:
        recs = list(ex.map(one, jobs))
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
