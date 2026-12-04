# Generate vs. Select pilot

Question: inside one running MILP solve, does an LLM that **writes new heuristic code**
(from live solver state + the natural-language problem description) beat an LLM that
**picks from a fixed menu** of heuristics, under the same inputs, the same async loop and the
same spare CPU core?

## Layout
| file | role |
|---|---|
| `gen_instances.py` | set cover / capacitated facility location generators (Gasse et al. 2019 style); writes `.lp`, `.json` data, `.txt` NL description |
| `run.py` | one run: SCIP on core 1, controller thread asks the policy, executor runs the heuristic on core 2, improving solutions are injected into the live solve |
| `exec_heur.py`, `heurtools.py` | executor subprocess and the tool API every heuristic gets (`submip`, `complete`, ...) |
| `menu.py` | the fixed menu (RENS, RINS, local branching, random LNS), written in the same format generated code must use |
| `policies.py` | arms and the shared prompt context |
| `llm.py` | LLM backends (Anthropic SDK default; OpenAI-compatible; local `claude -p`) |
| `analyze.py` | primal integral (SGM), final gap, injected improvements |

## Arms
| arm | worker core runs | LLM |
|---|---|---|
| A0 | nothing (default SCIP) | no |
| A0w | random LNS forever (controls for the extra core) | no |
| A7 | hand-written rule picks from menu | no |
| A2 | LLM picks from menu + params | yes |
| A4 | LLM writes new heuristic code, sees its previous code + outcome | yes |
| A5 | A4 without the NL description | yes |

A2/A4/A5 receive the identical context (`policies.context_text`); only the output space differs.
Every decision cycle lasts at least `--min_cycle` seconds for every arm.

## Running
```bash
.venv/bin/python gen_instances.py --family cfl --n 10 --customers 400 --seed 3 --out instances/cfl_hard
./run_pilot_nollm.sh                       # A0, A0w, A7
export ANTHROPIC_API_KEY=...               # or LLM_BACKEND=openai_compat + LLM_BASE_URL + LLM_API_KEY
./run_pilot_llm.sh                         # A2, A4, A5
.venv/bin/python analyze.py results/pilot
```
Note: generated code is executed locally (in a subprocess with a time limit, not a hardened sandbox).
