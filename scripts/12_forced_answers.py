"""
Step 12. Could the frontier models have answered the questions they declined?

Every "I don't know" answer of the eight frontier models (released since July 2026) to the 450 published questions is
asked again with an instruction that requires an answer. Everything else is as in step 2: OpenRouter, temperature 0,
up to 8,000 output tokens, no tools or web search. Answers go to results/forced/<model>.jsonl (re-running resumes)
and are scored with step 3:  python3 -I 03_score.py <workdir> forced

Usage:
  OPENROUTER_API_KEY=... python3 -I 12_forced_answers.py <workdir> [--pilot N] [--workers N]
"""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import requests

WD = Path(sys.argv[1])
args = sys.argv[2:]
PILOT = int(args[args.index("--pilot") + 1]) if "--pilot" in args else None
WORKERS = int(args[args.index("--workers") + 1]) if "--workers" in args else 8  # parallel calls per model
KEY = os.environ["OPENROUTER_API_KEY"]
URL = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM = ("You are answering a genomics question about the human genome unless stated otherwise. "
          "Reply with the answer only, no explanation. "
          "Always give an answer; if you are not certain, give your best guess.")

models = pd.read_csv(WD / "models.csv", parse_dates=["release_date"])
frontier = list(models.model_id[models.release_date >= "2026-07-01"])
questions = pd.read_csv(WD / "questions.csv", keep_default_na=False).set_index("qid")
sc = pd.read_csv(WD / "results/scored_raw.csv")
todo_all = sc[(sc.set == "original") & sc.model_id.isin(frontier) & (sc.outcome == "don't know")][["model_id", "qid"]]
if PILOT:
    todo_all = todo_all.groupby("model_id").head(PILOT)
out_dir = WD / ("results/forced_pilot" if PILOT else "results/forced")
out_dir.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()
print(f"{len(todo_all)} declined questions to ask again", flush=True)


def ask(model_id, qid):
    body = {"model": model_id,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": questions.loc[qid, "question"]}],
            "temperature": 0, "max_tokens": 8000, "usage": {"include": True}}
    err = None
    for attempt in range(6):
        t0 = time.time()
        try:
            r = requests.post(URL, json=body, timeout=300,
                              headers={"Authorization": f"Bearer {KEY}", "X-Title": "GeneTuring shelf life"})
            j = r.json()
            if r.status_code == 200 and j.get("choices"):
                msg = j["choices"][0]["message"]
                u = j.get("usage", {})
                return {"qid": qid, "model_id": model_id, "answer": (msg.get("content") or "").strip(),
                        "finish": j["choices"][0].get("finish_reason"),
                        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                        "cost_usd": u.get("cost"), "provider": j.get("provider"),
                        "seconds": round(time.time() - t0, 2), "error": None}
            err = j.get("error", {}).get("message", str(j)[:300])
            if r.status_code in (400, 401, 402, 403, 404):  # will not fix itself
                return {"qid": qid, "model_id": model_id, "answer": None, "error": f"{r.status_code}: {err}"}
        except Exception as e:
            err = repr(e)[:300]
        time.sleep(min(60, 3 * 2 ** attempt))
    return {"qid": qid, "model_id": model_id, "answer": None, "error": err}


def run_model(model_id):
    path = out_dir / (model_id.replace("/", "__") + ".jsonl")
    done = set()
    if path.exists():
        for line in path.open():
            rec = json.loads(line)
            if rec.get("error") is None:
                done.add(rec["qid"])
    todo = [q for q in todo_all.qid[todo_all.model_id == model_id] if q not in done]
    cost = 0.0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for fut in as_completed([pool.submit(ask, model_id, q) for q in todo]):
            rec = fut.result()
            with lock, path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            cost += rec.get("cost_usd") or 0
    print(f"{model_id}: {len(todo)} new answers, ${cost:.3f}", flush=True)
    return cost


total = 0.0
with ThreadPoolExecutor(max_workers=8) as pool:
    for c in pool.map(run_model, frontier):
        total += c
print(f"TOTAL ${total:.2f}")
