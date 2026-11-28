"""
Step 2. Ask every model every question through OpenRouter.

- One call per question, no tools, no web search, temperature 0 where the model accepts it.
- The same short instruction for every model. It allows "I don't know", so a model that
  knows it cannot answer is not forced to guess.
- Answers are appended to results/raw/<model>.jsonl as they arrive; re-running the script
  skips questions that already have an answer, so a crash or a stop costs nothing.

Usage:
  OPENROUTER_API_KEY=... python3 -I 02_run_models.py <workdir> [--pilot N] [--models id1,id2] [--v2]
"""
import json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import requests

WD = Path(sys.argv[1])
args = sys.argv[2:]
PILOT = int(args[args.index("--pilot") + 1]) if "--pilot" in args else None
ONLY = args[args.index("--models") + 1].split(",") if "--models" in args else None

KEY = os.environ["OPENROUTER_API_KEY"]
URL = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM = ("You are answering a genomics question about the human genome unless stated otherwise. "
          "Reply with the answer only, no explanation. "
          "If you do not know the answer, reply exactly: I don't know.")

V2 = "--v2" in args  # the harder question set built by 07_v2_questions.py
questions = pd.read_csv(WD / ("questions_v2.csv" if V2 else "questions.csv"), keep_default_na=False)
models = pd.read_csv(WD / "models.csv")
if ONLY:
    models = models[models.model_id.isin(ONLY)]
if PILOT:  # a few questions per task, for a cost check
    questions = questions[questions.set == ("v2" if V2 else "original")].groupby("task").head(PILOT)

out_dir = WD / (("results/pilot" if PILOT else "results/raw") + ("_v2" if V2 else ""))
out_dir.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()


def ask(model_id, q):
    body = {"model": model_id,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": q.question}],
            "temperature": 0,
            "max_tokens": 8000,
            "usage": {"include": True}}
    for attempt in range(6):
        t0 = time.time()
        try:
            r = requests.post(URL, json=body, timeout=300,
                              headers={"Authorization": f"Bearer {KEY}",
                                       "X-Title": "GeneTuring shelf life"})
            j = r.json()
            if r.status_code == 200 and j.get("choices"):
                msg = j["choices"][0]["message"]
                u = j.get("usage", {})
                return {"qid": q.qid, "model_id": model_id, "answer": (msg.get("content") or "").strip(),
                        "finish": j["choices"][0].get("finish_reason"),
                        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                        "cost_usd": u.get("cost"), "provider": j.get("provider"),
                        "seconds": round(time.time() - t0, 2), "error": None}
            err = j.get("error", {}).get("message", str(j)[:300])
            if r.status_code in (400, 401, 402, 403, 404):  # will not fix itself
                return {"qid": q.qid, "model_id": model_id, "answer": None, "error": f"{r.status_code}: {err}"}
        except Exception as e:
            err = repr(e)[:300]
        time.sleep(min(60, 3 * 2 ** attempt))
    return {"qid": q.qid, "model_id": model_id, "answer": None, "error": err}


def run_model(model_id):
    path = out_dir / (model_id.replace("/", "__") + ".jsonl")
    done = set()
    if path.exists():
        for line in path.open():
            rec = json.loads(line)
            if rec.get("error") is None:
                done.add(rec["qid"])
    todo = [q for q in questions.itertuples() if q.qid not in done]
    cost = 0.0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(ask, model_id, q) for q in todo]):  # saved as each one arrives
            rec = fut.result()
            with lock, path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            cost += rec.get("cost_usd") or 0
    print(f"{model_id}: {len(todo)} new answers, ${cost:.3f}", flush=True)
    return cost


total = 0.0
with ThreadPoolExecutor(max_workers=11) as pool:  # several models at once
    for c in pool.map(run_model, models.model_id):
        total += c
print(f"TOTAL ${total:.2f}")
