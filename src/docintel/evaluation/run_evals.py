import json, re, time

from dotenv import load_dotenv

load_dotenv()

from langsmith import Client, evaluate

from ..agent.graph import _text, build_graph
from ..agent.llm import judge_llm

from .dataset import DATASET, get_dataset

graph = build_graph()
judge = judge_llm()

def _with_retry(fn, tries: int=3):
    for _ in range(tries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            if "per day" in msg or "RPD" in msg:
                raise
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                time.sleep(45)
            else:
                raise
    return fn()

def target(inputs: dict) -> dict:
    out = _with_retry(lambda: graph.invoke({
        "question": inputs["question"]}
    ))
    time.sleep(5)
    return {
        "answer": out["answer"],
        "route": out["route"],
        "contexts": [h.text for h in out.get("hits", [])],
        "titles": [s["title"] for s in out.get("sources", [])],
    }

def _score(prompt: str, tries: int=4) -> float:
    for attempt in range(tries):
        try:
            raw = _text(judge.invoke(prompt))
            m = re.search(r"\{.*?\}", raw, re.S)
            if m:
                time.sleep(3)
                return float(json.loads(m.group(0))["score"])
        except Exception as e:
            msg = str(e)
            wait = 30 if ("429" in msg or "rate" in msg.lower()) else 5
            print(f"judge retry {attempt + 1}: {msg[:80]}")
            time.sleep(wait)
    raise RuntimeError("judge failed after retries")

    
def correctness(
    outputs: dict,
    reference_outputs: dict
) -> dict:
    if "answer" not in outputs:
            return {"key": "correctness", "score": None}
    s = _score(
        f"Reference key facts: {reference_outputs['reference']}\n"
        f"Answer: {outputs['answer']}\n"
        'Score 1 only if the answer contains ALL the key facts. If the reference says the papers do not '
        'contain the information, score 0 if the answer supplies the requested information anyway. '
        'A reply saying the topic is outside the indexed papers, or that no information was found, counts as declining. '
        'JSON only: {"score": 0 or 1}'
    )
    return {"key": "correctness", "score": s}

def groundedness(outputs: dict) -> dict:
    if "answer" not in outputs:
        return {"key": "groundedness", "score": None}
    if not outputs["contexts"]:
        return {"key": "groundedness", "score": 1.0}
    ctx = "\n---\n".join(outputs["contexts"])[:12000]
    s = _score(
        f"Context:\n{ctx}\n\nAsnwer: {outputs['answer']}\n"
        "Score 1 if every claim in the answer is supported by the context, else 0."
        'JSON only: {"score": 0 or 1}'
    )
    return {"key": "groundedness", "score": s}

def retrieval_hit(
    outputs: dict,
    reference_outputs: dict
) -> dict:
    if "answer" not in outputs:
            return {"key": "retrieval_hit", "score": None}
    if not reference_outputs["should_answer"]:
        declined = any(
            p in outputs["answer"].lower()
            for p in ("insufficient", "no mention", "not enough", "couldn't find", "outside", "do not contain", "does not contain")
        )
        return {"key": "retrieval_hit", "score": 1.0 if (not outputs["titles"] or declined) else 0.0}
    kws = [k.lower() for k in reference_outputs["title_keywords"]]
    hit = any(any(k in t.lower() for k in kws) for t in outputs["titles"])
    return {"key": "retrieval_hit", "score": 1.0 if hit else 0.0}


def run(prefix: str = "agentic-rag-hybrid"):
    from collections import defaultdict
    client = Client()
    get_dataset(client)
    results = evaluate(
        target,
        data=DATASET,
        evaluators=[correctness, groundedness, retrieval_hit],
        experiment_prefix=prefix,
        max_concurrency=1,
    )
    scores = defaultdict(list)
    for r in results:
        for e in r["evaluation_results"]["results"]:
            scores[e.key].append(e.score)
    print({k: round(sum(v) / len(v), 2) for k, v in scores.items()})