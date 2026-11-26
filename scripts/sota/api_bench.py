"""Run the 90-crop verifier benchmark (claude_sample.py) through the Mistral API (public crops).

Mistral Large 4 exposes no log-probabilities ("Logprobs are not enabled for this model",
checked 2026-11-02) and GLM 5.3 flash reasons before answering, so both give a verbal answer:
JSON {"answer": "yes"|"no", "p_yes": float}. Usage is appended to api_usage.jsonl.

Usage: uv run python scripts/sota/api_bench.py MODEL OUT_NAME   (e.g. mistral-large-4 mistral)
Writes claude_bench/answers_<OUT_NAME>.json, scored by claude_score.py with the others.
"""

from __future__ import annotations

import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from expand_names import mistral_key

R = Path(__file__).resolve().parents[2] / "research" / "rf100vl_sota"
B = R / "claude_bench"
SUFFIX = (
    '\nReply with JSON only: {"answer": "yes" or "no", "p_yes": your probability from 0 to 1 '
    "that the answer is yes}."
)


def ask(model: str, q: dict) -> tuple[dict, dict]:
    b64 = base64.b64encode((B / q["crop"]).read_bytes()).decode()
    body = {
        "model": model,
        "temperature": 0,
        "top_p": 1,  # the API refuses greedy sampling with its default top_p
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": f"data:image/jpeg;base64,{b64}"},
                    {"type": "text", "text": q["question"] + SUFFIX},
                ],
            }
        ],
    }
    for attempt in range(5):
        try:
            r = httpx.post(
                "https://api.mistral.ai/v1/chat/completions",
                json=body,
                timeout=300,
                headers={"Authorization": f"Bearer {mistral_key()}"},
            )
            d = r.json()
            if "choices" not in d:  # e.g. 429 rate limit: keep the API's message
                raise RuntimeError(f"HTTP {r.status_code}: {str(d)[:200]}")
            content = d["choices"][0]["message"]["content"]
            if isinstance(content, list):  # reasoning models: thinking chunks + text chunks
                content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
            a = json.loads(content[content.find("{") : content.rfind("}") + 1])
            ans = {
                "id": q["id"],
                "answer": str(a["answer"]).strip().lower(),
                "p_yes": float(a["p_yes"]),
            }
            return ans, d.get("usage", {})
        except Exception as exc:  # retried; a failure after 5 tries stops the run
            err = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(5 * 2**attempt)
    raise RuntimeError(f"item {q['id']}: {err}")


def main() -> None:
    model, name = sys.argv[1], sys.argv[2]
    qs = json.loads((B / "questions.json").read_text())
    with ThreadPoolExecutor(2) as pool:  # the API rate-limits more parallel requests
        out = list(pool.map(lambda q: ask(model, q), qs))
    answers = sorted((a for a, _ in out), key=lambda a: a["id"])
    (B / f"answers_{name}.json").write_text(json.dumps(answers, indent=1))
    with (R / "api_usage.jsonl").open("a") as f:
        for _, u in out:
            f.write(json.dumps({"task": "verifier_bench", "model": model, **u}) + "\n")
    tin = sum(u.get("prompt_tokens", 0) for _, u in out)
    tout = sum(u.get("completion_tokens", 0) for _, u in out)
    print(f"{model}: {len(answers)} answers, {sum(a['answer'] == 'yes' for a in answers)} yes; "
          f"tokens in {tin}, out {tout}")


if __name__ == "__main__":
    main()
