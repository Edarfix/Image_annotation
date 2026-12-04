"""OpenAI-compatible backend of the detection agent (``run.py --agent openai``).

The agent loop for models reached through a chat-completions API with tool calling: an open MLLM
served by vLLM (Qwen) or the Mistral API (Mistral Large 4, GLM 5.3 flash). Same tools
(``tools.py``), same session isolation (image copy + class names, plus the 1-shot example) and
same prompts as the Claude / codex backends; the loop is here instead of in a CLI.

- Tool results are text; images returned by a tool (zoom, show_boxes) go back in a user message
  right after the tool messages. Only the latest ``--keep-images`` such image messages stay in
  the history (older ones become a text placeholder) to bound the cost of long runs; the first
  message (example and image) is always kept.
- The model can only call the four tools. Two turns without a tool call, the tool budget or the
  turn cap force a last turn where only ``submit`` can be called.
- Mistral API runs log tokens and upper-bound $ (``mllm.API_PRICES``) per image (``api_usd`` in
  the record, used by ``--usd-cap``) and per run set in ``results/usage/api_usage.jsonl``.

Ported from ``scripts/sota/agent_openloop.py`` (git tag pre-reorg-2026-11-26). Stdlib only, so
it also runs inside the vLLM container.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from ovannot.rf100vl import common
from ovannot.rf100vl.agent.tools import TOOLS, Session, tools_for


def oai_tools(coords: str = "pixel") -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools_for(coords)
    ]


OAI_TOOLS = oai_tools()
MISTRAL_ENDPOINT = "https://api.mistral.ai/v1"
# Upper-bound list prices, USD per M tokens (in, out); same table as mllm.API_PRICES.
API_PRICES = {"mistral-large-4": (1.36, 4.18), "zai-glm-5-3-flash": (0.30, 1.00)}


def add_args(p) -> None:
    g = p.add_argument_group("openai backend")
    g.add_argument("--endpoint", default=MISTRAL_ENDPOINT, help="chat API base URL (…/v1)")
    g.add_argument("--max-tokens", type=int, default=8192)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--thinking", action="store_true", help="vLLM: enable_thinking")
    g.add_argument("--reasoning-effort", default="", help="Mistral API: e.g. low (GLM 5.3 flash)")
    g.add_argument("--keep-images", type=int, default=2, help="tool image messages kept")
    g.add_argument("--usd-cap", type=float, default=0.0, help="stop the run set past this $")


def _is_mistral(args) -> bool:
    return args.endpoint.startswith(MISTRAL_ENDPOINT)


def chat(args, body: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    if _is_mistral(args):
        from ovannot.rf100vl.names import mistral_key

        headers["Authorization"] = f"Bearer {mistral_key()}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if _is_mistral(args):
        opener = urllib.request.build_opener()  # the login node reaches the API through its proxy
    err = ""
    for attempt in range(5):
        req = urllib.request.Request(
            f"{args.endpoint}/chat/completions", data=json.dumps(body).encode(), headers=headers
        )
        try:
            with opener.open(req, timeout=900) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:300]!r}"
            if e.code not in (429, 500, 502, 503, 504):
                break
        except Exception as e:  # network, timeout
            err = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(5 * 2**attempt)
    raise RuntimeError(err)


def _text(content) -> str:
    """Message text; reasoning models return a list of thinking and text chunks."""
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if c.get("type") == "text")
    return content or ""


def _pruned(messages: list[dict], keep: int) -> list[dict]:
    """Messages with all but the last ``keep`` tool-image messages reduced to a placeholder."""
    idx = [i for i, m in enumerate(messages) if m.get("_tool_images")]
    drop = set(idx[:-keep]) if keep else set(idx)
    out = []
    for i, m in enumerate(messages):
        m = {k: v for k, v in m.items() if not k.startswith("_")}
        if i in drop:
            m = {"role": "user", "content": "[images returned by earlier tool calls: omitted]"}
        out.append(m)
    return out


def run_openai(sdir: Path, args, system: str, template: str, tlog: Path) -> dict:
    from ovannot.rf100vl.agent.run import first_images, user_text

    sess = Session(sdir)
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                for b64 in first_images(sess)
            ]
            + [{"type": "text", "text": user_text(sess, template)}],
        },
    ]
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    rec = {"tool_calls": [], "bad": [], "turns": 0, "nudges": 0, "errors": []}
    names = {t["name"] for t in TOOLS}
    submitted = False
    t0 = time.time()
    for turn in range(args.max_turns + 1):
        force = turn == args.max_turns or sess.calls >= sess.max_calls or rec["nudges"] >= 2
        if turn == args.max_turns:
            messages.append({"role": "user", "content": "Turn budget exhausted: call submit now."})
            rec["forced_submit"] = True
        body = {
            "model": args.model,
            "messages": _pruned(messages, args.keep_images),
            "tools": oai_tools(sess.coords),
            "tool_choice": (
                {"type": "function", "function": {"name": "submit"}} if force else "auto"
            ),
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
        }
        if _is_mistral(args):
            body["top_p"] = 1.0  # the Mistral API refuses greedy sampling with its default top_p
            if args.reasoning_effort:
                body["reasoning_effort"] = args.reasoning_effort
        else:
            body["chat_template_kwargs"] = {"enable_thinking": args.thinking}
        try:
            resp = chat(args, body)
        except Exception as e:  # context overflow, API or server error: stop this image
            rec["errors"].append(f"{type(e).__name__}: {str(e)[:300]}")
            if not submitted:  # not recorded by run.py: a rerun resumes this image
                rec["infra_error"] = rec["errors"][-1]
            break
        rec["turns"] += 1
        for k in usage:
            usage[k] += resp.get("usage", {}).get(k, 0) or 0
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        amsg = {"role": "assistant", "content": _text(msg.get("content"))}
        if calls:
            amsg["tool_calls"] = calls
        messages.append(amsg)
        if not calls:
            if rec["nudges"] >= 2:
                break
            rec["nudges"] += 1  # 1st: a reminder; 2nd: the next turn can only call submit
            messages.append({"role": "user", "content": "Use the tools; finish with submit."})
            continue
        images = []
        for c in calls:
            name = c["function"]["name"]
            rec["tool_calls"].append(name)
            if name not in names:
                rec["bad"].append(name)
            try:
                a = c["function"].get("arguments") or "{}"
                content, err = sess.call(name, json.loads(a) if isinstance(a, str) else a)
            except json.JSONDecodeError:
                content, err = (
                    [{"type": "text", "text": "Error: arguments are not valid JSON"}],
                    True,
                )
            text = "\n".join(x["text"] for x in content if x["type"] == "text")
            messages.append(
                {"role": "tool", "tool_call_id": c["id"], "name": name, "content": text}
            )
            images += [x for x in content if x["type"] == "image"]
            if name == "submit" and not err:
                submitted = True
        if images and not submitted:
            messages.append(
                {
                    "role": "user",
                    "_tool_images": True,
                    "content": [{"type": "text", "text": "Images returned by the tools above:"}]
                    + [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{x['mimeType']};base64,{x['data']}"},
                        }
                        for x in images
                    ],
                }
            )
        if submitted:
            break
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["usage"] = {
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
    }
    rec["model_id"] = args.model
    if _is_mistral(args):
        pin, pout = API_PRICES.get(args.model, (0.0, 0.0))
        rec["api_usd"] = round(
            (usage["prompt_tokens"] * pin + usage["completion_tokens"] * pout) / 1e6, 5
        )
    rec["audit_ok"] = not rec["bad"]
    tlog.write_text("\n".join(json.dumps(_strip_images(m)) for m in messages) + "\n")
    return rec


def _strip_images(m: dict) -> dict:
    m = {k: v for k, v in m.items() if not k.startswith("_")}
    if isinstance(m.get("content"), list):
        m["content"] = [
            {"type": "image_url", "image_url": "<image>"} if c.get("type") == "image_url" else c
            for c in m["content"]
        ]
    return m


def log_api_usage(args, new: list[dict]) -> None:
    """One line per run set in results/usage/api_usage.jsonl (Mistral API only)."""
    if not (_is_mistral(args) and new):
        return
    line = {
        "date": time.strftime("%Y-%m-%d"),
        "who": os.environ.get("RFVL_WHO", "agent"),
        "task": f"agent {args.tag} ({len(new)} images)",
        "model": args.model,
        "prompt_tokens": sum(r["usage"]["input_tokens"] for r in new),
        "completion_tokens": sum(r["usage"]["output_tokens"] for r in new),
        "usd": round(sum(r.get("api_usd", 0.0) for r in new), 5),
    }
    with (common.USAGE / "api_usage.jsonl").open("a") as f:
        f.write(json.dumps(line) + "\n")
    print("api usage:", line, flush=True)
