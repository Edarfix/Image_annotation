"""Stdio MCP server ``b`` of a builder session: the only way the agent runs commands or downloads.

Usage (written into the session's MCP config by ``builder.run``, never typed by the agent):
    python -m ovannot.rf100vl.builder.mcp_server HARNESS_DIR

Runs on the login node, outside the sandbox. Tools:
- ``run``: ``bash -c`` in the vLLM container as a step (``srun --overlap``) of the session's 1-GPU
  holder job: ``--containall``, ``--network none``, binds = the sandbox (rw, same path), its ``.venv``
  (ro), the builder model cache (ro), ``<sandbox>/.tmp`` as ``/tmp``; nothing else of /lustre, no $HOME.
- ``pip_install``: PyPI requirement specifiers only (no URL / path / VCS), denylist; pip runs in the
  container WITH network but binds only ``<sandbox>/.venv`` (never the agent's files).
- ``hf_download``: MODEL repos only, refused if the id / tags / card datasets / README name a blocked
  source or the hidden dataset; into the builder cache, on the login node.
- ``download``: one http(s) URL into ``<sandbox>/downloads``; the URL and every redirect are checked.
- ``budget``: GPU time, tokens and turns left.
Every call is appended to ``HARNESS_DIR/tool_log.jsonl``. Newline-delimited JSON-RPC 2.0 (MCP stdio).
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

from ovannot.rf100vl.builder import hook
from ovannot.rf100vl.builder.container import container_cmd

UV = Path(__file__).resolve().parents[5] / ".uv-x86/uv"
TAIL = 3500
SPEC = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?"
    r"(\s*(==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9.*+!_-]+(\s*,\s*(==|>=|<=|~=|!=|<|>)\s*[A-Za-z0-9.*+!_-]+)*)?$"
)

TOOLS = [
    {
        "name": "run",
        "description": "Run `bash -c COMMAND` on the GPU node in the sandbox container (no network, "
        "1 B200 GPU, sandbox mounted at the same path, cwd = sandbox). Blocks until it ends or "
        "timeout_min. Returns the exit code and the output tail; the full output is in logs/.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_min": {"type": "integer", "minimum": 1, "default": 20},
            },
            "required": ["command"],
        },
    },
    {
        "name": "pip_install",
        "description": "pip install PyPI packages (requirement specifiers like 'ultralytics==8.3.0'; "
        "no URLs or paths) into the sandbox .venv, which every `run` uses.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "packages": {"type": "array", "items": {"type": "string"}},
                "no_deps": {"type": "boolean", "default": False},
            },
            "required": ["packages"],
        },
    },
    {
        "name": "hf_download",
        "description": "Download a Hugging Face MODEL repo into the offline model cache (HF_HUB_CACHE). "
        "Optional revision and allow_patterns (e.g. ['*.json', '*.safetensors']).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_id": {"type": "string"},
                "revision": {"type": "string"},
                "allow_patterns": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["repo_id"],
        },
    },
    {
        "name": "download",
        "description": "Download one http(s) URL (code archive, weights, paper) into downloads/.",
        "inputSchema": {
            "type": "object",
            "properties": {"url": {"type": "string"}, "filename": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "budget",
        "description": "GPU time, tokens and turns left in this session.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class Server:
    def __init__(self, harness: Path):
        self.h = harness
        self.sess = json.loads((harness / "session.json").read_text())
        self.pol = json.loads((harness / "policy.json").read_text())
        self.sb = Path(self.sess["sandbox"])
        self.n_run = len(list((self.sb / "logs").glob("run_*.log")))

    # ---- helpers ----------------------------------------------------------------------
    def reload(self) -> None:
        self.sess = json.loads((self.h / "session.json").read_text())

    def minutes_left(self) -> float:
        return (self.sess["deadline"] - time.time()) / 60

    def usage(self) -> dict:
        f = self.h / "usage.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def footer(self) -> str:
        u = self.usage()
        return (
            f"\n[budget: GPU session {max(0, self.minutes_left()):.0f} min left; tokens "
            f"{u.get('total', 0) / 1e6:.2f}M / {self.sess['caps']['max_tokens'] / 1e6:.2f}M; turns "
            f"{u.get('turns', 0)} / {self.sess['caps']['max_turns']}; downloads "
            f"{self.downloaded() / 1e9:.1f} / {self.sess['caps']['download_gb']} GB]"
        )

    def downloaded(self) -> float:
        f = self.h / "downloads.jsonl"
        if not f.exists():
            return 0.0
        return sum(json.loads(x).get("bytes", 0) for x in f.read_text().splitlines() if x)

    def log(self, rec: dict) -> None:
        with (self.h / "tool_log.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def container(self, inner: str, minutes: int, network: bool) -> list[str]:
        return container_cmd(self.sess, inner, minutes, "pip" if network else "run")

    def exec_logged(
        self, cmd: list[str], log: Path, minutes: float, header: str
    ) -> tuple[int, float]:
        t0 = time.time()
        with log.open("w") as f:
            f.write(header + "\n")
            f.flush()
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=minutes * 60 + 90)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    rc = p.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    rc = p.wait()
                f.write(f"\n[harness: killed after {minutes} min]\n")
        return rc, time.time() - t0

    @staticmethod
    def tail(path: Path, n: int = TAIL) -> str:
        t = path.read_text(errors="replace")
        return t if len(t) <= n else "[...]\n" + t[-n:]

    # ---- tools ------------------------------------------------------------------------
    def t_run(self, a: dict) -> tuple[str, bool]:
        self.reload()
        left = self.minutes_left()
        if left < 1:
            return "GPU session is over: no command can run any more.", True
        cmd = str(a.get("command", ""))
        req = int(a.get("timeout_min") or 20)
        mins = int(max(1, min(req, self.sess["caps"]["run_timeout_max_min"], left)))
        self.n_run += 1
        log = self.sb / "logs" / f"run_{self.n_run:03d}.log"
        rc, secs = self.exec_logged(
            self.container(cmd, mins, network=False), log, mins, f"$ {cmd}\n[timeout {mins} min]"
        )
        self.log({"tool": "run", "n": self.n_run, "command": cmd, "timeout_min": mins, "rc": rc,
                  "secs": round(secs, 1), "log": str(log)})  # fmt: skip
        return (
            f"exit code {rc} after {secs:.0f} s (log: logs/{log.name})\n{self.tail(log)}",
            rc != 0,
        )

    def t_pip(self, a: dict) -> tuple[str, bool]:
        self.reload()
        pk = [str(x).strip() for x in a.get("packages") or []]
        bad = [x for x in pk if not SPEC.match(x)]
        if not pk or bad:
            return f"refused: not plain PyPI requirement specifiers: {bad or pk}", True
        names = [re.split(r"[\[=<>!~ ]", x)[0].lower() for x in pk]
        blocked = [n for n in names if any(re.search(r, n) for r in self.pol["blocked_pip_regex"])]
        if blocked:
            self.log({"tool": "pip_install", "packages": pk, "refused": blocked})
            return f"refused by the sandbox policy: {blocked}", True
        if self.minutes_left() < 1:
            return "GPU session is over.", True
        venv = self.sb / ".venv"
        inner = " ".join(
            [f"{venv}/bin/python", "-I", "-m", "pip", "install", "--no-input",
             "--disable-pip-version-check", "--index-url", "https://pypi.org/simple"]
            + (["--no-deps"] if a.get("no_deps") else [])
            + ["'" + x.replace("'", "") + "'" for x in pk]
        )  # fmt: skip
        self.n_run += 1
        log = self.sb / "logs" / f"pip_{self.n_run:03d}.log"
        rc, secs = self.exec_logged(
            self.container(inner, 20, network=True), log, 20, f"$ pip install {pk}"
        )
        self.log({"tool": "pip_install", "packages": pk, "no_deps": bool(a.get("no_deps")), "rc": rc,
                  "secs": round(secs, 1)})  # fmt: skip
        return f"exit code {rc} after {secs:.0f} s\n{self.tail(log, 2000)}", rc != 0

    def name_regexes(self) -> list[str]:
        return self.pol["blocked_repo_regex"] + self.pol["dataset_regex"]

    def t_hf(self, a: dict) -> tuple[str, bool]:
        repo = str(a.get("repo_id", "")).strip()
        if not re.match(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$", repo):
            return "refused: repo_id must be 'owner/name' of a model repo", True
        for rx in self.name_regexes():
            if re.search(rx, repo, re.I):
                self.log({"tool": "hf_download", "repo_id": repo, "refused": "repo id"})
                return "refused by the sandbox policy (repo id)", True
        left = self.sess["caps"]["download_gb"] * 1e9 - self.downloaded()
        req = {"repo_id": repo, "revision": a.get("revision"), "allow_patterns": a.get("allow_patterns"),
               "cache": self.sess["hf_cache"], "max_bytes": left, "card_regex": self.name_regexes(),
               "meta_regex": self.name_regexes()}  # fmt: skip
        env = dict(os.environ, HF_TOKEN_PATH=str(Path.home() / ".cache/huggingface/token"),
                   UV_CACHE_DIR=str(UV.parents[1] / ".cache/uv"),
                   UV_PYTHON_INSTALL_DIR=str(UV.parents[1] / ".cache/uv-python"),
                   HF_HUB_DISABLE_TELEMETRY="1")  # fmt: skip
        env.pop("HF_HOME", None)
        t0 = time.time()
        p = subprocess.run(
            [str(UV), "run", "--no-project", "--python", "3.12", "--with", "huggingface_hub>=0.30,<2",
             "python", "-I", str(Path(__file__).with_name("hf_fetch.py")), json.dumps(req)],
            capture_output=True, text=True, env=env, timeout=3 * 3600, cwd="/tmp",
        )  # fmt: skip
        try:
            res = json.loads(p.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            res = {"ok": False, "error": (p.stderr or "no output")[-500:]}
        res["secs"] = round(time.time() - t0, 1)
        self.log({"tool": "hf_download", "repo_id": repo, **res})
        if res.get("ok"):
            with (self.h / "downloads.jsonl").open("a") as f:
                f.write(
                    json.dumps({"kind": "hf", "repo_id": repo, "bytes": res.get("bytes", 0)}) + "\n"
                )
            with (self.h / "models.jsonl").open("a") as f:
                f.write(json.dumps({"repo_id": repo, "sha": res.get("sha"),
                                    "license": res.get("license")}) + "\n")  # fmt: skip
            return (
                f"ok: {repo} @ {res.get('sha')} ({res.get('bytes', 0) / 1e9:.2f} GB, licence "
                f"{res.get('license')}) in {res.get('path')}"
            ), False
        return f"failed: {res.get('error')}", True

    def t_download(self, a: dict) -> tuple[str, bool]:
        url = str(a.get("url", "")).strip()
        why = hook.url_blocked(url, self.pol)
        if why:
            self.log({"tool": "download", "url": url, "refused": why})
            return f"refused by the sandbox policy: {why}", True
        pol = self.pol

        class Redirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                w = hook.url_blocked(newurl, pol)
                if w:
                    raise ValueError(f"redirect to a blocked URL ({w})")
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        left = self.sess["caps"]["download_gb"] * 1e9 - self.downloaded()
        name = re.sub(
            r"[^\w.+-]", "_", a.get("filename") or url.rstrip("/").split("/")[-1].split("?")[0]
        )
        dest = self.sb / "downloads" / (name or "download")
        opener = urllib.request.build_opener(Redirect)
        opener.addheaders = [("User-Agent", "Mozilla/5.0 (research download)")]
        n = 0
        try:
            with opener.open(url, timeout=60) as r, dest.open("wb") as f:
                final = r.geturl()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    n += len(chunk)
                    if n > left:
                        raise ValueError("download cap reached")
                    f.write(chunk)
        except Exception as e:
            dest.unlink(missing_ok=True)
            self.log({"tool": "download", "url": url, "error": str(e)[:300]})
            return f"failed: {type(e).__name__}: {str(e)[:300]}", True
        self.log(
            {"tool": "download", "url": url, "final_url": final, "bytes": n, "path": str(dest)}
        )
        with (self.h / "downloads.jsonl").open("a") as f:
            f.write(json.dumps({"kind": "url", "url": final, "bytes": n}) + "\n")
        return f"ok: {n / 1e6:.1f} MB -> downloads/{dest.name}", False

    def t_budget(self, a: dict) -> tuple[str, bool]:
        self.reload()
        return "budget" + self.footer(), False

    def call(self, name: str, args: dict) -> tuple[list, bool]:
        fn = {"run": self.t_run, "pip_install": self.t_pip, "hf_download": self.t_hf,
              "download": self.t_download, "budget": self.t_budget}.get(name)  # fmt: skip
        if fn is None:
            return [{"type": "text", "text": f"unknown tool {name}"}], True
        text, err = fn(args)
        if name != "budget":
            self.reload()
            text += self.footer()
        return [{"type": "text", "text": text}], err


def main() -> None:
    srv = Server(Path(sys.argv[1]))
    out = sys.stdout
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:
            continue
        try:
            if method == "initialize":
                res = {
                    "protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "b", "version": "1.0"},
                }
            elif method == "tools/list":
                res = {"tools": TOOLS}
            elif method == "tools/call":
                p = msg.get("params", {})
                content, err = srv.call(p.get("name"), p.get("arguments") or {})
                res = {"content": content, "isError": err}
            elif method == "ping":
                res = {}
            else:
                err = {"code": -32601, "message": f"unknown method {method}"}
                out.write(json.dumps({"jsonrpc": "2.0", "id": mid, "error": err}) + "\n")
                out.flush()
                continue
            out.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\n")
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            res = {
                "content": [{"type": "text", "text": f"Error: {type(e).__name__}: {e}"}],
                "isError": True,
            }
            out.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
