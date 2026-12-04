"""Download one Hugging Face MODEL repo for a builder session (run by ``mcp_server.t_hf`` with
``uv run --with huggingface_hub python -I hf_fetch.py REQUEST_JSON``; standalone, no ovannot import).

Refuses: dataset / space repos (only ``model_info`` is queried), repos whose id, tags or card
``datasets`` match ``meta_regex``, whose README matches ``card_regex``, or larger than
``max_bytes``. Prints one JSON line: ``{"ok", "path", "sha", "bytes", "license"}`` or ``{"ok": false,
"error"}``. The token is read by huggingface_hub from HF_TOKEN_PATH and never printed.
"""

import fnmatch
import json
import re
import sys


def main() -> None:
    req = json.loads(sys.argv[1])
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    repo, rev = req["repo_id"], req.get("revision")
    try:
        info = api.model_info(repo, revision=rev, files_metadata=True)
    except Exception as e:
        print(
            json.dumps(
                {"ok": False, "error": f"not a model repo or unreachable: {type(e).__name__}"}
            )
        )
        return
    card = info.card_data.to_dict() if info.card_data else {}
    meta = " ".join([info.id, *(info.tags or []), *map(str, card.get("datasets") or [])])
    for rx in req["meta_regex"]:
        if re.search(rx, meta, re.I):
            print(
                json.dumps({"ok": False, "error": "refused by the sandbox policy (model metadata)"})
            )
            return
    files = [s for s in info.siblings or []]
    if any(s.rfilename == "README.md" for s in files):
        try:
            readme = open(
                hf_hub_download(repo, "README.md", revision=info.sha, cache_dir=req["cache"]),
                errors="replace",
            ).read()
        except Exception:
            readme = ""
        for rx in req["card_regex"]:
            if re.search(rx, readme, re.I):
                print(
                    json.dumps({"ok": False, "error": "refused by the sandbox policy (model card)"})
                )
                return
    pats = req.get("allow_patterns")
    keep = [s for s in files if not pats or any(fnmatch.fnmatch(s.rfilename, p) for p in pats)]
    size = sum(s.size or 0 for s in keep)
    if size > req["max_bytes"]:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"too large: {size / 1e9:.1f} GB > budget left "
                    f"{req['max_bytes'] / 1e9:.1f} GB",
                }
            )
        )
        return
    path = snapshot_download(repo, revision=info.sha, allow_patterns=pats, cache_dir=req["cache"])
    lic = card.get("license") or next(
        (t.split(":", 1)[1] for t in info.tags or [] if t.startswith("license:")), None
    )
    print(json.dumps({"ok": True, "path": path, "sha": info.sha, "bytes": size, "license": lic}))


if __name__ == "__main__":
    main()
