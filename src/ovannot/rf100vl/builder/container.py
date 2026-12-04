"""The container commands of a builder session (one place, used by the MCP server and the harness).

Every command is a step (``srun --jobid J --overlap``) of the session's 1-GPU holder job, running the
vLLM container with ``--containall`` (no $HOME, no /lustre, clean environment). Modes:

- ``run``: the agent's commands. ``--network none``; binds: sandbox rw (same path), ``.venv`` ro,
  builder model cache ro, ``<sandbox>/.tmp`` as /tmp.
- ``pip``: the harness's pip command. Network (site proxy); binds ONLY ``<sandbox>/.venv`` (rw) and a
  scratch /tmp, never the agent's files.
- ``predict``: the harness's run of ``pipeline/predict.sh``. ``--network none``; sandbox READ-ONLY
  (except ``.home``), model cache ro, held-out images ro, output dir rw, scratch /tmp.
"""

from __future__ import annotations

import os
from pathlib import Path

SYS_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def agent_env(sb: str, hf: str) -> dict:
    venv = f"{sb}/.venv"
    return {
        "PATH": f"{venv}/bin:{SYS_PATH}",
        "VIRTUAL_ENV": venv,
        "HF_HUB_CACHE": hf,
        "HF_HOME": f"{sb}/.home/hf",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "XDG_CACHE_HOME": f"{sb}/.home/cache",
        "TORCH_HOME": f"{sb}/.home/torch",
        "TRITON_CACHE_DIR": f"{sb}/.home/triton",
        "MPLCONFIGDIR": f"{sb}/.home/mpl",
        "PYTHONUNBUFFERED": "1",
        "TMPDIR": "/tmp",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
    }


def container_cmd(
    sess: dict, inner: str, minutes: int, mode: str = "run", eval_dir: str = ""
) -> list[str]:
    sb, hf = sess["sandbox"], sess["hf_cache"]
    venv = f"{sb}/.venv"
    net = ["--net", "--network", "none"]
    if mode == "run":
        env = agent_env(sb, hf)
        binds = [f"{sb}:{sb}", f"{venv}:{venv}:ro", f"{hf}:{hf}:ro", f"{sb}/.tmp:/tmp"]
        pwd, home = sb, f"{sb}/.home"
    elif mode == "predict":
        env = agent_env(sb, hf)
        binds = [
            f"{sb}:{sb}:ro", f"{sb}/.home:{sb}/.home", f"{venv}:{venv}:ro", f"{hf}:{hf}:ro",
            f"{eval_dir}/images:{eval_dir}/images:ro", f"{eval_dir}/out:{eval_dir}/out",
            f"{eval_dir}/tmp:/tmp",
        ]  # fmt: skip
        Path(f"{eval_dir}/tmp").mkdir(parents=True, exist_ok=True)
        pwd, home = sb, f"{sb}/.home"
    elif mode == "pip":
        env = {"PATH": SYS_PATH, "PIP_CACHE_DIR": "/tmp/pipcache"}
        for k in ("https_proxy", "http_proxy", "HTTPS_PROXY", "HTTP_PROXY", "no_proxy", "NO_PROXY"):
            if os.environ.get(k):
                env[k] = os.environ[k]
        Path(f"{sb}/.pip_tmp").mkdir(exist_ok=True)
        binds = [f"{venv}:{venv}", f"{sb}/.pip_tmp:/tmp"]
        pwd, net, home = "/tmp", [], f"{sb}/.pip_tmp"
    else:
        raise ValueError(mode)
    args = [x for b in binds for x in ("--bind", b)]
    args += [x for k, v in env.items() for x in ("--env", f"{k}={v}")]
    # No ohmyjob wrapper on these steps: it adds ~30 s and a stats block to every agent command
    # (the holder's own step is wrapped). HOME is set with --home (apptainer refuses --env HOME).
    return [
        "srun", f"--jobid={sess['jobid']}", "--overlap", "-n1", f"-c{sess['caps']['cpus']}",
        f"--time={max(1, int(minutes))}", "--quiet",
        "apptainer", "exec", "--containall", "--nv", *net, "--home", home, *args, "--pwd", pwd,
        sess["sif"], "bash", "-c", inner,
    ]  # fmt: skip
