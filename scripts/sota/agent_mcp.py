"""Minimal stdio MCP server exposing the agent tools of ``agent_tools.py`` for ONE image session.

Usage (written into the MCP config by ``agent_run.py``, never typed by the agent):
    python agent_mcp.py SESSION_DIR
The session directory holds only the image, the class names and the SAM 3 server address;
this process has no argument or code path that reaches annotations. Newline-delimited
JSON-RPC 2.0 on stdin/stdout (MCP stdio transport): initialize, tools/list, tools/call, ping.
No dependency beyond the standard library and Pillow.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_tools import TOOLS, Session


def main() -> None:
    sess = Session(Path(sys.argv[1]))
    tools = [
        {"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]}
        for t in TOOLS
    ]
    out = sys.stdout
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:  # notification
            continue
        try:
            if method == "initialize":
                res = {
                    "protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "det", "version": "1.0"},
                }
            elif method == "tools/list":
                res = {"tools": tools}
            elif method == "tools/call":
                p = msg.get("params", {})
                content, err = sess.call(p.get("name"), p.get("arguments") or {})
                res = {"content": content, "isError": err}
            elif method == "ping":
                res = {}
            else:
                out.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": mid,
                            "error": {"code": -32601, "message": f"unknown method {method}"},
                        }
                    )
                    + "\n"
                )
                out.flush()
                continue
            out.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\n")
        except Exception as e:  # tool crash: report it as a tool error, keep serving
            traceback.print_exc(file=sys.stderr)
            out.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": mid,
                        "result": {
                            "content": [{"type": "text", "text": f"Error: {type(e).__name__}"}],
                            "isError": True,
                        },
                    }
                )
                + "\n"
            )
        out.flush()


if __name__ == "__main__":
    main()
