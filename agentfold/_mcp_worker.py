"""Worker subprocess for agentfold-mcp: runs one tool call on a user's graph.

The MCP server (``agentfold/mcp_server.py``) starts ``python -P -m
agentfold._mcp_worker`` for every call that loads a graph from the user's project,
sends one JSON request on stdin, and reads one JSON reply. Running user code here
means a crash, ``sys.exit``, ``os._exit`` or hang in it costs that call only, and
each call imports the user's latest code.

The reply goes out on a private copy of the original stdout; fd 1 is pointed at
stderr first, so anything the user's code prints cannot corrupt the reply.
"""

from __future__ import annotations

import json
import os
import sys


def main() -> int:
    reply_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        request = json.loads(sys.stdin.read())
    except json.JSONDecodeError as e:
        reply = {"ok": False, "message": f"bad worker request: {e}"}
    else:
        from agentfold.mcp_server import run_request

        reply = run_request(request)
    sys.stdout.flush()
    with os.fdopen(reply_fd, "wb") as fh:
        fh.write(json.dumps(reply, default=str).encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
