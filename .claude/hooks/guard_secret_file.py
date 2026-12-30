#!/usr/bin/env python3
"""PreToolUse hook: keep the model from reading the VALUES in the project's secret env file.

Allowed:  set -a; . ./<secret file>; set +a; python script.py   (loads the key into the environment only)
Blocked:  Read/Edit/Write/Grep/NotebookEdit on that file, any other Bash mention of it, and
          Bash commands that would print the key variable (echo, env, printenv, curl -v, ...).
"""
import json, re, sys

SECRET_FILE = r"\.deepseek(?![A-Za-z0-9_])"
KEY_VAR = "DEEP_SEEK_API_KEY"

data = json.load(sys.stdin)
tool, inp = data.get("tool_name", ""), data.get("tool_input", {}) or {}


def deny(reason):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                             "permissionDecisionReason": reason}}))
    sys.exit(0)


if tool in ("Read", "Edit", "Write", "NotebookEdit", "Grep", "Glob"):
    target = " ".join(str(inp.get(k, "")) for k in ("file_path", "path", "notebook_path", "pattern", "glob"))
    if re.search(SECRET_FILE, target) or re.search(r"\.deep[\w.]*[*?\[]", target):
        deny("Blocked: the secret env file must not be read or edited by the model. Load it in a shell with `set -a; . ./<file>; set +a` instead.")

if tool == "Bash":
    cmd = inp.get("command", "")
    # Remove the one allowed form (sourcing the file) before looking for other mentions of it.
    stripped = re.sub(r"(?:^|[;&|(]\s*|\s)(?:\.|source)\s+(?:\./)?" + SECRET_FILE + r"(?![\w.])", " ", cmd)
    if re.search(SECRET_FILE, stripped) or re.search(r"\.deep[\w.]*[*?\[]", stripped):
        deny("Blocked: only sourcing the secret env file (`. ./<file>`) is allowed in Bash; any other use could print its values.")
    if re.search(SECRET_FILE, cmd) or KEY_VAR in cmd:
        leak = (r"\b(echo|printf|printenv|env|declare|typeset|xxd|base64|od|hexdump|tee|cat)\b|export\s+-p|\bset\s*(?:$|[;&|])"
                r"|print\s*\(|\s-v\b|--verbose|--trace|--dump-header|\s-D\s|/proc/|\bps\s+\S*e|\bdig\b|\bnslookup\b")
        if re.search(leak, cmd):
            deny("Blocked: this command could print the secret key (echo/env/printenv/curl -v/...). Use the key only inside a script that does not print it.")
sys.exit(0)
