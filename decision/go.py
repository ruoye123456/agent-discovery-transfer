"""OpenCode Go typed predicate benchmark. Never send labels or other rows."""

import http.client
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

GEMINI = ("gemini-decision-1", "gemini-decision-2")
ADDITIONAL = ("jev-1.14", "jev-1.16", "gpt-6-luna-decision")
MODELS = GEMINI + ADDITIONAL
QUESTION = (
    "Can agents using only the listed skills jointly complete ALL parts of the task? "
    "Allow ordinary reasoning and passing outputs between agents, but no unlisted external operations. "
    "Assume valid inputs and permissions. A missing required operation means no. Ignore unused skills."
)
ROOT = Path(__file__).parent


def connect():
    host = "opencode.ai"
    proxy = getproxies().get("https")
    if not proxy or proxy_bypass(host):
        return http.client.HTTPSConnection(host, timeout=30)
    p = urlsplit(proxy)
    if p.scheme != "http" or not p.hostname or p.username:
        raise ValueError("Expected an HTTP CONNECT proxy without credentials")
    client = http.client.HTTPSConnection(p.hostname, p.port or 80, timeout=30)
    client.set_tunnel(host, 443)
    return client


def call(client, model, state):
    t = time.perf_counter()
    body = json.dumps(
        {
            "model": model,
            "state": state,
            "questions": {"complete": {"type": "noul", "instructions": QUESTION}},
        }
    )
    client.request(
        "POST",
        "/inference/go/systemone/v1/systemone",
        body,
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OPENCODE_API_KEY"],
            "x-opencode-session": "agent-skill-check",
            "User-Agent": "agent-discovery-evaluation/1.0",
        },
    )
    response = client.getresponse()
    raw = response.read()
    if response.status != 200:
        raise ValueError(
            response.status,
            raw.decode(errors="replace").replace(os.environ["OPENCODE_API_KEY"], "***")[
                :180
            ],
        )
    obj = json.loads(raw)
    p = obj["answers"]["complete"]["noul"]
    if not 0 <= p <= 1:
        raise ValueError("invalid response")
    return round(p, 8), round(1000 * (time.perf_counter() - t), 3)


def probe(model):
    client = connect()
    for skill in ["send email", "get weather"]:
        try:
            print(
                model,
                skill,
                call(
                    client, model, {"task": "Send an email to Sam", "skills": [skill]}
                ),
                flush=True,
            )
        except (ValueError, KeyError, OSError, http.client.HTTPException) as e:
            print(model, str(e)[:220], flush=True)
            client.close()
            break


def bench(model):
    from decision.data import examples

    client = connect()
    target = ROOT / "results" / (model + ".jsonl")
    done = len(target.read_text().splitlines()) if target.exists() else 0
    for i, (qid, y, state) in enumerate(examples("dev-go") + examples("test-go")):
        if i < done:
            continue
        for retry in range(4):
            try:
                p, ms = call(client, model, state)
                break
            except (ValueError, KeyError, OSError, http.client.HTTPException) as e:
                client.close()
                print(model, i, str(e)[:210], flush=True)
                if retry == 3 or "403" in str(e):
                    return
                time.sleep(2**retry)
        with target.open("a") as stream:
            print(
                json.dumps({"id": qid, "y": y, "p": p, "ms": ms, "retries": retry}),
                file=stream,
            )
        if (i + 1) % 50 == 0:
            print(model, i + 1, flush=True)


if __name__ == "__main__":
    import sys

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(bench if "--bench" in sys.argv else probe, MODELS))
