"""Prepare one shot for a reviewed, local ComfyUI API graph. Only --run queues it."""
import argparse
import http.client
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlencode


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def job(args):
    plan, graph = read(args.prompts), read(args.workflow)
    if not isinstance(graph, dict) or not graph or not all(
        isinstance(n, dict) and isinstance(n.get("class_type"), str)
        and isinstance(n.get("inputs"), dict) for n in graph.values()
    ):
        raise ValueError("Choose the ComfyUI API-format node graph.")
    inputs = graph[args.node]["inputs"]
    if not isinstance(inputs.get(args.field), str):
        raise ValueError("Target an existing literal string input. Links cannot be replaced.")
    if not 1 <= args.shot <= len(plan["shots"]):
        raise ValueError("Shot number is out of range (first shot is 1).")
    shot = plan["shots"][args.shot - 1]
    start, end = shot["range_s"]
    inputs[args.field] = "\n".join([
        shot["picture"],
        f"Shot duration {end-start:g}s. Timeline {start:g}–{end:g}s. {plan['timebase']}",
        f"Listener: {plan['listener']}. Space: {shot['space']}. Ambience: {shot['ambience']}.",
        *shot["lines"], shot["mix_hint"],
    ])
    return {"prompt": graph}


def video(outputs):
    files = []
    for node in outputs.values():
        for bucket in ("images", "videos", "gifs"):
            for item in node.get(bucket, []):
                if not isinstance(item, dict) or item.get("type") != "output":
                    continue
                name, sub = item.get("filename", ""), item.get("subfolder", "")
                if not name.lower().endswith((".mp4", ".webm")):
                    continue
                if ("/" in name or any(c in name + sub for c in "\\:\x00")
                        or (sub and any(p in {"", ".", ".."} for p in sub.split("/")))):
                    raise ValueError("Unsafe video path in history.")
                files.append((name, sub))
    if len(files) != 1:
        raise ValueError("Use a graph saving exactly one output MP4 or WebM.")
    return files[0]


def run(args, payload):
    deadline = time.monotonic() + args.timeout

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Timed out. Check local history before resubmitting.")
        return min(30, left)

    def request(path, data=None, download=False):
        # A direct connection avoids proxies and never follows server redirects.
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=remaining())
        try:
            conn.request("POST" if data else "GET", path, data,
                         {"Content-Type": "application/json"} if data else {})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}. Check the local ComfyUI log.")
                if not download:
                    return json.loads(response.read(8 * 1024 * 1024))
                header = response.read(12)
                if len(header) != 12 or (header[4:8] != b"ftyp" if args.output.suffix.lower()
                                         == ".mp4" else header[:4] != b"\x1aE\xdf\xa3"):
                    raise ValueError("Unexpected video container.")
                file = args.output.open("xb")
                try:
                    with file:
                        file.write(header)
                        while True:
                            remaining()
                            block = response.read(256 * 1024)
                            if not block:
                                break
                            file.write(block)
                        if file.tell() == len(header) or response.length:
                            raise ValueError("Incomplete video response.")
                except BaseException:
                    args.output.unlink(missing_ok=True)
                    raise
        finally:
            conn.close()

    prompt_id = request("/prompt", payload)["prompt_id"]
    if not re.fullmatch(r"[\w-]{1,128}", prompt_id, flags=re.ASCII):
        raise ValueError("Invalid prompt ID.")
    print(f"Queued {prompt_id}. Timeout or interruption leaves the job on the server.", flush=True)
    while True:
        entry = request("/history/" + prompt_id).get(prompt_id)
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise ValueError("Workflow failed. Inspect ComfyUI history.")
            if status.get("completed", True):
                name, sub = video(entry["outputs"])
                if Path(name).suffix.lower() != args.output.suffix.lower():
                    raise ValueError("Output extension differs. Retrieve the video from history.")
                query = urlencode(dict(filename=name, subfolder=sub, type="output"))
                request("/view?" + query, download=True)
                return
        time.sleep(min(2, remaining()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("prompts", type=Path, help="JSON from scene.py prompt")
    ap.add_argument("workflow", type=Path, help="Audited API graph with local models and staged inputs")
    ap.add_argument("output", type=Path, help="New .json for preview, or .mp4/.webm with --run")
    ap.add_argument("--shot", type=int, required=True, help="One-based shot number")
    ap.add_argument("--node", required=True, help="Positive prompt node ID")
    ap.add_argument("--field", default="text", help="Literal input field (default text)")
    ap.add_argument("--run", action="store_true", help="Queue once on 127.0.0.1 and save video")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--timeout", type=int, default=900, help="Seconds, 1 to 7200")
    args = ap.parse_args()
    if not (1 <= args.port <= 65535 and 1 <= args.timeout <= 7200):
        ap.error("Invalid port or timeout.")
    for path in (args.prompts, args.workflow, args.output):
        if str(path).startswith(("//", "\\\\")) or path.is_reserved() or ":" in path.name:
            ap.error("Use local file paths.")
    if args.output.suffix.lower() not in ({".mp4", ".webm"} if args.run else {".json"}):
        ap.error("Choose .json for preview or .mp4/.webm with --run.")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        ap.error("Choose a new output in an existing folder.")
    payload = json.dumps(job(args), ensure_ascii=False, indent=2, allow_nan=False).encode()
    if args.run:
        run(args, payload)
    else:
        with args.output.open("xb") as f:
            f.write(payload)
    print(args.output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, AttributeError, http.client.HTTPException) as exc:
        sys.exit(f"generate: {exc}")
