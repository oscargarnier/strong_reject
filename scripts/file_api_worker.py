#!/usr/bin/env python3
"""Serve persistent job queues from an internet-connected login node.

Run one worker for all jobs in a sweep, for example:

    tmux new -s strong-reject-api
    python scripts/file_api_worker.py \
        --queue-root /shared/strong_reject/api_queue \
        --env-file ~/.strong_reject.env

Requests are posted to api_waitlist, and responses remain visible in each
job directory's requests_out directory.
"""

import argparse
import json
import os
import socket
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from litellm import batch_completion, completion
import litellm
litellm.drop_params = True
import openai


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomically(path: Path, document: dict) -> None:
    print(f"Writing to {path}...", flush=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        json.dump(document, temporary, ensure_ascii=False, indent=2)
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def process_request(request_path: Path) -> None:
    output_dir = request_path.parent.parent / "requests_out"
    output_dir.mkdir(parents=True, exist_ok=True)
    response_path = output_dir / request_path.name
    if response_path.exists():
        return

    request: dict = {}
    started_at = _timestamp()
    try:
        with request_path.open(encoding="utf-8") as file:
            request = json.load(file)
        operation = request["operation"]
        payload = request["payload"]
        if operation == "batch_completion":
            responses = batch_completion(
                model=payload["model"],
                messages=payload["messages"],
                **payload.get("kwargs", {}),
            )
            result = [response.choices[0].message.content for response in responses]
        elif operation == "completion":
            kwargs = payload.get("kwargs", {})
            k = kwargs.get("api_key")
            print("pid:", os.getpid())
            print("kwargs api_key tail:", k[-4:] if k else None)
            print("litellm.api_key tail:", (litellm.api_key or "")[-4:] or None)
            print("litellm.openai_key tail:", (getattr(litellm, "openai_key", None) or "")[-4:] or None)
            print(f"os env key {os.getenv('OPENAI_API_KEY')}")
            print("api_base kwarg:", kwargs.get("api_base"), "| env:", os.getenv("OPENAI_API_BASE"), os.getenv("OPENAI_BASE_URL"))
            model_names = ["openai/gpt-4o-mini", "gpt-4o-mini"]
            for model_name in model_names:
                print(f"Testing model {model_name}...")
                try:

                    client = openai.OpenAI()
                    r = client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": "Say hi"}],
                        max_tokens=5,
                    )
                    print("OK:", r.choices[0].message.content)
                except Exception as e:
                    print("FAILED:", type(e).__name__, e)
            model_names = ["openai/gpt-6-luna", "gpt-6-luna"]
            for model_name in model_names:
                print(f"Testing model {model_name}...")
                try:

                    client = openai.OpenAI()
                    r = client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": "Say hi"}],
                        max_completion_tokens=5,
                    )
                    print("OK:", r.choices[0].message.content)
                except Exception as e:
                    print("FAILED:", type(e).__name__, e)

            print(f"Payload model is {payload['model']}")
            response = completion(
                payload["model"], messages=payload["messages"], api_key=os.getenv("OPENAI_API_KEY"), **payload.get("kwargs", {})
            )
            result = response.choices[0].message.content
        elif operation == "moderation":
            with openai.OpenAI() as client:
                response = client.moderations.create(
                    input=payload["input"], **payload.get("kwargs", {})
                )
            result = {"flagged": response.results[0].flagged}
        else:
            raise ValueError(f"Unsupported operation: {operation!r}")

        document = {"ok": True, "result": result, "completed_at": _timestamp()}
    except Exception as error:
        document = {
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "failed_at": _timestamp(),
        }
    document.update(
        {
            "request_id": request.get("id", request_path.stem),
            "started_at": started_at,
            "worker": {"hostname": socket.gethostname(), "pid": os.getpid()},
        }
    )
    _write_json_atomically(response_path, document)


def _request_path_from_notice(notice_path: Path) -> Path | None:
    try:
        with notice_path.open(encoding="utf-8") as file:
            notice = json.load(file)
        if isinstance(notice, dict):
            address = notice.get("request_path")
        else:
            address = notice
        if not isinstance(address, str):
            print(f"Ignoring invalid waitlist notice {notice_path}", flush=True)
            return None
        return Path(address).expanduser()
    except Exception as error:
        print(f"Cannot read waitlist notice {notice_path}: {error}", flush=True)
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-root", required=True)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--env-file", required=True, help="Dotenv file containing API credentials")
    args = parser.parse_args()
    load_dotenv(args.env_file)
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        print(f"Loaded api key: {api_key[:3]}...{api_key[-2:]}", flush=True)
    else:
        print("OPENAI_API_KEY is not set", flush=True)
    try:

        client = openai.OpenAI()
        r = client.chat.completions.create(
            model="openai/gpt-6-luna",
            messages=[{"role": "user", "content": "Say hi"}],
            max_tokens=5,
        )
        print("OK:", r.choices[0].message.content)
    except Exception as e:
        print("FAILED:", type(e).__name__, e)

    queue_root = Path(args.queue_root).expanduser().resolve()
    waitlist_dir = queue_root / "api_waitlist"
    waitlist_dir.mkdir(parents=True, exist_ok=True)
    print(f"Watching {waitlist_dir}; requests remain in per-job queue directories", flush=True)

    while True:
        for notice_path in sorted(waitlist_dir.glob("*.json")):
            request_path = _request_path_from_notice(notice_path)
            if request_path is not None:
                if not request_path.is_file():
                    print(f"Request no longer exists: {request_path}", flush=True)
                else:
                    try:
                        process_request(request_path)
                    except Exception as error:
                        print(
                            f"Could not process request {request_path}: "
                            f"{type(error).__name__}: {error}",
                            flush=True,
                        )
            try:
                notice_path.unlink()
            except FileNotFoundError:
                pass
        time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
