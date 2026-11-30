"""Exercise prepared local samples through a running Studio API.

Run with `uv run --extra studio python scripts/verify_local.py`.
This is an integration check, not an accuracy benchmark or training run.
"""

import argparse
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8770")
    parser.add_argument("--output", type=Path, default=Path(".local/verification.json"))
    parser.add_argument("--skip-rgb", action="store_true")
    args = parser.parse_args()
    if urlsplit(args.url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("verification only connects to a local Studio server")
    report = {
        "purpose": "Local integration verification; not a held-out benchmark",
        "cases": [],
        "skipped": [],
    }

    with httpx.Client(base_url=args.url, timeout=300) as client:

        def request(method, path, **kwargs):
            response = client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()

        report["health"] = request("GET", "/api/health")
        config = request("GET", "/api/config")
        for sample in config["samples"]:
            session = request("POST", f"/api/samples/{sample['id']}")
            cases = [
                {
                    "model": model["id"],
                    "mode": model["mode"],
                    "views": list(range(model["trained_views"])),
                    "source": "keypoints",
                }
                for model in config["models"]
                if model["trained_views"] <= len(session["views"])
            ]
            if not cases:
                report["skipped"].append(
                    {
                        "sample": sample["id"],
                        "reason": "No compatible checkpoint registered",
                    }
                )
                continue
            if not args.skip_rgb:
                cases.append(
                    {
                        **cases[0],
                        "source": "rgb",
                        "max_frames": 3,
                    }
                )
            for options in cases:
                task = request(
                    "POST", f"/api/sessions/{session['id']}/infer", json=options
                )
                deadline = time.monotonic() + 300
                while task["status"] not in {"complete", "failed", "cancelled"}:
                    if time.monotonic() > deadline:
                        raise RuntimeError("reconstruction exceeded five minutes")
                    time.sleep(0.1)
                    task = request("GET", f"/api/jobs/{task['id']}")
                if task["status"] != "complete" or not task["metrics"].get(
                    "valid_frames"
                ):
                    raise RuntimeError(f"{sample['id']} {options}: {task['message']}")
                report["cases"].append(
                    {
                        "sample": sample["id"],
                        "source": session["source"],
                        "temporal": session.get("temporal", True),
                        "options": options,
                        "metrics": task["metrics"],
                    }
                )
                print(json.dumps(report["cases"][-1]), flush=True)
                if (
                    sample["id"] == "habitat-squat"
                    and options["source"] == "keypoints"
                    and options["model"] == cases[0]["model"]
                ):
                    export_dir = args.output.parent / "exports"
                    export_dir.mkdir(parents=True, exist_ok=True)
                    for kind in ("npz", "json", "gif", "mp4"):
                        response = client.get(f"/api/jobs/{task['id']}/export/{kind}")
                        response.raise_for_status()
                        (export_dir / f"habitat_squat.{kind}").write_bytes(
                            response.content
                        )
        report["status"] = "passed"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Verified {len(report['cases'])} cases; report: {args.output}")


if __name__ == "__main__":
    main()
