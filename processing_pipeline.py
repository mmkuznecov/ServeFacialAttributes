"""CLI for the shared pipeline. Reuse one local registry or one HTTP client."""

import argparse
import os
from pathlib import Path

import httpx

from src.analysis.face import Analysis
from src.analysis.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--server", help="e.g. http://127.0.0.1:8000")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--profile")
    group.add_argument("--features", help="comma-separated feature names")
    parser.add_argument("--max-faces", type=int, default=8)
    args = parser.parse_args()
    if not args.server:
        pipeline = Pipeline()
        for path in args.images:
            result = pipeline.analyze(
                path.read_bytes(),
                profile=args.profile,
                features=args.features.split(",") if args.features else None,
                max_faces=args.max_faces,
            )
            print(result.model_dump_json())
        return
    params = {"max_faces": args.max_faces}
    if args.features:
        params["features"] = args.features
    if args.profile:
        params["profile"] = args.profile
    token = os.getenv("FACE_API_KEY")
    headers = {"Content-Type": "application/octet-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(
        base_url=args.server, headers=headers, timeout=httpx.Timeout(35, connect=3), trust_env=False
    ) as client:
        for path in args.images:
            with path.open("rb") as stream:
                response = client.post("/v1/analyze", params=params, content=stream)
            response.raise_for_status()
            print(Analysis.model_validate_json(response.content).model_dump_json())


if __name__ == "__main__":
    main()
