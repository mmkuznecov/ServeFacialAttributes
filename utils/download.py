"""Fetch only explicitly pinned artifacts. Run as python -m utils.download."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from src.analysis.registry import DEFAULT_CONFIG, Catalog, Spec, verify


def require_https(request: httpx.Request):
    if request.url.scheme != "https":
        raise ValueError("HTTPS required for model downloads and redirects")


def transfer(client, url, file):
    # Drive can respond with a temporary confirmation page and HTTP 200.
    for attempt in range(3):
        with client.stream("GET", url) as response:
            response.raise_for_status()
            if response.headers.get("content-type", "").lower().startswith("text/html"):
                if response.url.host == "drive.usercontent.google.com" and attempt < 2:
                    continue
                raise ValueError("received HTML instead of model weights")
            for chunk in response.iter_bytes():
                file.write(chunk)
            return


def download(spec: Spec, root: Path, client: httpx.Client):
    if not (spec.weights and spec.url and spec.sha256):
        raise ValueError("No pinned download. Provision a trusted local checkpoint instead.")
    dest = root / spec.weights
    if verify(dest, spec.sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            transfer(client, spec.url, file)
            file.close()
            if not verify(tmp, spec.sha256):
                raise ValueError(f"checksum mismatch: {dest.name}")
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=["yunet"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--all-pinned", action="store_true", help="download all models with a URL and digest"
    )
    args = parser.parse_args()
    catalog = Catalog.read(args.config)
    if args.all_pinned:
        args.names = [name for name, spec in catalog.models.items() if spec.url]
    with httpx.Client(
        timeout=60, follow_redirects=True, max_redirects=5, event_hooks={"request": [require_https]}
    ) as client:
        for name in args.names:
            if name not in catalog.models:
                parser.error(f"unknown model: {name}")
            print(download(catalog.models[name], args.config.parent, client))


if __name__ == "__main__":
    main()
