"""Download model snapshots and verify their files against the recorded hashes."""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_models():
    return json.loads((ROOT / "asset_manifest.json").read_text())["models"]


def verify_model(item, model_root):
    directory = Path(model_root) / item["repository"].split("/")[-1]
    files = []
    for filename, expected in item["files"].items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing pinned model asset: {path}")
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {path}: expected {expected}, got {actual}")
        files.append({"file": filename, "sha256": actual, "bytes": path.stat().st_size})
    return {"repository": item["repository"], "revision": item["revision"], "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--model",
        action="append",
        choices=["chronos-2", "chronos-bolt-small", "moirai-1.1-R-base", "moirai-2.0-R-small"],
        help="Download/verify only this model; may be repeated. Defaults to Chronos-2, Chronos-Bolt and Moirai-1.1.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Read existing assets; never access the network or write model files",
    )
    args = parser.parse_args()
    model_root = args.model_root.expanduser().resolve()
    candidates = manifest_models()
    if args.model and "moirai-2.0-R-small" in args.model:
        candidates.append(json.loads((ROOT / "moirai2_asset_manifest.json").read_text()))
    selected = [
        x
        for x in candidates
        if args.model is None or x["repository"].split("/")[-1] in args.model
    ]
    for item in selected:
        directory = model_root / item["repository"].split("/")[-1]
        if not args.verify_only:
            # Do not silently replace an existing asset from a different revision.
            for filename, expected in item["files"].items():
                path = directory / filename
                if path.exists() and sha256(path) != expected:
                    raise ValueError(
                        f"Existing model asset differs from the pin: {path}. Use a fresh --model-root."
                    )
            missing = [name for name in item["files"] if not (directory / name).is_file()]
            if missing:
                os.environ.setdefault("HF_HOME", str(model_root / "hf-cache"))
                from huggingface_hub import snapshot_download

                snapshot_download(
                    repo_id=item["repository"],
                    revision=item["revision"],
                    local_dir=directory,
                    allow_patterns=missing,
                )
        checked = verify_model(item, model_root)
        if not args.verify_only:
            (directory / "download_manifest.json").write_text(json.dumps(item, indent=2) + "\n")
        print(
            f"Verified {checked['repository']} @ {checked['revision']} ({len(checked['files'])} files)",
            flush=True,
        )


if __name__ == "__main__":
    main()
