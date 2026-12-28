"""Stage locked inference assets, or verify and install a local/GitHub release."""

from __future__ import annotations

import argparse
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen

from mal.config import project_root
from mal.utils import read_json, sha256_of, write_json

ARCHIVES = {
    "scibert": "exp3_scibert_best.tar.gz",
    "textcnn": "exp2_textcnn_best.tar.gz",
    "tfidf_lr": "exp1_tfidf_best.tar.gz",
}
INDEXES = ("index_scibert_pca256.npz", "index_tfidf_sparse.npz")
ASSETS = (*ARCHIVES.values(), *INDEXES)
MANIFEST = Path("summary/release_manifest.json")
WEIGHTS = {
    "scibert": ("hf/model.safetensors", "hf/config.json", "hf/model_arch.json"),
    "textcnn": ("textcnn.pt", "vocab.json", "model_arch.json"),
    "tfidf_lr": ("model.joblib",),
}
TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "added_tokens.json", "vocab.txt")


def locked_runs(manifest: dict) -> dict[str, str]:
    runs = {}
    for rep in manifest["representatives"]:
        kind, run = rep["model_type"], rep["run_id"]
        if kind in runs or not re.fullmatch(r"[\w-]+(?:[.][\w-]+)*", run):
            raise ValueError(f"Invalid or ambiguous representative: {kind} {run}")
        if run.casefold() in {r.casefold() for r in runs.values()}:
            raise ValueError(f"Duplicate run_id: {run}")
        runs[kind] = run
    return runs


def _files(kind: str) -> set[str]:
    allowed = {"meta.json", *(f"weights/{name}" for name in WEIGHTS[kind])}
    if kind == "scibert":
        allowed.update(f"weights/hf/{name}" for name in TOKENIZER)
    return allowed


def _check_model(directory: Path, kind: str) -> None:
    meta = read_json(directory / "meta.json")
    if meta["model_type"] != kind or meta["run_id"] != directory.name:
        raise ValueError(f"Unexpected model identity in {directory}")
    weights = directory / "weights"
    for name in WEIGHTS[kind]:
        if not (weights / name).is_file():
            raise FileNotFoundError(weights / name)
    if kind == "scibert" and not any(
        (weights / "hf" / name).is_file() for name in ("tokenizer.json", "vocab.txt")
    ):
        raise FileNotFoundError(f"Missing SciBERT tokenizer in {weights}")


def stage_local(outputs: Path) -> list[dict]:
    manifest = read_json(outputs / MANIFEST)
    runs = locked_runs(manifest)
    stage = outputs / "release_stage"
    stage.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=stage) as tmp:
        work = Path(tmp)
        for kind, name in ARCHIVES.items():
            run = outputs / "models" / runs[kind]
            _check_model(run, kind)
            with tarfile.open(work / name, "w:gz") as archive:
                for rel in sorted(_files(kind)):
                    path = run / rel
                    if path.is_file():
                        if path.is_symlink() or not path.resolve().is_relative_to(run.resolve()):
                            raise ValueError(f"Unsafe model file: {path}")
                        archive.add(path, arcname=f"{run.name}/{rel}", recursive=False)
        for name in INDEXES:
            shutil.copyfile(outputs / "index" / name, work / name)
        artifacts = [
            {"filename": name, "sha256": sha256_of(work / name),
             "size_mb": (work / name).stat().st_size / 1_000_000}
            for name in ASSETS
        ]
        write_json(work / "manifest.json", {**manifest, "release_artifacts": artifacts})
        for name in ASSETS:
            (work / name).replace(stage / name)
        (work / "manifest.json").replace(outputs / MANIFEST)
    return artifacts


def _unpack(path: Path, directory: Path, kind: str) -> None:
    # Map exact POSIX member names to trusted destinations. Never interpret a tar
    # path, link target, permission or device as a filesystem instruction.
    allowed = {f"{directory.name}/{rel}": directory / rel for rel in _files(kind)}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            dest = allowed.pop(member.name, None)
            if dest is None or not member.isfile():
                raise ValueError(f"Unsafe or duplicate tar member: {member.name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, dest.open("xb") as target:
                shutil.copyfileobj(source, target)
    _check_model(directory, kind)


def install_release(outputs: Path, *, from_local: Path | None = None,
                    repo: str | None = None, tag: str | None = None) -> None:
    manifest = read_json(outputs / MANIFEST)
    runs = locked_runs(manifest)
    entries = manifest["release_artifacts"]
    hashes = {row["filename"]: row["sha256"] for row in entries}
    if len(entries) != len(ASSETS) or set(hashes) != set(ASSETS):
        raise ValueError("Expected exactly five locked release artifacts")
    if from_local is None:
        if not repo or not re.fullmatch(r"[\w-]+/[\w.-]+", repo) or not tag:
            raise ValueError("Expected --repo owner/repo and --tag tag")
        base = f"https://github.com/{repo}/releases/download/{quote(tag, safe='')}"

    with TemporaryDirectory(dir=outputs) as tmp:
        work = Path(tmp)
        # Verify the same private copies that will be unpacked, including both indexes.
        for name in ASSETS:
            path = work / name
            if from_local is not None:
                shutil.copyfile(from_local / name, path)
            else:
                with urlopen(f"{base}/{name}", timeout=90) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target)
            if sha256_of(path) != hashes[name]:
                raise ValueError(f"SHA256 mismatch: {name}")

        ready = work / "ready"
        for kind, name in ARCHIVES.items():
            _unpack(work / name, ready / "models" / runs[kind], kind)
        (ready / "index").mkdir()
        for name in INDEXES:
            (work / name).rename(ready / "index" / name)

        # Check all collisions before installing. Preserve local training outputs.
        pending = []
        for source in ready.rglob("*"):
            if not source.is_file():
                continue
            dest = outputs / source.relative_to(ready)
            if dest.resolve() != outputs.resolve() / source.relative_to(ready):
                raise ValueError(f"Unsafe destination: {dest}")
            if dest.exists():
                if not dest.is_file() or sha256_of(dest) != sha256_of(source):
                    raise FileExistsError(f"Refusing to overwrite different local file: {dest}")
            else:
                pending.append((source, dest))
        for source, dest in pending:
            dest.parent.mkdir(parents=True, exist_ok=True)
            source.rename(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage-local", action="store_true")
    mode.add_argument("--from-local", type=Path)
    mode.add_argument("--repo", help="GitHub owner/repo")
    parser.add_argument("--tag")
    args = parser.parse_args()
    if (args.repo is None) != (args.tag is None):
        parser.error("--repo and --tag must be supplied together")
    outputs = project_root() / "outputs"
    if args.stage_local:
        for row in stage_local(outputs):
            print(row["filename"], row["size_mb"], "MB", row["sha256"])
    else:
        install_release(outputs, from_local=args.from_local, repo=args.repo, tag=args.tag)
        print(f"Verified and installed {len(ASSETS)} assets in {outputs}")


if __name__ == "__main__":
    main()
