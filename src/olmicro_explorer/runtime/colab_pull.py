"""Check an existing Colab run and fetch verified results when it finishes."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

STAGES = (
    "sft",
    "dpo_human",
    "dpo_ai",
    "reward_human",
    "reward_ai",
    "ppo_human",
    "ppo_ai",
    "grpo_human",
    "grpo_ai",
)


def download(session, remote, target):
    # Keep CLI errors private. Some HTTP exceptions include signed URLs.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        part = Path(tmp) / "download"
        result = subprocess.run(
            ["colab", "download", "-s", session, remote, str(part)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=150,
            check=False,
        )
        if result.returncode or not part.is_file():
            raise OSError(f"Could not download {remote} from {session}")
        part.replace(target)


def fetch(get, out, run):
    cache = out / ("." + run + "-downloads")
    cache.mkdir(exist_ok=True)
    sha = cache / (run + ".sha256")
    get("exports/" + sha.name, sha)
    files = {}
    for row in sha.read_text().splitlines():
        digest, name = row.split()
        files[name] = digest
    names = [f"{run}-{s}.tgz" for s in STAGES] + [f"{run}.tgz"]
    if set(names) != set(files):
        raise ValueError("Incomplete or unexpected archive list")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for name in names:
            dest = cache / name
            if (
                not dest.exists()
                or hashlib.sha256(dest.read_bytes()).hexdigest() != files[name]
            ):
                print("Fetching", name, flush=True)
                get("exports/" + name, dest)
            if hashlib.sha256(dest.read_bytes()).hexdigest() != files[name]:
                raise OSError(f"Transfer checksum failed for {name}")
            with tarfile.open(dest, "r:gz") as archive:
                for m in archive:
                    if not (m.isreg() or m.isdir()) or Path(m.name).parts[0] != run:
                        raise ValueError("Unexpected file in result archive")
                archive.extractall(tmp, filter="data")
        root = Path(tmp) / run
        for s in STAGES:
            if not (root / s / "adapter_model.safetensors").is_file():
                raise ValueError(f"Missing adapter for {s}")
        for name in ("index.html", "review.jsonl", "cues.json", "reward_check.json"):
            if not (root / name).stat().st_size:
                raise ValueError(f"Missing results in {name}")
        config = json.loads((root / "manifest.json").read_text())["config"]
        if run != f"seed-{config['seed']}" or set(
            json.loads((root / "summary.json").read_text())
        ) != set(STAGES):
            raise ValueError("Unexpected seed or stage list")
        if (out / run).exists():
            raise FileExistsError(out / run)
        root.rename(out / run)
    for name in names:
        (cache / name).unlink()
    sha.replace(out / sha.name)
    cache.rmdir()
    print("Report", out / run / "index.html", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="Colab CLI session name")
    parser.add_argument("--remote", required=True, help="Remote workspace folder")
    parser.add_argument(
        "--out", type=Path, required=True, help="Local folder; the run lands in OUT/seed-SEED"
    )
    parser.add_argument(
        "--seed", type=int, default=1337, help="Training seed of the remote run (%(default)s)"
    )
    parser.add_argument("--job", default="full", help="Remote log and exit marker stem")
    parser.add_argument(
        "--watch", action="store_true", help="Wait and collect results, up to 6 hours"
    )
    args = parser.parse_args()
    if not shutil.which("colab"):
        parser.error("Colab CLI missing from PATH")
    if Path(args.job).name != args.job:
        parser.error("Expected a job name without directories")
    args.out.mkdir(exist_ok=True, parents=True)
    run = f"seed-{args.seed}"
    if (args.out / run).exists():
        parser.error(f"{args.out / run} exists. Choose another --out to preserve it.")

    def get(name, dest):
        download(args.session, args.remote.rstrip("/") + "/" + name, dest)

    deadline = time.monotonic() + 6 * 3600
    log = args.out / (args.job + ".log")
    status = args.out / (args.job + ".exit")
    failures = 0
    while True:
        try:
            get(log.name, log)
            lines = log.read_text().splitlines()
            print(
                time.strftime("%H:%M:%S"),
                *(lines[-1:] if args.watch else lines[-6:]),
                sep="\n",
                flush=True,
            )
            if f"Finished {run}" in lines:
                fetch(get, args.out, run)
                return
            try:
                get(status.name, status)
            except OSError:
                pass  # The exit marker only exists when the wrapper has stopped.
            else:
                if status.read_text().strip() != "0":
                    raise SystemExit(f"Training failed. See {log}")
            failures = 0
            if not args.watch:
                return
        except (OSError, subprocess.TimeoutExpired) as err:
            failures += 1
            if failures >= 5 or not args.watch:
                raise SystemExit(str(err)) from None
            print(err, flush=True)
        if time.monotonic() >= deadline:
            raise SystemExit("Stopped checking after six hours. Re-run to collect.")
        time.sleep(90)


if __name__ == "__main__":
    main()
