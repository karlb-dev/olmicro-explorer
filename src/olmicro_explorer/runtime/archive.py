"""Write-once catalogs for complete measurement sets in the mounted store."""

from .store import copy, read, sha, write


def publish(store, area, manifest, items):
    if not any(f.is_file() for f in items.values()):
        return
    missing = [k for k, f in items.items() if not f.is_file()]
    if missing:
        raise ValueError(f"Missing {manifest} data " + str(missing[:5]))
    meta = {k: sha(f) for k, f in items.items()}
    existing = read(store / manifest)
    if existing and existing != meta:
        raise ValueError("Choose a new archive for a different run")
    for k, f in items.items():
        dest = store / area / k
        if dest.is_file() and sha(dest) != meta[k]:
            raise ValueError("Changed backup " + k)
        copy(f, dest, meta[k])
    write(store / manifest, meta)
    print("Published", manifest, len(meta), "verified files", flush=True)


def recover(store, area, manifest, items):
    if not (store / manifest).is_file():
        return
    meta = read(store / manifest)
    if set(meta) != set(items):
        raise ValueError(f"Unexpected files for {manifest}")
    for k, path in items.items():
        copy(store / area / k, path, meta[k])
    print("Recovered", manifest, len(meta), "verified files", flush=True)


def check(store, manifest, items):
    if not (store / manifest).is_file():
        return True
    meta = read(store / manifest)
    return set(items) == set(meta) and all(
        p.is_file() and sha(p) == meta[k] for k, p in items.items()
    )
