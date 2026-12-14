"""Pack a local archive or unpack the verified snapshot during a Render build."""
import gzip
import hashlib
import json
import shutil
import sys

import numpy as np

import archive

PACK = archive.ROOT / "data/processed/render.npy.gz"
META = PACK.with_suffix(".json")
TARGET = archive.CACHE / "render.npy"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_id():
    if archive.VIEWS.stat().st_size < 200:
        return archive.VIEWS.read_text().split("oid sha256:")[1].split()[0]
    return digest(archive.VIEWS)


if __name__ == "__main__":
    archive.CACHE.mkdir(exist_ok=True)
    if sys.argv[1:] == ["--pack"]:
        rows = archive.load_archive()
        np.save(TARGET, np.stack(list(rows.values())), allow_pickle=False)
        with TARGET.open("rb") as src, gzip.open(PACK, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        META.write_text(json.dumps(dict(views=source_id(), catalog=digest(archive.CATALOG),
                                        matrix=digest(TARGET)), indent=2) + "\n")
    elif sys.argv[1:]:
        sys.exit("Use --pack to regenerate the snapshot or no arguments to unpack.")
    else:
        meta = json.loads(META.read_text())
        if meta["views"] != source_id() or meta["catalog"] != digest(archive.CATALOG):
            sys.exit("Archive changed. Regenerate with python src/render_archive.py --pack")
        with gzip.open(PACK, "rb") as src, TARGET.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if digest(TARGET) != meta["matrix"]:
            sys.exit("Invalid pageview snapshot")
        print("Verified pageview archive")
        import web_models
        web_models.index_baselines()
