"""Check split counts, YOLO label bounds and byte-level image overlap."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import argparse

DATA = Path(__file__).resolve().parent / "dataset"
EXPECTED = {"train": (1876, 8271, 361, 1983, 335),
            "val": (234, 1219, 43, 247, 48), "test": (235, 1181, 44, 225, 30)}


def audit(write=False):
    manifest, overlaps = [], ["split,file,first_split,first_file,sha256"]
    seen = {}
    prefix = defaultdict(set)
    for split, expected in EXPECTED.items():
        images = sorted((DATA / "images" / split).glob("*.jpg"))
        labels = DATA / "labels" / split
        if {p.stem for p in images} != {p.stem for p in labels.glob("*.txt")}:
            raise ValueError(f"Image/label mismatch in {split}")
        keep, counts = [], [0] * 4
        for image in images:
            label = labels / (image.stem + ".txt")
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                c, x, y, w, h = line.split()
                if c not in ("0", "1", "2", "3") or not all(0 <= float(v) <= 1 for v in (x,y,w,h)) or min(float(w),float(h)) <= 0:
                    raise ValueError(f"Invalid label in {label}: {line}")
                counts[int(c)] += 1
            digest = sha256(image.read_bytes()).hexdigest()
            prefix[image.name.split(".rf.")[0]].add(split)
            if digest in seen:
                old_split, old_name = seen[digest]
                overlaps.append(f"{split},{image.name},{old_split},{old_name},{digest}")
            else:
                seen[digest] = split, image.name
                keep.append("./" + image.relative_to(DATA).as_posix())
            for f in (image, label):
                key = digest if f == image else sha256(f.read_bytes()).hexdigest()
                manifest.append(f"{key}  {f.relative_to(DATA).as_posix()}")
        print(split, len(images), counts, "boxes", sum(counts), "first occurrences", len(keep))
        if (len(images), *counts) != expected:
            raise ValueError(f"Unexpected counts in {split}")
        if split != "train":
            (DATA / f"filtered_{split}.txt").write_text("\n".join(keep)+"\n", encoding="utf8")
    print("Unique image hashes:",len(seen), "shared filename prefixes:",sum(len(v)>1 for v in prefix.values()))
    for name, rows in [("SHA256SUMS", manifest), ("overlap.csv", overlaps)]:
        target = DATA / name
        text = "\n".join(rows) + "\n"
        if write:
            target.write_bytes(text.encode())
        elif target.read_text(encoding="utf8") != text:
            raise ValueError(f"Mismatch with {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-manifest", action="store_true", help="Maintainers only: rebuild published checksums")
    audit(parser.parse_args().write_manifest)
