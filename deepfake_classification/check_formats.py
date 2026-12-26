"""Can a one-line rule spot the fakes without looking at any faces?

Counts the real file format of every image in the deepfake dataset, then
scores the rule "if it is a JPEG, call it fake". Reads files only.

Run:  python check_formats.py
      python check_formats.py "C:\\path\\to\\deepfake-vs-real-60k"
Needs: pip install pillow   (and kagglehub, if you give no path)
"""
import sys
from collections import Counter
from pathlib import Path

from PIL import Image


def find_dataset():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    import kagglehub
    return Path(kagglehub.dataset_download("prithivsakthiur/deepfake-vs-real-60k"))


def folder(root, name):
    matches = [p for p in [root, *root.rglob("*")] if p.is_dir() and p.name.lower() == name.lower()]
    if not matches:
        sys.exit(f"No '{name}' folder found under {root}")
    return matches[0]


def count(path):
    endings, formats, sizes, unreadable = Counter(), Counter(), Counter(), 0
    for f in path.iterdir():
        if not f.is_file():
            continue
        try:
            with Image.open(f) as im:       # reads the header, not just the file name
                formats[im.format] += 1
                sizes[im.size] += 1
                endings[f.suffix.lower()] += 1
        except Exception:
            unreadable += 1
    return endings, formats, sizes, unreadable


root = find_dataset()
result = {}
for name in ("Fake", "Real"):
    endings, formats, sizes, bad = count(folder(root, name))
    result[name] = formats
    print(f"\n{name.upper()}: {sum(formats.values()):,} images")
    print("  file endings :", dict(endings))
    print("  true formats :", dict(formats))
    print("  common sizes :", sizes.most_common(3))
    if bad:
        print("  unreadable   :", bad)

total = sum(sum(c.values()) for c in result.values())
right = result["Fake"]["JPEG"] + (sum(result["Real"].values()) - result["Real"]["JPEG"])
print(f"\nRule 'JPEG means Fake': {right:,} of {total:,} correct = {right / total:.2%}")
print("Your ResNet50 scored 99.87% on its test images.")