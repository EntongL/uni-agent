"""Structural schedule label. Reads kernel source only; it does not open arm names or timings."""
import re
import sys
from pathlib import Path


LAUNCH = re.compile(r"^\s*(?!if\b)(?:self\.)?([A-Za-z_][A-Za-z0-9_]*)\[", re.M)


def launches(text):
    found = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        match = re.match(r"(?:self\.)?([A-Za-z_][A-Za-z0-9_]*)\[", stripped)
        if match and match.group(1) not in {"range", "dict", "list", "tuple"}:
            found.append(match.group(1))
    return found


def classify(text, family):
    sites = launches(text)
    names = set(sites)
    if family == "reduction":
        if len(sites) >= 2 and re.search(r"partial|nblocks", text):
            if len(names) >= 2:
                return "two"
            return "mixed"
        if len(sites) == 1:
            return "single"
        if len(sites) == 0:
            return "unreadable"
        return "other"
    if len(sites) == 1 and re.search(r"tl\.dot", text):
        return "fused"
    if len(sites) >= 2 and re.search(r"tl\.dot", text) and re.search(r"empty\(", text):
        dot_kernels = [name for name in sites if name != sites[-1]]
        if dot_kernels:
            return "split"
    if len(sites) == 0:
        return "unreadable"
    if len(sites) >= 2:
        return "other"
    return "unreadable"


def main():
    family = sys.argv[1]
    path = Path(sys.argv[2])
    text = path.read_text(encoding="utf-8", errors="replace")
    print(classify(text, family))


if __name__ == "__main__":
    main()
