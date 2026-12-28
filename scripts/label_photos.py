"""Label the real eval photos: click the item once, then pick its eBay color and type.

Name photos <category>_<n>.jpg (rug_1.jpg, wall_art_3.jpg, stool_2.jpg...).
For each photo not yet in labels.csv, a window opens: click the item (that is
the tap SAM gets), then in the terminal pick the color and the type from eBay's
lists by number or name (Enter = no clear answer).
Usage: python scripts/label_photos.py data/my_photos/eval
"""

import csv
import re
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from listright import allowed_values  # noqa: E402

CATEGORIES = {"chair": "CHAIR", "sofa": "SOFA", "rug": "RUG", "table": "TABLE", "wall_art": "WALL_ART",
              "lamp": "LAMP", "planter": "PLANTER", "jar": "JAR", "stool": "STOOL_SEATING", "pillow": "PILLOW"}
SHOW = 900  # longest side of the window, px
FIELDS = ["image", "category", "color", "type", "x", "y"]


def match_choice(answer: str, choices: list[str]) -> str | None:
    """'3' or 'office chair' -> the eBay value; '' -> '' (no clear answer); None if no match."""
    answer = answer.strip()
    if not answer:
        return ""
    if answer.isdigit() and 1 <= int(answer) <= len(choices):
        return choices[int(answer) - 1]
    return next((c for c in choices if c.lower() == answer.lower()), None)


def ask(question: str, choices: list[str]) -> str:
    if not choices:
        return ""
    print("  " + "  ".join(f"{i}={c}" for i, c in enumerate(choices, 1)))
    while (picked := match_choice(input(f"{question}: "), choices)) is None:
        print("  not in eBay's list; type a number, a name, or Enter = no clear answer")
    return picked


def category_of(filename: str) -> str | None:
    m = re.fullmatch(r"([a-z_]+?)_\d+\.(jpe?g|png)", filename.lower())
    return CATEGORIES.get(m.group(1)) if m else None


def to_original(x: int, y: int, scale: float) -> tuple[int, int]:
    """A click on the shrunken window -> pixel in the original photo."""
    return round(x / scale), round(y / scale)


def click(img) -> tuple[int, int]:
    scale = min(1.0, SHOW / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pos = []
    name = "click the item (Esc = skip)"
    cv2.namedWindow(name)
    cv2.setMouseCallback(name, lambda e, x, y, *_: pos.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    while not pos:
        cv2.imshow(name, small)
        if cv2.waitKey(30) == 27:
            break
    cv2.destroyAllWindows()
    return to_original(*pos[0], scale) if pos else (None, None)


def main() -> None:
    folder = Path(sys.argv[1])
    out = folder / "labels.csv"
    done = []
    if out.exists():
        with open(out, encoding="utf-8") as fh:
            done = list(csv.DictReader(fh))
    seen = {r["image"] for r in done}
    for p in sorted(folder.glob("*.*")):
        cat = category_of(p.name)
        if p.name in seen or cat is None:
            if cat is None and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                print(f"skip {p.name}: name it like chair_1.jpg")
            continue
        x, y = click(cv2.imread(str(p)))
        if x is None:
            continue
        color = ask(f"{p.name} ({cat}) color", allowed_values.values(cat, "Color"))
        kind = ask(f"{p.name} ({cat}) type", allowed_values.values(cat, "Type"))
        done.append({"image": p.name, "category": cat, "color": color, "type": kind, "x": x, "y": y})
        with open(out, "w", newline="", encoding="utf-8") as fh:  # save after every photo
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(done)
    print(f"{len(done)} labelled -> {out}")


if __name__ == "__main__":
    main()
