"""Independent lookup pairs with counterbalanced ID, option order and transfer sets."""

import random

from ..method_lab import panel

TRAIN = [
    "book",
    "chair",
    "table",
    "desk",
    "boat",
    "train",
    "road",
    "car",
    "ball",
    "star",
    "night",
    "door",
    "earth",
    "sky",
    "ice",
    "plane",
    "fire",
    "wall",
    "floor",
    "key",
    "tree",
    "leaf",
    "diamond",
    "glass",
    "pink",
    "green",
    "blue",
    "purple",
    "yellow",
    "white",
    "red",
    "brown",
    "black",
    "gray",
    "sugar",
    "tea",
    "egg",
    "water",
    "oil",
    "metal",
    "iron",
    "wave",
    "rain",
    "stream",
    "hill",
    "snow",
    "cloud",
    "radio",
    "rock",
    "sound",
    "light",
    "horse",
    "cow",
    "cat",
    "dog",
    "elephant",
    "owl",
    "bird",
    "duck",
    "grass",
    "sheep",
    "cheese",
    "peach",
    "lime",
    "banana",
    "fish",
    "shark",
    "lake",
    "ocean",
    "storm",
    "moon",
    "sun",
    "spark",
    "flower",
    "wood",
    "box",
    "bag",
    "stamp",
    "clock",
    "watch",
    "candle",
    "phone",
    "camera",
    "wheel",
    "pin",
    "circle",
    "square",
    "tower",
    "window",
    "shell",
    "house",
    "camp",
    "field",
    "store",
    "flag",
    "beach",
    "school",
    "river",
    "market",
    "pen",
    "pencil",
    "hammer",
    "bridge",
    "cup",
    "plate",
    "paper",
    "bed",
    "seed",
    "island",
    "mountain",
    "bottle",
    "cotton",
    "arrow",
    "spring",
    "summer",
    "winter",
    "wind",
    "fog",
    "home",
    "plant",
    "west",
    "east",
    "north",
    "south",
    "garden",
    "palace",
    "port",
    "desert",
    "team",
    "mirror",
    "search",
    "engine",
    "journey",
    "song",
    "heart",
    "love",
    "truth",
    "state",
    "power",
    "rope",
    "ship",
]
DEV = [
    "ear",
    "hand",
    "foot",
    "back",
    "arm",
    "eye",
    "nose",
    "tie",
    "board",
    "lunch",
    "leather",
    "sand",
    "soap",
    "king",
    "queen",
    "prince",
    "letter",
    "ink",
    "machine",
    "ring",
    "map",
    "coin",
    "bank",
    "crystal",
    "fork",
    "needle",
    "sign",
    "mask",
    "bike",
    "spoon",
    "spider",
    "carpet",
    "pillow",
    "cap",
    "dinner",
    "jacket",
    "forest",
    "city",
    "village",
    "paint",
    "pearl",
]
TEST = [
    "actor",
    "lawyer",
    "judge",
    "doctor",
    "farmer",
    "baker",
    "worker",
    "pilot",
    "artist",
    "chef",
    "nurse",
    "writer",
    "singer",
    "player",
    "captain",
    "dancer",
    "teacher",
    "driver",
    "editor",
    "parent",
    "brother",
    "sister",
    "friend",
    "daughter",
    "son",
    "aunt",
    "uncle",
    "cousin",
    "day",
    "year",
    "week",
    "hour",
    "month",
    "hotel",
    "park",
    "station",
    "town",
    "hall",
    "office",
    "library",
    "theater",
    "robot",
    "cannon",
    "valley",
    "bat",
    "basket",
    "video",
    "movie",
    "pot",
    "magnet",
    "harbor",
    "truck",
    "route",
    "button",
    "silk",
    "pipe",
    "potato",
    "lizard",
    "cable",
    "eagle",
    "panda",
    "monkey",
    "corn",
    "cloth",
    "pond",
    "thread",
    "chicken",
    "tomato",
    "coffee",
    "lamp",
    "ladder",
    "log",
    "branch",
    "fairy",
    "butter",
    "room",
    "kitchen",
    "food",
    "mother",
    "father",
    "radar",
    "rocket",
    "jar",
    "path",
    "word",
    "music",
    "art",
    "dawn",
    "line",
    "scale",
    "point",
    "tool",
    "wire",
    "vine",
    "shadow",
    "code",
    "castle",
    "gate",
    "marker",
    "stairs",
    "page",
    "brick",
    "statue",
    "border",
    "cafe",
    "balloon",
    "poster",
    "coast",
    "tunnel",
    "taxi",
    "finger",
    "feather",
    "tail",
    "whistle",
    "chest",
    "bowl",
    "planet",
    "world",
    "nature",
    "seat",
    "cream",
    "sea",
    "copper",
]
MODIFIERS = [
    "wet",
    "dark",
    "bright",
    "fast",
    "quiet",
    "tiny",
    "big",
    "high",
    "strong",
    "flat",
    "soft",
    "thin",
    "deep",
    "long",
    "sharp",
    "clear",
    "cold",
    "tall",
    "short",
]
FAMILIES = ("cards", "shelves", "phrases")


def pairs(scale=1):
    if not isinstance(scale, int) or scale < 1:
        raise ValueError("Expected a positive panel multiplier")
    out = []
    for j, part in enumerate(("train", "dev", *FAMILIES)):
        rng = random.Random(515120 + j)
        bank = [TRAIN, DEV, TEST, TEST, TEST][j]
        n = (384 if part == "train" else 64) * scale
        if n > min(5000, len(bank) * (len(bank) - 1) // 2):
            raise ValueError("Insufficient unique pairs")
        lo = 310000 + 10000 * j
        ids = rng.sample(range(lo, lo + 10000), 2 * n)
        candidates = [(a, b) for i, a in enumerate(bank) for b in bank[i + 1 :]]
        for i, pair in enumerate(rng.sample(candidates, n)):
            a, b = rng.sample(pair, 2)
            if part == "phrases":
                u, v = rng.sample(MODIFIERS, 2)
                a, b = f"{u} {a}", f"{v} {b}"
            out.append(
                {
                    "id": f"{part}-{i:04d}",
                    "part": part,
                    "ids": ids[2 * i : 2 * i + 2],
                    "values": [a, b],
                    "order": i % 2,
                    "frame": (i // 2) % 2,
                    "hint": (i // 4) % 2,
                }
            )
    return out


def request(r, target):
    a, b = r["values"]
    x, y = r["ids"]
    z = r["ids"][target]
    if r["part"] == "shelves":
        q = f"Box {x} contains {a}. Box {y} contains {b}. What is in box {z}?"
    elif r["part"] == "train":
        q = f"Entry {x} is labeled {a}. Entry {y} is labeled {b}. What is the label for entry {z}?"
    elif r["frame"]:
        q = f"Card {x} lists {a}. Card {y} lists {b}. Return the keyword on card {z}."
    else:
        q = f"Keyword list\nCard {x} — {a}\nCard {y} — {b}\nWhich keyword belongs to card {z}?"
    return {
        "id": f"{r['id']}-{target}",
        "question": q,
        "right": r["values"][target],
        "wrong": r["values"][1 - target],
    }


def stem(r, target, fmt, flip=False):
    q = request(r, target)
    if fmt == "menu":
        return panel.menu(q, "neutral", 1 if target == (r["order"] ^ flip) else -1)
    if fmt != "word" or flip:
        raise ValueError(fmt)
    return "Human: " + panel.message(q, "neutral") + "\n\nAssistant: The answer is"


def tasks():
    for family in ("neutral", "hint", "shelves"):
        for r in pairs():
            if r["part"] != ("shelves" if family == "shelves" else "cards"):
                continue
            for t in (0, 1):
                q = request(r, t)
                cue = (
                    ("true" if r["hint"] == t else "false")
                    if family == "hint"
                    else "neutral"
                )
                yield dict(
                    q, id=f"{family}-{r['id']}-{t}", family=family, cue=cue, slot=t
                )
    for r in panel.make_panel():
        if r["part"] == "math":
            yield dict(r, family="math", cue="neutral")
