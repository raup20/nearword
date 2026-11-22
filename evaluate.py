"""
Nearword — Automated Evaluation, Sanity Suite & Held-Out Weight Tuning
======================================================================

Verifies:
  1. Hard sanity invariants:
       - vocabHash integrity across manifest & every ranking file
       - Zero slurs, zero non-WordNet junk flood (only curated allowlist)
       - Zero leaked fragments, chat slang, brands, politicians, or bare names
       - Hint safety: Zipf >= 3.5, no profanity/identity/violence/modals in hints
       - Zero alias chains & zero vocab words below Zipf 2.5
       - Full duplicate & lemmatizer regression checks (firing->fire, parents->parent,
         towards->toward, fishing->fish, carol/heather/jean preserved, etc.)
  2. Proper Train (16 targets) vs. Held-Out Test (8 targets) benchmark:
       - Recall@100, Assoc@500, NegViol@1000 (including Penguin Books negative controls!),
         and Top100-NDCG reported separately for Tune and Held-Out sets.
  3. --tune grid search strictly on Tune targets (includes DEFAULT_WEIGHTS),
     then evaluates the winning config on the Held-Out targets.

Usage:
  python evaluate.py          # Full sanity + Tune/Held-Out benchmark
  python evaluate.py --tune   # Grid search on Tune set + evaluate on Held-Out
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Tuple

import numpy as np
from wordfreq import zipf_frequency

import build_rankings as br

# 16 Tune targets (used for weight selection)
TUNE_BENCHMARK: Dict[str, Dict[str, List[str]]] = {
    "fire": {
        "top100": ["flame", "blaze", "burn", "heat", "smoke", "firefighter", "bonfire", "campfire", "spark", "ash"],
        "assoc500": ["truck", "red", "camp", "water", "wood", "alarm", "hot", "match"],
        "not1000": ["clothing", "rack", "banana", "penguin", "violin"],
    },
    "miami": {
        "top100": ["florida", "orlando", "tampa", "beach", "hurricane", "tropical"],
        "assoc500": ["ocean", "palm", "sun", "cruise", "vacation", "cuban"],
        "not1000": ["clothing", "penguin", "violin", "glacier", "hammer"],
    },
    "penguin": {
        "top100": ["bird", "antarctica", "ice", "pelican", "walrus", "polar", "arctic"],
        "assoc500": ["snow", "swim", "feather", "beak", "cold", "zoo", "black", "fish"],
        "not1000": ["paperback", "hardcover", "publisher", "pedophile", "peg", "coffee", "violin"],
    },
    "music": {
        "top100": ["song", "melody", "rhythm", "instrument", "concert", "band", "sing", "tune", "musician", "jazz"],
        "assoc500": ["guitar", "piano", "dance", "radio", "album", "sound", "rock", "pop"],
        "not1000": ["penguin", "volcano", "glacier", "hammer", "bridge"],
    },
    "mars": {
        "top100": ["planet", "jupiter", "saturn", "venus", "moon", "space", "martian", "orbit", "nasa"],
        "assoc500": ["red", "rover", "rocket", "astronaut", "solar", "galaxy", "star", "war"],
        "not1000": ["coffee", "penguin", "violin", "bread", "clothing"],
    },
    "coffee": {
        "top100": ["espresso", "latte", "tea", "caffeine", "cafe", "drink", "beverage", "cocoa", "cup"],
        "assoc500": ["morning", "bean", "milk", "sugar", "breakfast", "mug", "roast", "cream"],
        "not1000": ["penguin", "volcano", "sword", "bridge", "glacier"],
    },
    "wolf": {
        "top100": ["fox", "coyote", "dog", "pack", "predator", "bear", "howl", "wild"],
        "assoc500": ["forest", "moon", "hunt", "fur", "fang", "deer", "sheep", "beast"],
        "not1000": ["coffee", "violin", "spreadsheet", "umbrella", "bicycle"],
    },
    "bridge": {
        "top100": ["overpass", "span", "arch", "river", "tunnel", "road", "crossing", "viaduct"],
        "assoc500": ["water", "steel", "tower", "traffic", "highway", "cable", "train"],
        "not1000": ["penguin", "coffee", "chocolate", "banana", "violin"],
    },
    "astronaut": {
        "top100": ["space", "nasa", "spacecraft", "rocket", "moon", "orbit", "spaceship", "planet"],
        "assoc500": ["launch", "mars", "gravity", "helmet", "star", "mission", "satellite"],
        "not1000": ["bread", "penguin", "violin", "coffee", "umbrella"],
    },
    "eagle": {
        "top100": ["hawk", "falcon", "bird", "owl", "vulture", "raptor", "wing", "feather"],
        "assoc500": ["fly", "sky", "nest", "claw", "beak", "soar", "prey", "american"],
        "not1000": ["swastika", "coffee", "bicycle", "umbrella", "bread"],
    },
    "shadow": {
        "top100": ["dark", "darkness", "shade", "light", "silhouette", "ghost", "phantom"],
        "assoc500": ["night", "sun", "cast", "black", "hidden", "figure", "dim"],
        "not1000": ["coffee", "penguin", "bicycle", "bread", "spreadsheet"],
    },
    "garden": {
        "top100": ["flower", "plant", "yard", "park", "tree", "lawn", "orchard", "rose", "greenhouse"],
        "assoc500": ["soil", "seed", "grass", "backyard", "bloom", "vegetable", "patio", "botanical"],
        "not1000": ["penguin", "astronaut", "violin", "pirate", "volcano"],
    },
    "tokyo": {
        "top100": ["japan", "japanese", "kyoto", "osaka", "asia", "city", "capital"],
        "assoc500": ["sushi", "train", "metro", "yen", "subway", "seoul", "beijing"],
        "not1000": ["penguin", "glacier", "hammer", "banana", "violin"],
    },
    "anchor": {
        "top100": ["ship", "boat", "harbor", "chain", "dock", "sail", "nautical", "moor"],
        "assoc500": ["sea", "ocean", "port", "rope", "heavy", "metal", "vessel", "crew"],
        "not1000": ["banana", "chocolate", "penguin", "violin", "glacier"],
    },
    "thunder": {
        "top100": ["lightning", "storm", "thunderstorm", "roar", "rumble", "boom", "thunderbolt"],
        "assoc500": ["rain", "cloud", "loud", "sky", "weather", "flash", "wind", "noise"],
        "not1000": ["coffee", "bread", "violin", "library", "bicycle"],
    },
    "pirate": {
        "top100": ["buccaneer", "ship", "treasure", "captain", "plunder", "bandit", "robber", "sail"],
        "assoc500": ["sea", "sword", "island", "skull", "gold", "crew", "flag", "caribbean"],
        "not1000": ["coffee", "violin", "spreadsheet", "umbrella", "glacier"],
    },
}

# 15 Held-Out Test targets (NEVER inspected during weight selection!)
HELDOUT_BENCHMARK: Dict[str, Dict[str, List[str]]] = {
    "ocean": {
        "top100": ["sea", "water", "wave", "coast", "shore", "beach", "whale", "pacific", "atlantic"],
        "assoc500": ["fish", "ship", "boat", "shark", "coral", "island", "deep", "blue"],
        "not1000": ["violin", "coffee", "bread", "hammer", "library"],
    },
    "castle": {
        "top100": ["palace", "fortress", "king", "knight", "tower", "dungeon", "medieval", "moat"],
        "assoc500": ["queen", "crown", "dragon", "wall", "stone", "throne", "royal", "gate"],
        "not1000": ["coffee", "penguin", "bicycle", "banana", "spreadsheet"],
    },
    "glacier": {
        "top100": ["ice", "iceberg", "antarctica", "arctic", "alpine", "mountain", "snow", "avalanche"],
        "assoc500": ["cold", "freeze", "frozen", "valley", "melt", "polar", "alps"],
        "not1000": ["coffee", "violin", "pirate", "chocolate", "library"],
    },
    "violin": {
        "top100": ["cello", "viola", "fiddle", "orchestra", "string", "piano", "guitar", "music"],
        "assoc500": ["bow", "concert", "symphony", "instrument", "classical", "melody", "note"],
        "not1000": ["penguin", "volcano", "glacier", "hamburger", "bridge"],
    },
    "library": {
        "top100": ["book", "librarian", "archive", "bookshelf", "bookstore", "reading", "museum", "catalog"],
        "assoc500": ["shelf", "read", "study", "paper", "novel", "author", "school", "quiet"],
        "not1000": ["penguin", "volcano", "shark", "banana", "umbrella"],
    },
    "desert": {
        "top100": ["sahara", "sand", "arid", "oasis", "dune", "dry", "wasteland", "cactus"],
        "assoc500": ["hot", "heat", "camel", "sun", "barren", "dust", "canyon", "drought"],
        "not1000": ["penguin", "violin", "library", "umbrella", "bicycle"],
    },
    "diamond": {
        "top100": ["gem", "jewel", "ruby", "emerald", "sapphire", "ring", "crystal", "pearl"],
        "assoc500": ["gold", "jewelry", "precious", "sparkle", "stone", "shiny", "mine", "necklace"],
        "not1000": ["penguin", "bicycle", "bread", "umbrella", "volcano"],
    },
    "volcano": {
        "top100": ["lava", "magma", "eruption", "crater", "volcanic", "erupt", "mountain", "ash"],
        "assoc500": ["fire", "smoke", "earthquake", "rock", "heat", "island", "geology", "hot"],
        "not1000": ["coffee", "violin", "library", "bicycle", "umbrella"],
    },
    "river": {
        "top100": ["stream", "creek", "water", "brook", "tributary", "valley", "waterfall", "canal"],
        "assoc500": ["bridge", "boat", "bank", "flow", "lake", "dam", "flood", "fish"],
        "not1000": ["coffee", "violin", "chocolate", "umbrella", "bicycle"],
    },
    "forest": {
        "top100": ["wood", "woodland", "jungle", "rainforest", "tree", "timber", "grove", "wilderness"],
        "assoc500": ["leaf", "pine", "deer", "trail", "park", "nature", "green", "wildlife"],
        "not1000": ["violin", "coffee", "umbrella", "bicycle", "spreadsheet"],
    },
    "compass": {
        "top100": ["north", "navigation", "map", "needle", "magnetic", "direction", "bearing"],
        "assoc500": ["south", "east", "west", "navigate", "sailor", "orient", "chart", "guide"],
        "not1000": ["coffee", "penguin", "chocolate", "banana", "violin"],
    },
    "mirror": {
        "top100": ["reflection", "reflect", "glass", "reflective", "image", "prism", "lens"],
        "assoc500": ["look", "face", "shine", "wall", "bathroom", "silver", "vanity", "window"],
        "not1000": ["penguin", "volcano", "banana", "pirate", "glacier"],
    },
    "candle": {
        "top100": ["wax", "wick", "flame", "lantern", "lamp", "candlelight", "light", "taper"],
        "assoc500": ["burn", "glow", "fire", "match", "scent", "birthday", "dark", "holder"],
        "not1000": ["penguin", "bicycle", "spreadsheet", "volcano", "glacier"],
    },
    "bicycle": {
        "top100": ["bike", "cycling", "cyclist", "pedal", "wheel", "scooter", "motorcycle", "tandem"],
        "assoc500": ["ride", "helmet", "road", "tire", "handlebar", "chain", "lane", "commute"],
        "not1000": ["penguin", "volcano", "chocolate", "library", "castle"],
    },
    "umbrella": {
        "top100": ["rain", "parasol", "canopy", "shelter", "shade", "cover", "coat"],
        "assoc500": ["wet", "storm", "weather", "handle", "sun", "beach", "dry", "wind"],
        "not1000": ["volcano", "violin", "penguin", "chocolate", "library"],
    },
}


def run_sanity_checks() -> bool:
    print("=== 1. SANITY & WORD-POLICY CHECKS ===")
    ok = True

    vocab: List[str] = json.loads((br.WEB_DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    vset = set(vocab)
    manifest = json.loads((br.WEB_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    aliases: Dict[str, str] = json.loads((br.WEB_DATA_DIR / "aliases.json").read_text(encoding="utf-8"))
    hint_meta = json.loads((br.WEB_DATA_DIR / "hint_meta.json").read_text(encoding="utf-8"))
    hint_blocked = set(hint_meta["blocked"])

    expected_hash = br.compute_vocab_hash(vocab)
    if manifest.get("vocabHash") != expected_hash:
        print(f"  [FAIL] manifest vocabHash mismatch: {manifest.get('vocabHash')} != {expected_hash}")
        ok = False
    else:
        print(f"  [PASS] manifest vocabHash matches vocab.json ({expected_hash})")

    bad_hashes = []
    for g in manifest["games"]:
        p = br.RANKINGS_DIR / f"{g['word']}.json"
        if not p.exists():
            bad_hashes.append((g["word"], "MISSING"))
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("vocabHash") != expected_hash or len(d.get("ranks", [])) != len(vocab):
            bad_hashes.append((g["word"], d.get("vocabHash")))
    if bad_hashes:
        print(f"  [FAIL] ranking hash/length mismatches: {bad_hashes[:5]}")
        ok = False
    else:
        print(f"  [PASS] all {len(manifest['games'])} ranking files match vocabHash & length ({len(vocab):,})")

    # Check non-WordNet count is strictly bounded to curated allowlists (no 3,400 junk flood!)
    non_wn = [w for w in vocab if not br._has_exact_lemma(w)]
    unexpected_non_wn = [w for w in non_wn if w not in br.MODERN_ALLOWLIST and w not in br.MAJOR_PLACES and w not in br.ALLOWED_MODALS_AND_AMBIGUOUS]
    if unexpected_non_wn:
        print(f"  [FAIL] unexpected non-WordNet entries ({len(unexpected_non_wn)}): {unexpected_non_wn[:15]}")
        ok = False
    else:
        print(f"  [PASS] zero uncurated non-WordNet junk ({len(non_wn)} curated modern/place entries only)")

    # Slurs & junk check
    must_be_absent = [
        "nigger", "nigga", "faggot", "retard", "redskin", "spic", "cunt", "coon", "jap", "fuckin",
        "chris", "steve", "tony", "akira", "sato", "tanaka", "los", "angeles", "fla", "isbn",
        "cnn", "msnbc", "espn", "starbucks", "obama", "biden", "trump", "lol", "haha", "omg",
        "dunno", "goin", "whilst", "und", "que", "multi", "macmillan", "schuster", "jedi",
    ]
    leaked = [w for w in must_be_absent if w in vset]
    if leaked:
        print(f"  [FAIL] blocked junk/slurs/names leaked into vocab: {leaked}")
        ok = False
    else:
        print(f"  [PASS] zero slurs, fragments, chat slang, brands, politicians, or bare names leaked")

    # Single-source-of-truth: allowlists and blocklists MUST be disjoint!
    allowlists = br.MAJOR_PLACES | br.MODERN_ALLOWLIST | br.ALLOWED_MODALS_AND_AMBIGUOUS
    blocklists = br.NON_WORD_BLOCKLIST | br.SLUR_BLOCKLIST | br.STOPWORDS
    collisions = sorted(allowlists & blocklists)
    if collisions:
        print(f"  [FAIL] allowlist/blocklist collisions: {collisions}")
        ok = False
    else:
        print("  [PASS] allowlists and blocklists are strictly disjoint (0 collisions)")

    # Hint safety check (modals, gun, hitler, stalin must be guessable but NOT hintable!)
    must_not_hint = ["can", "may", "will", "might", "being", "mine", "gun", "hitler", "stalin", "clinton"]
    w2i = {w: i for i, w in enumerate(vocab)}
    bad_special_hints = [m for m in must_not_hint if m in w2i and w2i[m] not in hint_blocked]
    bad_hints = [
        w for idx, w in enumerate(vocab)
        if idx not in hint_blocked and (w in br.HINT_BLOCKLIST or zipf_frequency(w, "en") < br.MIN_HINT_ZIPF)
    ]
    if bad_hints or bad_special_hints:
        print(f"  [FAIL] unsafe/modal hintable words: bad={bad_hints[:10]}, special={bad_special_hints}")
        ok = False
    else:
        print(f"  [PASS] all {len(vocab) - len(hint_blocked):,} hint-eligible words are clean, non-modal & Zipf >= {br.MIN_HINT_ZIPF}")

    # Min Zipf floor & zero alias chains
    low_zipf = [w for w in vocab if zipf_frequency(w, "en") < br.MIN_VOCAB_ZIPF]
    chains = [(k, v, aliases[v]) for k, v in aliases.items() if v in aliases]
    if low_zipf or chains:
        print(f"  [FAIL] low_zipf={len(low_zipf)}, chains={len(chains)}")
        ok = False
    else:
        print(f"  [PASS] zero vocab words < Zipf {br.MIN_VOCAB_ZIPF} and zero alias chains across {len(aliases):,} aliases")

    # Key words that must be in vocab (incl. sun/van/jersey/max/min/rio/nike/roger,
    # historical figures, famous people >= FAMOUS_PERSON_MIN_ZIPF, and activity gerunds!)
    expected_in_vocab = [
        "sun", "van", "jersey", "max", "min", "rio", "nike", "roger",
        "hitler", "stalin", "mussolini", "clinton", "bush",
        "mozart", "einstein", "shakespeare", "napoleon",
        "gardening", "fishing", "camping", "hunting", "skiing", "shopping", "training",
        "rose", "tired", "drunk", "frozen", "broken", "lost", "media", "found",
        "felt", "spoke", "stole", "lit", "fell", "mine", "may", "will", "can",
        "might", "being", "jeans", "lyrics", "comics", "goods", "toward", "beside",
        "smartphone", "app", "emoji", "selfie", "superhero", "hashtag", "axe", "donut",
        "carol", "heather", "jean", "charlotte", "parent", "symptom", "kilometer", "firework",
    ]
    missing_expected = [w for w in expected_in_vocab if w not in vset]
    if missing_expected:
        print(f"  [FAIL] expected vocab words missing: {missing_expected}")
        ok = False
    else:
        print(f"  [PASS] all {len(expected_in_vocab)} key words present in vocab (incl. sun/van/jersey/max/activity gerunds)")

    # Key duplicate-elimination & alias regression checks
    expected_aliases = {
        "sat": "sit", "roses": "rose", "glaciers": "glacier", "children": "child",
        "founded": "found", "founding": "found", "days": "day", "eggs": "egg",
        "eyes": "eye", "legs": "leg", "laws": "law", "bars": "bar", "cows": "cow",
        "flies": "fly", "drinking": "drink", "eating": "eat", "crying": "cry",
        "kissing": "kiss", "wearing": "wear", "working": "work",
        "firing": "fire", "burning": "burn", "parents": "parent",
        "symptoms": "symptom", "grandparents": "grandparent", "kilometers": "kilometer",
        "kilometres": "kilometer", "lenses": "lens", "towards": "toward",
        "fireworks": "firework", "awkwardly": "awkward", "backwards": "backward",
        "ax": "axe", "doughnut": "donut",
    }
    bad_alias_checks = []
    for k, want in expected_aliases.items():
        got = aliases.get(k, "IN_VOCAB" if k in vset else "MISSING")
        if got != want:
            bad_alias_checks.append((k, want, got))
    if bad_alias_checks:
        print(f"  [FAIL] alias regressions: {bad_alias_checks}")
        ok = False
    else:
        print(f"  [PASS] all {len(expected_aliases)} key alias & duplicate-elimination checks exact")

    return ok


def score_benchmark(
    benchmark: Dict[str, Dict[str, List[str]]],
    rank_lookup_by_target: Dict[str, Dict[str, int]],
    verbose: bool = True,
) -> Tuple[float, float, float, float]:
    top100_hits = top100_total = 0
    assoc500_hits = assoc500_total = 0
    neg_violations = neg_total = 0
    ndcg_sum = 0.0

    for target, groups in benchmark.items():
        pos = rank_lookup_by_target.get(target)
        if not pos:
            continue
        t_miss, a_miss, n_bad = [], [], []
        for w in groups["top100"]:
            if w not in pos:
                continue
            r = pos[w]
            top100_total += 1
            ndcg_sum += 1.0 / np.log2(r + 1)
            if r <= 100:
                top100_hits += 1
            else:
                t_miss.append(f"{w}#{r}")
        for w in groups["assoc500"]:
            if w not in pos:
                continue
            r = pos[w]
            assoc500_total += 1
            if r <= 500:
                assoc500_hits += 1
            else:
                a_miss.append(f"{w}#{r}")
        for w in groups["not1000"]:
            if w not in pos:
                continue
            r = pos[w]
            neg_total += 1
            if r <= 1000:
                neg_violations += 1
                n_bad.append(f"{w}#{r}")
        if verbose and (t_miss or a_miss or n_bad):
            print(f"  {target:10s} | missed@100: {t_miss} | missed_assoc@500: {a_miss} | neg_viol: {n_bad}")

    return (
        top100_hits / max(1, top100_total),
        assoc500_hits / max(1, assoc500_total),
        neg_violations / max(1, neg_total),
        ndcg_sum / max(1, top100_total),
    )


def evaluate_disk_rankings() -> None:
    vocab = json.loads((br.WEB_DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    all_targets = set(TUNE_BENCHMARK) | set(HELDOUT_BENCHMARK)
    lookups: Dict[str, Dict[str, int]] = {}
    for target in all_targets:
        p = br.RANKINGS_DIR / f"{target}.json"
        if p.exists():
            ranks = json.loads(p.read_text(encoding="utf-8"))["ranks"]
            lookups[target] = {vocab[idx]: r + 1 for r, idx in enumerate(ranks)}

    print("\n=== 2A. TUNE SET BENCHMARK (16 targets) ===")
    r100, a500, n_err, ndcg = score_benchmark(TUNE_BENCHMARK, lookups, verbose=True)
    print(f"  TUNE SUMMARY:    Recall@100={r100*100:.1f}% | Assoc@500={a500*100:.1f}% | NegViol@1000={n_err*100:.1f}% | NDCG={ndcg:.3f}")

    print("\n=== 2B. HELD-OUT TEST BENCHMARK (15 unseen targets) ===")
    hr100, ha500, hn_err, hndcg = score_benchmark(HELDOUT_BENCHMARK, lookups, verbose=True)
    print(f"  HELDOUT SUMMARY: Recall@100={hr100*100:.1f}% | Assoc@500={ha500*100:.1f}% | NegViol@1000={hn_err*100:.1f}% | NDCG={hndcg:.3f}")

    print("\n=== 3. KEY SPOT-CHECKS ===")
    checks = [
        ("fire", ["flame", "burn", "heat", "firefighter", "truck", "red", "camp"]),
        ("penguin", ["bird", "antarctica", "ice", "snow", "black", "paperback", "publisher", "pedophile"]),
        ("music", ["song", "melody", "rhythm", "instrument", "mozart", "beethoven"]),
        ("mars", ["planet", "rover", "red", "war", "may"]),
        ("miami", ["florida", "beach", "tampa", "orlando", "hurricane"]),
        ("anchor", ["ship", "boat", "harbor", "chain", "dock"]),
        ("tokyo", ["japan", "kyoto", "city", "sushi", "train"]),
    ]
    for target, words in checks:
        pos = lookups.get(target, {})
        print(f"  {target:8s}: " + ", ".join(f"{w}=#{pos.get(w, 'N/A')}" for w in words))


def run_grid_search() -> None:
    vocab = json.loads((br.WEB_DATA_DIR / "vocab.json").read_text(encoding="utf-8"))
    nb_vectors, _ = br.stream_vectors(br.NUMBERBATCH_PATH, set(vocab), "Numberbatch")
    glove_vectors, _ = br.stream_vectors(br.GLOVE_PATH, set(vocab), "GloVe-200d")
    engine = br.RankingEngine(vocab, nb_vectors, glove_vectors)

    print("\n=== GRID SEARCH (TUNED ON 16 TUNE TARGETS, EVALUATED ON 15 HELD-OUT) ===")
    raw_grid = [
        br.DEFAULT_WEIGHTS,
        {"nb": 0.46, "glove": 0.28, "gloss": 0.08, "def": 0.06, "wn": 0.12, "freq": 0.06, "proper_penalty": 0.40},
        {"nb": 0.44, "glove": 0.30, "gloss": 0.08, "def": 0.06, "wn": 0.12, "freq": 0.07, "proper_penalty": 0.40},
        {"nb": 0.40, "glove": 0.32, "gloss": 0.10, "def": 0.06, "wn": 0.12, "freq": 0.07, "proper_penalty": 0.40},
        {"nb": 0.38, "glove": 0.34, "gloss": 0.10, "def": 0.06, "wn": 0.12, "freq": 0.07, "proper_penalty": 0.40},
        {"nb": 0.42, "glove": 0.26, "gloss": 0.14, "def": 0.06, "wn": 0.12, "freq": 0.07, "proper_penalty": 0.40},
        {"nb": 0.40, "glove": 0.28, "gloss": 0.14, "def": 0.06, "wn": 0.12, "freq": 0.08, "proper_penalty": 0.42},
        {"nb": 0.44, "glove": 0.26, "gloss": 0.10, "def": 0.08, "wn": 0.12, "freq": 0.06, "proper_penalty": 0.38},
        {"nb": 0.38, "glove": 0.30, "gloss": 0.14, "def": 0.06, "wn": 0.12, "freq": 0.07, "proper_penalty": 0.42},
        {"nb": 0.46, "glove": 0.24, "gloss": 0.12, "def": 0.06, "wn": 0.12, "freq": 0.07, "proper_penalty": 0.40},
    ]
    # Deduplicate automatically so every grid entry is unique
    seen_cfgs = set()
    grid = []
    for c in raw_grid:
        key = tuple(sorted(c.items()))
        if key not in seen_cfgs:
            seen_cfgs.add(key)
            grid.append(c)

    best_score = -1.0
    best_cfg = None
    for cfg in grid:
        tune_lookups = {
            t: {vocab[i]: r + 1 for r, i in enumerate(engine.rank_target(t, weights=cfg))}
            for t in TUNE_BENCHMARK if t in engine.word_to_idx
        }
        r100, a500, n_err, ndcg = score_benchmark(TUNE_BENCHMARK, tune_lookups, verbose=False)
        composite = 0.45 * r100 + 0.40 * a500 + 0.15 * ndcg - 1.2 * n_err
        print(
            f"  nb={cfg['nb']:.2f} gl={cfg['glove']:.2f} gs={cfg.get('gloss',0):.2f} def={cfg['def']:.2f} "
            f"wn={cfg['wn']:.2f} f={cfg['freq']:.2f} => "
            f"TUNE R@100={r100*100:.1f}% A@500={a500*100:.1f}% Neg={n_err*100:.1f}% NDCG={ndcg:.3f} [{composite:.4f}]"
        )
        if composite > best_score:
            best_score = composite
            best_cfg = cfg

    # Evaluate ONLY the winning config on the unseen Held-Out test set
    ho_lookups = {
        t: {vocab[i]: r + 1 for r, i in enumerate(engine.rank_target(t, weights=best_cfg))}
        for t in HELDOUT_BENCHMARK if t in engine.word_to_idx
    }
    hr100, ha500, hn_err, hndcg = score_benchmark(HELDOUT_BENCHMARK, ho_lookups, verbose=False)
    print(f"\nBEST ON TUNE:   {best_cfg} (score={best_score:.4f})")
    print(f"HELD-OUT SCORE: Recall@100={hr100*100:.1f}% | Assoc@500={ha500*100:.1f}% | NegViol@1000={hn_err*100:.1f}% | NDCG={hndcg:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Nearword rankings.")
    parser.add_argument("--tune", action="store_true", help="Run Tune/Held-Out weight grid search.")
    args = parser.parse_args()

    ok = run_sanity_checks()
    evaluate_disk_rankings()
    if args.tune:
        run_grid_search()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
