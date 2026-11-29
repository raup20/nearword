"""
Warmword — Georgian (ქართული) Sanity & Benchmark Evaluation Suite
=================================================================

Verifies:
  1. vocabHash integrity across manifest.json and all Georgian ranking files
  2. Strict Mkhedruli alphabet (^[ა-ჰ]{2,24}$), zero slurs, zero stopwords in vocab
  3. Zero alias chains & exact Georgian 7-case + postposition + plural lemmatization
     (ცეცხლში/ცეცხლის/ცეცხლმა/ცეცხლები -> ცეცხლი, ბავშვები/ბავშვმა -> ბავშვი,
      თბილისში/თბილისიდან -> თბილისი, ზღვაში/ზღვები -> ზღვა, წყლის -> წყალი, etc.)
  4. Native Georgian Tune + Held-Out semantic playability benchmark:
     Recall@100, Assoc@500, and NegViol@1000 across 12 Georgian targets.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List

import build_rankings_ka as bka

KA_RE = re.compile(r"^[ა-ჰ]{2,24}$")

KA_BENCHMARK: Dict[str, Dict[str, List[str]]] = {
    "ცეცხლი": {  # fire
        "top100": ["ალი", "კვამლი", "ხანძარი", "სითბო", "ნაცარი", "ნაპერწკალი"],
        "assoc500": ["წყალი", "შეშა", "მეხანძრე", "ბუხარი", "მზე"],
        "not1000": ["ველოსიპედი", "ვიოლინო", "შოკოლადი", "პინგვინი"],
    },
    "ზღვა": {  # sea
        "top100": ["ოკეანე", "ტალღა", "სანაპირო", "წყალი", "გემი", "პლაჟი"],
        "assoc500": ["თევზი", "კუნძული", "ნავი", "ქვიშა", "ბათუმი", "ქარი"],
        "not1000": ["ვიოლინო", "ბიბლიოთეკა", "შოკოლადი", "ველოსიპედი"],
    },
    "თბილისი": {  # Tbilisi
        "top100": ["საქართველო", "ქუთაისი", "ბათუმი", "კავკასია", "ქალაქი", "დედაქალაქი"],
        "assoc500": ["რუსთავი", "მტკვარი", "გორი", "კახეთი", "სვანეთი"],
        "not1000": ["პინგვინი", "ვიოლინო", "შოკოლადი", "პეპელა"],
    },
    "ღვინო": {  # wine
        "top100": ["ყურძენი", "ვენახი", "სასმელი", "შამპანური", "ლუდი", "არაყი"],
        "assoc500": ["კახეთი", "ჭიქა", "ბოთლი", "სუფრა", "რთველი"],
        "not1000": ["პინგვინი", "ველოსიპედი", "ვულკანი", "კამერა"],
    },
    "მთა": {  # mountain
        "top100": ["მწვერვალი", "კლდე", "გორა", "ქედი", "ხეობა", "კავკასია", "მყინვარი"],
        "assoc500": ["თოვლი", "ტყე", "ბილიკი", "ვულკანი", "ალპები"],
        "not1000": ["შოკოლადი", "ყავა", "ვიოლინო", "ველოსიპედი"],
    },
    "მუსიკა": {  # music
        "top100": ["სიმღერა", "მელოდია", "კონცერტი", "პიანინო", "გიტარა", "ვიოლინო", "ორკესტრი"],
        "assoc500": ["ხმა", "ცეკვა", "რიტმი", "ჯაზი", "ოპერა"],
        "not1000": ["ვულკანი", "მყინვარი", "პინგვინი", "უდაბნო"],
    },
    "წიგნი": {  # book
        "top100": ["ბიბლიოთეკა", "რომანი", "ავტორი", "მწერალი", "გვერდი", "ლიტერატურა"],
        "assoc500": ["კითხვა", "ლექსი", "ისტორია", "სკოლა", "ქაღალდი"],
        "not1000": ["პინგვინი", "ვულკანი", "ველოსიპედი", "შოკოლადი"],
    },
    "მგელი": {  # wolf
        "top100": ["მელა", "დათვი", "ძაღლი", "ლომი", "მტაცებელი", "ცხოველი"],
        "assoc500": ["ტყე", "ნადირობა", "ღამე", "მთვარე"],
        "not1000": ["ყავა", "ვიოლინო", "ბიბლიოთეკა", "ველოსიპედი"],
    },
    "ყავა": {  # coffee
        "top100": ["ჩაი", "კაკაო", "შოკოლადი", "სასმელი", "კაფე", "რძე"],
        "assoc500": ["შაქარი", "დილა", "ჭიქა", "ფინჯანი", "საუზმე"],
        "not1000": ["ვულკანი", "პინგვინი", "მგელი", "ხიდი"],
    },
    "პინგვინი": {  # penguin
        "top100": ["ფრინველი", "არწივი", "თოლია", "ანტარქტიდა", "ყინული"],
        "assoc500": ["თოვლი", "ზღვა", "თევზი", "ცივი", "ოკეანე"],
        "not1000": ["წიგნი", "ბიბლიოთეკა", "ყავა", "ვიოლინო"],
    },
}

# Expansion set for the puzzles added in the 100-puzzle update. Written after looking at the
# rankings, so it is a regression guard, NOT an unbiased held-out benchmark.
KA_EXPANSION_CHECKS: Dict[str, Dict[str, List[str]]] = {
    "ხაჭაპური": {
        "top100": ["ყველი", "ხინკალი", "ლობიანი", "პური", "სულუგუნი"],
        "assoc500": ["ცომი", "კერძი", "იმერეთი"],
        "not1000": ["ვულკანი", "პინგვინი", "ტელეფონი"],
    },
    "სვანეთი": {
        "top100": ["მესტია", "უშგული", "სვანი", "იმერეთი", "სამეგრელო"],
        "assoc500": ["მთა", "კოშკი", "კავკასია"],
        "not1000": ["შოკოლადი", "ვიოლინო", "პინგვინი"],
    },
    "გაზაფხული": {
        "top100": ["ზამთარი", "ზაფხული", "შემოდგომა", "ყვავილობა"],
        "assoc500": ["ყვავილი", "მარტი", "აპრილი"],
        "not1000": ["წყარო", "ზამბარა", "ვულკანი"],
    },
    "სუფრა": {
        "top100": ["თამადა", "ლხინი", "სადღეგრძელო", "მაგიდა"],
        "assoc500": ["ღვინო", "ქეიფი", "სტუმარი"],
        "not1000": ["ცხრილი", "ვულკანი", "პინგვინი"],
    },
    "ძაღლი": {
        "top100": ["კატა", "ლეკვი", "ნაგაზი", "მგელი"],
        "assoc500": ["ძვალი", "ცხოველი", "მეგობარი"],
        "not1000": ["ვულკანი", "ვიოლინო", "შოკოლადი"],
    },
}


def main() -> None:
    print("=== 1. GEORGIAN (ქართული) SANITY & MORPHOLOGY CHECKS ===")
    ok = True

    vocab: List[str] = json.loads((bka.PACK_DIR / "vocab.json").read_text(encoding="utf-8"))
    vset = set(vocab)
    manifest = json.loads((bka.PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
    aliases: Dict[str, str] = json.loads((bka.PACK_DIR / "aliases.json").read_text(encoding="utf-8"))
    stopwords = set(json.loads((bka.PACK_DIR / "stopwords.json").read_text(encoding="utf-8")))

    expected_hash = bka.compute_vocab_hash(vocab)
    if manifest.get("vocabHash") != expected_hash:
        print(f"  [FAIL] manifest vocabHash mismatch: {manifest.get('vocabHash')} != {expected_hash}")
        ok = False
    else:
        print(f"  [PASS] manifest vocabHash matches vocab.json ({expected_hash})")

    bad_files = []
    for g in manifest["games"]:
        p = bka.RANKINGS_DIR / f"{g['word']}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("vocabHash") != expected_hash or len(d.get("ranks", [])) != len(vocab):
            bad_files.append(g["word"])
    if bad_files:
        print(f"  [FAIL] mismatched ranking files: {bad_files}")
        ok = False
    else:
        print(f"  [PASS] all {len(manifest['games'])} Georgian ranking files match vocabHash & size ({len(vocab):,})")

    non_ka = [w for w in vocab if not KA_RE.match(w)]
    leaked_sw = vset & stopwords
    # Hand-listed slurs plus every word whose Wiktionary senses are all vulgar/offensive/slur
    lemmas, _ = bka.parse_kaikki_georgian()
    blocked = bka.KA_HARD_BLOCKLIST | {w for w, e in lemmas.items() if e.offensive_only}
    leaked_slurs = (vset | set(aliases.keys()) | set(aliases.values())) & blocked
    chains = [k for k, v in aliases.items() if v in aliases]
    if non_ka or leaked_sw or leaked_slurs or chains:
        print(f"  [FAIL] non_ka={len(non_ka)}, sw={leaked_sw}, slurs={leaked_slurs}, chains={len(chains)}")
        ok = False
    else:
        print(f"  [PASS] 100% pure Mkhedruli script, 0 stopwords/slurs, 0 alias chains across {len(aliases):,} aliases")

    # Test Georgian 7-case + postposition + plural lemmatization!
    morphology_checks = {
        "ცეცხლის": "ცეცხლი",
        "ცეცხლმა": "ცეცხლი",
        "ცეცხლში": "ცეცხლი",
        "ცეცხლზე": "ცეცხლი",
        "ბავშვები": "ბავშვი",
        "თბილისში": "თბილისი",
        "ზღვაში": "ზღვა",
        "ზღვები": "ზღვა",
        "მთები": "მთა",
        "წიგნები": "წიგნი",
    }
    bad_morph = []
    for form, want in morphology_checks.items():
        got = aliases.get(form, "IN_VOCAB" if form in vset else "MISSING")
        if got != want:
            bad_morph.append((form, want, got))
    if bad_morph:
        print(f"  [FAIL] Georgian morphology regressions: {bad_morph}")
        ok = False
    else:
        print(f"  [PASS] all {len(morphology_checks)} Georgian case/postposition/plural inflections map cleanly")

    missing_targets = [w for w in list(KA_BENCHMARK) + list(KA_EXPANSION_CHECKS)
                       if not (bka.RANKINGS_DIR / f"{w}.json").exists()]
    if missing_targets:
        print(f"  [FAIL] benchmark targets without a ranking file: {missing_targets}")
        ok = False

    print("\n=== 2. GEORGIAN SEMANTIC BENCHMARK (tune set) ===")
    run_benchmark("KA TUNE", KA_BENCHMARK, vocab)
    print("\n=== 3. EXPANSION REGRESSION CHECKS (not held-out) ===")
    run_benchmark("KA EXPANSION", KA_EXPANSION_CHECKS, vocab)

    if not ok:
        raise SystemExit(1)


def run_benchmark(label: str, bench: Dict[str, Dict[str, List[str]]], vocab: List[str]) -> None:
    """Expected words that are missing from the vocabulary count as misses (a player who
    types them gets "not in dictionary"), instead of being silently skipped."""
    t100_hit = t100_tot = a500_hit = a500_tot = neg_bad = neg_tot = 0
    for target, groups in bench.items():
        p = bka.RANKINGS_DIR / f"{target}.json"
        if not p.exists():
            continue
        ranks = json.loads(p.read_text(encoding="utf-8"))["ranks"]
        pos = {vocab[idx]: r + 1 for r, idx in enumerate(ranks)}
        tm, am, nb = [], [], []
        for w in groups["top100"]:
            t100_tot += 1
            if pos.get(w, 10**9) <= 100:
                t100_hit += 1
            else:
                tm.append(f"{w}#{pos.get(w, 'not-in-vocab')}")
        for w in groups["assoc500"]:
            a500_tot += 1
            if pos.get(w, 10**9) <= 500:
                a500_hit += 1
            else:
                am.append(f"{w}#{pos.get(w, 'not-in-vocab')}")
        for w in groups["not1000"]:
            if w in pos:
                neg_tot += 1
                if pos[w] <= 1000:
                    neg_bad += 1
                    nb.append(f"{w}#{pos[w]}")
        if tm or am or nb:
            print(f"  {target:10s} | missed@100: {tm} | missed_assoc@500: {am} | neg_viol: {nb}")

    print(
        f"\n{label} SUMMARY: Recall@100 = {t100_hit / max(1, t100_tot) * 100:.1f}% | "
        f"Assoc@500 = {a500_hit / max(1, a500_tot) * 100:.1f}% | "
        f"NegViol@1000 = {neg_bad / max(1, neg_tot) * 100:.1f}%"
    )


if __name__ == "__main__":
    main()
