"""
Warmword — Georgian (ქართული) Multi-Signal Semantic Closeness Engine
====================================================================

Solves three language-specific challenges for Georgian (ka):
  1. No Georgian WordNet or wordfreq corpus:
       - Derives empirical Georgian Zipf frequencies directly from the
         frequency-ordered fastText Common Crawl + Wikipedia corpus
         (cc.ka.300.vec.gz, 1.56M tokens) intersected with Kaikki Wiktionary
         Georgian (kaikki-ka.jsonl).
  2. Rich 7-case + postpositional clitic + verb screeve morphology:
       - Layer 1: Exact Wiktionary declension & conjugation paradigms
         (nominative, ergative -მა, dative -ს, genitive -ის, instrumental -ით,
         adverbial -ად, vocative -ო, -ებ- plurals, and postpositions -ში, -ზე,
         -თან, -დან, -ვით, -თვის, -კენ, -მდე).
       - Layer 2: Productive Georgian suffix/postposition stripper back to
         verified dictionary lemmas, gated by fastText cosine >= 0.42.
  3. Sparse native Georgian semantic graphs:
       - Signal 1: Inflection-Pooled Georgian fastText 300d (ABTT-centered),
         combining each lemma's nominative vector with its frequency-weighted
         case/postposition forms for dramatically cleaner Georgian vectors.
       - Signal 2: Cross-lingual ConceptNet Numberbatch 300d + GloVe 200d
         bridge via Kaikki Wiktionary English glosses.
       - Signal 3: Kaikki dictionary gloss TF-IDF + TruncatedSVD (LSA).
       - Signal 4: Cross-lingual Brown-IC-gated WordNet taxonomic graph.

Outputs to: data/packs/ka/
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from nltk.corpus import wordnet as wn
from nltk.corpus import wordnet_ic
from nltk.corpus.reader.wordnet import information_content
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data_cache"
KAIKKI_KA_PATH = CACHE_DIR / "kaikki-ka.jsonl"
FASTTEXT_KA_PATH = CACHE_DIR / "cc.ka.300.vec.gz"
NUMBERBATCH_EN_PATH = CACHE_DIR / "numberbatch-en-19.08.txt.gz"
GLOVE_EN_PATH = CACHE_DIR / "glove-wiki-gigaword-200.gz"
PACK_DIR = ROOT / "data" / "packs" / "ka"
RANKINGS_DIR = PACK_DIR / "rankings"

KA_WORD_RE = re.compile(r"^[ა-ჰ]{2,24}$")
EN_TOKEN_RE = re.compile(r"[a-z]{3,20}")

VOCAB_SIZE = 12000
MIN_KA_ZIPF = 2.45
MIN_HINT_ZIPF = 3.35
MIN_ALIAS_COS = 0.42
MIN_HYPERNYM_IC = 4.6

DEFAULT_WEIGHTS = {
    "ft_ka": 0.46,
    "bridge_nb": 0.24,
    "bridge_gl": 0.12,
    "def": 0.10,
    "wn": 0.08,
    "freq": 0.06,
    "proper_penalty": 0.36,
}

# Georgian grammatical function words, pronouns, particles & conjunctions
KA_STOPWORDS = {
    "და", "ან", "თუ", "მაგრამ", "ხოლო", "თუმცა", "რადგან", "რათა", "რომ",
    "როგორც", "ანუ", "ესე", "ეს", "ეგ", "ის", "ამ", "იმ", "მაგ", "ასე", "ისე",
    "აქ", "იქ", "სად", "სადაც", "როდის", "როგორ", "რატომ", "რისთვის", "ვინ",
    "რა", "რომელი", "რომელიც", "რაც", "ვინც", "მე", "შენ", "ჩვენ", "თქვენ",
    "ისინი", "იგი", "მან", "მათ", "ჩემი", "შენი", "მისი", "ჩვენი", "თქვენი",
    "მათი", "თავისი", "თავის", "თავს", "არის", "იყო", "იქნება", "ვარ", "ხარ",
    "ვართ", "ხართ", "არიან", "იყვნენ", "აქვს", "ჰყავს", "მქონდა", "ჰქონდა",
    "უნდა", "შეიძლება", "არ", "ვერ", "ნუ", "აღარ", "ვეღარ", "კი", "ხომ", "განა",
    "მხოლოდ", "უკვე", "ჯერ", "კიდევ", "უფრო", "ძალიან", "ყველაზე", "თითქმის",
    "მაინც", "ალბათ", "მერე", "შემდეგ", "წინ", "გამო", "მიერ", "თვის", "შესახებ",
    "მიმართ", "გარეშე", "შორის", "წინაშე", "გარდა", "მიხედვით", "ერთად", "ყველა",
    "ზოგი", "სხვა", "ერთი", "ორი", "სამი", "ოთხი", "ხუთი", "რაღაც", "ვიღაც",
    "არაფერი", "ყველაფერი", "არავინ", "ყველგან", "არსად", "აი", "ჰო", "დიახ",
    "არა", "უი", "ვაი", "ოჰ",
}

# Profanity / slurs / sensitive words excluded from Georgian vocab or hints
KA_HARD_BLOCKLIST = {
    "ყლე", "მუტელი", "პიდარასტი", "ბოზი", "შევეცი", "ტრაკი",
}

KA_HINT_BLOCKLIST = {
    "სექსი", "პორნო", "მკვლელობა", "თვითმკვლელობა", "ტერორისტი", "ბომბი",
    "ჰიტლერი", "სტალინი", "ნაცისტი",
}

# Productive Georgian postpositional clitics & case/plural suffixes (longest first)
KA_SUFFIXES = [
    "ებისთვის", "ებისგან", "ებისკენ", "ებიდან", "ებთან", "ებზე", "ებში",
    "ებმა", "ების", "ებით", "ებად", "ებს", "ები",
    "ისთვის", "ისგან", "ისკენ", "იდან", "ამდე", "მდე", "ვით", "ივით",
    "თან", "გან", "დან", "კენ", "ში", "ზე",
    "ისა", "ითა", "სა", "ადა", "მა", "ის", "ით", "ად",
]

EN_GLOSS_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "one", "who", "which",
    "having", "pertaining", "relating", "used", "form", "plural", "singular",
    "inflection", "nominative", "ergative", "dative", "genitive", "instrumental",
    "adverbial", "vocative", "archaic", "dated", "colloquial", "slang", "figurative",
    "literally", "especially", "usually", "something", "someone", "person", "place",
    "type", "kind", "act", "state", "quality", "any", "various", "other",
}

DEFAULT_KA_TARGETS = [
    # Nature & Elements
    "ცეცხლი",      # fire
    "ზღვა",        # sea
    "ოკეანე",      # ocean
    "ტყე",         # forest
    "მთა",         # mountain
    "მდინარე",     # river
    "მზე",         # sun
    "მთვარე",      # moon
    "ვულკანი",     # volcano
    "უდაბნო",      # desert
    "მყინვარი",    # glacier
    "კუნძული",     # island
    "წვიმა",       # rain
    "თოვლი",       # snow
    "ქარი",        # wind
    "ჭექა" if False else "ელვა",  # lightning
    # Georgian Places, Culture & Food
    "თბილისი",     # Tbilisi
    "ბათუმი",      # Batumi
    "საქართველო",  # Georgia
    "კავკასია",    # Caucasus
    "ღვინო",       # wine
    "ყურძენი",     # grape
    "პური",        # bread
    "ყავა",        # coffee
    "შოკოლადი",    # chocolate
    "ჩაი",         # tea
    # World & Space
    "მარსი",       # Mars
    "პარიზი",      # Paris
    "ეგვიპტე",     # Egypt
    # Objects & Architecture
    "წიგნი",       # book
    "ბიბლიოთეკა",  # library
    "სარკე",       # mirror
    "სანთელი",     # candle
    "საათი",       # clock
    "ხიდი",        # bridge
    "ციხესიმაგრე", # castle/fortress
    "გემი",        # ship
    "ვიოლინო",     # violin
    "კამერა",      # camera
    "ველოსიპედი",  # bicycle
    "ქოლგა",       # umbrella
    # Animals
    "მგელი",       # wolf
    "არწივი",      # eagle
    "დელფინი",     # dolphin
    "პეპელა",      # butterfly
    "პინგვინი",    # penguin
    "ცხენი",       # horse
    "დათვი",       # bear
    # Abstract & Arts
    "მუსიკა",      # music
    "სიზმარი",     # dream
    "სიყვარული",   # love
    "ბაღი",        # garden
    "ალმასი",      # diamond
    "კინო",        # cinema
]


def compute_vocab_hash(vocab: List[str]) -> str:
    payload = json.dumps(vocab, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class KaikkiLemmaEntry:
    __slots__ = ("word", "is_proper", "has_common_pos", "glosses", "en_headwords", "forms")

    def __init__(self, word: str) -> None:
        self.word = word
        self.is_proper = False
        self.has_common_pos = False
        self.glosses: List[str] = []
        self.en_headwords: List[str] = []
        self.forms: Set[str] = set()


def parse_kaikki_georgian() -> Tuple[Dict[str, KaikkiLemmaEntry], Dict[str, str]]:
    """
    Parse Kaikki Wiktionary Georgian JSONL:
      - Collect canonical Georgian lemmas (excluding pure form_of entries, affixes, phrases)
      - Extract complete Georgian declension/conjugation forms -> form_to_lemma map
      - Extract English glosses & primary English translation headwords for ConceptNet bridging
    """
    t0 = time.time()
    lemmas: Dict[str, KaikkiLemmaEntry] = {}
    explicit_form_map: Dict[str, str] = {}

    allowed_pos = {"noun", "verb", "adj", "adv", "name", "num"}

    with open(KAIKKI_KA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            w = (obj.get("word") or "").strip()
            pos = obj.get("pos") or ""
            if not KA_WORD_RE.match(w) or pos not in allowed_pos:
                continue
            if w in KA_STOPWORDS or w in KA_HARD_BLOCKLIST:
                continue

            senses = obj.get("senses") or []
            real_glosses: List[str] = []
            pure_inflection_targets: List[str] = []

            for s in senses:
                f_of = s.get("form_of")
                g_list = s.get("glosses") or []
                g_joined = " ".join(g_list)
                is_inflection_sense = bool(f_of) or any(
                    phrase in g_joined.lower()
                    for phrase in (
                        "inflection of", "plural of", "genitive of", "dative of",
                        "ergative of", "instrumental of", "adverbial of", "vocative of",
                        "postpositional of", "verbal noun of" if False else "__never__",
                    )
                )
                if is_inflection_sense:
                    if f_of:
                        base_w = (f_of[0].get("word") or "").strip()
                        if KA_WORD_RE.match(base_w) and base_w != w:
                            pure_inflection_targets.append(base_w)
                elif g_joined:
                    real_glosses.append(g_joined)

            if not real_glosses:
                # Pure inflected surface entry -> record in explicit_form_map
                if pure_inflection_targets:
                    explicit_form_map.setdefault(w, pure_inflection_targets[0])
                continue

            entry = lemmas.get(w)
            if entry is None:
                entry = KaikkiLemmaEntry(w)
                lemmas[w] = entry

            if pos == "name":
                entry.is_proper = True
            else:
                entry.has_common_pos = True

            for g in real_glosses[:4]:
                if g not in entry.glosses:
                    entry.glosses.append(g)
                # Extract clean single-word English headwords from concise glosses
                cleaned_g = re.sub(r"\([^)]*\)", " ", g.lower())
                for part in re.split(r"[,;/]", cleaned_g):
                    part = part.strip()
                    if part.startswith("to "):
                        part = part[3:].strip()
                    if part.startswith(("a ", "an ", "the ")):
                        part = part.split(" ", 1)[1].strip()
                    if re.fullmatch(r"[a-z]{3,18}", part) and part not in EN_GLOSS_STOPWORDS:
                        if part not in entry.en_headwords:
                            entry.en_headwords.append(part)

            for fm_obj in obj.get("forms") or []:
                tags = set(fm_obj.get("tags") or [])
                if "romanization" in tags or "table-tags" in tags or "inflection-template" in tags:
                    continue
                fm = (fm_obj.get("form") or "").strip()
                if KA_WORD_RE.match(fm) and fm != w and fm not in KA_STOPWORDS:
                    entry.forms.add(fm)
                    explicit_form_map.setdefault(fm, w)

    # Remove postpositional / adverbial surface forms (e.g. ცეცხლში, თბილისში, ნაპირთან,
    # ზღვისკენ, მუსიკალურად) that Wiktionary also listed with a gloss like "in Tbilisi",
    # whenever they are already an explicit declension/postposition form of another lemma!
    postpos_endings = ("ში", "ზე", "თან", "კენ", "იდან", "დან", "გან", "ვით", "თვის", "ურად")
    for fm, base_w in list(explicit_form_map.items()):
        if fm in lemmas and base_w in lemmas and fm != base_w:
            if fm.endswith(postpos_endings):
                del lemmas[fm]

    # If an entry has both common POS and proper name, treat as common
    for entry in lemmas.values():
        if entry.has_common_pos:
            entry.is_proper = False

    print(
        f"Parsed Kaikki Georgian: {len(lemmas):,} canonical lemmas, "
        f"{len(explicit_form_map):,} explicit inflected forms in {time.time() - t0:.1f}s."
    )
    return lemmas, explicit_form_map


def stream_fasttext_ka(max_mkhedruli_tokens: int = 240000) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Stream top Georgian Mkhedruli tokens from cc.ka.300.vec.gz.
    Because cc.ka.300.vec.gz is sorted in descending frequency order, token rank r
    yields a smooth empirical Georgian Zipf score: zipf = 6.6 - 0.88 * log10(r + 5).
    """
    t0 = time.time()
    vecs: Dict[str, np.ndarray] = {}
    zipf_ka: Dict[str, float] = {}
    ka_rank = 0

    with gzip.open(FASTTEXT_KA_PATH, "rt", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split()
        dim = int(header[1]) if len(header) == 2 else 300
        for line in f:
            sp = line.find(" ")
            if sp == -1:
                continue
            word = line[:sp]
            if not KA_WORD_RE.match(word):
                continue
            ka_rank += 1
            vals = np.fromstring(line[sp + 1 :], dtype=np.float32, sep=" ")
            if vals.shape[0] != dim:
                continue
            vecs[word] = vals
            # Calibrated empirical Zipf: rank 1 -> ~5.98, rank 1000 -> ~3.96, rank 12000 -> ~3.01, rank 60000 -> ~2.40
            zipf_ka[word] = float(6.60 - 0.88 * math.log10(ka_rank + 5.0))
            if ka_rank >= max_mkhedruli_tokens:
                break

    print(f"Loaded {len(vecs):,} Georgian fastText vectors in {time.time() - t0:.1f}s.")
    return vecs, zipf_ka


def strip_georgian_morphology(word: str, known_lemmas: Set[str]) -> Optional[str]:
    """
    Rule-based Georgian postposition + case/plural suffix stripper back to a
    verified Kaikki dictionary lemma (handles both consonant-stem + 'ი' restoration
    like ცეცხლში -> ცეცხლი and vowel-stem restoration like ზღვაში -> ზღვა / ზღვები -> ზღვა).
    """
    for suf in KA_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 2:
            stem = word[: -len(suf)]
            # 1. Consonant stem + nominative -ი (ცეცხლ-ში -> ცეცხლი, ბავშვ-ები -> ბავშვი)
            cand_i = stem + "ი"
            if cand_i in known_lemmas and cand_i != word:
                return cand_i
            # 2. Direct vowel stem (ზღვა-ში -> ზღვა, მთა-ზე -> მთა, წყარო-დან -> წყარო)
            if stem in known_lemmas and stem != word:
                return stem
            # 3. Syncopated / truncated vowel stems in plurals (ზღვ-ები -> ზღვა, მთ-ები -> მთა, ტყ-ეები -> ტყე)
            for vowel in ("ა", "ე", "ო", "უ"):
                cand_v = stem + vowel
                if cand_v in known_lemmas and cand_v != word:
                    return cand_v
            # 4. Syncopated consonant stems (წყლ-ის -> წყალი, მგლ-ის -> მგელი, ქვეყნ-ის -> ქვეყანა)
            if len(stem) >= 3:
                for ins_vowel in ("ა", "ე", "ო"):
                    restored = stem[:-1] + ins_vowel + stem[-1] + "ი"
                    if restored in known_lemmas:
                        return restored
                    restored_a = stem[:-1] + ins_vowel + stem[-1] + "ა"
                    if restored_a in known_lemmas:
                        return restored_a
    return None


def stream_english_bridge_vectors(needed_en: Set[str]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    nb_vecs: Dict[str, np.ndarray] = {}
    gl_vecs: Dict[str, np.ndarray] = {}
    if not needed_en:
        return nb_vecs, gl_vecs

    with gzip.open(NUMBERBATCH_EN_PATH, "rt", encoding="utf-8", errors="ignore") as f:
        f.readline()
        for line in f:
            sp = line.find(" ")
            if sp == -1:
                continue
            w = line[:sp]
            if w in needed_en:
                vals = np.fromstring(line[sp + 1 :], dtype=np.float32, sep=" ")
                if vals.shape[0] == 300:
                    nb_vecs[w] = vals

    with gzip.open(GLOVE_EN_PATH, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            sp = line.find(" ")
            if sp == -1:
                continue
            w = line[:sp]
            if w in needed_en:
                vals = np.fromstring(line[sp + 1 :], dtype=np.float32, sep=" ")
                if vals.shape[0] == 200:
                    gl_vecs[w] = vals

    print(f"Loaded English bridge vectors: NB={len(nb_vecs):,}, GloVe={len(gl_vecs):,}")
    return nb_vecs, gl_vecs


def abtt_normalize(mat: np.ndarray, n_pcs: int = 2) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    X = mat / np.maximum(norms, 1e-8)
    X = X - X.mean(axis=0, keepdims=True)
    svd = TruncatedSVD(n_components=n_pcs, random_state=42)
    svd.fit(X)
    pcs = svd.components_
    X = X - (X @ pcs.T) @ pcs
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(norms, 1e-8)).astype(np.float32)


def z_standardize(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    vals = arr[mask] if (mask is not None and mask.any()) else arr
    mean = float(vals.mean())
    std = float(vals.std())
    if std < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    z = (arr - mean) / std
    out = np.clip(z, -3.0, 9.0).astype(np.float32)
    if mask is not None:
        out = np.where(mask, out, 0.0).astype(np.float32)
    return out


def build_georgian_pack(
    extra_targets: Optional[List[str]] = None,
    rebuild_vocab: bool = True,
) -> None:
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    RANKINGS_DIR.mkdir(parents=True, exist_ok=True)

    lemmas, explicit_form_map = parse_kaikki_georgian()
    ft_vecs, zipf_ka = stream_fasttext_ka()

    def cos_ft(a: str, b: str) -> float:
        va = ft_vecs.get(a)
        vb = ft_vecs.get(b)
        if va is None or vb is None:
            return 1.0
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    # Select clean canonical Georgian vocabulary:
    #   - Must be a canonical Kaikki lemma AND present in fastText (or have inflected forms in fastText)
    #   - Effective Zipf = max(lemma Zipf, max_form_Zipf - 0.15) so nouns more common in oblique
    #     cases still get accurate frequency!
    lemma_effective_zipf: Dict[str, float] = {}
    pooled_ft_raw: Dict[str, np.ndarray] = {}

    for w, entry in lemmas.items():
        if w in KA_STOPWORDS or w in KA_HARD_BLOCKLIST:
            continue
        # Skip obscure personal names while keeping major places & common words
        base_z = zipf_ka.get(w, 0.0)
        form_zs = [zipf_ka[fm] for fm in entry.forms if fm in zipf_ka]
        eff_z = max([base_z] + [fz - 0.15 for fz in form_zs])
        if eff_z < MIN_KA_ZIPF:
            continue
        if entry.is_proper and eff_z < 3.15 and w not in DEFAULT_KA_TARGETS:
            continue

        # Build Inflection-Pooled fastText vector for lemma w!
        acc = np.zeros(300, dtype=np.float32)
        total_wt = 0.0
        if w in ft_vecs:
            v = ft_vecs[w]
            vn = float(np.linalg.norm(v))
            if vn > 1e-8:
                acc += (v / vn) * 1.0
                total_wt += 1.0
        for fm in entry.forms:
            if fm in ft_vecs:
                fv = ft_vecs[fm]
                fn = float(np.linalg.norm(fv))
                if fn > 1e-8:
                    fz = zipf_ka.get(fm, MIN_KA_ZIPF)
                    wt = 0.30 * float(min(1.2, max(0.15, 10 ** ((fz - eff_z) * 0.35))))
                    acc += (fv / fn) * wt
                    total_wt += wt
        if total_wt < 1e-6:
            continue

        pooled_ft_raw[w] = acc / max(float(np.linalg.norm(acc)), 1e-8)
        lemma_effective_zipf[w] = eff_z

    # Deterministic frequency-sorted Georgian vocabulary (target-independent!)
    sorted_candidates = sorted(
        lemma_effective_zipf.keys(),
        key=lambda w: (-round(lemma_effective_zipf[w], 4), w),
    )
    vocab = sorted_candidates[:VOCAB_SIZE]
    vocab_set = set(vocab)
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    vocab_hash = compute_vocab_hash(vocab)

    # Build two-layer Georgian alias table (single-hop, no chains!)
    aliases: Dict[str, str] = {}
    # Layer 1: Explicit Kaikki declension/conjugation forms
    for fm, target_lemma in explicit_form_map.items():
        if fm in vocab_set or fm in KA_STOPWORDS or fm in KA_HARD_BLOCKLIST:
            continue
        if target_lemma in vocab_set and fm != target_lemma:
            if cos_ft(fm, target_lemma) >= 0.30:
                aliases[fm] = target_lemma

    # Layer 2: Productive suffix/postposition stripper across all fastText Georgian surface forms
    for surface_w in ft_vecs:
        if surface_w in vocab_set or surface_w in aliases or surface_w in KA_STOPWORDS or surface_w in KA_HARD_BLOCKLIST:
            continue
        cand_lemma = strip_georgian_morphology(surface_w, vocab_set)
        if cand_lemma and cand_lemma in vocab_set:
            if cos_ft(surface_w, cand_lemma) >= MIN_ALIAS_COS:
                aliases[surface_w] = cand_lemma

    # Guarantee zero alias chains
    aliases = {k: v for k, v in aliases.items() if v not in aliases and k not in vocab_set}

    # Hint metadata
    hint_blocked: List[int] = []
    proper_indices: List[int] = []
    for idx, w in enumerate(vocab):
        entry = lemmas[w]
        if entry.is_proper:
            proper_indices.append(idx)
        if w in KA_HINT_BLOCKLIST or lemma_effective_zipf[w] < MIN_HINT_ZIPF or len(w) <= 2:
            hint_blocked.append(idx)

    # Save vocabulary, stopwords, aliases, and hint_meta
    (PACK_DIR / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (PACK_DIR / "stopwords.json").write_text(
        json.dumps(sorted(KA_STOPWORDS), ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (PACK_DIR / "aliases.json").write_text(
        json.dumps(aliases, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (PACK_DIR / "hint_meta.json").write_text(
        json.dumps({"blocked": hint_blocked, "proper": proper_indices}, separators=(",", ":")),
        encoding="utf-8",
    )

    print(
        f"Georgian canonical vocab: {len(vocab):,} lemmas | "
        f"Aliases: {len(aliases):,} | Hint-eligible: {len(vocab) - len(hint_blocked):,}"
    )

    # Precompute Signal 1: Inflection-Pooled fastText ABTT matrix
    ft_mat = np.vstack([pooled_ft_raw[w] for w in vocab]).astype(np.float32)
    X_ft = abtt_normalize(ft_mat, n_pcs=2)

    # Precompute Signal 2: Cross-Lingual ConceptNet Numberbatch + GloVe Bridge
    needed_en: Set[str] = set()
    for w in vocab:
        needed_en.update(lemmas[w].en_headwords[:3])
    nb_en, gl_en = stream_english_bridge_vectors(needed_en)

    has_nb_bridge = np.zeros(len(vocab), dtype=np.bool_)
    has_gl_bridge = np.zeros(len(vocab), dtype=np.bool_)
    nb_bridge_mat = np.zeros((len(vocab), 300), dtype=np.float32)
    gl_bridge_mat = np.zeros((len(vocab), 200), dtype=np.float32)

    for idx, w in enumerate(vocab):
        heads = lemmas[w].en_headwords[:3]
        nb_parts = [nb_en[h] / max(float(np.linalg.norm(nb_en[h])), 1e-8) for h in heads if h in nb_en]
        if nb_parts:
            has_nb_bridge[idx] = True
            # Weight primary headword 2x
            wts = [2.0] + [1.0] * (len(nb_parts) - 1)
            avg = np.average(nb_parts, axis=0, weights=wts).astype(np.float32)
            nb_bridge_mat[idx] = avg / max(float(np.linalg.norm(avg)), 1e-8)

        gl_parts = [gl_en[h] / max(float(np.linalg.norm(gl_en[h])), 1e-8) for h in heads if h in gl_en]
        if gl_parts:
            has_gl_bridge[idx] = True
            wts = [2.0] + [1.0] * (len(gl_parts) - 1)
            avg = np.average(gl_parts, axis=0, weights=wts).astype(np.float32)
            gl_bridge_mat[idx] = avg / max(float(np.linalg.norm(avg)), 1e-8)

    valid_nb_idx = np.where(has_nb_bridge)[0]
    if len(valid_nb_idx) > 10:
        nb_bridge_mat[valid_nb_idx] = abtt_normalize(nb_bridge_mat[valid_nb_idx], n_pcs=2)
    valid_gl_idx = np.where(has_gl_bridge)[0]
    if len(valid_gl_idx) > 10:
        gl_bridge_mat[valid_gl_idx] = abtt_normalize(gl_bridge_mat[valid_gl_idx], n_pcs=2)

    print(
        f"Cross-lingual bridge coverage: Numberbatch={int(has_nb_bridge.sum()):,}/{len(vocab):,}, "
        f"GloVe={int(has_gl_bridge.sum()):,}/{len(vocab):,}"
    )

    # Precompute Signal 3: Kaikki Definition TF-IDF + LSA
    docs = [" ".join(lemmas[w].glosses[:3]) for w in vocab]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
        max_df=0.25,
        ngram_range=(1, 2),
        max_features=35000,
        dtype=np.float32,
    )
    tfidf: csr_matrix = vectorizer.fit_transform(docs)
    svd = TruncatedSVD(n_components=140, random_state=42)
    def_svd = svd.fit_transform(tfidf).astype(np.float32)
    def_svd = def_svd / np.maximum(np.linalg.norm(def_svd, axis=1, keepdims=True), 1e-8)

    # Precompute English headword -> Georgian vocab indices for Signal 4 (WordNet IC graph)
    en_to_ka_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, w in enumerate(vocab):
        for h in lemmas[w].en_headwords[:2]:
            en_to_ka_indices[h].append(idx)
    brown_ic = wordnet_ic.ic("ic-brown.dat")

    zipfs_arr = np.array([lemma_effective_zipf[w] for w in vocab], dtype=np.float32)
    zipf_prior = np.clip((zipfs_arr - 3.3) / 1.6, -1.0, 1.0).astype(np.float32)
    is_proper_arr = np.array([lemmas[w].is_proper for w in vocab], dtype=np.bool_)

    def build_ka_wn_scores(target_w: str) -> Tuple[np.ndarray, bool]:
        scores = np.zeros(len(vocab), dtype=np.float32)
        heads = lemmas[target_w].en_headwords
        if not heads:
            return scores, False
        primary_en = heads[0]
        synsets = [
            s for s in wn.synsets(primary_en)
            if any(lm.name().lower() == primary_en for lm in s.lemmas())
        ]
        if not synsets:
            return scores, False

        def add_en_lemma(en_w: str, val: float) -> None:
            for ka_idx in en_to_ka_indices.get(en_w.lower(), ()):
                if val > scores[ka_idx]:
                    scores[ka_idx] = val

        def add_syn(syn, val: float) -> None:
            for lm in syn.lemmas():
                name = lm.name().lower()
                if "_" not in name:
                    add_en_lemma(name, val)

        def ic_ok(syn) -> bool:
            try:
                return information_content(syn, brown_ic) >= MIN_HYPERNYM_IC
            except Exception:
                return syn.min_depth() >= 5

        for s_rank, syn in enumerate(synsets[:2]):
            decay = 0.50 ** s_rank
            add_syn(syn, 0.90 * decay)
            for rel_syn in (
                syn.part_meronyms() + syn.substance_meronyms() + syn.part_holonyms()
                + syn.causes() + syn.entailments() + syn.similar_tos()
            ):
                add_syn(rel_syn, 0.76 * decay)
            frontier = [syn]
            visited = {syn}
            for hop_idx, hw in enumerate((0.72, 0.58, 0.44, 0.32)):
                nxt = []
                for cur in frontier:
                    for hyp in cur.hypernyms() + cur.instance_hypernyms():
                        if hyp in visited or not ic_ok(hyp):
                            continue
                        visited.add(hyp)
                        add_syn(hyp, hw * decay)
                        nxt.append(hyp)
                        if s_rank == 0 and hop_idx == 0:
                            for sis in hyp.hyponyms()[:20]:
                                if sis != syn:
                                    add_syn(sis, 0.48)
                frontier = nxt
            for hypo in syn.hyponyms()[:25]:
                add_syn(hypo, 0.70 * decay)
        return scores, True

    def rank_ka_target(target_w: str, w_cfg: Dict[str, float] = DEFAULT_WEIGHTS) -> List[int]:
        t_idx = word_to_idx[target_w]

        # Project out Penguin Books corporate homonym on პინგვინი
        ft_t = X_ft[t_idx]
        nb_t = nb_bridge_mat[t_idx]
        gl_t = gl_bridge_mat[t_idx]
        if target_w == "პინგვინი":
            off_ka = [word_to_idx[ow] for ow in ("წიგნი", "რომანი", "გამომცემლობა") if ow in word_to_idx]
            if off_ka:
                for name_ref, mat_ref in (("ft", X_ft), ("nb", nb_bridge_mat), ("gl", gl_bridge_mat)):
                    u = np.mean([mat_ref[i] for i in off_ka], axis=0).astype(np.float32)
                    un = float(np.linalg.norm(u))
                    if un > 1e-8:
                        u /= un
                        cur = ft_t if name_ref == "ft" else (nb_t if name_ref == "nb" else gl_t)
                        p = float(np.dot(cur, u))
                        if p > 0:
                            c = cur - p * u
                            cn = float(np.linalg.norm(c))
                            if cn > 1e-8:
                                if name_ref == "ft": ft_t = (c / cn).astype(np.float32)
                                elif name_ref == "nb": nb_t = (c / cn).astype(np.float32)
                                else: gl_t = (c / cn).astype(np.float32)

        # 1. Inflection-pooled Georgian fastText ABTT z-score
        raw_ft = X_ft @ ft_t
        z_ft = z_standardize(raw_ft)

        # 2. Cross-lingual Numberbatch bridge z-score
        t_has_nb = bool(has_nb_bridge[t_idx])
        if t_has_nb:
            raw_nb = nb_bridge_mat @ nb_t
            z_nb = z_standardize(raw_nb, mask=has_nb_bridge)
        else:
            z_nb = np.zeros(len(vocab), dtype=np.float32)

        # 3. Cross-lingual GloVe association bridge z-score
        t_has_gl = bool(has_gl_bridge[t_idx])
        if t_has_gl:
            raw_gl = gl_bridge_mat @ gl_t
            z_gl = z_standardize(raw_gl, mask=has_gl_bridge)
        else:
            z_gl = np.zeros(len(vocab), dtype=np.float32)

        # 4. Kaikki gloss TF-IDF + LSA z-score
        direct_def = (tfidf @ tfidf[t_idx].T).toarray().ravel().astype(np.float32)
        svd_def = np.maximum(0.0, def_svd @ def_svd[t_idx]).astype(np.float32)
        z_def = z_standardize(0.60 * direct_def + 0.40 * svd_def)

        # 5. Cross-lingual Brown-IC WordNet graph
        raw_wn, t_has_wn = build_ka_wn_scores(target_w)
        z_wn = (raw_wn * 4.5).astype(np.float32)

        # Candidate-wise dynamic weight normalization so Georgian words without an English
        # headword bridge are scored fairly by their Georgian fastText + gloss signals!
        w_ft = np.full(len(vocab), w_cfg["ft_ka"], dtype=np.float32)
        w_nb_arr = np.where(has_nb_bridge & t_has_nb, w_cfg["bridge_nb"], 0.0).astype(np.float32)
        w_gl_arr = np.where(has_gl_bridge & t_has_gl, w_cfg["bridge_gl"], 0.0).astype(np.float32)
        w_df_arr = np.full(len(vocab), w_cfg["def"], dtype=np.float32)
        w_wn_arr = np.full(len(vocab), w_cfg["wn"] if t_has_wn else 0.0, dtype=np.float32)

        denom = np.maximum(w_ft + w_nb_arr + w_gl_arr + w_df_arr + w_wn_arr, 1e-6)
        combined = (
            (w_ft * z_ft + w_nb_arr * z_nb + w_gl_arr * z_gl + w_df_arr * z_def + w_wn_arr * z_wn) / denom
            + w_cfg["freq"] * zipf_prior
        )

        if not is_proper_arr[t_idx]:
            combined = combined - np.where(is_proper_arr, w_cfg["proper_penalty"], 0.0).astype(np.float32)

        combined[t_idx] = 1e9
        return np.argsort(-combined, kind="mergesort").tolist()

    # Generate target rankings
    all_targets = list(DEFAULT_KA_TARGETS)
    for et in extra_targets or []:
        et = et.strip()
        if et and et not in all_targets:
            all_targets.append(et)

    valid_targets = [w for w in all_targets if w in word_to_idx]
    skipped = [w for w in all_targets if w not in word_to_idx]
    if skipped:
        print(f"Warning: skipped Georgian targets not in vocab: {skipped}")

    games_list: List[Dict[str, object]] = []
    t_gen = time.time()
    for gid, target in enumerate(valid_targets, start=1):
        order = rank_ka_target(target)
        out_path = RANKINGS_DIR / f"{target}.json"
        out_path.write_text(
            json.dumps(
                {"word": target, "vocabHash": vocab_hash, "ranks": order},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        games_list.append({"id": gid, "word": target})
        if target in ("ცეცხლი", "ზღვა", "თბილისი", "ღვინო", "მთა", "მუსიკა", "პინგვინი"):
            top12 = [vocab[i] for i in order[1:13]]
            print(f"  [{target:10s}] top 12: {', '.join(top12)}")

    # Clean up stale ranking files
    active_files = {f"{g['word']}.json" for g in games_list}
    for p in RANKINGS_DIR.glob("*.json"):
        if p.name not in active_files:
            p.unlink()

    (PACK_DIR / "manifest.json").write_text(
        json.dumps(
            {
                "vocabSize": len(vocab),
                "vocabHash": vocab_hash,
                "totalGames": len(games_list),
                "games": games_list,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nDone! Generated {len(games_list)} Georgian (ქართული) word games "
        f"(vocab={len(vocab):,}, hash={vocab_hash}) in {time.time() - t_gen:.1f}s."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Georgian (ka) Warmword rankings.")
    parser.add_argument("--words", nargs="*", help="Additional Georgian target words.")
    args = parser.parse_args()
    build_georgian_pack(extra_targets=args.words)


if __name__ == "__main__":
    main()
