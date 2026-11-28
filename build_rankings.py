"""
Nearword — Multi-Signal Semantic Closeness Engine & Pre-Generator
=================================================================

Two-Level Word Policy:
  1. Guessable (~18,000 canonical single English words):
       - Real WordNet lemma (Zipf >= 2.5), excluding bare person names/surnames,
         multi-word name fragments, brands/TV networks, living politicians,
         chat slang, foreign fragments, abbreviations, slurs, and stopwords.
       - Curated MODERN_ALLOWLIST (smartphone, app, emoji, selfie, podcast,
         jeans, lyrics, comics, goods, toward, beside, superhero, etc.)
       - Curated MAJOR_PLACES & allowed modals (can, may, will, might, being, mine).
  2. Hintable (strict subset via hint_meta.json):
       - Zipf >= 3.5, clean (excludes profanity, identity/religious/violence
         terms, modals, interjections), skips proper nouns unless the target is
         itself a proper noun, and skips giveaway derivatives of the target.

Signals (per-target z-score normalized):
  1. ConceptNet Numberbatch 19.08 (ABTT-centered cosine)
  2. Agreement-gated GloVe Wiki-Gigaword 200d (ABTT-centered cosine, dampened
     when Numberbatch disagrees to block Wikipedia sense collisions like
     Penguin Books / Jedi Knight)
  3. Own-definition WordNet TF-IDF + LSA (no hypernym gloss duplication)
  4. Brown Information Content (IC >= 4.6) gated, relevance-sorted WordNet graph
  + Smooth Zipf frequency prior & proper-noun balancing.

Usage:
  python build_rankings.py --rebuild-vocab       # Full rebuild + delete stale files
  python build_rankings.py --words jazz volcano  # Safe incremental add/update
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from nltk.corpus import names as nltk_names
from nltk.corpus import wordnet as wn
from nltk.corpus import wordnet_ic
from nltk.corpus.reader.wordnet import information_content
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from wordfreq import top_n_list, zipf_frequency

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data_cache"
NUMBERBATCH_PATH = CACHE_DIR / "numberbatch-en-19.08.txt.gz"
GLOVE_PATH = CACHE_DIR / "glove-wiki-gigaword-200.gz"
WEB_DATA_DIR = ROOT / "data" / "packs" / "en"
RANKINGS_DIR = WEB_DATA_DIR / "rankings"

VOCAB_SIZE = 18000
MIN_VOCAB_ZIPF = 2.5
MIN_HINT_ZIPF = 3.5
FAMOUS_PERSON_MIN_ZIPF = 3.85
MIN_ALIAS_COSINE = 0.42
MIN_REGULAR_INFLECTION_COSINE = 0.30
MIN_HYPERNYM_IC = 4.6
WORD_RE = re.compile(r"^[a-z]{2,20}$")

# Signal weights (selected by evaluate.py --tune on 16 Tune targets, verified on 15 Held-Out targets)
DEFAULT_WEIGHTS = {
    "nb": 0.42,
    "glove": 0.28,
    "gloss": 0.12,
    "def": 0.06,
    "wn": 0.12,
    "freq": 0.07,
    "proper_penalty": 0.40,
}

# Gram-Schmidt off-sense projections for rare homonym/corporate embedding collisions
# (removes the unwanted sense subspace continuously in both Numberbatch and GloVe)
TARGET_OFF_SENSES: Dict[str, List[str]] = {
    "penguin": ["publisher", "paperback", "hardcover", "book"],
    "miami": ["ohio", "cincinnati", "cleveland", "akron"],
    "eagle": ["swastika", "nazi"],
}

# ---------------------------------------------------------------------------
# 1. Hard Exclusions (never in vocab or aliases)
# ---------------------------------------------------------------------------
SLUR_BLOCKLIST = {
    "nigger", "niggers", "nigga", "niggas", "niglet", "negro", "negroes",
    "faggot", "faggots", "fag", "fags", "retard", "retards", "retarded",
    "redskin", "redskins", "spic", "spics", "cunt", "cunts", "coon", "coons",
    "jap", "japs", "twat", "twats", "chink", "chinks", "kike", "kikes",
    "wetback", "wetbacks", "gook", "gooks", "tranny", "trannies", "shemale",
    "darkie", "darky", "beaner", "beaners", "wop", "wops", "kraut", "krauts",
    "raghead", "towelhead", "paki", "pakis", "zipperhead", "chinaman",
    "honky", "injun", "pickaninny", "sambo", "kyke", "dykes",
    "fuckin", "fucking",
}

# Hard-blocked living politicians, pure TV networks/brands & chat slang
# (blocked even if WordNet has a minor homograph like 'abc'=alphabet or 'trump'=card)
HARD_NON_WORD_BLOCKLIST = {
    # Chat slang & spoken spellings
    "lol", "lmao", "rofl", "haha", "hahaha", "omg", "wtf", "btw", "idk",
    "imo", "imho", "fyi", "tbh", "smh", "irl", "afk", "brb", "ugh", "huh",
    "dunno", "goin", "lookin", "outta", "cuz", "alot", "aint", "yall",
    # Pure TV networks, brands & companies
    "cnn", "msnbc", "nbc", "cbs", "abc", "espn", "bbc", "hbo", "mtv",
    "nikon", "kodak", "rolex", "starbucks", "xbox", "playstation", "nintendo",
    "iphone", "ipad", "macbook", "facebook", "instagram", "twitter", "tiktok",
    "youtube", "netflix", "spotify", "google", "microsoft", "walmart",
    "mcdonalds", "pepsi", "cocacola", "adidas", "gucci", "prada",
    "ferrari", "porsche", "toyota", "honda", "bmw", "mercedes",
    "macmillan", "schuster", "harpercollins", "reuters", "bloomberg",
    # Living contemporary politicians / news figures
    "obama", "biden", "trump", "modi", "putin", "zelensky", "netanyahu",
    "sanders", "pelosi", "macron", "merkel", "xi", "epstein",
}

# Soft-blocked multi-word place fragments, foreign particles & abbreviations:
# ONLY excluded if NOT on an explicit allowlist AND has no common WordNet sense.
FRAGMENT_BLOCKLIST = {
    "los", "angeles", "san", "francisco", "hong", "kong", "las", "puerto",
    "rhode", "del", "der", "la", "le", "von", "de", "und", "que",
    "les", "ing", "pre", "multi", "dade", "lauderdale", "aires", "buenos",
    "sao", "paulo", "kuala", "lumpur", "tel", "aviv", "abu", "dhabi",
    "costa", "rica", "sri", "lanka", "york", "zealand",
    "fla", "isbn", "ltd", "vol", "ave", "lbs", "gov", "usb", "pdf", "inc",
    "corp", "dept", "approx", "misc", "est", "jan", "feb", "apr",
    "aug", "sep", "sept", "oct", "nov", "dec", "tue", "thu", "fri",
    "hr", "hrs", "km", "cm", "mm", "kg", "mg", "ml", "oz", "ft", "yd",
    "sq", "mph", "kph", "rpm",
}

NON_WORD_BLOCKLIST = HARD_NON_WORD_BLOCKLIST | FRAGMENT_BLOCKLIST

# Pure grammatical glue / function words (carefully preserves guessable modals
# & ambiguous content words: can, may, will, might, being, mine, yes, no, up, down)
STOPWORDS = {
    # Articles & determiners
    "a", "an", "the", "this", "that", "these", "those", "such",
    "each", "every", "both", "another", "others", "several", "various",
    # Pronouns & indefinites
    "i", "me", "my", "myself",
    "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves",
    "who", "whom", "whose", "which", "what", "whoever", "whatever",
    "something", "anything", "everything", "nothing",
    "someone", "anyone", "everyone", "nobody",
    "somebody", "anybody", "everybody",
    # Pure auxiliary / copula verbs
    "am", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "having",
    "do", "does", "did", "doing",
    "would", "shall", "should", "could", "must", "cannot", "ought",
    # Conjunctions, interrogatives & structural connectors
    "and", "or", "but", "nor", "if", "then", "else", "than",
    "when", "where", "why", "how", "whenever", "wherever", "wherein",
    "while", "whilst", "although", "though", "albeit", "because", "since",
    "unless", "until", "whether", "whereas", "however", "therefore", "thus",
    "hence", "either", "neither", "yet", "so",
    # Structural prepositions
    "of", "to", "for", "with", "by", "from", "at", "as",
    "into", "onto", "upon", "unto", "per", "via", "about", "among",
    "amongst", "during", "without", "against", "beneath", "beyond",
    "within", "throughout", "thru",
    # Filler adverbs, contractions, titles, interjections
    "very", "just", "also", "too", "only", "already", "ever",
    "etc", "eg", "ie", "vs", "mr", "mrs", "ms", "dr", "jr", "sr", "st",
    "uh", "um", "ah", "oh", "eh", "hm", "hmm", "yeah", "yep", "nope", "nah",
    "ok", "okay", "gonna", "wanna", "gotta", "kinda", "sorta",
    "dont", "doesnt", "didnt", "cant", "couldnt", "wouldnt", "shouldnt",
    "wont", "isnt", "arent", "wasnt", "werent", "havent", "hasnt", "hadnt",
    "thats", "theres", "heres", "whats", "whos", "youre", "theyre",
    "ive", "youve", "weve", "theyve", "youll", "theyll", "im", "hes", "shes", "lets",
}

ALLOWED_2_LETTER = {"ox", "pi", "go", "tv", "id", "no", "up", "in", "on"}

# ---------------------------------------------------------------------------
# 2. Curated Allowlists (modern words, abbreviations, major places, modals)
# ---------------------------------------------------------------------------
MODERN_ALLOWLIST = {
    # Modern tech & culture
    "app", "emoji", "selfie", "smartphone", "podcast", "wifi", "blog", "vlog",
    "meme", "hashtag", "bitcoin", "username", "headphones", "gameplay", "remix",
    "playlist", "ebook", "laptop", "tablet", "browser", "internet", "email",
    "online", "offline", "download", "upload", "pixel", "avatar", "streaming",
    "drone", "robotics", "superhero", "cyber",
    # Everyday words absent from WordNet's lemma table (plus radio word 'roger',
    # goddess 'nike', and iconic historical figures kept guessable)
    "jeans", "lyrics", "comics", "goods", "toward", "beside", "media",
    "roger", "nike", "rio", "hitler", "stalin", "mussolini", "clinton",
    # Curated recognizable abbreviations
    "tv", "dna", "ufo", "usa", "nasa",
}

ALLOWED_MODALS_AND_AMBIGUOUS = {"can", "may", "will", "might", "being", "mine"}

MAJOR_PLACES = {
    # Continents & major regions
    "africa", "antarctica", "asia", "europe", "oceania", "arctic", "sahara",
    "amazon", "alps", "andes", "himalayas", "nile", "mediterranean",
    "caribbean", "scandinavia", "siberia", "patagonia", "greenland",
    # Major countries
    "america", "argentina", "australia", "austria", "belgium", "brazil",
    "canada", "chile", "china", "colombia", "croatia", "cuba", "denmark",
    "egypt", "england", "ethiopia", "finland", "france", "germany", "greece",
    "hungary", "iceland", "india", "indonesia", "iran", "iraq", "ireland",
    "israel", "italy", "jamaica", "japan", "kenya", "korea", "malaysia",
    "mexico", "morocco", "netherlands", "nigeria", "norway", "pakistan",
    "peru", "philippines", "poland", "portugal", "romania", "russia",
    "scotland", "singapore", "spain", "sweden", "switzerland", "syria",
    "taiwan", "thailand", "turkey", "ukraine", "venezuela", "vietnam", "wales",
    # Major world cities & US states
    "miami", "paris", "tokyo", "london", "berlin", "rome", "madrid", "vienna",
    "prague", "athens", "lisbon", "dublin", "amsterdam", "brussels", "zurich",
    "geneva", "stockholm", "oslo", "helsinki", "copenhagen", "warsaw",
    "budapest", "istanbul", "cairo", "dubai", "mumbai", "delhi", "beijing",
    "shanghai", "seoul", "bangkok", "jakarta", "manila", "sydney", "melbourne",
    "auckland", "toronto", "vancouver", "montreal", "chicago", "boston",
    "seattle", "denver", "atlanta", "dallas", "houston", "austin", "phoenix",
    "detroit", "philadelphia", "orlando", "tampa", "jacksonville", "vegas",
    "honolulu", "anchorage", "havana", "lima", "bogota", "santiago",
    "florida", "california", "texas", "alaska", "hawaii", "nevada", "arizona",
    "colorado", "oregon", "washington", "montana", "wyoming", "utah", "idaho",
    "kansas", "nebraska", "oklahoma", "arkansas", "louisiana", "mississippi",
    "alabama", "georgia", "tennessee", "kentucky", "virginia", "maryland",
    "delaware", "pennsylvania", "ohio", "michigan", "indiana", "illinois",
    "wisconsin", "minnesota", "iowa", "missouri", "vermont", "maine",
    "massachusetts", "connecticut",
    # Planets & space landmarks
    "mars", "jupiter", "saturn", "venus", "mercury", "uranus", "neptune",
    "pluto", "earth", "moon", "sun",
}

# ---------------------------------------------------------------------------
# 3. Hint Blocklist (guessable, NEVER served as automatic hints)
# ---------------------------------------------------------------------------
HINT_BLOCKLIST = {
    # Mild profanity, sexual/anatomical & crude terms
    "cock", "dyke", "bitch", "fuck", "shit", "ass", "asshole", "piss", "pee",
    "poop", "dick", "pussy", "whore", "slut", "bastard", "crap", "damn",
    "porn", "porno", "rape", "rapist", "pedophile", "paedophile", "nazi",
    "swastika", "isis", "aids", "penis", "vagina", "anus", "boob", "tit",
    "tits", "sexy", "horny", "erection", "orgasm", "prostitute", "hooker",
    "dildo", "fetish", "incest", "molest", "condom", "viagra", "sperm",
    "semen", "testicle", "scrotum", "clitoris", "nipple", "breast", "butt",
    "buttocks", "fart", "vomit", "cum", "jizz", "anal", "thong", "bong",
    "meth", "cocaine", "heroin", "marijuana", "weed",
    # Identity & religious terms (valid guesses, shouldn't be auto-hinted)
    "gay", "lesbian", "bisexual", "transgender", "queer", "homosexual",
    "jew", "jewish", "arab", "muslim", "islam", "islamic", "christian",
    "catholic", "protestant", "hindu", "buddhist", "sikh", "atheist",
    # Violence / graphic terms & controversial historical/political figures
    "bomb", "kill", "murder", "torture", "slaughter", "massacre", "suicide",
    "genocide", "holocaust", "terrorist", "terrorism", "jihad", "assassinate",
    "shoot", "stab", "gun", "gunfire", "hitler", "stalin", "mussolini", "clinton",
    # Modals, function-ish words & interjections (valid guesses, poor hints)
    "can", "may", "will", "might", "being", "mine", "yes", "no", "up", "down",
    "in", "on", "out", "off", "over", "under", "above", "below", "before",
    "after", "here", "there", "now", "always", "never", "more", "less",
    "same", "other", "few", "many", "all", "some", "own", "again", "often",
    "still", "once", "toward", "beside", "back", "away", "even", "well",
    "much", "very", "most", "any", "next", "last", "first", "part", "made",
    "take", "make", "give", "come", "go", "get", "see", "know", "think",
}

# ---------------------------------------------------------------------------
# 4. Lemmatizer & Duplicate Policy (one canonical entry per word)
# ---------------------------------------------------------------------------
KEEP_SEPARATE = {
    "rose", "felt", "spoke", "stole", "lit", "fell", "found", "media",
    "tired", "bored", "interested", "sophisticated", "drunk", "frozen",
    "broken", "lost", "left", "saw", "thought", "grounded", "wound", "bound",
    "bearing", "armed", "unarmed", "accustomed", "destined", "installed",
    "capita", "fries", "pants", "leggings", "panties", "paparazzi",
    "shenanigans", "jeans", "lyrics", "comics", "goods", "toward", "beside",
    "smartphone", "app", "emoji", "selfie", "superhero", "hashtag",
    "axe", "donut", "gray", "theater", "color",
}

# Explicit single-hop irregulars, unambiguous inflections & spelling aliases
IRREGULAR_ALIASES: Dict[str, str] = {
    # Irregular plurals & high-frequency plurals
    "children": "child", "men": "man", "women": "woman", "teeth": "tooth",
    "feet": "foot", "mice": "mouse", "geese": "goose", "oxen": "ox",
    "lice": "louse", "leaves": "leaf", "lives": "life", "knives": "knife",
    "wives": "wife", "wolves": "wolf", "halves": "half", "shelves": "shelf",
    "thieves": "thief", "calves": "calf", "loaves": "loaf", "elves": "elf",
    "scarves": "scarf", "cacti": "cactus", "fungi": "fungus",
    "octopi": "octopus", "alumni": "alumnus", "criteria": "criterion",
    "phenomena": "phenomenon", "syllabi": "syllabus", "foci": "focus",
    "radii": "radius", "nuclei": "nucleus", "indices": "index",
    "matrices": "matrix", "vertices": "vertex", "appendices": "appendix",
    "crises": "crisis", "analyses": "analysis", "diagnoses": "diagnosis",
    "hypotheses": "hypothesis", "oases": "oasis", "theses": "thesis",
    "heroes": "hero", "potatoes": "potato", "tomatoes": "tomato",
    "echoes": "echo", "volcanoes": "volcano", "tornadoes": "tornado",
    "mosquitoes": "mosquito", "roses": "rose",
    "parents": "parent", "grandparents": "grandparent", "symptoms": "symptom",
    "kilometers": "kilometer", "kilometres": "kilometer", "kilometre": "kilometer",
    "lenses": "lens", "fireworks": "firework", "towards": "toward",
    "firing": "fire", "firings": "fire", "burning": "burn", "burnings": "burn",
    # Unambiguous irregular past / participles
    "ate": "eat", "eaten": "eat", "ran": "run", "swam": "swim", "swum": "swim",
    "sang": "sing", "sung": "sing", "drank": "drink",
    "began": "begin", "begun": "begin", "broke": "break",
    "chose": "choose", "chosen": "choose", "drove": "drive", "driven": "drive",
    "fallen": "fall", "flew": "fly", "flown": "fly",
    "forgot": "forget", "forgotten": "forget", "froze": "freeze",
    "gave": "give", "given": "give", "grew": "grow", "grown": "grow",
    "knew": "know", "known": "know", "rode": "ride", "ridden": "ride",
    "risen": "rise", "seen": "see", "shook": "shake", "shaken": "shake",
    "spoken": "speak", "stolen": "steal", "swore": "swear", "sworn": "swear",
    "took": "take", "taken": "take", "threw": "throw", "thrown": "throw",
    "woke": "wake", "woken": "wake", "wore": "wear", "worn": "wear",
    "wrote": "write", "written": "write", "bought": "buy", "brought": "bring",
    "caught": "catch", "fought": "fight", "taught": "teach", "built": "build",
    "burnt": "burn", "dealt": "deal", "kept": "keep", "lent": "lend",
    "meant": "mean", "met": "meet", "paid": "pay", "said": "say",
    "sent": "send", "slept": "sleep", "spent": "spend", "stood": "stand",
    "told": "tell", "understood": "understand", "won": "win",
    "went": "go", "gone": "go", "heard": "hear", "held": "hold",
    "made": "make", "sat": "sit", "sold": "sell", "dug": "dig",
    "hung": "hang", "slid": "slide", "spun": "spin", "stuck": "stick",
    "stung": "sting", "struck": "strike", "swung": "swing", "bled": "bleed",
    "bred": "breed", "fed": "feed", "fled": "flee", "led": "lead", "sped": "speed",
    "founded": "found", "founding": "found",
    # Comparatives & superlatives
    "bigger": "big", "biggest": "big", "smaller": "small", "smallest": "small",
    "larger": "large", "largest": "large", "older": "old", "oldest": "old",
    "younger": "young", "youngest": "young", "longer": "long", "longest": "long",
    "shorter": "short", "shortest": "short", "higher": "high", "highest": "high",
    "lower": "low", "lowest": "low", "wider": "wide", "widest": "wide",
    "deeper": "deep", "deepest": "deep", "darker": "dark", "darkest": "dark",
    "stronger": "strong", "strongest": "strong", "weaker": "weak", "weakest": "weak",
    "faster": "fast", "fastest": "fast", "slower": "slow", "slowest": "slow",
    "warmer": "warm", "warmest": "warm", "colder": "cold", "coldest": "cold",
    "hotter": "hot", "hottest": "hot", "louder": "loud", "loudest": "loud",
    "quieter": "quiet", "quietest": "quiet", "sharper": "sharp", "sharpest": "sharp",
    "softer": "soft", "softest": "soft", "harder": "hard", "hardest": "hard",
    "brighter": "bright", "brightest": "bright", "cleaner": "clean", "cleanest": "clean",
    "sweeter": "sweet", "sweetest": "sweet", "richer": "rich", "richest": "rich",
    "poorer": "poor", "poorest": "poor", "taller": "tall", "tallest": "tall",
    "thicker": "thick", "thickest": "thick", "thinner": "thin", "thinnest": "thin",
    "heavier": "heavy", "heaviest": "heavy", "easier": "easy", "easiest": "easy",
    "happier": "happy", "happiest": "happy", "angrier": "angry", "angriest": "angry",
    "prettier": "pretty", "prettiest": "pretty", "uglier": "ugly", "ugliest": "ugly",
    "closer": "close", "closest": "close",
    # Spelling variants (less common -> more common)
    "theatre": "theater", "traveller": "traveler", "spectre": "specter",
    "yoghurt": "yogurt", "colour": "color", "flavour": "flavor",
    "honour": "honor", "humour": "humor", "labour": "labor",
    "neighbour": "neighbor", "behaviour": "behavior", "favour": "favor",
    "centre": "center", "metre": "meter", "litre": "liter",
    "fibre": "fiber", "lustre": "luster", "calibre": "caliber",
    "sabre": "saber", "sombre": "somber", "defence": "defense",
    "offence": "offense", "licence": "license", "practise": "practice",
    "analyse": "analyze", "organise": "organize", "realise": "realize",
    "recognise": "recognize", "apologise": "apologize", "criticise": "criticize",
    "memorise": "memorize", "catalogue": "catalog", "dialogue": "dialog",
    "programme": "program", "cheque": "check", "tyre": "tire",
    "aeroplane": "airplane", "aluminium": "aluminum", "grey": "gray",
    "jewellery": "jewelry", "plough": "plow", "pyjamas": "pajamas",
    "woollen": "woolen", "marvellous": "marvelous", "lense": "lens",
    "ax": "axe", "doughnut": "donut", "manoeuvre": "maneuver",
}

KEEP_PLURAL_NOUNS = {
    "glasses", "scissors", "pants", "trousers", "shorts", "jeans", "clothes",
    "news", "physics", "mathematics", "politics", "ethics", "economics",
    "athletics", "species", "series", "woods", "goods", "savings", "earnings",
    "headquarters", "crossroads", "outskirts", "belongings", "surroundings",
    "remains", "stairs", "odds", "customs", "blues", "tights",
    "goggles", "binoculars", "pliers", "tweezers", "shears", "tongs",
    "pajamas", "lyrics", "tropics", "comics", "olympics", "fries",
    "leggings", "panties", "shenanigans", "paparazzi",
    # Proper nouns & distinct words ending in -s
    "mars", "paris", "alps", "andes", "texas", "kansas", "arkansas", "vegas",
    "athens", "brussels", "naples", "wales", "bahamas", "philippines",
    "netherlands", "illinois", "ganges", "lens", "chaos", "ethos", "pathos",
    "logos", "cosmos", "atlas", "canvas", "christmas", "measles", "mumps",
    "rabies", "diabetes", "herpes", "shingles", "billiards", "checkers",
    "dominoes", "darts", "aerobics", "acoustics", "alias", "bias", "gas", "bus",
}

# Concrete objects, fields, AND distinct activity/occupation gerund nouns
# (keeps gardening separate from garden, fishing from fish, camping from camp, etc.,
# so guessing an activity doesn't hand out a free win on the place/object target;
# pure verb inflections like firing/burning/eating/drinking/working still merge!)
KEEP_ING_NOUNS = {
    # Concrete nouns, events & fields
    "building", "clothing", "wedding", "painting", "drawing", "feeling",
    "meaning", "meeting", "warning", "ceiling", "morning", "evening",
    "lightning", "blessing", "earring", "herring", "pudding", "darling",
    "sibling", "sapling", "dumpling", "scaffolding", "padding", "bedding",
    "stuffing", "topping", "icing", "frosting", "seasoning", "dressing",
    "lining", "casing", "tubing", "wiring", "plumbing", "roofing", "flooring",
    "fencing", "marketing", "banking", "accounting", "engineering",
    "programming", "advertising", "ring", "king", "wing", "spring", "string",
    "thing", "swing", "sting", "sling", "being", "mining",
    # Distinct activity / sport / occupation gerund nouns
    "gardening", "fishing", "camping", "hunting", "skiing", "surfing",
    "sailing", "shopping", "boxing", "farming", "wrestling", "bowling",
    "skating", "hiking", "cycling", "climbing", "diving", "baking",
    "knitting", "sewing", "cooking", "swimming", "dancing", "singing",
    "training", "teaching", "learning", "reading", "writing", "acting",
    "gaming", "racing", "gambling",
}

KEEP_LY_ADVERBS = {
    "hardly", "barely", "nearly", "lately", "rarely", "scarcely", "shortly",
    "merely", "fairly", "really", "actually", "especially", "usually",
    "mostly", "partly", "mainly", "only", "early", "likely", "unlikely",
    "highly", "deeply", "widely", "closely", "formerly",
}

DEFAULT_TARGET_WORDS = [
    # Classics & user examples
    "fire", "miami",
    # Nature & Elements
    "ocean", "forest", "volcano", "thunder", "desert", "glacier", "rainbow",
    "river", "island", "mountain",
    # Cities, Places & Space
    "paris", "tokyo", "egypt", "mars", "london",
    # Everyday Objects & Food
    "coffee", "chocolate", "compass", "mirror", "candle", "bicycle",
    "umbrella", "violin", "clock", "bread", "camera", "anchor",
    # Animals
    "penguin", "dolphin", "eagle", "wolf", "butterfly", "octopus",
    # Architecture, Roles & Adventure
    "castle", "library", "lighthouse", "bridge", "pirate", "dragon",
    "astronaut", "knight",
    # Abstract & Culture
    "music", "dream", "gravity", "shadow", "winter", "garden", "diamond",
    "cinema",
]


def compute_vocab_hash(vocab: List[str]) -> str:
    payload = json.dumps(vocab, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def get_stopwords() -> Set[str]:
    return {w.lower() for w in STOPWORDS if WORD_RE.match(w.lower())}


def _has_exact_lemma(word: str, pos=None) -> bool:
    syns = wn.synsets(word, pos=pos) if pos else wn.synsets(word)
    for s in syns:
        for lm in s.lemmas():
            if lm.name().lower() == word:
                return True
    return False


def _has_common_wn_sense(word: str) -> bool:
    """Return True if word has at least one non-instance (common word) exact WordNet sense."""
    for s in wn.synsets(word):
        if s.instance_hypernyms():
            continue
        if any(lm.name().lower() == word for lm in s.lemmas()):
            return True
    return False


def _build_name_filter() -> Set[str]:
    try:
        return {n.lower() for n in nltk_names.words()}
    except LookupError:
        return set()


def _is_excluded_person_name(word: str, first_names: Set[str]) -> bool:
    """
    Detect bare first names and surnames without blocking ordinary English words
    (e.g. carol, heather, jean, charlotte, rose, grace, bill, mark, frank).
    """
    if word in MAJOR_PLACES or word in MODERN_ALLOWLIST or word in ALLOWED_MODALS_AND_AMBIGUOUS:
        return False

    # Check WordNet noun senses for named individuals
    noun_syns = [
        s for s in wn.synsets(word, pos=wn.NOUN)
        if any(lm.name().lower() == word for lm in s.lemmas())
    ]
    has_person_inst = False
    has_common_noun = False
    for s in noun_syns:
        inst_hyps = s.instance_hypernyms()
        if inst_hyps:
            for ih in inst_hyps:
                anc = {h.name() for path in ih.hypernym_paths() for h in path}
                if "person.n.01" in anc:
                    has_person_inst = True
        else:
            has_common_noun = True

    # Bare historical surname/person entry with no common-noun sense:
    # drop unless famous enough (>= FAMOUS_PERSON_MIN_ZIPF, e.g. mozart/einstein/shakespeare)
    if has_person_inst and not has_common_noun:
        return zipf_frequency(word, "en") < FAMOUS_PERSON_MIN_ZIPF

    # First name in NLTK names corpus with NO common-word WordNet sense
    if word in first_names and not _has_common_wn_sense(word):
        return True

    return False


def _is_blocked_non_word(word: str) -> bool:
    """
    Hard-blocked brands/TV networks/living politicians/chat slang are always excluded.
    Soft-blocked fragments/abbreviations are ONLY excluded if NOT on an explicit
    allowlist AND have no common WordNet dictionary sense.
    """
    if word in HARD_NON_WORD_BLOCKLIST:
        return True
    if word not in FRAGMENT_BLOCKLIST:
        return False
    if (
        word in MAJOR_PLACES
        or word in MODERN_ALLOWLIST
        or word in ALLOWED_MODALS_AND_AMBIGUOUS
        or word in IRREGULAR_ALIASES
    ):
        return False
    if _has_common_wn_sense(word):
        return False
    return True


def _is_proper_noun(word: str) -> bool:
    """Return True if word is a place/person/named proper noun."""
    if word in MAJOR_PLACES:
        return True
    syns = [
        s for s in wn.synsets(word, pos=wn.NOUN)
        if any(lm.name().lower() == word for lm in s.lemmas())
    ]
    if not syns:
        return False
    return bool(syns[0].instance_hypernyms())


def _valid_base(raw_w: str, candidate_base: str, allow_rarer_base: bool = False) -> bool:
    """
    Verify candidate_base is a real dictionary word (Zipf >= 2.5, never fake
    bases like caput/instal/unarm/shenanigan). For regular plurals/inflections,
    allow_rarer_base=True lets parents->parent and symptoms->symptom merge!
    """
    if not candidate_base or candidate_base == raw_w:
        return False
    if not WORD_RE.match(candidate_base):
        return False
    if candidate_base in STOPWORDS or candidate_base in SLUR_BLOCKLIST or _is_blocked_non_word(candidate_base):
        return False
    if len(candidate_base) == 2 and candidate_base not in ALLOWED_2_LETTER:
        return False
    z_base = zipf_frequency(candidate_base, "en")
    if z_base < MIN_VOCAB_ZIPF:
        return False
    if not allow_rarer_base:
        if z_base < zipf_frequency(raw_w, "en") - 0.55:
            return False
    return True


def canonicalize_word_initial(word: str) -> Tuple[str, bool]:
    """
    Single-hop canonical lemmatizer.
    Returns (canonical_base, is_regular_inflection).
    """
    w = word.lower().strip()
    if w in KEEP_SEPARATE or w in KEEP_PLURAL_NOUNS or w in KEEP_ING_NOUNS:
        return w, False
    if w in IRREGULAR_ALIASES:
        cand = IRREGULAR_ALIASES[w]
        return (cand, True) if _valid_base(w, cand, allow_rarer_base=True) else (w, False)

    # 1. Pure inflections not present as an exact WordNet lemma (glaciers, fires, apples)
    if not _has_exact_lemma(w):
        for pos in (wn.NOUN, wn.VERB, wn.ADJ, wn.ADV):
            base = wn.morphy(w, pos)
            if base and base != w and _valid_base(w, base, allow_rarer_base=True):
                return base, True
        return w, False

    # 2. Past participles (-ed) that are not standalone nouns (burned -> burn, fired -> fire)
    if w.endswith("ed") and len(w) >= 5:
        base_v = wn.morphy(w, wn.VERB)
        if base_v and base_v != w and not _has_exact_lemma(w, pos=wn.NOUN):
            if _valid_base(w, base_v, allow_rarer_base=True):
                return base_v, True

    # 3. Present participles / gerunds (-ing): consistent merge into base verb
    #    unless on KEEP_ING_NOUNS (building, clothing, wedding, painting, etc.)
    if w.endswith("ing") and len(w) >= 5:
        base_v = wn.morphy(w, wn.VERB)
        if base_v and base_v != w:
            if _valid_base(w, base_v, allow_rarer_base=True):
                return base_v, True

    # 4. -wards -> -ward directional variants
    if w.endswith("wards") and len(w) >= 6:
        base_ward = w[:-1]
        if _has_exact_lemma(base_ward) and _valid_base(w, base_ward, allow_rarer_base=True):
            return base_ward, True

    # 5. Pure -ly adverbs -> base adjective via WordNet pertainym (awkwardly -> awkward)
    if w.endswith("ly") and len(w) >= 5 and w not in KEEP_LY_ADVERBS:
        if not any(_has_exact_lemma(w, pos=p) for p in (wn.NOUN, wn.ADJ, wn.VERB)):
            adv_syns = [
                s for s in wn.synsets(w, pos=wn.ADV)
                if any(lm.name().lower() == w for lm in s.lemmas())
            ]
            for s in adv_syns[:2]:
                for lm in s.lemmas():
                    if lm.name().lower() == w:
                        for p in lm.pertainyms():
                            cand = p.name().lower()
                            if (
                                cand != w
                                and "_" not in cand
                                and w.startswith(cand[: max(3, len(cand) - 2)])
                                and zipf_frequency(cand, "en") >= 3.0
                                and _valid_base(w, cand, allow_rarer_base=False)
                            ):
                                return cand, False

    # 6. Comparative / superlative adjectives (-er / -est)
    if (w.endswith("er") or w.endswith("est")) and len(w) >= 5:
        if not _has_exact_lemma(w, pos=wn.NOUN):
            base_a = wn.morphy(w, wn.ADJ)
            if base_a and base_a != w and _has_exact_lemma(base_a, pos=wn.ADJ):
                if _valid_base(w, base_a, allow_rarer_base=True):
                    return base_a, True

    # 7. Regular -s / -es / -ies plurals INCLUDING 3-letter bases (days->day, eggs->egg)
    #    and plurals more common than singular (parents->parent, symptoms->symptom).
    if (
        w.endswith("s")
        and not w.endswith(("ss", "us", "is", "ics", "ous"))
        and len(w) >= 4
    ):
        candidates_s = []
        if w.endswith("ies") and len(w) >= 5:
            candidates_s.append(w[:-3] + "y")
        if w.endswith(("ches", "shes", "xes", "zes", "oes")) and len(w) >= 5:
            candidates_s.append(w[:-2])
        candidates_s.append(w[:-1])
        for base_n in candidates_s:
            if len(base_n) >= 3 and _has_exact_lemma(base_n, pos=wn.NOUN):
                if _valid_base(w, base_n, allow_rarer_base=True):
                    return base_n, True
                break

    return w, False


def stream_vectors(path: Path, candidates: Set[str], label: str) -> Tuple[Dict[str, np.ndarray], int]:
    """Stream gzipped word vectors (Numberbatch or GloVe) for candidate words."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    print(f"Streaming {path.name} ({label}) for {len(candidates):,} words...")
    t0 = time.time()
    vectors: Dict[str, np.ndarray] = {}
    dim: Optional[int] = None
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f):
            space_idx = line.find(" ")
            if space_idx == -1:
                continue
            word = line[:space_idx]
            if line_no == 0 and word.isdigit():
                parts = line.strip().split()
                if len(parts) == 2 and parts[1].isdigit():
                    dim = int(parts[1])
                    continue
            if word in candidates:
                vals = np.fromstring(line[space_idx + 1 :], dtype=np.float32, sep=" ")
                if dim is None:
                    dim = vals.shape[0]
                if vals.shape[0] == dim:
                    vectors[word] = vals
    print(f"Loaded {len(vectors):,} {label} vectors (dim={dim}) in {time.time() - t0:.1f}s.")
    return vectors, dim or 300


def build_vocabulary(
    stopwords: Set[str],
    target_size: int = VOCAB_SIZE,
) -> Tuple[List[str], Dict[str, str], Dict[str, List[int]], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Build a 100% deterministic, target-independent canonical dictionary vocabulary
    strictly following the Two-Level Word Policy (no non-WordNet junk flood!).
    """
    first_names = _build_name_filter()
    raw_top = top_n_list("en", 75000)

    raw_candidates: List[str] = []
    seen_raw: Set[str] = set()

    # Target-independent pool
    initial_pool = (
        list(raw_top)
        + sorted(MODERN_ALLOWLIST)
        + sorted(MAJOR_PLACES)
        + sorted(ALLOWED_MODALS_AND_AMBIGUOUS)
        + sorted(IRREGULAR_ALIASES.keys())
    )
    for raw in initial_pool:
        w = raw.lower().strip()
        if w in seen_raw or w in stopwords or w in SLUR_BLOCKLIST or _is_blocked_non_word(w):
            continue
        if not WORD_RE.match(w):
            continue
        if len(w) == 2 and w not in ALLOWED_2_LETTER and w not in IRREGULAR_ALIASES:
            continue
        raw_candidates.append(w)
        seen_raw.add(w)

    proposed_canon: Dict[str, Tuple[str, bool]] = {}
    all_needed: Set[str] = set()
    for w in raw_candidates:
        c, is_reg = canonicalize_word_initial(w)
        if c in stopwords or c in SLUR_BLOCKLIST or _is_blocked_non_word(c):
            c, is_reg = w, False
        proposed_canon[w] = (c, is_reg)
        all_needed.add(w)
        all_needed.add(c)

    nb_vectors, _ = stream_vectors(NUMBERBATCH_PATH, all_needed, "Numberbatch")
    glove_vectors, _ = stream_vectors(GLOVE_PATH, all_needed, "GloVe-200d")

    def vec_cos(a: str, b: str) -> float:
        best = -1.0
        for store in (nb_vectors, glove_vectors):
            va = store.get(a)
            vb = store.get(b)
            if va is None or vb is None:
                continue
            na = float(np.linalg.norm(va))
            nb = float(np.linalg.norm(vb))
            if na > 1e-8 and nb > 1e-8:
                c = float(np.dot(va, vb) / (na * nb))
                if c > best:
                    best = c
        return 1.0 if best < -0.5 else best

    validated_aliases: Dict[str, str] = {}
    rejected_aliases: List[Tuple[str, str, float]] = []
    final_canon_candidates: List[str] = []
    seen_canon: Set[str] = set()

    def is_allowed_guessable(w: str) -> bool:
        """Two-level Word Policy (Guessable gate): NO generic in_both_emb flood!"""
        if w in MODERN_ALLOWLIST or w in MAJOR_PLACES or w in ALLOWED_MODALS_AND_AMBIGUOUS:
            return True
        return _has_exact_lemma(w)

    def consider_canon(w: str) -> None:
        if (
            w in seen_canon
            or w in stopwords
            or w in SLUR_BLOCKLIST
            or _is_blocked_non_word(w)
            or w in IRREGULAR_ALIASES
        ):
            return
        if w not in nb_vectors:
            return
        if _is_excluded_person_name(w, first_names):
            return
        if zipf_frequency(w, "en") < MIN_VOCAB_ZIPF:
            return
        if not is_allowed_guessable(w):
            return
        seen_canon.add(w)
        final_canon_candidates.append(w)

    for w in raw_candidates:
        c, is_reg = proposed_canon[w]
        # Resolve plural-of-alias cleanly (axes->ax->axe, doughnuts->doughnut->donut,
        # workings->working->work, burnings->burning->burn, firings->firing->fire)
        if c != w and c in proposed_canon and proposed_canon[c][0] != c:
            c2, _ = proposed_canon[c]
            if c in IRREGULAR_ALIASES or vec_cos(w, c2) >= MIN_REGULAR_INFLECTION_COSINE:
                c = c2
        if c != w:
            if w in IRREGULAR_ALIASES:
                validated_aliases[w] = c
                consider_canon(c)
                continue
            cos_sim = vec_cos(w, c)
            thresh = MIN_REGULAR_INFLECTION_COSINE if is_reg else MIN_ALIAS_COSINE
            if cos_sim >= thresh:
                validated_aliases[w] = c
                consider_canon(c)
            else:
                rejected_aliases.append((w, c, cos_sim))
                consider_canon(w)
        else:
            consider_canon(w)

    # Sort strictly by Zipf frequency (descending, then alphabetical) -> deterministic!
    final_canon_candidates.sort(key=lambda w: (-round(zipf_frequency(w, "en"), 4), w))
    vocab = final_canon_candidates[:target_size]
    vocab_set = set(vocab)

    # Finalize single-hop aliases (key not in vocab, value in vocab, no chaining)
    aliases: Dict[str, str] = {}
    for k, v in validated_aliases.items():
        if k in vocab_set or k in SLUR_BLOCKLIST or k in stopwords or _is_blocked_non_word(k):
            continue
        if v in vocab_set and k != v:
            aliases[k] = v

    # Guarantee no alias chain survives
    aliases = {k: v for k, v in aliases.items() if v not in aliases}

    # Build Two-Level Hint Metadata:
    #   blocked: indices never served as hints (profanity, identity/religious/violence,
    #            modals/function words, Zipf < 3.5, 2-letter words)
    #   proper:  proper-noun indices (skipped as hints unless target is also a proper noun)
    hint_blocked: List[int] = []
    proper_indices: List[int] = []
    for idx, w in enumerate(vocab):
        if _is_proper_noun(w):
            proper_indices.append(idx)
        if (
            w in HINT_BLOCKLIST
            or zipf_frequency(w, "en") < MIN_HINT_ZIPF
            or len(w) <= 2
            or (not _has_exact_lemma(w) and w not in MODERN_ALLOWLIST and w not in MAJOR_PLACES)
        ):
            hint_blocked.append(idx)

    hint_meta = {"blocked": hint_blocked, "proper": proper_indices}
    non_wn_count = sum(1 for w in vocab if not _has_exact_lemma(w))
    print(
        f"Canonical vocab: {len(vocab):,} words (non-WordNet curated: {non_wn_count}) | "
        f"Aliases: {len(aliases):,} (rejected {len(rejected_aliases)} low-cosine merges) | "
        f"Hint-eligible: {len(vocab) - len(hint_blocked):,}/{len(vocab):,}"
    )
    return vocab, aliases, hint_meta, nb_vectors, glove_vectors


def abtt_normalize(mat: np.ndarray, n_pcs: int = 2) -> np.ndarray:
    """L2-normalize, subtract mean, project out top principal components, re-normalize."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    X = mat / np.maximum(norms, 1e-8)
    X = X - X.mean(axis=0, keepdims=True)
    svd = TruncatedSVD(n_components=n_pcs, random_state=42)
    svd.fit(X)
    pcs = svd.components_
    X = X - (X @ pcs.T) @ pcs
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(norms, 1e-8)).astype(np.float32)


def build_definition_profiles(vocab: List[str]) -> Tuple[csr_matrix, np.ndarray, np.ndarray]:
    """Own-definition WordNet TF-IDF + LSA (no hypernym gloss duplication)."""
    t0 = time.time()
    docs: List[str] = []
    has_def = np.zeros(len(vocab), dtype=np.bool_)

    for idx, w in enumerate(vocab):
        synsets = [
            s for s in wn.synsets(w)
            if any(lm.name().lower() == w for lm in s.lemmas())
        ]
        if not synsets:
            docs.append("")
            continue

        has_def[idx] = True
        parts: List[str] = []
        for s_rank, syn in enumerate(synsets[:4]):
            reps = 2 if s_rank == 0 else 1
            for _ in range(reps):
                parts.append(syn.definition())
                for ex in syn.examples()[:2]:
                    parts.append(ex)
                for lm in syn.lemmas()[:5]:
                    parts.append(lm.name().replace("_", " "))
        docs.append(" ".join(parts))

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
        max_df=0.22,
        ngram_range=(1, 2),
        max_features=45000,
        dtype=np.float32,
    )
    tfidf = vectorizer.fit_transform(docs)
    svd = TruncatedSVD(n_components=160, random_state=42)
    def_svd = svd.fit_transform(tfidf).astype(np.float32)
    norms = np.linalg.norm(def_svd, axis=1, keepdims=True)
    def_svd = def_svd / np.maximum(norms, 1e-8)

    print(
        f"Own-definition profiles built ({int(has_def.sum()):,}/{len(vocab):,} words) "
        f"in {time.time() - t0:.1f}s."
    )
    return tfidf, def_svd, has_def


def build_wordnet_graph_scores(
    target_word: str,
    vocab: List[str],
    word_to_idx: Dict[str, int],
    raw_nb_cos: np.ndarray,
    brown_ic,
) -> Tuple[np.ndarray, bool]:
    """Brown-IC-gated (IC >= 4.6), relevance-sorted WordNet lexical & taxonomic graph."""
    scores = np.zeros(len(vocab), dtype=np.float32)
    synsets = [
        s for s in wn.synsets(target_word)
        if any(lm.name().lower() == target_word for lm in s.lemmas())
    ]
    if not synsets:
        return scores, False

    def add_score(lemma_name: str, val: float) -> None:
        w = lemma_name.lower()
        if w in word_to_idx:
            idx = word_to_idx[w]
            if val > scores[idx]:
                scores[idx] = val

    def add_synset_lemmas(syn, val: float) -> None:
        for lm in syn.lemmas():
            name = lm.name().lower()
            if "_" not in name:
                add_score(name, val)

    def syn_relevance(syn) -> float:
        best = -1.0
        for lm in syn.lemmas():
            name = lm.name().lower()
            idx = word_to_idx.get(name)
            if idx is not None and raw_nb_cos[idx] > best:
                best = float(raw_nb_cos[idx])
        return best

    def syn_ic_ok(syn) -> bool:
        try:
            ic_val = information_content(syn, brown_ic)
            return ic_val >= MIN_HYPERNYM_IC
        except Exception:
            return syn.min_depth() >= 5

    for s_rank, syn in enumerate(synsets[:3]):
        sense_decay = 0.50 ** s_rank

        add_synset_lemmas(syn, 0.92 * sense_decay)

        for lm in syn.lemmas():
            for rel in lm.derivationally_related_forms():
                add_score(rel.name(), 0.84 * sense_decay)
            for rel in lm.pertainyms():
                add_score(rel.name(), 0.80 * sense_decay)

        for rel_syn in (
            syn.part_meronyms()
            + syn.substance_meronyms()
            + syn.member_meronyms()
            + syn.part_holonyms()
            + syn.substance_holonyms()
            + syn.member_holonyms()
        ):
            add_synset_lemmas(rel_syn, 0.78 * sense_decay)

        for rel_syn in syn.causes() + syn.entailments():
            add_synset_lemmas(rel_syn, 0.80 * sense_decay)

        for rel_syn in syn.similar_tos() + syn.also_sees() + syn.attributes():
            add_synset_lemmas(rel_syn, 0.74 * sense_decay)

        frontier = [syn]
        hop_weights = (0.74, 0.60, 0.46, 0.34)
        visited_hyp = {syn}
        for hop_idx, h_weight in enumerate(hop_weights):
            next_frontier = []
            for cur in frontier:
                for hyp in cur.hypernyms() + cur.instance_hypernyms():
                    if hyp in visited_hyp:
                        continue
                    visited_hyp.add(hyp)
                    if not syn_ic_ok(hyp):
                        continue
                    add_synset_lemmas(hyp, h_weight * sense_decay)
                    next_frontier.append(hyp)
                    if s_rank == 0 and hop_idx == 0:
                        sisters = [st for st in hyp.hyponyms() if st != syn]
                        sisters.sort(key=syn_relevance, reverse=True)
                        for sister in sisters[:20]:
                            add_synset_lemmas(sister, 0.50)
            frontier = next_frontier

        hypos = sorted(syn.hyponyms(), key=syn_relevance, reverse=True)
        for hypo in hypos[:25]:
            add_synset_lemmas(hypo, 0.72 * sense_decay)
            if s_rank == 0:
                hypos2 = sorted(hypo.hyponyms(), key=syn_relevance, reverse=True)
                for hypo2 in hypos2[:10]:
                    add_synset_lemmas(hypo2, 0.44)

    return scores, True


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


class RankingEngine:
    """Pre-loaded semantic engine for fast ranking & evaluation."""

    def __init__(
        self,
        vocab: List[str],
        nb_vectors: Dict[str, np.ndarray],
        glove_vectors: Dict[str, np.ndarray],
    ) -> None:
        self.vocab = vocab
        self.word_to_idx = {w: i for i, w in enumerate(vocab)}
        self.brown_ic = wordnet_ic.ic("ic-brown.dat")

        nb_mat = np.vstack([nb_vectors[w] for w in vocab]).astype(np.float32)
        self.X_nb = abtt_normalize(nb_mat, n_pcs=2)

        g_dim = next(iter(glove_vectors.values())).shape[0]
        self.has_glove = np.array([w in glove_vectors for w in vocab], dtype=np.bool_)
        g_mat = np.zeros((len(vocab), g_dim), dtype=np.float32)
        valid_g_idx = np.where(self.has_glove)[0]
        raw_g_valid = np.vstack([glove_vectors[vocab[i]] for i in valid_g_idx]).astype(np.float32)
        g_mat[valid_g_idx] = abtt_normalize(raw_g_valid, n_pcs=2)
        self.X_glove = g_mat
        print(f"GloVe-200d coverage: {int(self.has_glove.sum()):,}/{len(vocab):,} vocab words.")

        self.tfidf, self.def_svd, self.has_def = build_definition_profiles(vocab)

        zipfs = np.array([zipf_frequency(w, "en") for w in vocab], dtype=np.float32)
        self.zipf_prior = np.clip((zipfs - 3.6) / 1.8, -1.0, 1.0).astype(np.float32)
        self.is_proper = np.array([_is_proper_noun(w) for w in vocab], dtype=np.bool_)
        self._stopwords = get_stopwords()

    def _primary_gloss_centroid(self, target_word: str) -> Optional[np.ndarray]:
        """
        Sense-disambiguated primary-definition centroid vector in Numberbatch space.
        Anchors polysemous/brand-colliding words (penguin -> Antarctic bird, NOT
        Penguin Books; eagle -> bird of prey, NOT swastika; miami -> Florida city,
        NOT Algonquian tribe; bridge -> crossing, NOT erection).
        """
        syns = [
            s for s in wn.synsets(target_word)
            if any(lm.name().lower() == target_word for lm in s.lemmas())
        ]
        if not syns:
            return None
        primary = syns[0]
        tokens: List[str] = re.findall(r"[a-z]{3,20}", primary.definition().lower())
        for lm in primary.lemmas()[:4]:
            tokens.extend(re.findall(r"[a-z]{3,20}", lm.name().lower().replace("_", " ")))
        for hyp in primary.hypernyms()[:2]:
            for lm in hyp.lemmas()[:2]:
                tokens.extend(re.findall(r"[a-z]{3,20}", lm.name().lower().replace("_", " ")))
        vecs = []
        for tok in tokens:
            if tok in self._stopwords or tok == target_word:
                continue
            idx = self.word_to_idx.get(tok)
            if idx is None:
                base = wn.morphy(tok)
                if base:
                    idx = self.word_to_idx.get(base)
            if idx is not None:
                vecs.append(self.X_nb[idx])
        if not vecs:
            return None
        centroid = np.mean(vecs, axis=0).astype(np.float32)
        norm = float(np.linalg.norm(centroid))
        return centroid / norm if norm > 1e-8 else None

    def _project_off_sense(self, target_vec: np.ndarray, matrix: np.ndarray, off_words: List[str]) -> np.ndarray:
        """Gram-Schmidt projection removing an unwanted homonym/brand sense direction."""
        vecs = [matrix[self.word_to_idx[ow]] for ow in off_words if ow in self.word_to_idx]
        if not vecs:
            return target_vec
        u = np.mean(vecs, axis=0).astype(np.float32)
        u_norm = float(np.linalg.norm(u))
        if u_norm < 1e-8:
            return target_vec
        u = u / u_norm
        proj = float(np.dot(target_vec, u))
        if proj > 0.0:
            cleaned = target_vec - proj * u
            c_norm = float(np.linalg.norm(cleaned))
            if c_norm > 1e-8:
                return (cleaned / c_norm).astype(np.float32)
        return target_vec

    def score_target(
        self,
        target_word: str,
        weights: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        w = weights or DEFAULT_WEIGHTS
        t_idx = self.word_to_idx[target_word]
        n = len(self.vocab)
        off_words = TARGET_OFF_SENSES.get(target_word, [])

        # Signal 1: ConceptNet Numberbatch ABTT z-score (with optional off-sense projection)
        nb_t = self._project_off_sense(self.X_nb[t_idx], self.X_nb, off_words) if off_words else self.X_nb[t_idx]
        raw_nb = self.X_nb @ nb_t
        z_nb = z_standardize(raw_nb)

        # Signal 2: Primary-Sense Gloss Centroid z-score
        gloss_vec = self._primary_gloss_centroid(target_word)
        target_has_gloss = gloss_vec is not None
        if target_has_gloss:
            raw_gloss = self.X_nb @ gloss_vec
            z_gloss = z_standardize(raw_gloss)
        else:
            z_gloss = np.zeros(n, dtype=np.float32)

        # Signal 3: GloVe-200d Co-occurrence / Association ABTT z-score
        # Ordinary common WordNet words pass UNGATED (preserving fire->truck/red,
        # miami->beach, penguin->black); gentle damping ONLY for proper nouns / non-WN entries.
        target_has_glove = bool(self.has_glove[t_idx])
        if target_has_glove:
            gl_t = self._project_off_sense(self.X_glove[t_idx], self.X_glove, off_words) if off_words else self.X_glove[t_idx]
            raw_glove = self.X_glove @ gl_t
            z_glove_raw = z_standardize(raw_glove, mask=self.has_glove)
            non_common = self.is_proper | (~self.has_def)
            damp = np.where(non_common & (z_glove_raw > 0.0), 0.72, 1.0).astype(np.float32)
            z_glove = np.where(self.has_glove, z_glove_raw * damp, 0.0).astype(np.float32)
        else:
            z_glove = np.zeros(n, dtype=np.float32)

        # Signal 4: Own-definition WordNet TF-IDF + LSA z-score
        target_has_def = bool(self.has_def[t_idx])
        if target_has_def:
            direct_def = (self.tfidf @ self.tfidf[t_idx].T).toarray().ravel().astype(np.float32)
            svd_def = np.maximum(0.0, self.def_svd @ self.def_svd[t_idx]).astype(np.float32)
            raw_def = (0.60 * direct_def + 0.40 * svd_def) * self.has_def
            z_def = z_standardize(raw_def, mask=self.has_def)
            z_def = np.where(self.has_def, z_def, 0.0).astype(np.float32)
        else:
            z_def = np.zeros(n, dtype=np.float32)

        # Signal 5: Brown-IC-gated WordNet graph (calibrated onto z-scale)
        raw_wn, target_has_wn = build_wordnet_graph_scores(
            target_word, self.vocab, self.word_to_idx, raw_nb, self.brown_ic
        )
        z_wn = (raw_wn * 4.5).astype(np.float32)

        w_nb = w["nb"]
        w_gl = w["glove"] if target_has_glove else 0.0
        # Place proper nouns get slightly more gloss weight to anchor geographic sense
        w_gs = (w.get("gloss", 0.0) + (0.06 if self.is_proper[t_idx] else 0.0)) if target_has_gloss else 0.0
        w_df = w["def"] if target_has_def else 0.0
        w_wn = w["wn"] if target_has_wn else 0.0
        total_w = w_nb + w_gl + w_gs + w_df + w_wn

        combined = (
            (w_nb / total_w) * z_nb
            + (w_gl / total_w) * z_glove
            + (w_gs / total_w) * z_gloss
            + (w_df / total_w) * z_def
            + (w_wn / total_w) * z_wn
            + w["freq"] * self.zipf_prior
        )

        # Down-weight proper nouns when target is a common noun
        if not self.is_proper[t_idx]:
            combined = combined - np.where(self.is_proper, w["proper_penalty"], 0.0).astype(np.float32)

        combined[t_idx] = 1e9
        return combined

    def rank_target(
        self,
        target_word: str,
        weights: Optional[Dict[str, float]] = None,
    ) -> List[int]:
        scores = self.score_target(target_word, weights=weights)
        return np.argsort(-scores, kind="mergesort").tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-generate Nearword rankings.")
    parser.add_argument(
        "--words",
        nargs="*",
        help="Add or update specific target words using the existing vocab.json safely.",
    )
    parser.add_argument(
        "--rebuild-vocab",
        action="store_true",
        help="Rebuild vocab.json, regenerate ALL games, and delete stale ranking files.",
    )
    args = parser.parse_args()

    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RANKINGS_DIR.mkdir(parents=True, exist_ok=True)

    vocab_path = WEB_DATA_DIR / "vocab.json"
    manifest_path = WEB_DATA_DIR / "manifest.json"
    stopwords = get_stopwords()

    old_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"games": []}
    )
    # Preserve stable word -> id mapping even if DEFAULT_TARGET_WORDS is reordered
    stable_ids: Dict[str, int] = {
        g["word"]: int(g["id"]) for g in old_manifest.get("games", []) if "word" in g and "id" in g
    }

    incremental_mode = bool(args.words) and not args.rebuild_vocab and vocab_path.exists()

    if incremental_mode:
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        vocab_hash = compute_vocab_hash(vocab)
        if old_manifest.get("vocabHash") != vocab_hash:
            raise RuntimeError(
                "manifest.json vocabHash does not match vocab.json! Run with --rebuild-vocab."
            )
        nb_vectors, _ = stream_vectors(NUMBERBATCH_PATH, set(vocab), "Numberbatch")
        glove_vectors, _ = stream_vectors(GLOVE_PATH, set(vocab), "GloVe-200d")
        target_words = [w.lower().strip() for w in args.words]
        games_list: List[Dict[str, object]] = list(old_manifest.get("games", []))
    else:
        (WEB_DATA_DIR / "stopwords.json").write_text(
            json.dumps(sorted(stopwords), separators=(",", ":")), encoding="utf-8"
        )
        vocab, aliases, hint_meta, nb_vectors, glove_vectors = build_vocabulary(
            stopwords, target_size=VOCAB_SIZE
        )
        vocab_hash = compute_vocab_hash(vocab)
        vocab_path.write_text(
            json.dumps(vocab, separators=(",", ":")), encoding="utf-8"
        )
        (WEB_DATA_DIR / "aliases.json").write_text(
            json.dumps(aliases, separators=(",", ":")), encoding="utf-8"
        )
        (WEB_DATA_DIR / "hint_meta.json").write_text(
            json.dumps(hint_meta, separators=(",", ":")), encoding="utf-8"
        )
        # Remove legacy hint_blocked.json if present
        legacy_hb = WEB_DATA_DIR / "hint_blocked.json"
        if legacy_hb.exists():
            legacy_hb.unlink()

        base_targets = list(DEFAULT_TARGET_WORDS)
        for w in list(stable_ids.keys()) + (args.words or []):
            w = w.lower().strip()
            if w not in base_targets:
                base_targets.append(w)
        target_words = base_targets
        games_list = []

    engine = RankingEngine(vocab, nb_vectors, glove_vectors)

    valid_targets = [w for w in target_words if w in engine.word_to_idx]
    missing = set(target_words) - set(valid_targets)
    if missing:
        print(f"Warning: skipped targets not in vocab: {sorted(missing)}")

    known_words = {g["word"] for g in games_list}
    next_id = max(list(stable_ids.values()) + [0]) + 1

    t_start = time.time()
    for target in valid_targets:
        order = engine.rank_target(target)
        out_path = RANKINGS_DIR / f"{target}.json"
        out_path.write_text(
            json.dumps(
                {"word": target, "vocabHash": vocab_hash, "ranks": order},
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        if target not in known_words:
            gid = stable_ids.get(target, next_id)
            if target not in stable_ids:
                next_id += 1
            games_list.append({"id": gid, "word": target})
            known_words.add(target)

        if target in ("fire", "miami", "penguin", "music", "mars", "bridge", "coffee", "tokyo", "anchor", "london"):
            top12 = [vocab[idx] for idx in order[1:13]]
            print(f"  [{target:8s}] top 12: {', '.join(top12)}")

    # Sort manifest games by stable ID
    games_list.sort(key=lambda g: int(g["id"]))

    # On full rebuild, remove stale ranking files for words no longer in manifest
    if not incremental_mode:
        active_files = {f"{g['word']}.json" for g in games_list}
        for p in RANKINGS_DIR.glob("*.json"):
            if p.name not in active_files:
                p.unlink()
                print(f"  Removed stale ranking file: {p.name}")

    manifest_path.write_text(
        json.dumps(
            {
                "vocabSize": len(vocab),
                "vocabHash": vocab_hash,
                "totalGames": len(games_list),
                "games": games_list,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nDone! Wrote {len(valid_targets)} ranking file(s) "
        f"(vocab={len(vocab):,}, hash={vocab_hash}, total games={len(games_list)}) "
        f"in {time.time() - t_start:.1f}s."
    )


if __name__ == "__main__":
    main()
