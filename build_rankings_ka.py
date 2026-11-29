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

VOCAB_SIZE = 16000
# Frequency floor for common words. 2.05 is roughly fastText rank 150k: a large sample of the
# 2.05-2.45 band reads as ordinary dictionary words (კანფეტი, ტენისი, ონკანი, თავშალი); below
# ~1.95 compound numerals and stray inflected forms start to dominate.
MIN_KA_ZIPF = 2.05
# Place names (countries, cities, rivers, regions, planets) may go lower than other proper nouns;
# person names keep the stricter cutoff so surnames and given names do not flood the vocabulary.
MIN_KA_GEO_ZIPF = 2.60
MIN_KA_PROPER_ZIPF = 3.15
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

# Profanity / slurs / sensitive words excluded from Georgian vocab or hints. Words whose every
# Wiktionary sense is tagged vulgar/offensive/slur are blocked automatically (see
# BAD_SENSE_TAGS); this list covers slurs that also carry a rare neutral sense.
KA_HARD_BLOCKLIST = {
    "ყლე", "მუტელი", "პიდარასტი", "ბოზი", "შევეცი", "ტრაკი",
    "ზანგი", "პედერასტი", "გოთვერანი",
}

# Case, plural and postposition endings of Kaikki entries that are really inflected forms of
# another word. Verb endings such as -ებს are deliberately absent (აკეთებს is a verb lemma).
INFLECTED_LEMMA_ENDINGS = ("ადმი", "მდე", "ები", "ებით", "ებმა", "ების", "ებზე", "ებში", "ით", "ად")

# Wiktionary sense tags that make a sense unfit for a family word game
BAD_SENSE_TAGS = {"vulgar", "offensive", "slur", "ethnic"}

# Proper-noun senses that name a place ("Budapest (the capital city of Hungary)")
GEO_GLOSS_RE = re.compile(
    r"\b(city|capital|country|town|village|river|lake|sea|ocean|mountains?|range|region|"
    r"province|state|island|islands|peninsula|continent|planet|district|republic|kingdom|"
    r"desert|valley|gorge|monastery|county|municipality|archipelago|strait|bay|gulf|empire)\b"
)
GEO_CATEGORY_RE = re.compile(
    r"^(Places|Cities|Towns|Villages|Countries|Rivers|Lakes|Mountains|Regions|Provinces|"
    r"Islands|Continents|Planets|Capital cities|Seas|Oceans|Deserts)\b"
)
PERSON_SENSE_RE = re.compile(r"given name|surname|patronymic|diminutive of")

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

# Culturally central Georgian words that the frequency estimate (fastText rank on Common
# Crawl, which under-represents regional & culinary vocabulary) or the proper-noun cutoff
# would otherwise drop. These bypass MIN_KA_ZIPF and the proper-noun threshold, but still
# need a Kaikki entry (or a KA_EXTRA_LEMMAS entry) and a fastText vector.
KA_FORCE_INCLUDE = {
    # Regions, towns, rivers & landmarks
    "სვანეთი", "იმერეთი", "თუშეთი", "ხევსურეთი", "ფოთი", "სიღნაღი", "ჭიათურა",
    "ქობულეთი", "რიონი", "ენგური", "სვეტიცხოველი", "ნარიყალა", "ანტარქტიდა",
    # Food, wine & drink
    "ლობიანი", "საცივი", "აჯიკა", "მჭადი", "ჩაქაფული", "ჩახოხბილი", "ელარჯი",
    "გოზინაყი", "ტარხუნა", "ლიმონათი", "ნესვი", "რქაწითელი", "საფერავი",
    # Music, literature & everyday nature
    "ფანდური", "ჩონგური", "პოლიფონია", "ვეფხისტყაოსანი", "თამარი", "კიბორჩხალა",
}

# Words that are missing from Kaikki Wiktionary altogether (no gloss, no POS) but are
# well-known to Georgian players. Each entry: (pos, English gloss, English bridge headwords).
KA_EXTRA_LEMMAS: Dict[str, Tuple[str, str, List[str]]] = {
    "მესტია": ("name", "Mestia, the main town of Svaneti in the Caucasus mountains", []),
    "უშგული": ("name", "Ushguli, a community of highland villages with medieval towers in Svaneti", []),
    "ვარძია": ("name", "Vardzia, a medieval cave monastery complex in southern Georgia", []),
    "გელათი": ("name", "Gelati, a medieval monastery and academy near Kutaisi", []),
    "უფლისციხე": ("name", "Uplistsikhe, an ancient rock-hewn cave town near Gori", []),
    "ბაკურიანი": ("name", "Bakuriani, a mountain ski resort in Georgia", []),
    "გუდაური": ("name", "Gudauri, a ski resort in the Greater Caucasus", []),
    "ლაგოდეხი": ("name", "Lagodekhi, a town and nature reserve in Kakheti", []),
    "ალპები": ("name", "the Alps, a mountain range in Europe", ["alps"]),
    "თბილისობა": ("noun", "Tbilisoba, the annual city festival of Tbilisi", ["festival"]),
    "ფხალი": ("noun", "pkhali, a Georgian dish of minced vegetables with walnuts", []),
    "ტყლაპი": ("noun", "tklapi, a thin sheet of dried fruit puree", []),
    "შოთი": ("noun", "shoti, a Georgian bread baked in a tone oven", ["bread"]),
    "ფერხული": ("noun", "perkhuli, a Georgian round dance with song", ["dance"]),
    "მეხანძრე": ("noun", "firefighter, fireman", ["firefighter", "fireman"]),
    "მტაცებელი": ("noun", "predator, predatory animal", ["predator"]),
}

# Common nouns that Kaikki lacks but that are frequent in Georgian text. Found by listing
# top-40k fastText tokens that are not Kaikki words yet appear with >= 5 of their own case
# forms (ტესტი -> ტესტის/ტესტში/ტესტზე/ტესტები...), then glossed by hand; names, plurals and
# function words from that list were left out. Each entry: (English gloss, bridge headwords).
KA_MISSING_NOUNS: Dict[str, Tuple[str, List[str]]] = {
    "ჩატი": ("chat, online chat", ["chat"]),
    "მატჩი": ("match, a sports game", ["match"]),
    "ტესტი": ("test, exam", ["test", "exam"]),
    "ლოგო": ("logo, emblem of a brand", ["logo", "emblem"]),
    "ბანერი": ("banner, advertising banner", ["banner"]),
    "რეკორდი": ("record, best achievement", ["record"]),
    "კოლეჯი": ("college", ["college"]),
    "ანიმაცია": ("animation, animated film", ["animation", "cartoon"]),
    "ავატარი": ("avatar", ["avatar"]),
    "ანსამბლი": ("ensemble, musical or dance group", ["ensemble"]),
    "თრილერი": ("thriller, suspense film or novel", ["thriller"]),
    "სიურპრიზი": ("surprise", ["surprise"]),
    "კათედრალი": ("cathedral", ["cathedral"]),
    "ვიტრაჟი": ("stained-glass window", ["window", "glass"]),
    "ლიმიტი": ("limit", ["limit"]),
    "დეტექტორი": ("detector", ["detector"]),
    "სიმულატორი": ("simulator", ["simulator"]),
    "ნავიგატორი": ("navigator", ["navigator"]),
    "ჩაკრა": ("chakra", ["chakra"]),
    "ლენტა": ("ribbon, tape", ["ribbon", "tape"]),
    "ოქსიდი": ("oxide", ["oxide"]),
    "შენადნობი": ("alloy", ["alloy"]),
    "რეპერი": ("rapper", ["rapper"]),
    "დრამერი": ("drummer", ["drummer"]),
    "ადმინი": ("admin, administrator of a website", ["admin", "administrator"]),
    "ტემპი": ("tempo, pace", ["tempo", "pace"]),
    "ფანი": ("fan, enthusiastic supporter", ["fan", "supporter"]),
    "პასი": ("pass of the ball in sports", ["pass"]),
    "შტორმი": ("storm at sea, gale", ["storm", "gale"]),
    "ანატომია": ("anatomy", ["anatomy"]),
    "კოლექცია": ("collection", ["collection"]),
    "კონცეფცია": ("concept, conception", ["concept"]),
    "ფანტასტიკა": ("science fiction, fantasy genre", ["fantasy", "fiction"]),
    "რელიეფი": ("relief, terrain", ["relief", "terrain"]),
    "პერკუსია": ("percussion instruments", ["percussion"]),
    "ბრილიანტი": ("brilliant, cut diamond", ["diamond", "gem"]),
    "კონსერვატორია": ("music conservatory", ["conservatory"]),
    "რეზიდენცია": ("residence", ["residence"]),
    "ლეიბლი": ("record label", ["label"]),
    "ტელეკომპანია": ("television company, broadcaster", ["broadcaster", "television"]),
    "კინოსტუდია": ("film studio", ["studio", "film"]),
    "ფოტოსესია": ("photo shoot", ["photoshoot", "photography"]),
    "პროგრამირება": ("computer programming", ["programming"]),
    "ავტომაგისტრალი": ("highway, motorway", ["highway", "motorway"]),
    "გუბერნია": ("governorate, province of the Russian Empire", ["province", "governorate"]),
    "ეგზარქოსი": ("exarch, head of an exarchate church", ["exarch"]),
    "ლავრა": ("lavra, a large monastery", ["monastery"]),
    "საამირო": ("emirate", ["emirate"]),
    "ბომბდამშენი": ("bomber aircraft", ["bomber"]),
    "უცხოპლანეტელი": ("alien, extraterrestrial", ["alien", "extraterrestrial"]),
    "მომსახურება": ("service", ["service"]),
    "ნაკვეთი": ("plot of land, lot", ["plot", "lot"]),
    "შესასვლელი": ("entrance", ["entrance"]),
    "დასახლება": ("settlement", ["settlement"]),
    "გამომცემლობა": ("publishing house, publisher", ["publisher"]),
    "მიწოდება": ("supply, delivery", ["supply", "delivery"]),
    "მოპოვება": ("extraction, mining; obtaining", ["extraction", "mining"]),
    "მფარველი": ("patron, protector, guardian", ["patron", "protector", "guardian"]),
    "საძინებელი": ("bedroom", ["bedroom"]),
    "ღონისძიება": ("event, organized occasion; measure", ["event"]),
    "ნამუშევარი": ("piece of work, artwork", ["artwork"]),
    "ნაშრომი": ("scholarly work, treatise, study", ["treatise", "monograph"]),
    "მეურნეობა": ("farm; husbandry, economy", ["farm", "husbandry"]),
    "წარმოშობა": ("origin, descent", ["origin"]),
    "გასართობი": ("entertainment, amusement", ["entertainment", "amusement"]),
    "თანამშრომლობა": ("cooperation, collaboration", ["cooperation", "collaboration"]),
    "დარტყმა": ("blow, strike, hit", ["blow", "strike"]),
    "დადგენილება": ("resolution, decree", ["decree", "resolution"]),
    "სახელმძღვანელო": ("textbook, manual", ["textbook", "manual"]),
    "შეძენა": ("purchase, acquisition", ["purchase", "acquisition"]),
    "მფრინავი": ("pilot, aviator", ["pilot", "aviator"]),
    "ნაკრძალი": ("nature reserve, sanctuary", ["reserve", "sanctuary"]),
    "დამუშავება": ("processing, treatment", ["processing"]),
    "მოვლა": ("care, maintenance, upkeep", ["care", "maintenance"]),
    "მხატვრობა": ("painting, murals", ["painting", "mural"]),
    "ზოლი": ("stripe, strip, band", ["stripe", "strip"]),
    "შეტევა": ("attack, offensive", ["attack", "offensive"]),
    "ადგილმდებარეობა": ("location, position", ["location"]),
    "შენარჩუნება": ("preservation, retention", ["preservation"]),
    "გადმოწერა": ("download", ["download"]),
    "არეალი": ("range, habitat area", ["range", "habitat"]),
    "სიმძლავრე": ("power, capacity of an engine or plant", ["power", "capacity"]),
    "მაიორი": ("major, military rank", ["major"]),
    "შეთავაზება": ("offer, proposal", ["offer", "proposal"]),
    "სამკაული": ("jewelry, ornament", ["jewelry", "ornament"]),
    "დაჯილდოება": ("awarding, award ceremony", ["award"]),
    "გამოშვება": ("release, issue; graduating class", ["release", "issue"]),
    "განთავსება": ("placement, accommodation", ["placement"]),
    "საძმო": ("brotherhood, fraternity", ["brotherhood", "fraternity"]),
    "სამიზნე": ("target", ["target"]),
    "შეგრძნება": ("sensation, feeling", ["sensation", "feeling"]),
    "გაძლიერება": ("strengthening, amplification", ["strengthening"]),
    "გზაჯვარედინი": ("crossroads, intersection", ["crossroads", "intersection"]),
    "ფრონტი": ("front line in a war", ["front"]),
    "ზრუნვა": ("care, concern", ["care", "concern"]),
    "შემქმნელი": ("creator", ["creator"]),
    "მრჩეველი": ("adviser, counselor", ["adviser", "counselor"]),
    "საფარი": ("cover, covering", ["cover", "covering"]),
    "პრემიერი": ("premier, prime minister", ["premier"]),
    "გამგებელი": ("governor, administrator", ["governor", "administrator"]),
    "კივილი": ("scream, screech", ["scream", "screech"]),
    "დატვირთვა": ("load, workload", ["load", "workload"]),
    "შემუშავება": ("development, elaboration", ["development"]),
    "გადატრიალება": ("coup d'etat, overthrow", ["coup"]),
    "ნაწყვეტი": ("excerpt, fragment", ["excerpt"]),
    "სუბიექტი": ("subject", ["subject"]),
    "თანაავტორი": ("co-author", ["coauthor"]),
    "შეჭრა": ("invasion, intrusion", ["invasion"]),
    "ენათმეცნიერი": ("linguist", ["linguist"]),
    "გარეკანი": ("book cover", ["cover"]),
    "გამჭვირვალობა": ("transparency", ["transparency"]),
    "დაკვირვება": ("observation", ["observation"]),
    "ფირფიტა": ("plate, disc; gramophone record", ["plate", "disc"]),
    "კლავიში": ("key of a keyboard or piano", ["key"]),
    "გადაკვეთა": ("intersection, crossing", ["intersection", "crossing"]),
    "დადგმა": ("staging, theatre production", ["staging", "production"]),
    "ღვთისმსახურება": ("divine service, liturgy", ["liturgy", "worship"]),
    "შტამი": ("strain of a virus or bacterium", ["strain"]),
    "ტემპერამენტი": ("temperament", ["temperament"]),
    "მოთხოვნილება": ("need, requirement", ["need", "requirement"]),
    "მღვდელმთავარი": ("bishop, hierarch", ["bishop", "hierarch"]),
    "გადასახლება": ("exile, deportation", ["exile", "deportation"]),
    "გადასასვლელი": ("crossing, passage", ["crossing", "passage"]),
    "საგუშაგო": ("checkpoint, outpost", ["checkpoint", "outpost"]),
    "ნეშტი": ("mortal remains, relics", ["remains", "relics"]),
    "წინასწარმეტყველება": ("prophecy", ["prophecy"]),
    "განქორწინება": ("divorce", ["divorce"]),
    "სამაროვანი": ("burial ground, necropolis", ["cemetery", "necropolis"]),
    "სამარხი": ("tomb, grave", ["tomb", "grave"]),
    "აღრიცხვა": ("registration, accounting", ["registration"]),
    "ელფერი": ("tinge, shade", ["tinge", "shade"]),
    "ნარევი": ("mixture", ["mixture"]),
    "ნაზავი": ("mixture, blend", ["mixture", "blend"]),
    "განშტოება": ("branch, branching", ["branch"]),
    "აღლუმი": ("parade", ["parade"]),
    "ნეტარება": ("bliss", ["bliss"]),
    "კანცელარია": ("chancellery, office", ["chancellery", "office"]),
    "დანამატი": ("supplement, add-on, additive", ["supplement", "additive"]),
    "მშვენიერება": ("beauty", ["beauty"]),
    "გაძევება": ("expulsion", ["expulsion"]),
    "სულისკვეთება": ("spirit, ethos", ["spirit"]),
    "ხუცესი": ("elder, priest", ["priest", "elder"]),
    "დაბრკოლება": ("obstacle", ["obstacle"]),
    "სანახაობა": ("spectacle, show", ["spectacle", "show"]),
    "გასაუბრება": ("interview", ["interview"]),
    "აღმასვლა": ("ascent, rise", ["ascent"]),
    "მახარებელი": ("evangelist", ["evangelist"]),
    "მიმომხილველი": ("columnist, commentator", ["columnist", "commentator"]),
    "მრწამსი": ("creed, belief", ["creed", "belief"]),
    "შემოსევა": ("invasion, raid", ["invasion", "raid"]),
    "სისხლდენა": ("bleeding, hemorrhage", ["bleeding", "hemorrhage"]),
    "მეღვინეობა": ("winemaking", ["winemaking", "viticulture"]),
    "მდგრადობა": ("stability, sustainability", ["stability", "sustainability"]),
    "გაუარესება": ("deterioration, worsening", ["deterioration"]),
    "თქმულება": ("legend, tale", ["legend", "tale"]),
    "მიმდევრობა": ("sequence", ["sequence"]),
    "ჩანახატი": ("sketch", ["sketch"]),
    "დანაკლისი": ("deficit, shortfall", ["deficit", "shortage"]),
    "ტექნოლოგია": ("technology", ["technology"]),
    "ტრადიცია": ("tradition", ["tradition"]),
    "გამოცანა": ("riddle, puzzle", ["riddle", "puzzle"]),
    "ქანდაკება": ("sculpture, statue", ["sculpture", "statue"]),
    "რეკომენდაცია": ("recommendation", ["recommendation"]),
    "ვარიანტი": ("variant, option", ["variant", "option"]),
    "შეზღუდვა": ("restriction, limitation", ["restriction", "limitation"]),
    "კონსულტაცია": ("consultation", ["consultation"]),
    "ინიციატივა": ("initiative", ["initiative"]),
    "შთაბეჭდილება": ("impression", ["impression"]),
    "უმცირესობა": ("minority", ["minority"]),
    "ცერემონია": ("ceremony", ["ceremony"]),
    "აქსესუარი": ("accessory", ["accessory"]),
}
for _w, (_gloss, _heads) in KA_MISSING_NOUNS.items():
    KA_EXTRA_LEMMAS.setdefault(_w, ("noun", _gloss, _heads))

# Per-target off-sense anchors: the English bridge maps a Georgian word onto an ambiguous
# English headword, dragging in the wrong sense (penguin -> Penguin Books, spring -> water
# spring, supra "table" -> data table). The mean of these anchor words is projected out of
# the target vector in every signal.
KA_OFF_SENSE: Dict[str, Tuple[str, ...]] = {
    "პინგვინი": ("წიგნი", "რომანი", "გამომცემლობა"),
    "გაზაფხული": ("წყარო", "ზამბარა", "სემესტრი"),
    "სუფრა": ("ცხრილი", "დაფა"),
    "ქოლგა": ("ორგანიზაცია",),          # umbrella organization
    "დათვი": ("ატარებს", "იტანს"),       # to bear = to carry / endure
    "გული": ("სკივრი",),                 # chest = box
}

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
    "ელვა",        # lightning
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
    # --- Added in the 100-puzzle expansion. Always APPEND new targets: practice numbers are
    # --- persisted in manifest.json and the backend database, so existing ones must not move.
    # Georgian food & culture
    "ხაჭაპური",    # khachapuri
    "ხინკალი",     # khinkali
    "ჩურჩხელა",    # churchkhela
    "სუფრა",       # supra (feast)
    "თამადა",      # tamada (toastmaster)
    "ქვევრი",      # qvevri (clay wine vessel)
    "ჩოხა",        # chokha
    "რთველი",      # grape harvest
    "ანბანი",      # alphabet
    "ყველი",       # cheese
    "თაფლი",       # honey
    "ნიგოზი",      # walnut
    "ბროწეული",    # pomegranate
    "ვაშლი",       # apple
    # Georgian places
    "სვანეთი",     # Svaneti
    "კახეთი",      # Kakheti
    "ქუთაისი",     # Kutaisi
    "მცხეთა",      # Mtskheta
    "მტკვარი",     # Mtkvari (Kura) river
    "ყაზბეგი",     # Kazbegi
    # Everyday life
    "სახლი",       # house
    "ოჯახი",       # family
    "სკოლა",       # school
    "ექიმი",       # doctor
    "მასწავლებელი", # teacher
    "ბებია",       # grandmother
    "სოფელი",      # village
    "ძაღლი",       # dog
    "კატა",        # cat
    "ფეხბურთი",    # football
    "ჭადრაკი",     # chess
    "მატარებელი",  # train
    "თვითმფრინავი", # airplane
    "ტელეფონი",    # telephone
    "ოქრო",        # gold
    "გული",        # heart
    "ვარსკვლავი",  # star
    "ცისარტყელა",  # rainbow
    "ჩანჩქერი",    # waterfall
    "ტბა",         # lake
    "ზამთარი",     # winter
    "გაზაფხული",   # spring
    "ლომი",        # lion
    "ფუტკარი",     # bee
    "ეკლესია",     # church
    "ზღაპარი",     # fairy tale
]


def compute_vocab_hash(vocab: List[str]) -> str:
    payload = json.dumps(vocab, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class KaikkiLemmaEntry:
    __slots__ = (
        "word", "is_proper", "has_common_pos", "is_geo", "n_senses", "n_bad_senses",
        "n_derog_senses", "glosses", "en_headwords", "forms",
    )

    def __init__(self, word: str) -> None:
        self.word = word
        self.is_proper = False
        self.has_common_pos = False
        self.is_geo = False
        # Real (non-inflection) senses, and how many carry vulgar/offensive or derogatory tags
        self.n_senses = 0
        self.n_bad_senses = 0
        self.n_derog_senses = 0
        self.glosses: List[str] = []
        self.en_headwords: List[str] = []
        self.forms: Set[str] = set()

    @property
    def offensive_only(self) -> bool:
        return self.n_senses > 0 and self.n_bad_senses == self.n_senses

    @property
    def hint_unsafe(self) -> bool:
        return self.n_bad_senses > 0 or (self.n_senses > 0 and self.n_derog_senses == self.n_senses)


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
    # Verbal nouns (masdars) such as თამაში "game", ცურვა "swimming", ნადირობა "hunting".
    # Wiktionary files them only as "verbal noun of <verb>", but players use them as ordinary
    # nouns, so they become their own lemmas instead of collapsing into the finite verb
    # (otherwise typing თამაში would be shown as თამაშობს "plays").
    masdar_of: Dict[str, str] = {}
    masdar_forms: Dict[str, Set[str]] = defaultdict(set)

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
            n_bad = n_derog = 0
            sense_is_geo = False

            for s in senses:
                f_of = s.get("form_of")
                g_list = s.get("glosses") or []
                g_joined = " ".join(g_list)
                is_inflection_sense = bool(f_of) or any(
                    phrase in g_joined.lower()
                    for phrase in (
                        "inflection of", "plural of", "genitive of", "dative of",
                        "ergative of", "instrumental of", "adverbial of", "vocative of",
                        "postpositional of",
                    )
                )
                if is_inflection_sense:
                    if f_of:
                        base_w = (f_of[0].get("word") or "").strip()
                        if KA_WORD_RE.match(base_w) and base_w != w:
                            pure_inflection_targets.append(base_w)
                            if pos == "noun" and "verbal noun of" in g_joined.lower():
                                masdar_of.setdefault(w, base_w)
                elif g_joined:
                    real_glosses.append(g_joined)
                    s_tags = set(s.get("tags") or [])
                    n_bad += bool(s_tags & BAD_SENSE_TAGS)
                    n_derog += "derogatory" in s_tags
                    if pos == "name" and not PERSON_SENSE_RE.search(g_joined):
                        cats = [c.get("name", "") if isinstance(c, dict) else str(c)
                                for c in (s.get("categories") or [])]
                        if GEO_GLOSS_RE.search(g_joined.lower()) or any(GEO_CATEGORY_RE.match(c) for c in cats):
                            sense_is_geo = True

            if not real_glosses:
                # Pure inflected surface entry -> record in explicit_form_map
                if pure_inflection_targets:
                    explicit_form_map.setdefault(w, pure_inflection_targets[0])
                if w in masdar_of:
                    for fm_obj in obj.get("forms") or []:
                        fm = (fm_obj.get("form") or "").strip()
                        if KA_WORD_RE.match(fm) and fm != w and fm not in KA_STOPWORDS:
                            masdar_forms[w].add(fm)
                continue

            entry = lemmas.get(w)
            if entry is None:
                entry = KaikkiLemmaEntry(w)
                lemmas[w] = entry

            if pos == "name":
                entry.is_proper = True
                entry.is_geo = entry.is_geo or sense_is_geo
            else:
                entry.has_common_pos = True
            entry.n_senses += len(real_glosses)
            entry.n_bad_senses += n_bad
            entry.n_derog_senses += n_derog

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

    # Promote verbal nouns to lemmas, borrowing the verb's English glosses for the bridges.
    # The masdar -> verb entry stays in explicit_form_map on purpose: if the masdar makes it
    # into the vocabulary the alias layer skips it, and if it is too rare it still falls back
    # to aliasing onto its verb (as before) instead of becoming "not in dictionary".
    promoted_masdars = 0
    for m, verb in masdar_of.items():
        if m in lemmas:
            # Already a lemma with its own senses (e.g. თამაში "game")
            continue
        if m in KA_HARD_BLOCKLIST:
            continue
        verb_entry = lemmas.get(verb)
        if verb_entry is None or not verb_entry.glosses:
            continue
        entry = KaikkiLemmaEntry(m)
        entry.has_common_pos = True
        entry.glosses = list(verb_entry.glosses[:3])
        entry.en_headwords = list(verb_entry.en_headwords)
        # A masdar inherits its verb's register (the verbal noun of a vulgar verb is vulgar too)
        entry.n_senses = verb_entry.n_senses
        entry.n_bad_senses = verb_entry.n_bad_senses
        entry.n_derog_senses = verb_entry.n_derog_senses
        entry.forms = set(masdar_forms.get(m, ()))
        lemmas[m] = entry
        promoted_masdars += 1
        for fm in entry.forms:
            # The masdar's own case forms (თამაშის, თამაშში) belong to the masdar
            if explicit_form_map.get(fm) in (None, verb):
                explicit_form_map[fm] = m

    # Hand-curated entries for well-known words that Kaikki lacks entirely
    for w, (pos, gloss, heads) in KA_EXTRA_LEMMAS.items():
        if w in lemmas:
            continue
        entry = KaikkiLemmaEntry(w)
        entry.is_proper = pos == "name"
        entry.has_common_pos = pos != "name"
        entry.glosses = [gloss]
        entry.n_senses = 1
        entry.en_headwords = list(heads)
        lemmas[w] = entry
        explicit_form_map.pop(w, None)

    # Remove postpositional / adverbial surface forms (e.g. ცეცხლში, თბილისში, ნაპირთან,
    # ზღვისკენ, მუსიკალურად) that Wiktionary also listed with a gloss like "in Tbilisi",
    # whenever they are already an explicit declension/postposition form of another lemma!
    postpos_endings = ("ში", "ზე", "თან", "კენ", "იდან", "დან", "გან", "ვით", "თვის", "ურად")
    for fm, base_w in list(explicit_form_map.items()):
        if fm in lemmas and base_w in lemmas and fm != base_w:
            # Verbal nouns merely end in -ში by coincidence (თამაში "game" is not "in თამა")
            if fm.endswith(postpos_endings) and fm not in masdar_of:
                del lemmas[fm]

    # If an entry has both common POS and proper name, treat as common
    for entry in lemmas.values():
        if entry.has_common_pos:
            entry.is_proper = False

    print(
        f"Parsed Kaikki Georgian: {len(lemmas):,} canonical lemmas "
        f"(+{promoted_masdars} verbal nouns, +{len(KA_EXTRA_LEMMAS)} curated), "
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
            # 0. A stem that still ends in -ი belongs to an -ია noun (ტექნოლოგი-ები ->
            # ტექნოლოგია); consonant-stem nouns drop their -ი (ტექნოლოგ-ები -> ტექნოლოგი).
            if stem.endswith("ი") and stem + "ა" in known_lemmas and stem + "ა" != word:
                return stem + "ა"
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

    # Vulgar-only / slur-only words never enter the vocabulary, and their surface forms are
    # never aliased onto another lemma either.
    auto_blocked = {w for w, e in lemmas.items() if e.offensive_only and w not in KA_FORCE_INCLUDE}
    blocked = KA_HARD_BLOCKLIST | auto_blocked

    # Kaikki also gives some inflected forms an entry of their own (წვერები, შუადღით, ჭკვიანად,
    # ადამიანებისადმი). Fold them into their base word, so they are accepted as that word,
    # unless the form is clearly more common than its base: then it has become a word in its
    # own right (ნაკლები "less", მანამდე "before that", ზაგრები "Zagreb").
    fold_to: Dict[str, str] = {}
    for fm, base in explicit_form_map.items():
        if (fm in lemmas and base in lemmas and fm != base and fm.endswith(INFLECTED_LEMMA_ENDINGS)
                and fm not in KA_FORCE_INCLUDE and fm not in KA_EXTRA_LEMMAS and fm not in DEFAULT_KA_TARGETS
                and zipf_ka.get(fm, 0.0) <= zipf_ka.get(base, 0.0) + 0.3
                # used like its base (დღემდე "to this day" is not used like დღე "day")
                and cos_ft(fm, base) >= 0.30):
            fold_to[fm] = base
    folded: Set[str] = set(fold_to)
    # The folded entry's own forms (საიდუმლოებში of საიდუმლოები) follow it to the base word
    for fm, target in list(explicit_form_map.items()):
        hops = 0
        while target in fold_to and hops < 4:
            target = fold_to[target]
            hops += 1
        if hops and target != fm:
            explicit_form_map[fm] = target

    for w, entry in lemmas.items():
        if w in KA_STOPWORDS or w in blocked or w in folded:
            continue
        base_z = zipf_ka.get(w, 0.0)
        form_zs = [zipf_ka[fm] for fm in entry.forms if fm in zipf_ka]
        eff_z = max([base_z] + [fz - 0.15 for fz in form_zs])
        forced = w in KA_FORCE_INCLUDE or w in KA_EXTRA_LEMMAS or w in DEFAULT_KA_TARGETS
        if eff_z < MIN_KA_ZIPF and not forced:
            continue
        # Skip obscure personal names while keeping well-known places & common words
        min_proper = MIN_KA_GEO_ZIPF if entry.is_geo else MIN_KA_PROPER_ZIPF
        if entry.is_proper and eff_z < min_proper and not forced:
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
        if fm in vocab_set or fm in KA_STOPWORDS or fm in blocked:
            continue
        if target_lemma in vocab_set and fm != target_lemma:
            # Wiktionary files -ით words such as სუნთქვით / კითხვით only as the short form of an
            # adjective (სუნთქვითი "respiratory"), but players mean the noun's instrumental case
            # ("by breathing" -> სუნთქვა). Every other form keeps Wiktionary's target: broader
            # overrides misread abstract nouns (თავისუფლების "of freedom" is not თავისუფალი).
            best = target_lemma
            if target_lemma == fm + "ი" and fm.endswith("ით"):
                alt = strip_georgian_morphology(fm, vocab_set)
                if alt and alt != target_lemma and alt != fm:
                    best = alt
            if cos_ft(fm, best) >= 0.30:
                aliases[fm] = best

    # Layer 2: Productive suffix/postposition stripper across all fastText Georgian surface forms
    for surface_w in ft_vecs:
        if surface_w in vocab_set or surface_w in aliases or surface_w in KA_STOPWORDS or surface_w in blocked:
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
        if (w in KA_HINT_BLOCKLIST or entry.hint_unsafe
                or lemma_effective_zipf[w] < MIN_HINT_ZIPF or len(w) <= 2):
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

    curated_in = sum(1 for w in KA_EXTRA_LEMMAS if w in vocab_set)
    curated_missing = sorted(w for w in KA_EXTRA_LEMMAS if w not in vocab_set and w not in blocked)
    print(
        f"Georgian canonical vocab: {len(vocab):,} lemmas "
        f"({sum(1 for w in vocab if lemmas[w].is_geo):,} places, {curated_in} curated) | "
        f"Aliases: {len(aliases):,} | Hint-eligible: {len(vocab) - len(hint_blocked):,} | "
        f"Blocked as vulgar/slur: {len(blocked):,} | Inflected entries folded: {len(folded):,}"
    )
    if curated_missing:
        print(f"Warning: curated words without a fastText vector were left out: {curated_missing}")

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

        # Project out English homonyms that leak in through the translation bridge
        ft_t = X_ft[t_idx]
        nb_t = nb_bridge_mat[t_idx]
        gl_t = gl_bridge_mat[t_idx]
        if target_w in KA_OFF_SENSE:
            off_ka = [word_to_idx[ow] for ow in KA_OFF_SENSE[target_w] if ow in word_to_idx]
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

        # The off-sense anchors themselves also arrive through the WordNet graph and the
        # gloss TF-IDF (წყარო's headword is literally "spring"), which projection cannot
        # reach, so demote them explicitly.
        for ow in KA_OFF_SENSE.get(target_w, ()):
            if ow in word_to_idx:
                combined[word_to_idx[ow]] -= 2.0

        combined[t_idx] = 1e9
        return np.argsort(-combined, kind="mergesort").tolist()

    # Generate target rankings with STABLE practice numbers: the backend stores
    # (lang, practice_number) per word, so an existing word must keep its id forever and new
    # words (DEFAULT_KA_TARGETS additions or --words) are appended after the highest id.
    # Targets from earlier --words runs are kept because they are read back from the manifest.
    manifest_path = PACK_DIR / "manifest.json"
    existing_ids: Dict[str, int] = {}
    if manifest_path.exists():
        for g in json.loads(manifest_path.read_text(encoding="utf-8")).get("games", []):
            existing_ids[str(g["word"])] = int(g["id"])

    all_targets = sorted(existing_ids, key=existing_ids.get)
    for et in list(DEFAULT_KA_TARGETS) + [w.strip() for w in (extra_targets or [])]:
        if et and et not in all_targets:
            all_targets.append(et)

    skipped = [w for w in all_targets if w not in word_to_idx]
    if skipped:
        lost = [w for w in skipped if w in existing_ids]
        if lost:
            raise SystemExit(
                f"Existing Georgian puzzles dropped out of the vocabulary: {lost}. "
                "Add them to KA_FORCE_INCLUDE (players may have attempts on them)."
            )
        print(f"Warning: skipped new Georgian targets not in vocab: {skipped}")

    next_id = max(existing_ids.values(), default=0) + 1
    target_ids: List[Tuple[int, str]] = []
    for w in all_targets:
        if w not in word_to_idx:
            continue
        if w in existing_ids:
            target_ids.append((existing_ids[w], w))
        else:
            target_ids.append((next_id, w))
            next_id += 1
    target_ids.sort()

    games_list: List[Dict[str, object]] = []
    t_gen = time.time()
    for gid, target in target_ids:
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
        top12 = [vocab[i] for i in order[1:13]]
        print(f"  #{gid:<3d} [{target}] top 12: {', '.join(top12)}")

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
