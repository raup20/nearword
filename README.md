# Nearword

A minimal semantic word-guessing game. Guess a single English word and see its exact numerical rank from **#1** (the secret word) to **#18,000** based on meaning.

## Features
- **51 pre-generated puzzles** across 18,000 canonical English words (plus 15,800+ automatic inflection & spelling aliases).
- **Multi-signal semantic ranking**: combines ConceptNet Numberbatch, GloVe Wiki-Gigaword 200d, WordNet primary-sense gloss disambiguation, own-definition TF-IDF/LSA, and Brown Information Content-gated WordNet taxonomy.
- **Minimal UI**: dark & light themes, 3-tier proximity bars, smart filtered hints, compound input normalization, and local progress persistence.
- **Zero-build static deploy**: `web/` is pure HTML/CSS/JS + JSON (~5.3 MB) with Cloudflare Pages security headers in `web/_headers`.

## Run Locally
```bash
python serve.py
# Open http://127.0.0.1:8765
```

## Adding More Words / Rebuilding
Install dependencies into a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
Download ConceptNet Numberbatch 19.08 (`numberbatch-en-19.08.txt.gz`) and GloVe Wiki-Gigaword 200d (`glove-wiki-gigaword-200.gz`) into `data_cache/`, then:
```bash
# Add new games safely without changing vocab.json or breaking existing games
python build_rankings.py --words volcano jazz submarine

# Full vocabulary + rankings rebuild
python build_rankings.py --rebuild-vocab

# Run sanity checks & Tune/Held-Out benchmark
python evaluate.py
```

## Deploy to Cloudflare (Workers Static Assets)
Deploy directly with the official Cloudflare CLI (`cf`):
```bash
cf auth login
cf deploy ./web
```
Or connect this GitHub repo in the Cloudflare dashboard (**Workers & Pages** → **Create** → import repo, leave build command blank, set static assets directory to `web`). `web/_headers` automatically applies all security headers.
