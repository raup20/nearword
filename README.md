# Warmword — Bilingual Semantic Word Game (English & ქართული)

**Warmword** is a full-stack semantic word-guessing game (and the **first semantic word game for Georgian / ქართული**) built with **Kotlin + Spring Boot**, **PostgreSQL**, **Docker**, and a custom multi-signal **Python NLP ranking & evaluation pipeline**.

Guess a single word and see its exact numerical rank by meaning—from **#1** (the secret word) down to **#18,000** in English or **#12,797** in Georgian.

**Live:** [warmword.pages.dev](https://warmword.pages.dev)

---

## Production Architecture

- **Frontend & Edge Proxy:** Hosted on **Cloudflare Pages** (`web/`), paired with a same-origin Cloudflare Pages Function (`functions/api/[[path]].js`) that proxies `/api/*` to the backend—keeping `HttpOnly` session/guest cookies first-party (`SameSite=Lax`) and preserving a strict `connect-src 'self'` CSP.
- **Application Server:** Multi-stage **Docker** (`Dockerfile`, `render.yaml`) running the Kotlin + Spring Boot 4.2 fat JAR in **Frankfurt (`eu-central-1`)**, tuned for low-memory containers (`~318 MB` RSS with SerialGC and deduplicated alias strings).
- **Database:** Managed **PostgreSQL 17** in **Frankfurt (`eu-central-1`)** via Supavisor IPv4 Session Pooler (`prepareThreshold=0`), Flyway migrations (`V1__init.sql`), and Row-Level Security enabled on all `public` tables with public Data API access revoked (configured manually in the Supabase dashboard — it is **not** part of the Flyway migrations, so a fresh database does not get it automatically).
- **Proxy secret (recommended):** set the same random value as `WARMWORD_PROXY_SECRET` on Cloudflare Pages **first**, then on Render. The API then refuses direct calls to its `onrender.com` URL and rate-limits by the real player IP (without it, all players can share Cloudflare's Worker egress IP in one rate-limit bucket).

---

## Architecture Highlights

- **Cheat-Proof Kotlin + Spring Boot Backend (`backend/`)**
  - **In-memory `O(1)` `RankingStore`**: Loads canonical vocabularies, inflection alias tables, hint safety masks, and pre-ranked `IntArray` packs at startup (`< 0.05 ms` per guess lookup; secret words and ranking files are never exposed to the browser).
  - **Daily Puzzles & Practice Archive**: Deterministic `Europe/Berlin` daily puzzle rotation (`Daily #1, #2, ...`) per language plus **51 English** and **100 Georgian** practice puzzles. A word is not repeated as a daily until every other puzzle has had its turn, daily attempts are tracked per date, and today's daily is locked in practice mode (otherwise *Give Up* in practice revealed the daily answer).
  - **Seamless Guest → Account Sync**: Players start immediately via an `HttpOnly` anonymous guest cookie (`ww_guest`). Creating an account or signing in (`BCrypt` + `HttpOnly` session cookie `ww_session`) automatically claims their active and solved guest attempts onto their profile and the leaderboard.
  - **Server-Verified Leaderboards & Streaks**: Daily and All-Time leaderboards ranked by `(hints_used ASC, guesses_count ASC, duration_ms ASC)`—only server-verified `SOLVED` attempts count.
  - **Production Hardening**: Flyway database migrations (`V1__init.sql`), strict self-only `Content-Security-Policy` (self-hosted `Inter`, `Noto Sans Georgian`, and `JetBrains Mono` variable `.woff2` fonts), and sliding-window per-IP rate limiting.

- **English Multi-Signal Semantic Engine (`build_rankings.py`, `evaluate.py`)**
  - Blends **ConceptNet Numberbatch 19.08** (ABTT-centered), **GloVe Wiki-Gigaword 200d** associations, **WordNet Primary-Sense Gloss Centroids** (with Gram-Schmidt off-sense projection to eliminate homonym collisions like *Penguin Books*), **own-definition TF-IDF/LSA**, and **Brown Information Content (`IC >= 4.6`) WordNet taxonomy**.
  - Two-level **Guessable vs. Hintable** word policy across **18,000** canonical base words + **15,880** inflection/spelling aliases.
  - **Held-Out Benchmark (15 unseen targets)**: `Recall@100 = 98.3%` · `Assoc@500 = 88.0%` · `NegViol@1000 = 4.0%`.

- **Georgian (`ქართული`) Semantic Engine (`build_rankings_ka.py`, `evaluate_ka.py`)**
  - **Challenge 1 — No `wordfreq` or Georgian WordNet**: Derives smooth empirical Georgian Zipf frequencies from the frequency-ordered Common Crawl + Wikipedia corpus (`cc.ka.300.vec.gz`, 1.56M tokens) intersected with **Kaikki Wiktionary Georgian**.
  - **Challenge 2 — Heavy 7-Case + Postpositional Morphology**: Two-layer Georgian lemmatizer combining exact Wiktionary declension/conjugation tables with a cosine-gated productive postposition & suffix stripper (`-ში`, `-ზე`, `-თან`, `-იდან`, `-ვით`, `-თვის`, `-კენ`, `-ებ-` plurals, and all 7 cases)—mapping **320,556** Georgian surface forms onto **12,797** canonical Mkhedruli lemmas (`ცეცხლში` / `ცეცხლის` / `ცეცხლმა` → `ცეცხლი`).
  - **Challenge 3 — Sparse Native Embeddings**: Uses **Inflection-Pooled fastText 300d** (averaging each lemma's nominative vector with frequency-weighted case/postposition vectors) bridged into **ConceptNet Numberbatch + GloVe + Brown-IC WordNet** via Wiktionary gloss translations.
  - **Georgian vocabulary extras**: verbal nouns are kept as their own words (`თამაში` "game" is not shown as `თამაშობს` "plays"), plus a curated list of regions, dishes and culture words that Common-Crawl frequencies under-rate (`სვანეთი`, `მესტია`, `ლობიანი`, `მჭადი`, `ფანდური`, `ვეფხისტყაოსანი`, …), and ~170 hand-glossed common nouns that Wiktionary lacks (`ტესტი`, `მატჩი`, `ჩატი`, `კოლეჯი`, `სიურპრიზი`, …). Practice numbers are stable: new targets are appended, never renumbered.
  - **Georgian vocabulary limits**: the frequency floor (`MIN_KA_ZIPF = 2.05`, about fastText rank 150k) is the main size knob. Place names are allowed down to `2.60`, person names need `3.15`. Words whose every Wiktionary sense is tagged vulgar/offensive/slur are blocked automatically, and inflected forms that Wiktionary lists as separate entries (`წვერები`, `ჭკვიანად`) are folded into their base word.
  - **Georgian Benchmark (tune set, no held-out split yet)**: `Recall@100 = 90.2%` · `Assoc@500 = 92.0%` · `NegViol@1000 = 5.0%` — expected words missing from the vocabulary count as misses instead of being skipped (0 alias chains, 100% pure Mkhedruli). The 8,505-word pack scored 91.8% / 94.0% / 10.0%; the small dip comes from 50% more competing words, and in percentile terms the misses are no further out.

---

## Quickstart

### Option 1: Docker Compose (PostgreSQL 16 + Spring Boot API + Web UI)
```bash
docker compose up --build
# Open http://localhost:8080
```

### Option 2: Local Development (JDK 21, Zero Docker Required)
Runs with Gradle Wrapper and embedded H2 in `PostgreSQL` compatibility mode executing the exact same Flyway migration:
```bash
cd backend
./gradlew bootRun
# Open http://localhost:8080
```

Run the backend integration test suite (verifies English & Georgian gameplay, inflection normalization, guest-to-account claiming, and leaderboards):
```bash
cd backend
./gradlew test
```

---

## Rebuilding Language Packs & Running NLP Benchmarks

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# Evaluate existing English & Georgian packs in data/packs/{en,ka}
.venv\Scripts\python evaluate.py
.venv\Scripts\python evaluate_ka.py

# Rebuild packs from data_cache/ embeddings
.venv\Scripts\python build_rankings.py --rebuild-vocab
.venv\Scripts\python build_rankings_ka.py
```

---

## REST API Overview (`/api/v1`)

| Method & Path | Description |
| :--- | :--- |
| `GET /api/v1/languages` | Available language packs (`en`, `ka`), dictionary sizes, and puzzle counts |
| `GET /api/v1/puzzles/{lang}/daily` | Today's shared daily puzzle state for caller (user or guest) |
| `GET /api/v1/puzzles/{lang}/practice` | Practice puzzle catalog with caller's solved status |
| `GET /api/v1/puzzles/{lang}/practice/{num}` | Load a specific practice puzzle |
| `POST /api/v1/puzzles/{id}/guess?daily=true\|false` | Submit a word guess (validates, lemmatizes, returns rank) |
| `POST /api/v1/puzzles/{id}/hint?daily=true\|false` | Reveal a server-filtered hint halfway to `#1` |
| `POST /api/v1/puzzles/{id}/give-up?daily=true\|false` | Forfeit attempt and reveal secret word + top 12 closest words |
| `POST /api/v1/auth/register` · `/login` · `/logout` | Cookie-authenticated accounts with automatic guest progress claiming |
| `GET /api/v1/leaderboards/{lang}/daily` · `/streaks` | Daily fastest/fewest-guess solvers and all-time daily winners |
| `GET /api/v1/users/me/stats?lang=en\|ka` | Personal solve count, daily streaks, best solve, and average guesses |
