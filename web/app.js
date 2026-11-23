(() => {
  "use strict";

  const STORAGE_KEY = "warmword_state_v1";
  const THEME_KEY = "warmword_theme";

  // DOM elements
  const els = {
    gamePill: document.getElementById("game-pill"),
    btnHint: document.getElementById("btn-hint"),
    btnNew: document.getElementById("btn-new"),
    btnGiveUp: document.getElementById("btn-giveup"),
    btnTheme: document.getElementById("btn-theme"),
    btnInfo: document.getElementById("btn-info"),
    statGuesses: document.getElementById("stat-guesses"),
    statHints: document.getElementById("stat-hints"),
    statBest: document.getElementById("stat-best"),
    guessForm: document.getElementById("guess-form"),
    guessInput: document.getElementById("guess-input"),
    btnSubmit: document.getElementById("btn-submit"),
    feedback: document.getElementById("feedback"),
    winBanner: document.getElementById("win-banner"),
    winTitle: document.getElementById("win-title"),
    winSubtitle: document.getElementById("win-subtitle"),
    winWord: document.getElementById("win-word"),
    winTopWords: document.getElementById("win-top-words"),
    btnNextGame: document.getElementById("btn-next-game"),
    latestSection: document.getElementById("latest-section"),
    latestCard: document.getElementById("latest-card"),
    historyHeader: document.getElementById("history-header"),
    vocabNote: document.getElementById("vocab-note"),
    guessList: document.getElementById("guess-list"),
    emptyState: document.getElementById("empty-state"),
    emptyTotal: document.getElementById("empty-total"),
    pickerModal: document.getElementById("picker-modal"),
    infoModal: document.getElementById("info-modal"),
    btnRandomGame: document.getElementById("btn-random-game"),
    gameGrid: document.getElementById("game-grid"),
  };

  // App state
  let manifest = null;
  let vocab = [];
  let stopwords = new Set();
  let aliases = {};            // inflected form -> canonical base word
  let hintBlocked = new Set(); // vocab indices never surfaced as hints
  let properIndices = new Set(); // proper-noun indices (skipped as hints for common-noun targets)
  let currentGame = null;      // { id, word }
  let currentRankOrder = [];   // array of vocab indices (index 0 => rank 1)
  let rankMap = new Map();     // word -> 1-based rank
  let savedStore = loadStore();

  function loadStore() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          const activeWord =
            typeof parsed.activeWord === "string" && /^[a-z]{2,20}$/.test(parsed.activeWord)
              ? parsed.activeWord
              : null;
          const cleanGames = {};
          if (parsed.games && typeof parsed.games === "object" && !Array.isArray(parsed.games)) {
            for (const [k, v] of Object.entries(parsed.games)) {
              if (!/^[a-z]{2,20}$/.test(k) || !v || typeof v !== "object") continue;
              const guesses = Array.isArray(v.guesses)
                ? v.guesses.filter(
                    (g) =>
                      g &&
                      typeof g.word === "string" &&
                      /^[a-z]{2,20}$/.test(g.word) &&
                      Number.isInteger(g.rank) &&
                      g.rank >= 1
                  ).map((g) => ({ word: g.word, rank: g.rank, isHint: Boolean(g.isHint) }))
                : [];
              cleanGames[k] = {
                guesses,
                hints: Number.isInteger(v.hints) && v.hints >= 0 ? v.hints : 0,
                solved: Boolean(v.solved),
                gaveUp: Boolean(v.gaveUp),
              };
            }
          }
          return { activeWord, games: cleanGames };
        }
      }
    } catch (_) {}
    return { activeWord: null, games: {} };
  }

  function persistStore() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(savedStore));
    } catch (_) {}
  }

  function getGameState(gameWord) {
    if (!savedStore.games[gameWord]) {
      savedStore.games[gameWord] = {
        guesses: [],     // [{ word, rank, isHint }]
        hints: 0,
        solved: false,
        gaveUp: false,
      };
    }
    return savedStore.games[gameWord];
  }

  function setFeedback(message = "", type = "") {
    els.feedback.textContent = message;
    els.feedback.className = type ? `feedback ${type}` : "feedback";
  }

  function getTier(rank) {
    if (rank <= 300) return "tier-close";
    if (rank <= 1500) return "tier-mid";
    return "tier-far";
  }

  // Logarithmic closeness bar width (100% at #1, smooth falloff to ~4% at #18,000)
  function getBarWidth(rank, total) {
    if (rank === 1) return 100;
    const ratio = Math.log(rank) / Math.log(total);
    const pct = Math.max(4, Math.min(97, (1 - ratio) * 100));
    return pct.toFixed(1);
  }

  function createGuessRow(item, { isLatest = false } = {}) {
    const row = document.createElement("div");
    const tier = getTier(item.rank);
    row.className = `guess-row ${tier}${isLatest ? " is-latest" : ""}${item.rank === 1 ? " is-win" : ""}`;
    row.dataset.word = item.word;

    const bar = document.createElement("div");
    bar.className = "guess-bar";
    bar.style.width = `${getBarWidth(item.rank, vocab.length)}%`;

    const wordWrap = document.createElement("div");
    wordWrap.className = "guess-word-wrap";

    const wordSpan = document.createElement("span");
    wordSpan.className = "guess-word";
    wordSpan.textContent = item.word;
    wordWrap.appendChild(wordSpan);

    if (item.isHint) {
      const badge = document.createElement("span");
      badge.className = "hint-badge";
      badge.textContent = "hint";
      wordWrap.appendChild(badge);
    }

    const meta = document.createElement("div");
    meta.className = "guess-meta";

    const rankSpan = document.createElement("span");
    rankSpan.className = "guess-rank";
    rankSpan.textContent = `#${item.rank.toLocaleString()}`;

    meta.appendChild(rankSpan);

    row.appendChild(bar);
    row.appendChild(wordWrap);
    row.appendChild(meta);
    return row;
  }

  function render() {
    if (!currentGame) return;
    const state = getGameState(currentGame.word);
    const finished = state.solved || state.gaveUp;

    els.gamePill.textContent = `Game #${currentGame.id}`;
    els.emptyTotal.textContent = vocab.length.toLocaleString();
    els.vocabNote.textContent = `out of ${vocab.length.toLocaleString()} words`;

    const realGuesses = state.guesses.filter((g) => !g.isHint).length;
    els.statGuesses.textContent = realGuesses.toLocaleString();
    els.statHints.textContent = state.hints.toLocaleString();

    if (state.guesses.length > 0) {
      const best = Math.min(...state.guesses.map((g) => g.rank));
      els.statBest.textContent = `#${best.toLocaleString()}`;
    } else {
      els.statBest.textContent = "—";
    }

    // Input & buttons state
    els.guessInput.disabled = finished;
    els.btnSubmit.disabled = finished;
    els.btnHint.disabled = finished;
    els.btnGiveUp.disabled = finished;

    // Win / Give-up banner
    if (finished) {
      els.winBanner.classList.remove("hidden");
      els.winBanner.classList.toggle("gave-up", state.gaveUp && !state.solved);
      els.winWord.textContent = currentGame.word;

      if (state.solved) {
        els.winTitle.textContent = `You found "${currentGame.word}"!`;
        const hintText = state.hints > 0 ? ` and ${state.hints} hint${state.hints === 1 ? "" : "s"}` : "";
        els.winSubtitle.textContent = `Solved in ${realGuesses} guess${realGuesses === 1 ? "" : "es"}${hintText}.`;
      } else {
        els.winTitle.textContent = `The word was "${currentGame.word}"`;
        els.winSubtitle.textContent = `You made ${realGuesses} guess${realGuesses === 1 ? "" : "es"} before revealing it.`;
      }

      // Render top 12 closest words (DOM-safe, no innerHTML)
      els.winTopWords.replaceChildren();
      for (let i = 1; i <= 12 && i < currentRankOrder.length; i++) {
        const w = vocab[currentRankOrder[i]];
        const chip = document.createElement("span");
        chip.className = "chip";
        const wordEl = document.createElement("span");
        wordEl.textContent = w;
        const rankEl = document.createElement("span");
        rankEl.className = "chip-rank";
        rankEl.textContent = `#${i + 1}`;
        chip.appendChild(wordEl);
        chip.appendChild(rankEl);
        els.winTopWords.appendChild(chip);
      }
    } else {
      els.winBanner.classList.add("hidden");
    }

    // Latest guess
    if (state.guesses.length > 0) {
      const latest = state.guesses[state.guesses.length - 1];
      els.latestSection.classList.remove("hidden");
      els.latestCard.replaceChildren(createGuessRow(latest, { isLatest: true }));
    } else {
      els.latestSection.classList.add("hidden");
    }

    // Sorted guess list
    if (state.guesses.length > 0) {
      els.emptyState.classList.add("hidden");
      els.historyHeader.classList.remove("hidden");
      const sorted = [...state.guesses].sort((a, b) => a.rank - b.rank);
      const latestWord = state.guesses[state.guesses.length - 1].word;
      els.guessList.replaceChildren(
        ...sorted.map((item) =>
          createGuessRow(item, { isLatest: item.word === latestWord })
        )
      );
    } else {
      els.emptyState.classList.remove("hidden");
      els.historyHeader.classList.add("hidden");
      els.guessList.replaceChildren();
    }
  }

  function highlightExistingRow(word) {
    const safeWord = typeof CSS !== "undefined" && CSS.escape ? CSS.escape(word) : word.replace(/[^a-z]/g, "");
    const row = els.guessList.querySelector(`.guess-row[data-word="${safeWord}"]`);
    if (!row) return;
    row.classList.remove("pulse");
    void row.offsetWidth;
    row.classList.add("pulse");
  }

  function submitGuess(rawInput) {
    if (!currentGame) return;
    const state = getGameState(currentGame.word);
    if (state.solved || state.gaveUp) return;

    const rawClean = String(rawInput).trim().toLowerCase();
    if (!rawClean) return;
    if (rawClean.length > 32) {
      setFeedback("That word is too long.", "error");
      return;
    }

    // Try joining spaces/hyphens into a single closed compound (e.g. "fire fighter" -> "firefighter",
    // "camp-fire" -> "campfire") and accept only if the joined form exists in our dictionary/aliases.
    let cleaned = rawClean;
    if (/[\s-]/.test(rawClean)) {
      const joined = rawClean.replace(/[\s-]+/g, "");
      if (/^[a-z]+$/.test(joined)) {
        const joinedCanon = aliases[joined] || joined;
        if (rankMap.has(joinedCanon)) {
          cleaned = joined;
        }
      }
    }

    // Single-word validation (for non-compound multi-word phrases like "new york")
    if (/\s/.test(cleaned)) {
      setFeedback("Single words only — no spaces (e.g. 'miami' is fine, 'new york' is not).", "error");
      return;
    }
    if (!/^[a-z]+$/.test(cleaned)) {
      setFeedback("Letters only — no numbers, hyphens, or punctuation.", "error");
      return;
    }

    // Stopword validation
    if (stopwords.has(cleaned)) {
      setFeedback(`Common filler words like "${cleaned}" don't count.`, "error");
      return;
    }

    // Automatic inflection / compound / spelling normalization
    const canonical = aliases[cleaned] || cleaned;
    const wasNormalized = canonical !== rawClean;

    // Dictionary / vocabulary check
    const rank = rankMap.get(canonical);
    if (rank === undefined) {
      setFeedback(`"${cleaned}" isn't in the game dictionary.`, "error");
      return;
    }

    // Duplicate check
    const existing = state.guesses.find((g) => g.word === canonical);
    if (existing) {
      const msg = wasNormalized
        ? `Normalized "${rawClean}" → "${canonical}" (already guessed, #${existing.rank.toLocaleString()}).`
        : `You already guessed "${canonical}" (#${existing.rank.toLocaleString()}).`;
      setFeedback(msg, "info");
      highlightExistingRow(canonical);
      return;
    }

    // Record valid guess under canonical base word
    state.guesses.push({ word: canonical, rank, isHint: false });
    if (rank === 1) {
      state.solved = true;
      setFeedback(wasNormalized ? `Normalized "${rawClean}" → "${canonical}".` : "");
    } else if (wasNormalized) {
      setFeedback(`Normalized "${rawClean}" → "${canonical}" (#${rank.toLocaleString()}).`, "info");
    } else if (rank <= 10) {
      setFeedback(`So close! "${canonical}" is #${rank}.`, "info");
    } else {
      setFeedback("");
    }

    persistStore();
    render();
  }

  function giveHint() {
    if (!currentGame) return;
    const state = getGameState(currentGame.word);
    if (state.solved || state.gaveUp) return;

    const guessedWords = new Set(state.guesses.map((g) => g.word));
    const bestRank =
      state.guesses.length > 0
        ? Math.min(...state.guesses.map((g) => g.rank))
        : 600;

    // Pick a hint roughly halfway between current best rank and #1 (minimum rank #2)
    let targetRank = Math.max(2, Math.floor(bestRank / 2));
    if (bestRank <= 2) {
      setFeedback("You're already at #2 — the secret word is right next to it!", "info");
      return;
    }

    // Find nearest unguessed, clean, non-giveaway hint around targetRank
    const targetWord = currentGame.word;
    const targetVocabIdx = currentRankOrder[0];
    const targetIsProper = properIndices.has(targetVocabIdx);

    function isGiveawayDerivative(candidateWord, rank) {
      if (rank > 60) return false;
      if (targetWord.length >= 4 && (candidateWord.startsWith(targetWord) || candidateWord.endsWith(targetWord))) {
        return true;
      }
      if (candidateWord.length >= 4 && (targetWord.startsWith(candidateWord) || targetWord.endsWith(candidateWord))) {
        return true;
      }
      return false;
    }

    let chosenIdx = -1;
    for (let offset = 0; offset < currentRankOrder.length; offset++) {
      for (const candidateRank of [targetRank - offset, targetRank + offset]) {
        if (candidateRank >= 2 && candidateRank <= currentRankOrder.length) {
          const vIdx = currentRankOrder[candidateRank - 1];
          const w = vocab[vIdx];
          if (
            !guessedWords.has(w) &&
            !hintBlocked.has(vIdx) &&
            (targetIsProper || !properIndices.has(vIdx)) &&
            !isGiveawayDerivative(w, candidateRank)
          ) {
            chosenIdx = candidateRank;
            break;
          }
        }
      }
      if (chosenIdx !== -1) break;
    }

    if (chosenIdx === -1) return;
    const hintWord = vocab[currentRankOrder[chosenIdx - 1]];
    state.guesses.push({ word: hintWord, rank: chosenIdx, isHint: true });
    state.hints += 1;
    setFeedback(`Hint revealed: "${hintWord}" (#${chosenIdx.toLocaleString()}).`, "info");
    persistStore();
    render();
  }

  function giveUp() {
    if (!currentGame) return;
    const state = getGameState(currentGame.word);
    if (state.solved || state.gaveUp) return;

    state.gaveUp = true;
    if (!state.guesses.some((g) => g.rank === 1)) {
      state.guesses.push({ word: currentGame.word, rank: 1, isHint: true });
    }
    setFeedback("");
    persistStore();
    render();
  }

  async function loadGame(gameWordOrId) {
    const gameMeta =
      manifest.games.find((g) => g.word === gameWordOrId || g.id === gameWordOrId) ||
      manifest.games[0];
    setFeedback("Loading puzzle...");
    const resp = await fetch(`data/rankings/${gameMeta.word}.json`);
    if (!resp.ok) {
      setFeedback("Failed to load puzzle data.", "error");
      return;
    }
    const data = await resp.json();

    // Refuse to load a ranking file whose vocabHash does not match manifest.json
    if (
      !data ||
      data.vocabHash !== manifest.vocabHash ||
      !Array.isArray(data.ranks) ||
      data.ranks.length !== vocab.length
    ) {
      setFeedback("Puzzle data is out of sync with the dictionary (hash mismatch).", "error");
      return;
    }

    currentGame = gameMeta;
    currentRankOrder = data.ranks;

    // Build fast O(1) lookup map: word -> 1-based rank
    rankMap = new Map();
    for (let i = 0; i < currentRankOrder.length; i++) {
      rankMap.set(vocab[currentRankOrder[i]], i + 1);
    }

    savedStore.activeWord = gameMeta.word;
    persistStore();
    setFeedback("");
    render();
    els.guessInput.value = "";
    const st = getGameState(gameMeta.word);
    if (!st.solved && !st.gaveUp) {
      els.guessInput.focus();
    }
  }

  function openModal(modalEl) {
    modalEl.classList.remove("hidden");
  }

  function closeModal(modalEl) {
    modalEl.classList.add("hidden");
  }

  function renderGamePicker() {
    els.gameGrid.replaceChildren();
    for (const g of manifest.games) {
      const st = savedStore.games[g.word];
      const tile = document.createElement("button");
      tile.className = "game-tile";
      tile.textContent = `#${g.id}`;
      if (currentGame && currentGame.word === g.word) tile.classList.add("active");
      if (st && st.solved) tile.classList.add("solved");
      tile.addEventListener("click", () => {
        closeModal(els.pickerModal);
        loadGame(g.word);
      });
      els.gameGrid.appendChild(tile);
    }
  }

  function pickNextGame() {
    const unplayed = manifest.games.filter((g) => {
      const st = savedStore.games[g.word];
      return g.word !== currentGame?.word && (!st || (!st.solved && !st.gaveUp));
    });
    const pool = unplayed.length > 0 ? unplayed : manifest.games.filter((g) => g.word !== currentGame?.word);
    const next = pool[Math.floor(Math.random() * pool.length)] || manifest.games[0];
    loadGame(next.word);
  }

  // Event wiring
  els.guessForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitGuess(els.guessInput.value);
    els.guessInput.value = "";
    els.guessInput.focus();
  });

  els.btnHint.addEventListener("click", giveHint);
  els.btnGiveUp.addEventListener("click", giveUp);
  els.btnNextGame.addEventListener("click", pickNextGame);

  els.btnNew.addEventListener("click", () => {
    renderGamePicker();
    openModal(els.pickerModal);
  });

  els.btnRandomGame.addEventListener("click", () => {
    closeModal(els.pickerModal);
    pickNextGame();
  });

  els.btnInfo.addEventListener("click", () => openModal(els.infoModal));

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    els.btnTheme.textContent = theme === "dark" ? "☀" : "☾";
    els.btnTheme.title = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (_) {}
  }

  applyTheme(localStorage.getItem(THEME_KEY) || "dark");
  els.btnTheme.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  document.querySelectorAll("[data-close]").forEach((el) => {
    el.addEventListener("click", () => {
      const target = document.getElementById(el.dataset.close);
      if (target) closeModal(target);
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeModal(els.pickerModal);
      closeModal(els.infoModal);
    }
  });

  // Bootstrap
  async function init() {
    try {
      const [manifestRes, vocabRes, swRes, aliasRes, hintRes] = await Promise.all([
        fetch("data/manifest.json"),
        fetch("data/vocab.json"),
        fetch("data/stopwords.json"),
        fetch("data/aliases.json"),
        fetch("data/hint_meta.json"),
      ]);
      manifest = await manifestRes.json();
      vocab = await vocabRes.json();
      stopwords = new Set(await swRes.json());
      aliases = await aliasRes.json();
      const hintMeta = await hintRes.json();
      hintBlocked = new Set(hintMeta.blocked || []);
      properIndices = new Set(hintMeta.proper || []);
      await loadGame(savedStore.activeWord || manifest.games[0].word);
    } catch (err) {
      console.error(err);
      setFeedback("Could not load game data. Make sure you're running via serve.py.", "error");
    }
  }

  init();
})();
