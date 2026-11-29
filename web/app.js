(() => {
  "use strict";

  const THEME_KEY = "warmword_theme";
  const PREFS_KEY = "warmword_prefs_v2";

  const metaApi = document.querySelector('meta[name="warmword-api"]');
  const API_BASE = metaApi ? metaApi.content.replace(/\/+$/, "") : "";

  const I18N = {
    en: {
      hint: "Hint",
      practiceBtn: "Practice",
      dailyBtn: "Daily",
      giveUp: "Give Up",
      signIn: "Sign In",
      guesses: "Guesses",
      hints: "Hints",
      best: "Best",
      placeholder: "Type a single word...",
      guessBtn: "Guess",
      latest: "Latest guess",
      allGuesses: "All guesses (closest first)",
      outOf: (n) => `out of ${n.toLocaleString()} words`,
      emptyMainPrefix: "Guess the secret word. Every valid word is ranked from ",
      emptyMainMid: " to ",
      emptySub: "Single words only · Common filler words don't count.",
      dailyPill: (n) => `Daily #${n}`,
      practicePill: (n) => `Practice #${n}`,
      hintBadge: "hint",
      closestTo: "Closest words to",
      leaderboard: "Leaderboard",
      nextPractice: "Practice Puzzle",
      winTitle: (w) => `You found "${w}"!`,
      winSub: (g, h) =>
        `Solved in ${g} guess${g === 1 ? "" : "es"}${h > 0 ? ` and ${h} hint${h === 1 ? "" : "s"}` : ""}.`,
      gaveUpTitle: (w) => `The word was "${w}"`,
      gaveUpSub: (g) => `You made ${g} guess${g === 1 ? "" : "es"} before revealing it.`,
      normalizedAlready: (raw, canon, r) =>
        `Normalized "${raw}" → "${canon}" (already guessed, #${r.toLocaleString()}).`,
      alreadyGuessed: (w, r) => `You already guessed "${w}" (#${r.toLocaleString()}).`,
      normalizedGuess: (raw, canon, r) => `Normalized "${raw}" → "${canon}" (#${r.toLocaleString()}).`,
      normalizedWin: (raw, canon) => `Normalized "${raw}" → "${canon}".`,
      soClose: (w, r) => `So close! "${w}" is #${r}.`,
      hintRevealed: (w, r) => `Hint revealed: "${w}" (#${r.toLocaleString()}).`,
      pickerTitle: "Choose a Mode",
      playDaily: "Play Today's Daily",
      randomPractice: "Random Practice",
      practiceGrid: "Practice Puzzles",
      lbTitle: "Leaderboard (English)",
      lbDailyTab: "Today's Daily",
      lbStreaksTab: "All-Time Solvers",
      lbEmpty: "No registered solves yet today — be the first!",
      lbEmptyAllTime: "No daily wins recorded yet.",
      lbPrompt: "Sign in so your daily solves appear on the leaderboard.",
      confirmGiveUp: "Give up today's daily? This can't be undone and won't count on the leaderboard.",
      dailyTileTitle: "Today's daily — play it in Daily mode",
      newDailyReady: "A new daily puzzle is ready!",
      dailyOnlyMoved: "That word is today's daily — switched to Daily mode.",
      errors: {
        RATE_LIMITED: "Too many requests — please slow down for a minute.",
        PUZZLE_FINISHED: "This puzzle is already finished.",
        USERNAME_TAKEN: "That username is already taken.",
        INVALID_CREDENTIALS: "Invalid username or password.",
        PASSWORD_TOO_LONG: "Password is too long (max 72 bytes).",
        CONFLICT: "That overlapped with another request — please try again.",
        UPSTREAM_UNAVAILABLE: "Game server is waking up — please retry in a few seconds.",
      },
      colRank: "#",
      colPlayer: "Player",
      colGuesses: "Guesses",
      colHints: "Hints",
      colTime: "Time",
      colWins: "Daily Wins",
      colAvg: "Avg Guesses",
      accountTitle: "Account",
      createAccount: "Create Account",
      username: "Username",
      emailOpt: "Email (optional)",
      password: "Password",
      authNote: "Guest progress in this browser is automatically claimed when you sign in or create an account.",
      claimedToast: (n) => (n > 0 ? `Welcome! Claimed ${n} solved/active puzzle(s) onto your account.` : "Signed in!"),
      signOut: "Sign Out",
      statsLangSub: "English Stats",
      stStreak: "Daily Streak",
      stBestStreak: "Best Streak",
      stDaily: "Daily Wins",
      stTotal: "Total Solved",
      stBestG: "Best Solve",
      stAvgG: "Avg Guesses",
      infoTitle: "How to Play",
      infoParagraphs: [
        "Guess the secret word. After each guess, you'll see its exact numerical rank showing how close it is in meaning to the secret word (#1).",
        "Play Today's Daily (one shared word per day with a live leaderboard) or switch to Practice mode anytime.",
      ],
      infoRulesTitle: "Rules",
      infoRules: [
        "Single English words only (cities like miami count; multi-word phrases like new york don't).",
        "Plurals, verb tenses, and variations automatically match their base word (children → child, glaciers → glacier).",
        "Common filler words (the, an, and, etc.) and non-words don't count.",
      ],
    },
    ka: {
      hint: "მინიშნება",
      practiceBtn: "ვარჯიში",
      dailyBtn: "დღის სიტყვა",
      giveUp: "დანებება",
      signIn: "შესვლა",
      guesses: "მცდელობა",
      hints: "მინიშნება",
      best: "საუკეთესო",
      placeholder: "შეიყვანე ერთი ქართული სიტყვა...",
      guessBtn: "ცდა",
      latest: "ბოლო სიტყვა",
      allGuesses: "ყველა მცდელობა (სიახლოვის მიხედვით)",
      outOf: (n) => `${n.toLocaleString()} სიტყვიდან`,
      emptyMainPrefix: "გამოიცანი საიდუმლო სიტყვა. ყველა სიტყვა დალაგებულია ",
      emptyMainMid: "-დან ",
      emptySub: "მხოლოდ ერთი სიტყვა · დამხმარე სიტყვები (და, რომ, ეს...) არ ითვლება.",
      dailyPill: (n) => `დღის #${n}`,
      practicePill: (n) => `ვარჯიში #${n}`,
      hintBadge: "მინიშნება",
      closestTo: "უახლოესი სიტყვები:",
      leaderboard: "ლიდერბორდი",
      nextPractice: "სავარჯიშო თამაში",
      winTitle: (w) => `გამოიცანი: „${w}“!`,
      winSub: (g, h) =>
        `${g} მცდელობა${h > 0 ? ` და ${h} მინიშნება` : ""}.`,
      gaveUpTitle: (w) => `საიდუმლო სიტყვა იყო „${w}“`,
      gaveUpSub: (g) => `გამჟღავნებამდე სცადე ${g} სიტყვა.`,
      normalizedAlready: (raw, canon, r) =>
        `ჩასწორდა „${raw}“ → „${canon}“ (უკვე ნაცადია, #${r.toLocaleString()}).`,
      alreadyGuessed: (w, r) => `„${w}“ უკვე სცადე (#${r.toLocaleString()}).`,
      normalizedGuess: (raw, canon, r) => `ჩასწორდა „${raw}“ → „${canon}“ (#${r.toLocaleString()}).`,
      normalizedWin: (raw, canon) => `ჩასწორდა „${raw}“ → „${canon}“.`,
      soClose: (w, r) => `ძალიან ახლოსაა! „${w}“ არის #${r}.`,
      hintRevealed: (w, r) => `მინიშნება: „${w}“ (#${r.toLocaleString()}).`,
      pickerTitle: "აირჩიე რეჟიმი",
      playDaily: "დღევანდელი სიტყვა",
      randomPractice: "შემთხვევითი ვარჯიში",
      practiceGrid: "სავარჯიშო სიტყვები",
      lbTitle: "ლიდერბორდი (ქართული)",
      lbDailyTab: "დღის შედეგები",
      lbStreaksTab: "ყველა დროის",
      lbEmpty: "დღეს ჯერ არავის გამოუცნია — იყავი პირველი!",
      lbEmptyAllTime: "დღის მოგებები ჯერ არ არის.",
      lbPrompt: "შედი ანგარიშზე, რომ შენი შედეგი ლიდერბორდზე გამოჩნდეს.",
      confirmGiveUp: "ნამდვილად ნებდები დღის სიტყვაზე? ამის გაუქმება შეუძლებელია და ლიდერბორდზე არ ჩაითვლება.",
      dailyTileTitle: "დღევანდელი სიტყვა — ითამაშე „დღის სიტყვის“ რეჟიმში",
      newDailyReady: "ახალი დღის სიტყვა მზადაა!",
      dailyOnlyMoved: "ეს სიტყვა დღევანდელი დღის სიტყვაა — გადაერთე „დღის სიტყვაზე“.",
      errors: {
        RATE_LIMITED: "ძალიან ბევრი მოთხოვნაა — გთხოვ, ერთი წუთით შეანელე.",
        PUZZLE_FINISHED: "ეს თავსატეხი უკვე დასრულებულია.",
        USERNAME_TAKEN: "ეს მომხმარებლის სახელი დაკავებულია.",
        INVALID_CREDENTIALS: "არასწორი მომხმარებლის სახელი ან პაროლი.",
        PASSWORD_TOO_LONG: "პაროლი ძალიან გრძელია (მაქს. 72 ბაიტი; ქართული ასო = 3 ბაიტი).",
        VALIDATION_ERROR: "შეამოწმე შეყვანილი მონაცემები (სახელი: 3–24 ლათინური ასო/ციფრი/_, პაროლი: მინ. 8 სიმბოლო).",
        CONFLICT: "მოთხოვნა სხვა მოთხოვნას დაემთხვა — სცადე თავიდან.",
        UPSTREAM_UNAVAILABLE: "სერვერი იღვიძებს — სცადე რამდენიმე წამში.",
        NOT_FOUND: "ვერ მოიძებნა.",
      },
      colRank: "#",
      colPlayer: "მოთამაშე",
      colGuesses: "მცდელობა",
      colHints: "მინიშნება",
      colTime: "დრო",
      colWins: "მოგება",
      colAvg: "საშ. მცდელობა",
      accountTitle: "ანგარიში",
      createAccount: "რეგისტრაცია",
      username: "მომხმარებლის სახელი",
      emailOpt: "ელ-ფოსტა (არასავალდებულო)",
      password: "პაროლი",
      authNote: "სტუმრის პროგრესი ავტომატურად მიებმება შენს ანგარიშს შესვლისას ან რეგისტრაციისას.",
      claimedToast: (n) => (n > 0 ? `მოგესალმებით! ანგარიშზე გადმოვიდა ${n} თამაში.` : "წარმატებით შეხვედი!"),
      signOut: "გასვლა",
      statsLangSub: "ქართული სტატისტიკა",
      stStreak: "დღიური სერია",
      stBestStreak: "საუკეთესო სერია",
      stDaily: "დღის მოგება",
      stTotal: "სულ გამოცნობილი",
      stBestG: "საუკეთესო შედეგი",
      stAvgG: "საშ. მცდელობა",
      infoTitle: "თამაშის წესები",
      infoParagraphs: [
        "გამოიცანი საიდუმლო სიტყვა (#1). ყოველი მცდელობის შემდეგ გაიგებ სიტყვის რიგით ნომერს აზრობრივი სიახლოვის მიხედვით — რაც უფრო პატარაა რიცხვი, მით უფრო ახლოს ხარ.",
        "შეგიძლია ითამაშო როგორც „დღის სიტყვა“ (საერთო ყოველდღიური თავსატეხი ლიდერბორდით), ისე სავარჯიშო რეჟიმი.",
      ],
      infoRulesTitle: "წესები",
      infoRules: [
        "მხოლოდ ერთი ქართული სიტყვა (ქალაქები, მაგ. თბილისი, დასაშვებია).",
        "ბრუნვები, მრავლობითი რიცხვი და თანდებულები (-ში, -ზე, -იდან, -ები...) ავტომატურად გადადის საწყის ფორმაზე (მაგ. ცეცხლში → ცეცხლი, ბავშვები → ბავშვი).",
        "დამხმარე სიტყვები (და, რომ, არის, ეს...) არ ითვლება.",
      ],
    },
  };

  // DOM references
  const els = {
    langSwitch: document.getElementById("lang-switch"),
    gamePill: document.getElementById("game-pill"),
    btnHint: document.getElementById("btn-hint"),
    btnMode: document.getElementById("btn-mode"),
    btnGiveUp: document.getElementById("btn-giveup"),
    btnLeaderboard: document.getElementById("btn-leaderboard"),
    btnAccount: document.getElementById("btn-account"),
    btnTheme: document.getElementById("btn-theme"),
    btnInfo: document.getElementById("btn-info"),
    lblGuesses: document.getElementById("lbl-guesses"),
    lblHints: document.getElementById("lbl-hints"),
    lblBest: document.getElementById("lbl-best"),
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
    lblClosestTo: document.getElementById("lbl-closest-to"),
    winWord: document.getElementById("win-word"),
    winTopWords: document.getElementById("win-top-words"),
    btnWinLeaderboard: document.getElementById("btn-win-leaderboard"),
    btnNextGame: document.getElementById("btn-next-game"),
    latestSection: document.getElementById("latest-section"),
    lblLatest: document.getElementById("lbl-latest"),
    latestCard: document.getElementById("latest-card"),
    historyHeader: document.getElementById("history-header"),
    lblAllGuesses: document.getElementById("lbl-all-guesses"),
    vocabNote: document.getElementById("vocab-note"),
    guessList: document.getElementById("guess-list"),
    emptyState: document.getElementById("empty-state"),
    emptyMain: document.getElementById("empty-main"),
    emptySub: document.getElementById("empty-sub"),
    pickerModal: document.getElementById("picker-modal"),
    pickerTitle: document.getElementById("picker-title"),
    btnGoDaily: document.getElementById("btn-go-daily"),
    btnRandomGame: document.getElementById("btn-random-game"),
    lblPracticeGrid: document.getElementById("lbl-practice-grid"),
    gameGrid: document.getElementById("game-grid"),
    lbModal: document.getElementById("leaderboard-modal"),
    lbTitle: document.getElementById("lb-title"),
    tabLbDaily: document.getElementById("tab-lb-daily"),
    tabLbStreaks: document.getElementById("tab-lb-streaks"),
    lbMeta: document.getElementById("lb-meta"),
    lbContent: document.getElementById("lb-content"),
    lbPrompt: document.getElementById("lb-signin-prompt"),
    lblLbPrompt: document.getElementById("lbl-lb-prompt"),
    btnLbSignin: document.getElementById("btn-lb-signin"),
    accountModal: document.getElementById("account-modal"),
    accountTitle: document.getElementById("account-title"),
    authGuestView: document.getElementById("auth-guest-view"),
    authUserView: document.getElementById("auth-user-view"),
    tabAuthLogin: document.getElementById("tab-auth-login"),
    tabAuthRegister: document.getElementById("tab-auth-register"),
    authForm: document.getElementById("auth-form"),
    lblUsername: document.getElementById("lbl-username"),
    authUsername: document.getElementById("auth-username"),
    fieldEmail: document.getElementById("field-email"),
    lblEmail: document.getElementById("lbl-email"),
    authEmail: document.getElementById("auth-email"),
    lblPassword: document.getElementById("lbl-password"),
    authPassword: document.getElementById("auth-password"),
    authError: document.getElementById("auth-error"),
    btnAuthSubmit: document.getElementById("btn-auth-submit"),
    lblAuthNote: document.getElementById("lbl-auth-note"),
    profileUsername: document.getElementById("profile-username"),
    profileLangLabel: document.getElementById("profile-lang-label"),
    btnLogout: document.getElementById("btn-logout"),
    stStreak: document.getElementById("st-streak"),
    stBestStreak: document.getElementById("st-best-streak"),
    stDailySolved: document.getElementById("st-daily-solved"),
    stTotalSolved: document.getElementById("st-total-solved"),
    stBestGuess: document.getElementById("st-best-guess"),
    stAvgGuess: document.getElementById("st-avg-guess"),
    lblStStreak: document.getElementById("lbl-st-streak"),
    lblStBestStreak: document.getElementById("lbl-st-best-streak"),
    lblStDaily: document.getElementById("lbl-st-daily"),
    lblStTotal: document.getElementById("lbl-st-total"),
    lblStBestG: document.getElementById("lbl-st-best-g"),
    lblStAvgG: document.getElementById("lbl-st-avg-g"),
    infoModal: document.getElementById("info-modal"),
    infoTitle: document.getElementById("info-title"),
    infoBody: document.getElementById("info-body"),
  };

  // Runtime state
  let prefs = loadPrefs();
  let currentLang = prefs.lang || "en";
  let currentMode = prefs.mode || "daily"; // "daily" | "practice"
  const practiceNumByLang = prefs.practiceNumByLang; // remembered per language
  let currentPracticeNum = practiceNumByLang[currentLang] || 1;
  let currentUser = null; // { id, username, email } | null
  let currentPuzzle = null; // PuzzleStateDto from server
  let practiceCatalog = []; // PracticeItemDto[]
  let authTab = "login"; // "login" | "register"
  let lbTab = "daily"; // "daily" | "streaks"
  let busy = false;

  function t() {
    return I18N[currentLang] || I18N.en;
  }

  function validPracticeNum(n) {
    return Number.isInteger(n) && n > 0 ? n : 1;
  }

  function loadPrefs() {
    try {
      const raw = localStorage.getItem(PREFS_KEY);
      if (raw) {
        const p = JSON.parse(raw);
        if (p && typeof p === "object") {
          const lang = p.lang === "ka" ? "ka" : "en";
          const byLang = { en: 1, ka: 1 };
          if (p.practiceNumByLang && typeof p.practiceNumByLang === "object") {
            byLang.en = validPracticeNum(p.practiceNumByLang.en);
            byLang.ka = validPracticeNum(p.practiceNumByLang.ka);
          } else {
            byLang[lang] = validPracticeNum(p.practiceNum); // pre-per-language prefs
          }
          return {
            lang,
            mode: p.mode === "practice" ? "practice" : "daily",
            practiceNumByLang: byLang,
          };
        }
      }
    } catch (_) {}
    return { lang: "en", mode: "daily", practiceNumByLang: { en: 1, ka: 1 } };
  }

  function savePrefs() {
    practiceNumByLang[currentLang] = currentPracticeNum;
    try {
      localStorage.setItem(
        PREFS_KEY,
        JSON.stringify({
          lang: currentLang,
          mode: currentMode,
          practiceNumByLang,
        })
      );
    } catch (_) {}
  }

  /** Localized text for an API error: Georgian players should not get English server text. */
  function errorText(err) {
    const map = t().errors || {};
    if (err && err.code && map[err.code]) return map[err.code];
    return (err && err.message) || "Request failed.";
  }

  async function apiFetch(path, options = {}) {
    const headers = Object.assign({ Accept: "application/json" }, options.headers || {});
    if (options.body && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const resp = await fetch(`${API_BASE}${path}`, {
      method: options.method || "GET",
      headers,
      body: options.body,
      credentials: "include",
    });
    let payload = null;
    const text = await resp.text();
    if (text) {
      try {
        payload = JSON.parse(text);
      } catch (_) {
        payload = null;
      }
    }
    if (!resp.ok) {
      const err = new Error((payload && payload.message) || `Request failed (${resp.status})`);
      err.status = resp.status;
      err.code = payload && payload.code;
      throw err;
    }
    return payload;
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

  function getBarWidth(rank, total) {
    if (rank === 1) return 100;
    const safeTotal = Math.max(2000, total || 18000);
    const ratio = Math.log(rank) / Math.log(safeTotal);
    const pct = Math.max(4, Math.min(97, (1 - ratio) * 100));
    return pct.toFixed(1);
  }

  function createGuessRow(item, totalWords, { isLatest = false } = {}) {
    const row = document.createElement("div");
    const tier = getTier(item.rank);
    row.className = `guess-row ${tier}${isLatest ? " is-latest" : ""}${item.rank === 1 ? " is-win" : ""}`;
    row.dataset.word = item.word;

    const bar = document.createElement("div");
    bar.className = "guess-bar";
    bar.style.width = `${getBarWidth(item.rank, totalWords)}%`;

    const wordWrap = document.createElement("div");
    wordWrap.className = "guess-word-wrap";

    const wordSpan = document.createElement("span");
    wordSpan.className = "guess-word";
    wordSpan.textContent = item.word;
    wordWrap.appendChild(wordSpan);

    if (item.isHint) {
      const badge = document.createElement("span");
      badge.className = "hint-badge";
      badge.textContent = t().hintBadge;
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

  function highlightExistingRow(word) {
    const safeWord = typeof CSS !== "undefined" && CSS.escape ? CSS.escape(word) : word;
    const row = els.guessList.querySelector(`.guess-row[data-word="${safeWord}"]`);
    if (!row) return;
    row.classList.remove("pulse");
    void row.offsetWidth;
    row.classList.add("pulse");
  }

  function renderEmptyInfoText(totalWords) {
    const tr = t();
    els.emptyMain.replaceChildren();
    els.emptyMain.appendChild(document.createTextNode(tr.emptyMainPrefix));
    const b1 = document.createElement("strong");
    b1.textContent = "#1";
    els.emptyMain.appendChild(b1);
    els.emptyMain.appendChild(document.createTextNode(tr.emptyMainMid));
    const b2 = document.createElement("strong");
    b2.textContent = `#${(totalWords || 18000).toLocaleString()}`;
    els.emptyMain.appendChild(b2);
    els.emptyMain.appendChild(document.createTextNode("."));
    els.emptySub.textContent = tr.emptySub;
  }

  function renderInfoModalContent() {
    const tr = t();
    els.infoTitle.textContent = tr.infoTitle;
    els.infoBody.replaceChildren();
    for (const pText of tr.infoParagraphs) {
      const p = document.createElement("p");
      p.textContent = pText;
      els.infoBody.appendChild(p);
    }
    const h3 = document.createElement("h3");
    h3.textContent = tr.infoRulesTitle;
    els.infoBody.appendChild(h3);
    const ul = document.createElement("ul");
    for (const rText of tr.infoRules) {
      const li = document.createElement("li");
      li.textContent = rText;
      ul.appendChild(li);
    }
    els.infoBody.appendChild(ul);
  }

  function applyStaticLabels() {
    const tr = t();
    document.documentElement.lang = currentLang;
    els.langSwitch.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lang === currentLang);
    });

    els.btnHint.textContent = tr.hint;
    els.btnMode.textContent = currentMode === "daily" ? tr.practiceBtn : tr.dailyBtn;
    els.btnGiveUp.textContent = tr.giveUp;
    els.btnAccount.textContent = currentUser ? `@${currentUser.username}` : tr.signIn;

    els.lblGuesses.textContent = tr.guesses;
    els.lblHints.textContent = tr.hints;
    els.lblBest.textContent = tr.best;
    els.guessInput.placeholder = tr.placeholder;
    els.btnSubmit.textContent = tr.guessBtn;
    els.lblClosestTo.textContent = tr.closestTo;
    els.btnWinLeaderboard.textContent = tr.leaderboard;
    els.btnNextGame.textContent = tr.nextPractice;
    els.lblLatest.textContent = tr.latest;
    els.lblAllGuesses.textContent = tr.allGuesses;

    els.pickerTitle.textContent = tr.pickerTitle;
    els.btnGoDaily.textContent = tr.playDaily;
    els.btnRandomGame.textContent = tr.randomPractice;
    els.lblPracticeGrid.textContent = tr.practiceGrid;

    els.lbTitle.textContent = tr.lbTitle;
    els.tabLbDaily.textContent = tr.lbDailyTab;
    els.tabLbStreaks.textContent = tr.lbStreaksTab;
    els.lblLbPrompt.textContent = tr.lbPrompt;
    els.btnLbSignin.textContent = tr.signIn;

    els.accountTitle.textContent = tr.accountTitle;
    els.tabAuthLogin.textContent = tr.signIn;
    els.tabAuthRegister.textContent = tr.createAccount;
    els.lblUsername.textContent = tr.username;
    els.lblEmail.textContent = tr.emailOpt;
    els.lblPassword.textContent = tr.password;
    els.btnAuthSubmit.textContent = authTab === "login" ? tr.signIn : tr.createAccount;
    els.lblAuthNote.textContent = tr.authNote;
    els.btnLogout.textContent = tr.signOut;
    els.profileLangLabel.textContent = tr.statsLangSub;
    els.lblStStreak.textContent = tr.stStreak;
    els.lblStBestStreak.textContent = tr.stBestStreak;
    els.lblStDaily.textContent = tr.stDaily;
    els.lblStTotal.textContent = tr.stTotal;
    els.lblStBestG.textContent = tr.stBestG;
    els.lblStAvgG.textContent = tr.stAvgG;

    renderInfoModalContent();
  }

  function render() {
    applyStaticLabels();
    if (!currentPuzzle) return;

    const tr = t();
    const p = currentPuzzle;
    const finished = p.status !== "IN_PROGRESS";

    els.gamePill.textContent =
      p.mode === "daily" ? tr.dailyPill(p.number) : tr.practicePill(p.number);

    renderEmptyInfoText(p.totalWords);
    els.vocabNote.textContent = tr.outOf(p.totalWords);

    els.statGuesses.textContent = p.guessesCount.toLocaleString();
    els.statHints.textContent = p.hintsUsed.toLocaleString();
    els.statBest.textContent = p.bestRank ? `#${p.bestRank.toLocaleString()}` : "—";

    els.guessInput.disabled = finished || busy;
    els.btnSubmit.disabled = finished || busy;
    els.btnHint.disabled = finished || busy;
    els.btnGiveUp.disabled = finished || busy;

    if (finished && p.secretWord) {
      els.winBanner.classList.remove("hidden");
      els.winBanner.classList.toggle("gave-up", p.status === "GAVE_UP");
      els.winWord.textContent = p.secretWord;
      els.btnWinLeaderboard.classList.toggle("hidden", p.mode !== "daily");

      if (p.status === "SOLVED") {
        els.winTitle.textContent = tr.winTitle(p.secretWord);
        els.winSubtitle.textContent = tr.winSub(p.guessesCount, p.hintsUsed);
      } else {
        els.winTitle.textContent = tr.gaveUpTitle(p.secretWord);
        els.winSubtitle.textContent = tr.gaveUpSub(p.guessesCount);
      }

      els.winTopWords.replaceChildren();
      for (const cw of p.topClosest || []) {
        const chip = document.createElement("span");
        chip.className = "chip";
        const wSpan = document.createElement("span");
        wSpan.textContent = cw.word;
        const rSpan = document.createElement("span");
        rSpan.className = "chip-rank";
        rSpan.textContent = `#${cw.rank}`;
        chip.appendChild(wSpan);
        chip.appendChild(rSpan);
        els.winTopWords.appendChild(chip);
      }
    } else {
      els.winBanner.classList.add("hidden");
    }

    const guesses = p.guesses || [];
    if (guesses.length > 0) {
      const latest = guesses[guesses.length - 1];
      els.latestSection.classList.remove("hidden");
      els.latestCard.replaceChildren(createGuessRow(latest, p.totalWords, { isLatest: true }));

      els.emptyState.classList.add("hidden");
      els.historyHeader.classList.remove("hidden");
      const sorted = [...guesses].sort((a, b) => a.rank - b.rank);
      els.guessList.replaceChildren(
        ...sorted.map((item) =>
          createGuessRow(item, p.totalWords, { isLatest: item.word === latest.word })
        )
      );
    } else {
      els.latestSection.classList.add("hidden");
      els.emptyState.classList.remove("hidden");
      els.historyHeader.classList.add("hidden");
      els.guessList.replaceChildren();
    }
  }

  async function loadActivePuzzle() {
    setFeedback("");
    try {
      if (currentMode === "daily") {
        currentPuzzle = await apiFetch(`/api/v1/puzzles/${currentLang}/daily`);
      } else {
        currentPuzzle = await apiFetch(
          `/api/v1/puzzles/${currentLang}/practice/${currentPracticeNum}`
        );
      }
      render();
      els.guessInput.value = "";
      if (currentPuzzle.status === "IN_PROGRESS") {
        els.guessInput.focus();
      }
    } catch (err) {
      if (err.code === "DAILY_ONLY" && currentMode === "practice") {
        await switchToDaily(t().dailyOnlyMoved);
        return;
      }
      setFeedback(errorText(err) || "Could not load puzzle.", "error");
    }
  }

  async function switchToDaily(message) {
    currentMode = "daily";
    savePrefs();
    await loadActivePuzzle();
    if (message) setFeedback(message, "info");
  }

  /**
   * Shared error handling for guess / hint / give-up. A tab left open past midnight gets
   * NOT_TODAYS_DAILY from the server; a practice tile that became today's daily gets
   * DAILY_ONLY. Both recover by loading the current daily instead of showing an error.
   */
  async function handleActionError(err) {
    if (err.code === "NOT_TODAYS_DAILY") {
      await switchToDaily(t().newDailyReady);
    } else if (err.code === "DAILY_ONLY") {
      await switchToDaily(t().dailyOnlyMoved);
    } else {
      setFeedback(errorText(err), "error");
    }
  }

  async function submitGuess(rawInput) {
    if (!currentPuzzle || busy || currentPuzzle.status !== "IN_PROGRESS") return;
    const cleaned = String(rawInput).trim();
    if (!cleaned) return;

    busy = true;
    try {
      const isDaily = currentPuzzle.mode === "daily";
      const res = await apiFetch(
        `/api/v1/puzzles/${currentPuzzle.puzzleId}/guess?daily=${isDaily}`,
        {
          method: "POST",
          body: JSON.stringify({ word: cleaned }),
        }
      );
      currentPuzzle = res.puzzle;
      const tr = t();

      if (res.alreadyGuessed) {
        setFeedback(
          res.normalizedFrom
            ? tr.normalizedAlready(res.normalizedFrom, res.word, res.rank)
            : tr.alreadyGuessed(res.word, res.rank),
          "info"
        );
        render();
        highlightExistingRow(res.word);
        return;
      }

      if (res.rank === 1) {
        setFeedback(
          res.normalizedFrom ? tr.normalizedWin(res.normalizedFrom, res.word) : "",
          "info"
        );
      } else if (res.normalizedFrom) {
        setFeedback(tr.normalizedGuess(res.normalizedFrom, res.word, res.rank), "info");
      } else if (res.rank <= 10) {
        setFeedback(tr.soClose(res.word, res.rank), "info");
      } else {
        setFeedback("");
      }
    } catch (err) {
      busy = false;
      await handleActionError(err);
    } finally {
      busy = false;
      render();
      if (currentPuzzle && currentPuzzle.status === "IN_PROGRESS") {
        els.guessInput.focus();
      }
    }
  }

  async function requestHint() {
    if (!currentPuzzle || busy || currentPuzzle.status !== "IN_PROGRESS") return;
    busy = true;
    try {
      const isDaily = currentPuzzle.mode === "daily";
      const res = await apiFetch(
        `/api/v1/puzzles/${currentPuzzle.puzzleId}/hint?daily=${isDaily}`,
        { method: "POST" }
      );
      currentPuzzle = res.puzzle;
      setFeedback(t().hintRevealed(res.word, res.rank), "info");
    } catch (err) {
      busy = false;
      await handleActionError(err);
    } finally {
      busy = false;
      render();
    }
  }

  async function giveUp() {
    if (!currentPuzzle || busy || currentPuzzle.status !== "IN_PROGRESS") return;
    // The daily is one attempt per day, so a mis-click on "Give Up" should not end it
    if (currentPuzzle.mode === "daily" && !window.confirm(t().confirmGiveUp)) return;
    busy = true;
    try {
      const isDaily = currentPuzzle.mode === "daily";
      currentPuzzle = await apiFetch(
        `/api/v1/puzzles/${currentPuzzle.puzzleId}/give-up?daily=${isDaily}`,
        { method: "POST" }
      );
      setFeedback("");
    } catch (err) {
      busy = false;
      await handleActionError(err);
    } finally {
      busy = false;
      render();
    }
  }

  // Modals
  function openModal(el) {
    el.classList.remove("hidden");
  }

  function closeModal(el) {
    el.classList.add("hidden");
  }

  async function openModePicker() {
    els.gameGrid.replaceChildren();
    openModal(els.pickerModal);
    try {
      const data = await apiFetch(`/api/v1/puzzles/${currentLang}/practice`);
      practiceCatalog = data.puzzles || [];
      els.gameGrid.replaceChildren();
      for (const item of practiceCatalog) {
        const tile = document.createElement("button");
        tile.type = "button";
        tile.className = "game-tile";
        tile.textContent = `#${item.number}`;
        if (currentMode === "practice" && currentPracticeNum === item.number) {
          tile.classList.add("active");
        }
        if (item.status === "SOLVED") {
          tile.classList.add("solved");
        }
        if (item.isTodaysDaily) {
          // Locked server-side too: practice must not reveal today's daily answer
          tile.classList.add("is-daily");
          tile.title = t().dailyTileTitle;
          tile.addEventListener("click", () => {
            closeModal(els.pickerModal);
            switchToDaily();
          });
          els.gameGrid.appendChild(tile);
          continue;
        }
        tile.addEventListener("click", () => {
          closeModal(els.pickerModal);
          currentMode = "practice";
          currentPracticeNum = item.number;
          savePrefs();
          loadActivePuzzle();
        });
        els.gameGrid.appendChild(tile);
      }
    } catch (err) {
      setFeedback(errorText(err), "error");
    }
  }

  async function switchToRandomPractice() {
    try {
      const data = await apiFetch(`/api/v1/puzzles/${currentLang}/practice`);
      practiceCatalog = data.puzzles || [];
      const playable = practiceCatalog.filter((p) => !p.isTodaysDaily);
      const unplayed = playable.filter((p) => !p.status && p.number !== currentPracticeNum);
      const pool = unplayed.length > 0 ? unplayed : playable;
      if (pool.length > 0) {
        const chosen = pool[Math.floor(Math.random() * pool.length)];
        currentMode = "practice";
        currentPracticeNum = chosen.number;
        savePrefs();
        await loadActivePuzzle();
      }
    } catch (err) {
      setFeedback(errorText(err), "error");
    }
  }

  function formatDuration(ms) {
    const totalSec = Math.max(1, Math.round((ms || 0) / 1000));
    const m = Math.floor(totalSec / 60);
    const s = totalSec % 60;
    return m > 0 ? `${m}m ${s}s` : `${s}s`;
  }

  async function renderLeaderboard() {
    const tr = t();
    els.tabLbDaily.classList.toggle("active", lbTab === "daily");
    els.tabLbStreaks.classList.toggle("active", lbTab === "streaks");
    els.lbPrompt.classList.toggle("hidden", Boolean(currentUser));
    els.lbContent.replaceChildren();
    els.lbMeta.textContent = "";

    try {
      if (lbTab === "daily") {
        const data = await apiFetch(`/api/v1/leaderboards/${currentLang}/daily`);
        els.lbMeta.textContent = `${tr.dailyPill(data.dayNumber)} · ${data.puzzleDate}`;
        if (!data.entries || data.entries.length === 0) {
          const empty = document.createElement("div");
          empty.className = "lb-empty";
          empty.textContent = tr.lbEmpty;
          els.lbContent.appendChild(empty);
          return;
        }
        const table = document.createElement("table");
        table.className = "lb-table";
        const thead = document.createElement("thead");
        const hr = document.createElement("tr");
        for (const col of [tr.colRank, tr.colPlayer, tr.colGuesses, tr.colHints, tr.colTime]) {
          const th = document.createElement("th");
          th.textContent = col;
          hr.appendChild(th);
        }
        thead.appendChild(hr);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        for (const row of data.entries) {
          const rEl = document.createElement("tr");
          if (row.isCurrentUser) rEl.classList.add("is-me");
          for (const val of [
            `#${row.position}`,
            row.username,
            String(row.guessesCount),
            String(row.hintsUsed),
            formatDuration(row.durationMs),
          ]) {
            const td = document.createElement("td");
            td.textContent = val;
            rEl.appendChild(td);
          }
          tbody.appendChild(rEl);
        }
        table.appendChild(tbody);
        els.lbContent.appendChild(table);
      } else {
        const entries = await apiFetch(`/api/v1/leaderboards/${currentLang}/streaks`);
        if (!entries || entries.length === 0) {
          const empty = document.createElement("div");
          empty.className = "lb-empty";
          empty.textContent = tr.lbEmptyAllTime;
          els.lbContent.appendChild(empty);
          return;
        }
        const table = document.createElement("table");
        table.className = "lb-table";
        const thead = document.createElement("thead");
        const hr = document.createElement("tr");
        for (const col of [tr.colRank, tr.colPlayer, tr.colWins, tr.colAvg]) {
          const th = document.createElement("th");
          th.textContent = col;
          hr.appendChild(th);
        }
        thead.appendChild(hr);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        for (const row of entries) {
          const rEl = document.createElement("tr");
          if (row.isCurrentUser) rEl.classList.add("is-me");
          for (const val of [
            `#${row.position}`,
            row.username,
            String(row.totalDailySolved),
            String(row.avgGuesses),
          ]) {
            const td = document.createElement("td");
            td.textContent = val;
            rEl.appendChild(td);
          }
          tbody.appendChild(rEl);
        }
        table.appendChild(tbody);
        els.lbContent.appendChild(table);
      }
    } catch (err) {
      const empty = document.createElement("div");
      empty.className = "lb-empty";
      empty.textContent = errorText(err);
      els.lbContent.appendChild(empty);
    }
  }

  async function openAccountModal() {
    els.authError.textContent = "";
    if (currentUser) {
      els.authGuestView.classList.add("hidden");
      els.authUserView.classList.remove("hidden");
      els.profileUsername.textContent = `@${currentUser.username}`;
      openModal(els.accountModal);
      try {
        const stats = await apiFetch(`/api/v1/users/me/stats?lang=${currentLang}`);
        els.stStreak.textContent = String(stats.currentStreak);
        els.stBestStreak.textContent = String(stats.bestStreak);
        els.stDailySolved.textContent = String(stats.dailySolved);
        els.stTotalSolved.textContent = String(stats.totalSolved);
        els.stBestGuess.textContent = stats.bestGuessCount != null ? String(stats.bestGuessCount) : "—";
        els.stAvgGuess.textContent = stats.avgGuesses != null ? String(stats.avgGuesses) : "—";
      } catch (_) {}
    } else {
      els.authUserView.classList.add("hidden");
      els.authGuestView.classList.remove("hidden");
      syncAuthTabs();
      openModal(els.accountModal);
      els.authUsername.focus();
    }
  }

  function syncAuthTabs() {
    const tr = t();
    els.tabAuthLogin.classList.toggle("active", authTab === "login");
    els.tabAuthRegister.classList.toggle("active", authTab === "register");
    els.fieldEmail.classList.toggle("hidden", authTab !== "register");
    els.authPassword.autocomplete = authTab === "login" ? "current-password" : "new-password";
    els.btnAuthSubmit.textContent = authTab === "login" ? tr.signIn : tr.createAccount;
    els.authError.textContent = "";
  }

  // Event listeners
  els.guessForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = els.guessInput.value;
    els.guessInput.value = "";
    submitGuess(val);
  });

  els.btnHint.addEventListener("click", requestHint);
  els.btnGiveUp.addEventListener("click", giveUp);

  els.langSwitch.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextLang = btn.dataset.lang;
      if (nextLang && nextLang !== currentLang) {
        practiceNumByLang[currentLang] = currentPracticeNum;
        currentLang = nextLang;
        currentPracticeNum = practiceNumByLang[nextLang] || 1;
        savePrefs();
        applyStaticLabels();
        loadActivePuzzle();
      }
    });
  });

  els.gamePill.addEventListener("click", openModePicker);

  els.btnMode.addEventListener("click", () => {
    if (currentMode === "daily") {
      openModePicker();
    } else {
      currentMode = "daily";
      savePrefs();
      loadActivePuzzle();
    }
  });

  els.btnGoDaily.addEventListener("click", () => {
    closeModal(els.pickerModal);
    currentMode = "daily";
    savePrefs();
    loadActivePuzzle();
  });

  els.btnRandomGame.addEventListener("click", () => {
    closeModal(els.pickerModal);
    switchToRandomPractice();
  });

  els.btnNextGame.addEventListener("click", switchToRandomPractice);

  els.btnLeaderboard.addEventListener("click", () => {
    openModal(els.lbModal);
    renderLeaderboard();
  });

  els.btnWinLeaderboard.addEventListener("click", () => {
    openModal(els.lbModal);
    renderLeaderboard();
  });

  els.tabLbDaily.addEventListener("click", () => {
    lbTab = "daily";
    renderLeaderboard();
  });

  els.tabLbStreaks.addEventListener("click", () => {
    lbTab = "streaks";
    renderLeaderboard();
  });

  els.btnLbSignin.addEventListener("click", () => {
    closeModal(els.lbModal);
    openAccountModal();
  });

  els.btnAccount.addEventListener("click", openAccountModal);

  els.tabAuthLogin.addEventListener("click", () => {
    authTab = "login";
    syncAuthTabs();
  });

  els.tabAuthRegister.addEventListener("click", () => {
    authTab = "register";
    syncAuthTabs();
  });

  els.authForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    els.authError.textContent = "";
    const username = els.authUsername.value.trim();
    const password = els.authPassword.value;
    const email = els.authEmail.value.trim();
    const endpoint = authTab === "login" ? "/api/v1/auth/login" : "/api/v1/auth/register";
    const payload =
      authTab === "login"
        ? { username, password }
        : { username, email: email || null, password };

    try {
      const res = await apiFetch(endpoint, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      currentUser = res.user;
      els.authPassword.value = "";
      closeModal(els.accountModal);
      setFeedback(t().claimedToast(res.claimedAttempts || 0), "info");
      await loadActivePuzzle();
    } catch (err) {
      els.authError.textContent = errorText(err);
    }
  });

  els.btnLogout.addEventListener("click", async () => {
    try {
      await apiFetch("/api/v1/auth/logout", { method: "POST" });
    } catch (_) {}
    currentUser = null;
    closeModal(els.accountModal);
    await loadActivePuzzle();
  });

  els.btnInfo.addEventListener("click", () => {
    renderInfoModalContent();
    openModal(els.infoModal);
  });

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    els.btnTheme.textContent = theme === "dark" ? "☀" : "☾";
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (_) {}
  }

  // Guarded: with storage blocked (privacy mode, some embedded browsers) an unguarded
  // localStorage read threw here and stopped init() from ever running — a blank game.
  let savedTheme = null;
  try {
    savedTheme = localStorage.getItem(THEME_KEY);
  } catch (_) {}
  applyTheme(savedTheme === "light" ? "light" : "dark");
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
      closeModal(els.lbModal);
      closeModal(els.accountModal);
      closeModal(els.infoModal);
    }
  });

  // Bootstrap (with automatic cold-start wake-up retries for free-tier container sleep)
  async function init() {
    applyStaticLabels();
    const wakeMsg =
      currentLang === "ka"
        ? "სერვერი იღვიძებს — გთხოვთ დაიცადოთ ~20 წამი..."
        : "Waking up game server — takes ~20s after idle…";
    const wakeTimer = setTimeout(() => {
      setFeedback(wakeMsg, "info");
    }, 2200);

    let lastErr = null;
    for (let attempt = 0; attempt < 6; attempt++) {
      try {
        const meRes = await apiFetch("/api/v1/auth/me");
        clearTimeout(wakeTimer);
        if (meRes && meRes.authenticated) {
          currentUser = meRes.user;
        }
        setFeedback("", "");
        await loadActivePuzzle();
        return;
      } catch (err) {
        lastErr = err;
        const transient = !err.status || err.status === 502 || err.status === 503 || err.status === 504;
        if (!transient || attempt === 5) break;
        setFeedback(wakeMsg, "info");
        await new Promise((r) => setTimeout(r, 4500));
      }
    }
    clearTimeout(wakeTimer);
    console.error(lastErr);
    setFeedback(
      currentLang === "ka"
        ? "სერვერთან დაკავშირება ვერ მოხერხდა — სცადეთ გვერდის განახლება."
        : "Game server unavailable — please refresh in a moment.",
      "error"
    );
  }

  init();
})();
