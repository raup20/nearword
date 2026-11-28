package dev.warmword.api.game

import dev.warmword.api.auth.CallerIdentity
import dev.warmword.api.config.ApiException
import dev.warmword.api.config.WarmwordProperties
import dev.warmword.api.ranking.LanguagePack
import dev.warmword.api.ranking.RankingStore
import org.slf4j.LoggerFactory
import org.springframework.boot.context.event.ApplicationReadyEvent
import org.springframework.context.event.EventListener
import org.springframework.http.HttpStatus
import org.springframework.jdbc.core.simple.JdbcClient
import org.springframework.stereotype.Service
import org.springframework.transaction.annotation.Transactional
import java.sql.Date
import java.sql.Timestamp
import java.time.Duration
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.temporal.ChronoUnit
import java.util.Random
import java.util.UUID

data class DbPuzzle(
    val id: Long,
    val lang: String,
    val practiceNumber: Int,
    val secretWord: String,
    val vocabHash: String,
)

private data class DbAttempt(
    val id: UUID,
    val guessesCount: Int,
    val hintsUsed: Int,
    val bestRank: Int?,
    val status: String,
    val startedAt: Instant,
    val completedAt: Instant?,
    val durationMs: Long?,
)

@Service
class PuzzleService(
    private val jdbc: JdbcClient,
    private val rankingStore: RankingStore,
    private val props: WarmwordProperties,
) {
    private val log = LoggerFactory.getLogger(javaClass)
    private val berlinZone = ZoneId.of("Europe/Berlin")

    @EventListener(ApplicationReadyEvent::class)
    @Transactional
    fun syncLanguagePacks() {
        for (lang in rankingStore.availableLanguages()) {
            val pack = rankingStore.getPack(lang)
            val existingByWord = jdbc.sql(
                "SELECT id, lang, practice_number, secret_word, vocab_hash FROM puzzles WHERE lang = :lang"
            )
                .param("lang", lang)
                .query { rs, _ ->
                    DbPuzzle(
                        id = rs.getLong("id"),
                        lang = rs.getString("lang"),
                        practiceNumber = rs.getInt("practice_number"),
                        secretWord = rs.getString("secret_word"),
                        vocabHash = rs.getString("vocab_hash"),
                    )
                }
                .list()
                .associateBy { it.secretWord }

            var inserted = 0
            var updated = 0
            for (g in pack.manifest.games) {
                val existing = existingByWord[g.word]
                if (existing == null) {
                    jdbc.sql(
                        """
                        INSERT INTO puzzles (lang, practice_number, secret_word, vocab_hash)
                        VALUES (:lang, :num, :word, :hash)
                        """.trimIndent()
                    )
                        .param("lang", lang)
                        .param("num", g.id)
                        .param("word", g.word)
                        .param("hash", pack.manifest.vocabHash)
                        .update()
                    inserted++
                } else if (existing.practiceNumber != g.id || existing.vocabHash != pack.manifest.vocabHash) {
                    jdbc.sql(
                        """
                        UPDATE puzzles
                        SET practice_number = :num, vocab_hash = :hash
                        WHERE id = :id
                        """.trimIndent()
                    )
                        .param("num", g.id)
                        .param("hash", pack.manifest.vocabHash)
                        .param("id", existing.id)
                        .update()
                    updated++
                }
            }
            log.info(
                "Synchronized {} puzzles in DB for language '{}' (inserted={}, updated={})",
                pack.manifest.games.size, lang, inserted, updated
            )
        }
    }

    fun listLanguages(): LanguagesResponse {
        val labels = mapOf(
            "en" to "English",
            "ka" to "ქართული",
            "de" to "Deutsch",
        )
        val items = rankingStore.availableLanguages().map { code ->
            val pack = rankingStore.getPack(code)
            LanguageInfoDto(
                code = code,
                label = labels[code] ?: code.uppercase(),
                totalWords = pack.totalWords,
                totalPracticePuzzles = pack.manifest.games.size,
            )
        }
        return LanguagesResponse(items)
    }

    fun currentBerlinDate(): LocalDate = LocalDate.now(berlinZone)

    @Transactional
    fun getOrAssignDailyPuzzle(lang: String, date: LocalDate = currentBerlinDate()): Pair<Int, DbPuzzle> {
        val cleanLang = lang.lowercase()
        if (!rankingStore.hasPack(cleanLang)) {
            throw ApiException(HttpStatus.NOT_FOUND, "UNSUPPORTED_LANG", "Unsupported language: $cleanLang")
        }

        val existing = jdbc.sql(
            """
            SELECT ds.day_number, p.id, p.lang, p.practice_number, p.secret_word, p.vocab_hash
            FROM daily_schedule ds
            JOIN puzzles p ON p.id = ds.puzzle_id
            WHERE ds.lang = :lang AND ds.puzzle_date = :dt
            """.trimIndent()
        )
            .param("lang", cleanLang)
            .param("dt", Date.valueOf(date))
            .query { rs, _ ->
                rs.getInt("day_number") to DbPuzzle(
                    id = rs.getLong("id"),
                    lang = rs.getString("lang"),
                    practiceNumber = rs.getInt("practice_number"),
                    secretWord = rs.getString("secret_word"),
                    vocabHash = rs.getString("vocab_hash"),
                )
            }
            .optional()
            .orElse(null)

        if (existing != null) return existing

        val allPuzzles = jdbc.sql(
            """
            SELECT id, lang, practice_number, secret_word, vocab_hash
            FROM puzzles WHERE lang = :lang ORDER BY practice_number ASC
            """.trimIndent()
        )
            .param("lang", cleanLang)
            .query { rs, _ ->
                DbPuzzle(
                    id = rs.getLong("id"),
                    lang = rs.getString("lang"),
                    practiceNumber = rs.getInt("practice_number"),
                    secretWord = rs.getString("secret_word"),
                    vocabHash = rs.getString("vocab_hash"),
                )
            }
            .list()

        if (allPuzzles.isEmpty()) {
            throw ApiException(HttpStatus.NOT_FOUND, "NO_PUZZLES", "No puzzles configured for $cleanLang")
        }

        val dayNumber = maxOf(1, ChronoUnit.DAYS.between(props.epochDate, date).toInt() + 1)
        // Deterministic seeded shuffle offset so Daily #1 != Practice #1
        val shuffled = ArrayList(allPuzzles)
        shuffled.shuffle(Random(cleanLang.hashCode().toLong() xor 0x5741524D2026L))
        val chosen = shuffled[(dayNumber - 1).mod(shuffled.size)]

        jdbc.sql(
            """
            INSERT INTO daily_schedule (lang, puzzle_date, day_number, puzzle_id)
            VALUES (:lang, :dt, :dayNum, :pid)
            """.trimIndent()
        )
            .param("lang", cleanLang)
            .param("dt", Date.valueOf(date))
            .param("dayNum", dayNumber)
            .param("pid", chosen.id)
            .update()

        return dayNumber to chosen
    }

    @Transactional
    fun getDailyState(lang: String, caller: CallerIdentity): PuzzleStateDto {
        val today = currentBerlinDate()
        val (dayNum, puzzle) = getOrAssignDailyPuzzle(lang, today)
        val pack = rankingStore.getPack(puzzle.lang)
        val attempt = findAttempt(puzzle.id, isDaily = true, caller = caller)
        return buildPuzzleStateDto(
            puzzle = puzzle,
            pack = pack,
            isDaily = true,
            displayNumber = dayNum,
            puzzleDate = today,
            attempt = attempt,
        )
    }

    fun listPracticePuzzles(lang: String, caller: CallerIdentity): PracticeListResponse {
        val cleanLang = lang.lowercase()
        val pack = rankingStore.getPack(cleanLang)
        val puzzles = jdbc.sql(
            "SELECT id, practice_number FROM puzzles WHERE lang = :lang ORDER BY practice_number ASC"
        )
            .param("lang", cleanLang)
            .query { rs, _ -> rs.getLong("id") to rs.getInt("practice_number") }
            .list()

        val attemptMap = loadCallerPracticeAttemptSummary(cleanLang, caller)
        val items = puzzles.map { (pid, num) ->
            val summary = attemptMap[pid]
            PracticeItemDto(
                puzzleId = pid,
                number = num,
                status = summary?.first,
                guessesCount = summary?.second,
            )
        }
        return PracticeListResponse(lang = cleanLang, totalWords = pack.totalWords, puzzles = items)
    }

    fun getPracticeState(lang: String, practiceNumber: Int, caller: CallerIdentity): PuzzleStateDto {
        val cleanLang = lang.lowercase()
        val pack = rankingStore.getPack(cleanLang)
        val puzzle = jdbc.sql(
            """
            SELECT id, lang, practice_number, secret_word, vocab_hash
            FROM puzzles WHERE lang = :lang AND practice_number = :num
            """.trimIndent()
        )
            .param("lang", cleanLang)
            .param("num", practiceNumber)
            .query { rs, _ ->
                DbPuzzle(
                    id = rs.getLong("id"),
                    lang = rs.getString("lang"),
                    practiceNumber = rs.getInt("practice_number"),
                    secretWord = rs.getString("secret_word"),
                    vocabHash = rs.getString("vocab_hash"),
                )
            }
            .optional()
            .orElseThrow { NoSuchElementException("Practice puzzle #$practiceNumber not found for $cleanLang") }

        val attempt = findAttempt(puzzle.id, isDaily = false, caller = caller)
        return buildPuzzleStateDto(
            puzzle = puzzle,
            pack = pack,
            isDaily = false,
            displayNumber = puzzle.practiceNumber,
            puzzleDate = null,
            attempt = attempt,
        )
    }

    @Transactional
    fun submitGuess(
        puzzleId: Long,
        isDaily: Boolean,
        rawWord: String,
        caller: CallerIdentity,
    ): GuessActionResponse {
        val (puzzle, displayNumber, puzzleDate) = resolvePuzzleContext(puzzleId, isDaily)
        val pack = rankingStore.getPack(puzzle.lang)

        var attempt = findAttempt(puzzle.id, isDaily, caller)
        if (attempt != null && attempt.status != "IN_PROGRESS") {
            throw ApiException(HttpStatus.CONFLICT, "PUZZLE_FINISHED", "This puzzle is already finished.")
        }

        val resolution = when (val res = pack.resolveGuess(rawWord, puzzle.secretWord)) {
            is LanguagePack.GuessResolution.Invalid ->
                throw ApiException(HttpStatus.UNPROCESSABLE_CONTENT, res.code, res.message)
            is LanguagePack.GuessResolution.Valid -> res
        }

        val now = Instant.now()
        if (attempt == null) {
            attempt = createAttempt(puzzle.id, isDaily, puzzleDate, caller, now)
        }

        val existingGuesses = loadGuesses(attempt.id)
        val duplicate = existingGuesses.firstOrNull { it.word == resolution.canonicalWord }
        if (duplicate != null) {
            val state = buildPuzzleStateDto(puzzle, pack, isDaily, displayNumber, puzzleDate, attempt, existingGuesses)
            return GuessActionResponse(
                word = duplicate.word,
                normalizedFrom = resolution.normalizedFrom,
                rank = duplicate.rank,
                alreadyGuessed = true,
                puzzle = state,
            )
        }

        val nextOrder = existingGuesses.size + 1
        jdbc.sql(
            """
            INSERT INTO attempt_guesses (attempt_id, guess_order, word, rank, is_hint, guessed_at)
            VALUES (:aid, :ord, :word, :rank, FALSE, :now)
            """.trimIndent()
        )
            .param("aid", attempt.id)
            .param("ord", nextOrder)
            .param("word", resolution.canonicalWord)
            .param("rank", resolution.rank)
            .param("now", Timestamp.from(now))
            .update()

        val newGuessesCount = attempt.guessesCount + 1
        val newBest = attempt.bestRank?.let { minOf(it, resolution.rank) } ?: resolution.rank
        val solved = resolution.rank == 1
        val newStatus = if (solved) "SOLVED" else "IN_PROGRESS"
        val completedAt = if (solved) now else null
        val durationMs = if (solved) maxOf(0L, Duration.between(attempt.startedAt, now).toMillis()) else null

        jdbc.sql(
            """
            UPDATE game_attempts
            SET guesses_count = :gc,
                best_rank = :br,
                status = :st,
                completed_at = :cat,
                duration_ms = :dur
            WHERE id = :id
            """.trimIndent()
        )
            .param("gc", newGuessesCount)
            .param("br", newBest)
            .param("st", newStatus)
            .param("cat", completedAt?.let { Timestamp.from(it) })
            .param("dur", durationMs)
            .param("id", attempt.id)
            .update()

        val updatedAttempt = attempt.copy(
            guessesCount = newGuessesCount,
            bestRank = newBest,
            status = newStatus,
            completedAt = completedAt,
            durationMs = durationMs,
        )
        val updatedGuesses = existingGuesses + GuessEntryDto(resolution.canonicalWord, resolution.rank, isHint = false)
        val state = buildPuzzleStateDto(puzzle, pack, isDaily, displayNumber, puzzleDate, updatedAttempt, updatedGuesses)

        return GuessActionResponse(
            word = resolution.canonicalWord,
            normalizedFrom = resolution.normalizedFrom,
            rank = resolution.rank,
            alreadyGuessed = false,
            puzzle = state,
        )
    }

    @Transactional
    fun requestHint(puzzleId: Long, isDaily: Boolean, caller: CallerIdentity): GuessActionResponse {
        val (puzzle, displayNumber, puzzleDate) = resolvePuzzleContext(puzzleId, isDaily)
        val pack = rankingStore.getPack(puzzle.lang)

        val now = Instant.now()
        var attempt = findAttempt(puzzle.id, isDaily, caller)
        if (attempt != null && attempt.status != "IN_PROGRESS") {
            throw ApiException(HttpStatus.CONFLICT, "PUZZLE_FINISHED", "This puzzle is already finished.")
        }
        if (attempt == null) {
            attempt = createAttempt(puzzle.id, isDaily, puzzleDate, caller, now)
        }

        val existingGuesses = loadGuesses(attempt.id)
        val alreadySet = existingGuesses.map { it.word }.toSet()
        val chosen = pack.selectHint(puzzle.secretWord, alreadySet, attempt.bestRank)
            ?: throw ApiException(
                HttpStatus.UNPROCESSABLE_CONTENT,
                "NO_HINT_AVAILABLE",
                if (puzzle.lang == "ka") "უკვე #2-ზე ხარ — საიდუმლო სიტყვა ძალიან ახლოსაა!"
                else "You're already at #2 — the secret word is right next to it!"
            )

        val (hintWord, hintRank) = chosen
        jdbc.sql(
            """
            INSERT INTO attempt_guesses (attempt_id, guess_order, word, rank, is_hint, guessed_at)
            VALUES (:aid, :ord, :word, :rank, TRUE, :now)
            """.trimIndent()
        )
            .param("aid", attempt.id)
            .param("ord", existingGuesses.size + 1)
            .param("word", hintWord)
            .param("rank", hintRank)
            .param("now", Timestamp.from(now))
            .update()

        val newHints = attempt.hintsUsed + 1
        val newBest = attempt.bestRank?.let { minOf(it, hintRank) } ?: hintRank

        jdbc.sql(
            """
            UPDATE game_attempts
            SET hints_used = :hu, best_rank = :br
            WHERE id = :id
            """.trimIndent()
        )
            .param("hu", newHints)
            .param("br", newBest)
            .param("id", attempt.id)
            .update()

        val updatedAttempt = attempt.copy(hintsUsed = newHints, bestRank = newBest)
        val updatedGuesses = existingGuesses + GuessEntryDto(hintWord, hintRank, isHint = true)
        val state = buildPuzzleStateDto(puzzle, pack, isDaily, displayNumber, puzzleDate, updatedAttempt, updatedGuesses)

        return GuessActionResponse(
            word = hintWord,
            normalizedFrom = null,
            rank = hintRank,
            alreadyGuessed = false,
            puzzle = state,
        )
    }

    @Transactional
    fun giveUp(puzzleId: Long, isDaily: Boolean, caller: CallerIdentity): PuzzleStateDto {
        val (puzzle, displayNumber, puzzleDate) = resolvePuzzleContext(puzzleId, isDaily)
        val pack = rankingStore.getPack(puzzle.lang)
        val now = Instant.now()

        var attempt = findAttempt(puzzle.id, isDaily, caller)
        if (attempt != null && attempt.status != "IN_PROGRESS") {
            return buildPuzzleStateDto(puzzle, pack, isDaily, displayNumber, puzzleDate, attempt)
        }
        if (attempt == null) {
            attempt = createAttempt(puzzle.id, isDaily, puzzleDate, caller, now)
        }

        val existingGuesses = loadGuesses(attempt.id).toMutableList()
        if (existingGuesses.none { it.rank == 1 }) {
            jdbc.sql(
                """
                INSERT INTO attempt_guesses (attempt_id, guess_order, word, rank, is_hint, guessed_at)
                VALUES (:aid, :ord, :word, 1, TRUE, :now)
                """.trimIndent()
            )
                .param("aid", attempt.id)
                .param("ord", existingGuesses.size + 1)
                .param("word", puzzle.secretWord)
                .param("now", Timestamp.from(now))
                .update()
            existingGuesses.add(GuessEntryDto(puzzle.secretWord, 1, isHint = true))
        }

        jdbc.sql(
            """
            UPDATE game_attempts
            SET status = 'GAVE_UP', best_rank = 1, completed_at = :cat
            WHERE id = :id
            """.trimIndent()
        )
            .param("cat", Timestamp.from(now))
            .param("id", attempt.id)
            .update()

        val updatedAttempt = attempt.copy(status = "GAVE_UP", bestRank = 1, completedAt = now)
        return buildPuzzleStateDto(puzzle, pack, isDaily, displayNumber, puzzleDate, updatedAttempt, existingGuesses)
    }

    private fun resolvePuzzleContext(puzzleId: Long, isDaily: Boolean): Triple<DbPuzzle, Int, LocalDate?> {
        val puzzle = jdbc.sql(
            "SELECT id, lang, practice_number, secret_word, vocab_hash FROM puzzles WHERE id = :id"
        )
            .param("id", puzzleId)
            .query { rs, _ ->
                DbPuzzle(
                    id = rs.getLong("id"),
                    lang = rs.getString("lang"),
                    practiceNumber = rs.getInt("practice_number"),
                    secretWord = rs.getString("secret_word"),
                    vocabHash = rs.getString("vocab_hash"),
                )
            }
            .optional()
            .orElseThrow { NoSuchElementException("Puzzle $puzzleId not found") }

        if (!isDaily) {
            return Triple(puzzle, puzzle.practiceNumber, null)
        }

        val today = currentBerlinDate()
        val sched = jdbc.sql(
            """
            SELECT day_number, puzzle_date FROM daily_schedule
            WHERE lang = :lang AND puzzle_id = :pid
            ORDER BY puzzle_date DESC LIMIT 1
            """.trimIndent()
        )
            .param("lang", puzzle.lang)
            .param("pid", puzzle.id)
            .query { rs, _ -> rs.getInt("day_number") to rs.getDate("puzzle_date").toLocalDate() }
            .optional()
            .orElse(1 to today)

        return Triple(puzzle, sched.first, sched.second)
    }

    private fun findAttempt(puzzleId: Long, isDaily: Boolean, caller: CallerIdentity): DbAttempt? {
        val sql = if (caller.user != null) {
            """
            SELECT id, guesses_count, hints_used, best_rank, status, started_at, completed_at, duration_ms
            FROM game_attempts
            WHERE user_id = :uid AND puzzle_id = :pid AND is_daily = :daily
            ORDER BY started_at DESC LIMIT 1
            """.trimIndent()
        } else {
            """
            SELECT id, guesses_count, hints_used, best_rank, status, started_at, completed_at, duration_ms
            FROM game_attempts
            WHERE guest_token_hash = :gth AND user_id IS NULL AND puzzle_id = :pid AND is_daily = :daily
            ORDER BY started_at DESC LIMIT 1
            """.trimIndent()
        }

        val spec = jdbc.sql(sql)
            .param("pid", puzzleId)
            .param("daily", isDaily)
        val bound = if (caller.user != null) {
            spec.param("uid", caller.user.id)
        } else {
            spec.param("gth", caller.guestTokenHash)
        }

        return bound.query { rs, _ ->
            DbAttempt(
                id = UUID.fromString(rs.getString("id")),
                guessesCount = rs.getInt("guesses_count"),
                hintsUsed = rs.getInt("hints_used"),
                bestRank = rs.getObject("best_rank") as? Int,
                status = rs.getString("status"),
                startedAt = rs.getTimestamp("started_at").toInstant(),
                completedAt = rs.getTimestamp("completed_at")?.toInstant(),
                durationMs = (rs.getObject("duration_ms") as? Number)?.toLong(),
            )
        }.optional().orElse(null)
    }

    private fun createAttempt(
        puzzleId: Long,
        isDaily: Boolean,
        puzzleDate: LocalDate?,
        caller: CallerIdentity,
        now: Instant,
    ): DbAttempt {
        val id = UUID.randomUUID()
        jdbc.sql(
            """
            INSERT INTO game_attempts (
                id, user_id, guest_token_hash, puzzle_id, is_daily, puzzle_date,
                guesses_count, hints_used, best_rank, status, started_at
            ) VALUES (
                :id, :uid, :gth, :pid, :daily, :pdate, 0, 0, NULL, 'IN_PROGRESS', :now
            )
            """.trimIndent()
        )
            .param("id", id)
            .param("uid", caller.user?.id)
            .param("gth", caller.guestTokenHash)
            .param("pid", puzzleId)
            .param("daily", isDaily)
            .param("pdate", puzzleDate?.let { Date.valueOf(it) })
            .param("now", Timestamp.from(now))
            .update()

        return DbAttempt(
            id = id,
            guessesCount = 0,
            hintsUsed = 0,
            bestRank = null,
            status = "IN_PROGRESS",
            startedAt = now,
            completedAt = null,
            durationMs = null,
        )
    }

    private fun loadGuesses(attemptId: UUID): List<GuessEntryDto> =
        jdbc.sql(
            """
            SELECT word, rank, is_hint
            FROM attempt_guesses
            WHERE attempt_id = :aid
            ORDER BY guess_order ASC
            """.trimIndent()
        )
            .param("aid", attemptId)
            .query { rs, _ ->
                GuessEntryDto(
                    word = rs.getString("word"),
                    rank = rs.getInt("rank"),
                    isHint = rs.getBoolean("is_hint"),
                )
            }
            .list()

    private fun loadCallerPracticeAttemptSummary(lang: String, caller: CallerIdentity): Map<Long, Pair<String, Int>> {
        val sql = if (caller.user != null) {
            """
            SELECT ga.puzzle_id, ga.status, ga.guesses_count
            FROM game_attempts ga
            JOIN puzzles p ON p.id = ga.puzzle_id
            WHERE p.lang = :lang AND ga.is_daily = FALSE AND ga.user_id = :uid
            """.trimIndent()
        } else {
            """
            SELECT ga.puzzle_id, ga.status, ga.guesses_count
            FROM game_attempts ga
            JOIN puzzles p ON p.id = ga.puzzle_id
            WHERE p.lang = :lang AND ga.is_daily = FALSE AND ga.guest_token_hash = :gth AND ga.user_id IS NULL
            """.trimIndent()
        }
        val spec = jdbc.sql(sql).param("lang", lang)
        val bound = if (caller.user != null) spec.param("uid", caller.user.id) else spec.param("gth", caller.guestTokenHash)
        val out = HashMap<Long, Pair<String, Int>>()
        bound.query { rs, _ ->
            out[rs.getLong("puzzle_id")] = rs.getString("status") to rs.getInt("guesses_count")
        }.list()
        return out
    }

    private fun buildPuzzleStateDto(
        puzzle: DbPuzzle,
        pack: LanguagePack,
        isDaily: Boolean,
        displayNumber: Int,
        puzzleDate: LocalDate?,
        attempt: DbAttempt?,
        preloadedGuesses: List<GuessEntryDto>? = null,
    ): PuzzleStateDto {
        val status = attempt?.status ?: "IN_PROGRESS"
        val finished = status != "IN_PROGRESS"
        val guesses = when {
            attempt == null -> emptyList()
            preloadedGuesses != null -> preloadedGuesses
            else -> loadGuesses(attempt.id)
        }
        val topClosest = if (finished) {
            pack.topClosestWords(puzzle.secretWord, 12).map { ClosestWordDto(it.first, it.second) }
        } else {
            null
        }
        return PuzzleStateDto(
            puzzleId = puzzle.id,
            lang = puzzle.lang,
            mode = if (isDaily) "daily" else "practice",
            number = displayNumber,
            puzzleDate = puzzleDate?.toString(),
            totalWords = pack.totalWords,
            status = status,
            guessesCount = attempt?.guessesCount ?: 0,
            hintsUsed = attempt?.hintsUsed ?: 0,
            bestRank = attempt?.bestRank,
            guesses = guesses,
            secretWord = if (finished) puzzle.secretWord else null,
            topClosest = topClosest,
        )
    }
}
