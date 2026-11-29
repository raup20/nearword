package dev.warmword.api.game

import dev.warmword.api.auth.AuthUser
import dev.warmword.api.config.ApiException
import dev.warmword.api.ranking.RankingStore
import org.springframework.http.HttpStatus
import org.springframework.jdbc.core.simple.JdbcClient
import org.springframework.stereotype.Service
import java.time.LocalDate
import java.util.UUID
import kotlin.math.roundToInt

@Service
class LeaderboardService(
    private val jdbc: JdbcClient,
    private val puzzleService: PuzzleService,
    private val rankingStore: RankingStore,
) {

    fun getDailyLeaderboard(lang: String, date: LocalDate?, currentUser: AuthUser?): DailyLeaderboardResponse {
        val today = puzzleService.currentBerlinDate()
        val targetDate = date ?: today
        if (targetDate.isAfter(today)) {
            // Used to create schedule rows for arbitrary future dates on a plain GET
            throw ApiException(HttpStatus.BAD_REQUEST, "INVALID_DATE", "Leaderboards exist only for past and current days.")
        }
        val scheduled = if (targetDate == today) {
            puzzleService.getOrAssignDailyPuzzle(lang, today)
        } else {
            if (!rankingStore.hasPack(lang)) {
                throw ApiException(HttpStatus.NOT_FOUND, "UNSUPPORTED_LANG", "Unsupported language: $lang")
            }
            puzzleService.findScheduledDaily(lang, targetDate)
        }
        if (scheduled == null) {
            return DailyLeaderboardResponse(
                lang = lang.lowercase(),
                puzzleDate = targetDate.toString(),
                dayNumber = puzzleService.dayNumberFor(targetDate),
                entries = emptyList(),
            )
        }
        val (dayNumber, puzzle) = scheduled

        val rows = jdbc.sql(
            """
            SELECT u.id AS user_id, u.username, ga.guesses_count, ga.hints_used, COALESCE(ga.duration_ms, 0) AS duration_ms
            FROM game_attempts ga
            JOIN users u ON u.id = ga.user_id
            WHERE ga.puzzle_id = :pid
              AND ga.is_daily = TRUE
              AND ga.puzzle_date = :dt
              AND ga.status = 'SOLVED'
            ORDER BY ga.hints_used ASC, ga.guesses_count ASC, ga.duration_ms ASC, ga.completed_at ASC
            LIMIT 50
            """.trimIndent()
        )
            .param("pid", puzzle.id)
            .param("dt", java.sql.Date.valueOf(targetDate))
            .query { rs, rowNum ->
                val uid = UUID.fromString(rs.getString("user_id"))
                DailyLeaderboardEntryDto(
                    position = rowNum + 1,
                    username = rs.getString("username"),
                    guessesCount = rs.getInt("guesses_count"),
                    hintsUsed = rs.getInt("hints_used"),
                    durationMs = rs.getLong("duration_ms"),
                    isCurrentUser = currentUser?.id == uid,
                )
            }
            .list()

        return DailyLeaderboardResponse(
            lang = puzzle.lang,
            puzzleDate = targetDate.toString(),
            dayNumber = dayNumber,
            entries = rows,
        )
    }

    fun getAllTimeLeaderboard(lang: String, currentUser: AuthUser?): List<StreakLeaderboardEntryDto> {
        val cleanLang = lang.lowercase()
        return jdbc.sql(
            """
            SELECT u.id AS user_id,
                   u.username,
                   COUNT(*) AS solved_count,
                   AVG(CAST(ga.guesses_count AS DOUBLE PRECISION)) AS avg_guesses
            FROM game_attempts ga
            JOIN users u ON u.id = ga.user_id
            JOIN puzzles p ON p.id = ga.puzzle_id
            -- only attempts on the puzzle that really was the daily on that date count
            JOIN daily_schedule ds
              ON ds.lang = p.lang AND ds.puzzle_id = ga.puzzle_id AND ds.puzzle_date = ga.puzzle_date
            WHERE p.lang = :lang
              AND ga.is_daily = TRUE
              AND ga.status = 'SOLVED'
            GROUP BY u.id, u.username
            ORDER BY solved_count DESC, avg_guesses ASC
            LIMIT 50
            """.trimIndent()
        )
            .param("lang", cleanLang)
            .query { rs, rowNum ->
                val uid = UUID.fromString(rs.getString("user_id"))
                val avg = (rs.getDouble("avg_guesses") * 10.0).roundToInt() / 10.0
                StreakLeaderboardEntryDto(
                    position = rowNum + 1,
                    username = rs.getString("username"),
                    totalDailySolved = rs.getInt("solved_count"),
                    avgGuesses = avg,
                    isCurrentUser = currentUser?.id == uid,
                )
            }
            .list()
    }

    fun getUserStats(lang: String, user: AuthUser?): UserStatsDto {
        val u = user ?: throw ApiException(HttpStatus.UNAUTHORIZED, "UNAUTHENTICATED", "Sign in to view account stats.")
        val cleanLang = lang.lowercase()

        val solvedGuesses = jdbc.sql(
            """
            SELECT ga.guesses_count,
                   CASE WHEN ga.is_daily = TRUE AND ds.puzzle_id IS NOT NULL THEN TRUE ELSE FALSE END AS verified_daily,
                   ga.puzzle_date
            FROM game_attempts ga
            JOIN puzzles p ON p.id = ga.puzzle_id
            LEFT JOIN daily_schedule ds
              ON ds.lang = p.lang AND ds.puzzle_id = ga.puzzle_id AND ds.puzzle_date = ga.puzzle_date
            WHERE ga.user_id = :uid AND p.lang = :lang AND ga.status = 'SOLVED'
            """.trimIndent()
        )
            .param("uid", u.id)
            .param("lang", cleanLang)
            .query { rs, _ ->
                Triple(
                    rs.getInt("guesses_count"),
                    rs.getBoolean("verified_daily"),
                    rs.getDate("puzzle_date")?.toLocalDate()
                )
            }
            .list()

        val totalSolved = solvedGuesses.size
        val dailyDates = solvedGuesses
            .filter { it.second && it.third != null }
            .mapNotNull { it.third }
            .distinct()
            .sorted()

        val (currentStreak, bestStreak) = computeStreaks(dailyDates, puzzleService.currentBerlinDate())
        val bestGuess = solvedGuesses.minOfOrNull { it.first }
        val avgGuess = if (solvedGuesses.isNotEmpty()) {
            ((solvedGuesses.map { it.first }.average()) * 10.0).roundToInt() / 10.0
        } else {
            null
        }

        return UserStatsDto(
            username = u.username,
            lang = cleanLang,
            totalSolved = totalSolved,
            dailySolved = dailyDates.size,
            currentStreak = currentStreak,
            bestStreak = bestStreak,
            bestGuessCount = bestGuess,
            avgGuesses = avgGuess,
        )
    }

    private fun computeStreaks(sortedDates: List<LocalDate>, today: LocalDate): Pair<Int, Int> {
        if (sortedDates.isEmpty()) return 0 to 0
        var best = 1
        var cur = 1
        for (i in 1 until sortedDates.size) {
            if (sortedDates[i - 1].plusDays(1) == sortedDates[i]) {
                cur++
                if (cur > best) best = cur
            } else {
                cur = 1
            }
        }
        val dateSet = sortedDates.toSet()
        var active = 0
        var probe = if (dateSet.contains(today)) today else today.minusDays(1)
        while (dateSet.contains(probe)) {
            active++
            probe = probe.minusDays(1)
        }
        return active to best
    }
}
