package dev.warmword.api.game

import jakarta.validation.constraints.NotBlank
import jakarta.validation.constraints.Size

data class GuessEntryDto(
    val word: String,
    val rank: Int,
    val isHint: Boolean,
)

data class ClosestWordDto(
    val word: String,
    val rank: Int,
)

data class PuzzleStateDto(
    val puzzleId: Long,
    val lang: String,
    val mode: String, // "daily" | "practice"
    val number: Int,  // dayNumber or practiceNumber
    val puzzleDate: String?,
    val totalWords: Int,
    val status: String, // "IN_PROGRESS" | "SOLVED" | "GAVE_UP"
    val guessesCount: Int,
    val hintsUsed: Int,
    val bestRank: Int?,
    val guesses: List<GuessEntryDto>,
    val secretWord: String? = null,
    val topClosest: List<ClosestWordDto>? = null,
)

data class PracticeItemDto(
    val puzzleId: Long,
    val number: Int,
    val status: String?, // null, "IN_PROGRESS", "SOLVED", "GAVE_UP"
    val guessesCount: Int?,
    val isTodaysDaily: Boolean = false, // locked in practice while it is today's daily
)

data class PracticeListResponse(
    val lang: String,
    val totalWords: Int,
    val puzzles: List<PracticeItemDto>,
)

data class SubmitGuessRequest(
    @field:NotBlank
    @field:Size(max = 48)
    val word: String,
)

data class GuessActionResponse(
    val word: String,
    val normalizedFrom: String?,
    val rank: Int,
    val alreadyGuessed: Boolean,
    val puzzle: PuzzleStateDto,
)

data class LanguagesResponse(
    val languages: List<LanguageInfoDto>,
)

data class LanguageInfoDto(
    val code: String,
    val label: String,
    val totalWords: Int,
    val totalPracticePuzzles: Int,
)

data class DailyLeaderboardEntryDto(
    val position: Int,
    val username: String,
    val guessesCount: Int,
    val hintsUsed: Int,
    val durationMs: Long,
    val isCurrentUser: Boolean,
)

data class DailyLeaderboardResponse(
    val lang: String,
    val puzzleDate: String,
    val dayNumber: Int,
    val entries: List<DailyLeaderboardEntryDto>,
)

data class StreakLeaderboardEntryDto(
    val position: Int,
    val username: String,
    val totalDailySolved: Int,
    val avgGuesses: Double,
    val isCurrentUser: Boolean,
)

data class UserStatsDto(
    val username: String,
    val lang: String,
    val totalSolved: Int,
    val dailySolved: Int,
    val currentStreak: Int,
    val bestStreak: Int,
    val bestGuessCount: Int?,
    val avgGuesses: Double?,
)
