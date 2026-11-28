package dev.warmword.api.game

import dev.warmword.api.config.CallerContext
import jakarta.servlet.http.HttpServletRequest
import org.springframework.format.annotation.DateTimeFormat
import org.springframework.web.bind.annotation.GetMapping
import org.springframework.web.bind.annotation.PathVariable
import org.springframework.web.bind.annotation.RequestMapping
import org.springframework.web.bind.annotation.RequestParam
import org.springframework.web.bind.annotation.RestController
import java.time.LocalDate

@RestController
@RequestMapping("/api/v1")
class LeaderboardController(
    private val leaderboardService: LeaderboardService,
) {

    @GetMapping("/leaderboards/{lang}/daily")
    fun dailyLeaderboard(
        @PathVariable lang: String,
        @RequestParam(required = false) @DateTimeFormat(iso = DateTimeFormat.ISO.DATE) date: LocalDate?,
        request: HttpServletRequest,
    ): DailyLeaderboardResponse =
        leaderboardService.getDailyLeaderboard(lang, date, CallerContext.get(request).user)

    @GetMapping("/leaderboards/{lang}/streaks")
    fun streakLeaderboard(
        @PathVariable lang: String,
        request: HttpServletRequest,
    ): List<StreakLeaderboardEntryDto> =
        leaderboardService.getAllTimeLeaderboard(lang, CallerContext.get(request).user)

    @GetMapping("/users/me/stats")
    fun myStats(
        @RequestParam(defaultValue = "en") lang: String,
        request: HttpServletRequest,
    ): UserStatsDto =
        leaderboardService.getUserStats(lang, CallerContext.get(request).user)
}
