package dev.warmword.api.game

import dev.warmword.api.config.CallerContext
import jakarta.servlet.http.HttpServletRequest
import jakarta.validation.Valid
import org.springframework.web.bind.annotation.GetMapping
import org.springframework.web.bind.annotation.PathVariable
import org.springframework.web.bind.annotation.PostMapping
import org.springframework.web.bind.annotation.RequestBody
import org.springframework.web.bind.annotation.RequestMapping
import org.springframework.web.bind.annotation.RequestParam
import org.springframework.web.bind.annotation.RestController

@RestController
@RequestMapping("/api/v1")
class PuzzleController(
    private val puzzleService: PuzzleService,
) {

    @GetMapping("/languages")
    fun listLanguages(): LanguagesResponse = puzzleService.listLanguages()

    @GetMapping("/puzzles/{lang}/daily")
    fun getDaily(
        @PathVariable lang: String,
        request: HttpServletRequest,
    ): PuzzleStateDto = puzzleService.getDailyState(lang, CallerContext.get(request))

    @GetMapping("/puzzles/{lang}/practice")
    fun listPractice(
        @PathVariable lang: String,
        request: HttpServletRequest,
    ): PracticeListResponse = puzzleService.listPracticePuzzles(lang, CallerContext.get(request))

    @GetMapping("/puzzles/{lang}/practice/{number}")
    fun getPractice(
        @PathVariable lang: String,
        @PathVariable number: Int,
        request: HttpServletRequest,
    ): PuzzleStateDto = puzzleService.getPracticeState(lang, number, CallerContext.get(request))

    @PostMapping("/puzzles/{puzzleId}/guess")
    fun submitGuess(
        @PathVariable puzzleId: Long,
        @RequestParam(defaultValue = "true") daily: Boolean,
        @Valid @RequestBody body: SubmitGuessRequest,
        request: HttpServletRequest,
    ): GuessActionResponse =
        puzzleService.submitGuess(puzzleId, isDaily = daily, rawWord = body.word, caller = CallerContext.get(request))

    @PostMapping("/puzzles/{puzzleId}/hint")
    fun requestHint(
        @PathVariable puzzleId: Long,
        @RequestParam(defaultValue = "true") daily: Boolean,
        request: HttpServletRequest,
    ): GuessActionResponse =
        puzzleService.requestHint(puzzleId, isDaily = daily, caller = CallerContext.get(request))

    @PostMapping("/puzzles/{puzzleId}/give-up")
    fun giveUp(
        @PathVariable puzzleId: Long,
        @RequestParam(defaultValue = "true") daily: Boolean,
        request: HttpServletRequest,
    ): PuzzleStateDto =
        puzzleService.giveUp(puzzleId, isDaily = daily, caller = CallerContext.get(request))
}
