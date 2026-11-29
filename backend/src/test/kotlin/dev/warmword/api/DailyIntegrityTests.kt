package dev.warmword.api

import jakarta.servlet.http.Cookie
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.springframework.beans.factory.annotation.Autowired
import org.springframework.boot.test.context.SpringBootTest
import org.springframework.boot.webmvc.test.autoconfigure.AutoConfigureMockMvc
import org.springframework.context.annotation.Import
import org.springframework.http.MediaType
import org.springframework.jdbc.core.simple.JdbcClient
import org.springframework.test.context.TestPropertySource
import org.springframework.test.web.servlet.MockMvc
import org.springframework.test.web.servlet.get
import org.springframework.test.web.servlet.post
import tools.jackson.databind.JsonNode
import tools.jackson.databind.ObjectMapper
import java.sql.Date
import java.time.LocalDate

@SpringBootTest
@AutoConfigureMockMvc
@Import(TestClockConfig::class)
@TestPropertySource(
    properties = [
        "spring.datasource.url=jdbc:h2:mem:warmword_daily_test;DB_CLOSE_DELAY=-1;MODE=PostgreSQL;DATABASE_TO_LOWER=TRUE;DEFAULT_NULL_ORDERING=HIGH",
        "warmword.packs-dir=../data/packs",
        "warmword.web-dir=../web",
    ]
)
class DailyIntegrityTests {

    @Autowired lateinit var mockMvc: MockMvc
    @Autowired lateinit var mapper: ObjectMapper
    @Autowired lateinit var clock: MutableClock
    @Autowired lateinit var jdbc: JdbcClient

    private fun json(body: String): JsonNode = mapper.readTree(body)

    private fun newGuest(): Cookie {
        val res = mockMvc.get("/api/v1/languages").andReturn()
        return requireNotNull(res.response.getCookie("ww_guest"))
    }

    private fun daily(lang: String, guest: Cookie): JsonNode =
        json(mockMvc.get("/api/v1/puzzles/$lang/daily") { cookie(guest) }
            .andExpect { status { isOk() } }.andReturn().response.contentAsString)

    private fun guess(puzzleId: Long, daily: Boolean, word: String, guest: Cookie) =
        mockMvc.post("/api/v1/puzzles/$puzzleId/guess?daily=$daily") {
            cookie(guest)
            contentType = MediaType.APPLICATION_JSON
            content = """{"word":"$word"}"""
        }

    @Test
    fun `practice mode cannot be used to reveal today's daily answer`() {
        clock.setDate(LocalDate.of(2027, 1, 10))
        val guest = newGuest()
        val dailyId = daily("en", guest)["puzzleId"].asLong()

        val practice = json(mockMvc.get("/api/v1/puzzles/en/practice") { cookie(guest) }
            .andReturn().response.contentAsString)["puzzles"]
        val flagged = (0 until practice.size()).map { practice[it] }.filter { it["isTodaysDaily"].asBoolean() }
        assertEquals(1, flagged.size, "exactly one practice tile is today's daily")
        assertEquals(dailyId, flagged[0]["puzzleId"].asLong())

        // The old exploit: give up in practice -> learn the daily word -> 1-guess daily win
        mockMvc.post("/api/v1/puzzles/$dailyId/give-up?daily=false") { cookie(guest) }
            .andExpect { status { isConflict() } }
            .andExpect { jsonPath("$.code") { value("DAILY_ONLY") } }
        mockMvc.get("/api/v1/puzzles/en/practice/${flagged[0]["number"].asInt()}") { cookie(guest) }
            .andExpect { status { isConflict() } }
        guess(dailyId, daily = false, word = "water", guest = guest)
            .andExpect { status { isConflict() } }
    }

    @Test
    fun `only today's puzzle can be played as daily`() {
        clock.setDate(LocalDate.of(2027, 2, 1))
        val guest = newGuest()
        val dailyId = daily("en", guest)["puzzleId"].asLong()
        val otherId = jdbc.sql("SELECT id FROM puzzles WHERE lang = 'en' AND practice_number > 0 AND id <> :d ORDER BY id LIMIT 1")
            .param("d", dailyId).query(Long::class.java).single()

        // Used to create an is_daily attempt on any puzzle -> unlimited "daily wins"
        guess(otherId, daily = true, word = "water", guest = guest)
            .andExpect { status { isConflict() } }
            .andExpect { jsonPath("$.code") { value("NOT_TODAYS_DAILY") } }
    }

    @Test
    fun `yesterday's daily can be finished after midnight, but not started`() {
        val day = LocalDate.of(2027, 3, 1)
        clock.setDate(day)
        val early = newGuest()
        val pid = daily("en", early)["puzzleId"].asLong()
        guess(pid, daily = true, word = "water", guest = early).andExpect { status { isOk() } }

        clock.setDate(day.plusDays(1))
        val res = json(guess(pid, daily = true, word = "tree", guest = early)
            .andExpect { status { isOk() } }.andReturn().response.contentAsString)
        assertEquals(day.toString(), res["puzzle"]["puzzleDate"].asString(), "still counts for yesterday")
        assertEquals(2, res["puzzle"]["guessesCount"].asInt())

        val late = newGuest()
        guess(pid, daily = true, word = "water", guest = late)
            .andExpect { status { isConflict() } }
    }

    @Test
    fun `a puzzle that comes back as a later daily starts fresh`() {
        val first = LocalDate.of(2027, 4, 1)
        clock.setDate(first)
        val guest = newGuest()
        val pid = daily("en", guest)["puzzleId"].asLong()
        mockMvc.post("/api/v1/puzzles/$pid/give-up?daily=true") { cookie(guest) }
            .andExpect { status { isOk() } }

        // Force the same word to be the daily again later (the rotation eventually repeats)
        val later = first.plusDays(120)
        jdbc.sql("INSERT INTO daily_schedule (lang, puzzle_date, day_number, puzzle_id) VALUES ('en', :d, 999, :p)")
            .param("d", Date.valueOf(later)).param("p", pid).update()
        clock.setDate(later)

        val again = daily("en", guest)
        assertEquals(pid, again["puzzleId"].asLong())
        assertEquals("IN_PROGRESS", again["status"].asString(), "old GAVE_UP attempt must not carry over")
        assertEquals(0, again["guessesCount"].asInt())
    }

    @Test
    fun `daily rotation does not repeat a word within one full cycle`() {
        val guest = newGuest()
        val langs = json(mockMvc.get("/api/v1/languages").andReturn().response.contentAsString)["languages"]
        val ka = (0 until langs.size()).map { langs[it] }.first { it["code"].asString() == "ka" }
        val total = ka["totalPracticePuzzles"].asInt()
        val start = LocalDate.of(2028, 1, 1)
        val seen = HashSet<Long>()
        for (i in 0 until total) {
            clock.setDate(start.plusDays(i.toLong()))
            val id = daily("ka", guest)["puzzleId"].asLong()
            assertTrue(seen.add(id), "Georgian daily repeated puzzle $id on day $i of a $total-day cycle")
        }
    }

    @Test
    fun `leaderboards reject future dates instead of scheduling them`() {
        clock.setDate(LocalDate.of(2027, 5, 1))
        mockMvc.get("/api/v1/leaderboards/en/daily?date=2099-01-01")
            .andExpect { status { isBadRequest() } }
        val past = json(mockMvc.get("/api/v1/leaderboards/en/daily?date=2026-11-02")
            .andExpect { status { isOk() } }.andReturn().response.contentAsString)
        assertEquals(0, past["entries"].size())
        val scheduledFuture = jdbc.sql("SELECT COUNT(*) FROM daily_schedule WHERE puzzle_date = :d")
            .param("d", Date.valueOf(LocalDate.of(2099, 1, 1))).query(Int::class.java).single()
        assertEquals(0, scheduledFuture, "a GET must not create schedule rows for future dates")
    }

    @Test
    fun `over-long passwords are rejected cleanly instead of crashing BCrypt`() {
        val georgian30 = "ა".repeat(30) // 90 bytes in UTF-8: BCrypt only handles 72
        mockMvc.post("/api/v1/auth/register") {
            cookie(newGuest())
            contentType = MediaType.APPLICATION_JSON
            content = """{"username":"ka_player","password":"$georgian30"}"""
        }
            .andExpect { status { isBadRequest() } }
            .andExpect { jsonPath("$.code") { value("PASSWORD_TOO_LONG") } }

        mockMvc.post("/api/v1/auth/login") {
            contentType = MediaType.APPLICATION_JSON
            content = """{"username":"nobody_here","password":"$georgian30"}"""
        }.andExpect { status { isUnauthorized() } }
    }

    @Test
    fun `cookies are SameSite Lax`() {
        val res = mockMvc.get("/api/v1/languages").andReturn()
        val header = res.response.getHeaders("Set-Cookie").first { it.startsWith("ww_guest=") }
        assertTrue(header.contains("SameSite=Lax"), header)
        assertNotEquals(-1, header.indexOf("HttpOnly"))
    }
}
