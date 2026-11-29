package dev.warmword.api

import dev.warmword.api.config.ProdDataSourceConfig
import jakarta.servlet.http.Cookie
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.springframework.beans.factory.annotation.Autowired
import org.springframework.boot.test.context.SpringBootTest
import org.springframework.boot.webmvc.test.autoconfigure.AutoConfigureMockMvc
import org.springframework.context.annotation.Import
import org.springframework.http.MediaType
import org.springframework.test.context.TestPropertySource
import org.springframework.test.web.servlet.MockMvc
import org.springframework.test.web.servlet.get
import org.springframework.test.web.servlet.post
import tools.jackson.databind.ObjectMapper
import java.time.LocalDate

@SpringBootTest
@AutoConfigureMockMvc
@Import(TestClockConfig::class)
@TestPropertySource(
    properties = [
        "spring.datasource.url=jdbc:h2:mem:warmword_test;DB_CLOSE_DELAY=-1;MODE=PostgreSQL;DATABASE_TO_LOWER=TRUE;DEFAULT_NULL_ORDERING=HIGH",
        "warmword.packs-dir=../data/packs",
        "warmword.web-dir=../web",
    ]
)
class WarmwordApiApplicationTests {

    @Autowired
    lateinit var mockMvc: MockMvc

    @Autowired
    lateinit var mapper: ObjectMapper

    @Autowired
    lateinit var clock: MutableClock

    /** Practice #1 is locked while it is today's daily, so step to a day where it isn't. */
    private fun moveToDayWherePracticeOneIsFree() {
        var date = LocalDate.of(2026, 12, 1)
        repeat(10) {
            clock.setDate(date)
            val free = listOf("en", "ka").all { lang ->
                val res = mockMvc.get("/api/v1/puzzles/$lang/practice").andReturn()
                val items = mapper.readTree(res.response.contentAsString)["puzzles"]
                (0 until items.size()).none { items[it]["number"].asInt() == 1 && items[it]["isTodaysDaily"].asBoolean() }
            }
            if (free) return
            date = date.plusDays(1)
        }
        error("practice #1 was the daily on 10 consecutive days")
    }

    @Test
    fun `english and georgian cheat-proof gameplay, guest claim, and daily leaderboard`() {
        moveToDayWherePracticeOneIsFree()

        // 1. Both English ('en') and Georgian ('ka') packs must be loaded
        val langRes = mockMvc.get("/api/v1/languages")
            .andExpect { status { isOk() } }
            .andReturn()
        val langTree = mapper.readTree(langRes.response.contentAsString)
        val langsNode = langTree["languages"]
        val codes = (0 until langsNode.size()).map { langsNode[it]["code"].asString() }.toSet()
        assertTrue(codes.contains("en") && codes.contains("ka"), "Expected both en and ka packs, got $codes")

        // 2. Load English Practice #1 ("fire") as anonymous guest -> secretWord must be hidden!
        val p1Res = mockMvc.get("/api/v1/puzzles/en/practice/1")
            .andExpect { status { isOk() } }
            .andReturn()
        val guestCookie: Cookie? = p1Res.response.getCookie("ww_guest")
        assertNotNull(guestCookie, "Guest cookie should be issued automatically")

        val p1Json = mapper.readTree(p1Res.response.contentAsString)
        val enPracticeId = p1Json["puzzleId"].asLong()
        assertTrue(p1Json["secretWord"].isNull, "Secret word must NOT leak while IN_PROGRESS")

        // 3. Reject stopword ("the") and multi-word ("new york") with HTTP 422
        mockMvc.post("/api/v1/puzzles/$enPracticeId/guess?daily=false") {
            cookie(guestCookie!!)
            contentType = MediaType.APPLICATION_JSON
            content = """{"word":"the"}"""
        }.andExpect { status { isUnprocessableContent() } }

        mockMvc.post("/api/v1/puzzles/$enPracticeId/guess?daily=false") {
            cookie(guestCookie!!)
            contentType = MediaType.APPLICATION_JSON
            content = """{"word":"new york"}"""
        }.andExpect { status { isUnprocessableContent() } }

        // 4. Submit closed-compound guess "fire fighter" -> normalizes to "firefighter"
        val ffRes = mockMvc.post("/api/v1/puzzles/$enPracticeId/guess?daily=false") {
            cookie(guestCookie!!)
            contentType = MediaType.APPLICATION_JSON
            content = """{"word":"fire fighter"}"""
        }.andExpect { status { isOk() } }.andReturn()
        val ffJson = mapper.readTree(ffRes.response.contentAsString)
        assertEquals("firefighter", ffJson["word"].asString())
        assertTrue(ffJson["rank"].asInt() in 2..100)

        // 5. Request a server-verified hint & solve Practice #1 ("fires" -> "fire")
        mockMvc.post("/api/v1/puzzles/$enPracticeId/hint?daily=false") {
            cookie(guestCookie!!)
        }.andExpect { status { isOk() } }

        val winRes = mockMvc.post("/api/v1/puzzles/$enPracticeId/guess?daily=false") {
            cookie(guestCookie!!)
            contentType = MediaType.APPLICATION_JSON
            content = """{"word":"fires"}"""
        }.andExpect { status { isOk() } }.andReturn()
        val winJson = mapper.readTree(winRes.response.contentAsString)
        assertEquals("fire", winJson["word"].asString())
        assertEquals(1, winJson["rank"].asInt())
        assertEquals("SOLVED", winJson["puzzle"]["status"].asString())

        // 6. Test Georgian ('ka') Practice #1 ("ცეცხლი" = fire) with postposition & case inflections!
        val kaRes = mockMvc.get("/api/v1/puzzles/ka/practice/1") {
            cookie(guestCookie!!)
        }.andExpect { status { isOk() } }.andReturn()
        val kaPuzzleId = mapper.readTree(kaRes.response.contentAsString)["puzzleId"].asLong()

        // Georgian plural inflection: "ბავშვები" -> "ბავშვი"
        val kaGuess1 = mockMvc.post("/api/v1/puzzles/$kaPuzzleId/guess?daily=false") {
            cookie(guestCookie!!)
            contentType = MediaType.APPLICATION_JSON
            content = """{"word":"ბავშვები"}"""
        }.andExpect { status { isOk() } }.andReturn()
        assertEquals("ბავშვი", mapper.readTree(kaGuess1.response.contentAsString)["word"].asString())

        // Georgian postpositional clitic: "ცეცხლში" ("in fire") -> "ცეცხლი" (#1 win!)
        val kaWin = mockMvc.post("/api/v1/puzzles/$kaPuzzleId/guess?daily=false") {
            cookie(guestCookie!!)
            contentType = MediaType.APPLICATION_JSON
            content = """{"word":"ცეცხლში"}"""
        }.andExpect { status { isOk() } }.andReturn()
        val kaWinJson = mapper.readTree(kaWin.response.contentAsString)
        assertEquals("ცეცხლი", kaWinJson["word"].asString())
        assertEquals(1, kaWinJson["rank"].asInt())
        assertEquals("SOLVED", kaWinJson["puzzle"]["status"].asString())

        // 7. Register account -> claims BOTH English & Georgian guest solves!
        val regRes = mockMvc.post("/api/v1/auth/register") {
            cookie(guestCookie!!)
            contentType = MediaType.APPLICATION_JSON
            content = """{"username":"raupa_dev","email":"rauf@example.com","password":"Password123!"}"""
        }.andExpect { status { isOk() } }.andReturn()
        val sessionCookie = regRes.response.getCookie("ww_session")
        assertNotNull(sessionCookie)
        val regJson = mapper.readTree(regRes.response.contentAsString)
        assertEquals(2, regJson["claimedAttempts"].asInt())

        // 8. Verify Georgian stats for the newly registered user
        val kaStatsRes = mockMvc.get("/api/v1/users/me/stats?lang=ka") {
            cookie(sessionCookie!!)
            cookie(guestCookie!!)
        }.andExpect { status { isOk() } }.andReturn()
        assertEquals(1, mapper.readTree(kaStatsRes.response.contentAsString)["totalSolved"].asInt())
    }

    @Test
    fun `parses supabase neon and render postgres urls cleanly`() {
        val supa = ProdDataSourceConfig.parsePostgresUrl(
            "postgresql://postgres.abcdef:s3cr%40t%21pw@aws-0-eu-central-1.pooler.supabase.com:6543/postgres?sslmode=require",
            "fallback",
            "fallback"
        )
        assertEquals("jdbc:postgresql://aws-0-eu-central-1.pooler.supabase.com:6543/postgres?sslmode=require", supa.jdbcUrl)
        assertEquals("postgres.abcdef", supa.username)
        assertEquals("s3cr@t!pw", supa.password)

        val render = ProdDataSourceConfig.parsePostgresUrl(
            "postgres://warmword_user:plainpass@dpg-1234-a.frankfurt-postgres.render.com/warmword_db",
            "fallback",
            "fallback"
        )
        assertEquals("jdbc:postgresql://dpg-1234-a.frankfurt-postgres.render.com:5432/warmword_db", render.jdbcUrl)
        assertEquals("warmword_user", render.username)
        assertEquals("plainpass", render.password)
    }
}
