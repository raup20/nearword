package dev.warmword.api

import org.springframework.boot.test.context.TestConfiguration
import org.springframework.context.annotation.Bean
import org.springframework.context.annotation.Primary
import java.time.Clock
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId

/** A clock tests can move between days (daily puzzles roll over at midnight Berlin time). */
class MutableClock(@Volatile var now: Instant) : Clock() {
    private val berlin: ZoneId = ZoneId.of("Europe/Berlin")

    override fun getZone(): ZoneId = berlin
    override fun instant(): Instant = now
    override fun withZone(zone: ZoneId): Clock = object : Clock() {
        override fun getZone(): ZoneId = zone
        override fun instant(): Instant = this@MutableClock.now
        override fun withZone(z: ZoneId): Clock = this@MutableClock.withZone(z)
    }

    fun setDate(date: LocalDate) {
        now = date.atTime(12, 0).atZone(berlin).toInstant()
    }
}

@TestConfiguration
class TestClockConfig {
    @Bean
    @Primary
    fun mutableClock(): MutableClock = MutableClock(LocalDate.of(2026, 12, 1).atTime(12, 0)
        .atZone(ZoneId.of("Europe/Berlin")).toInstant())
}
