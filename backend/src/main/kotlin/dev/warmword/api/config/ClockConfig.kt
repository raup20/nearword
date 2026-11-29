package dev.warmword.api.config

import org.springframework.context.annotation.Bean
import org.springframework.context.annotation.Configuration
import java.time.Clock
import java.time.ZoneId

/** Daily puzzles roll over at midnight Berlin time. Injected so tests can move the date. */
@Configuration
class ClockConfig {
    @Bean
    fun clock(): Clock = Clock.system(ZoneId.of("Europe/Berlin"))
}
