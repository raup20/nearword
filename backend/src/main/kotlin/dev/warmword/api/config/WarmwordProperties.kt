package dev.warmword.api.config

import org.springframework.boot.context.properties.ConfigurationProperties
import java.time.LocalDate

@ConfigurationProperties(prefix = "warmword")
data class WarmwordProperties(
    val packsDir: String = "../data/packs",
    val webDir: String = "../web",
    val corsOrigins: String = "http://localhost:8080,http://127.0.0.1:8080,https://warmword.pages.dev",
    val cookieSecure: Boolean = false,
    val epochDate: LocalDate = LocalDate.of(2026, 11, 1),
)
