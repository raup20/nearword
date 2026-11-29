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
    /**
     * Shared secret between the Cloudflare Pages proxy and this API. When set, /api/ requests
     * must carry it in X-Warmword-Proxy (direct calls to the Render URL get 403), and the
     * client IP for rate limiting is taken from X-Warmword-Client-IP. When empty, the old
     * header-based IP detection is used.
     */
    val proxySecret: String = "",
)
