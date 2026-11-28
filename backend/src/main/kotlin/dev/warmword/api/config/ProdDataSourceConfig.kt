package dev.warmword.api.config

import com.zaxxer.hikari.HikariConfig
import com.zaxxer.hikari.HikariDataSource
import org.slf4j.LoggerFactory
import org.springframework.context.annotation.Bean
import org.springframework.context.annotation.Configuration
import org.springframework.context.annotation.Profile
import org.springframework.core.env.Environment
import java.net.URI
import java.net.URLDecoder
import java.nio.charset.StandardCharsets
import javax.sql.DataSource

@Configuration
@Profile("prod")
class ProdDataSourceConfig {
    private val log = LoggerFactory.getLogger(javaClass)

    @Bean
    fun dataSource(env: Environment): DataSource {
        val rawDbUrl = env.getProperty("DATABASE_URL")?.trim()?.takeIf { it.isNotEmpty() }
            ?: env.getProperty("SPRING_DATASOURCE_URL")?.trim()?.takeIf { it.isNotEmpty() }
            ?: "jdbc:postgresql://postgres:5432/warmword"

        val fallbackUser = env.getProperty("SPRING_DATASOURCE_USERNAME") ?: "warmword"
        val fallbackPass = env.getProperty("SPRING_DATASOURCE_PASSWORD") ?: "warmword"

        val resolved = parsePostgresUrl(rawDbUrl, fallbackUser, fallbackPass)
        log.info("Configured PostgreSQL DataSource -> {}", resolved.safeLogUrl)

        val cfg = HikariConfig().apply {
            jdbcUrl = resolved.jdbcUrl
            username = resolved.username
            password = resolved.password
            driverClassName = "org.postgresql.Driver"
            maximumPoolSize = env.getProperty("WARMWORD_DB_POOL_SIZE", Int::class.java, 5)
            minimumIdle = 1
            connectionTimeout = 20_000
            idleTimeout = 300_000
            maxLifetime = 900_000
            // Required for Supabase / Neon PgBouncer transaction & session poolers
            addDataSourceProperty("prepareThreshold", "0")
            addDataSourceProperty("reWriteBatchedInserts", "true")
        }
        return HikariDataSource(cfg)
    }

    data class ResolvedDb(
        val jdbcUrl: String,
        val username: String,
        val password: String,
        val safeLogUrl: String,
    )

    companion object {
        fun parsePostgresUrl(raw: String, fallbackUser: String, fallbackPass: String): ResolvedDb {
            val stripped = when {
                raw.startsWith("jdbc:postgresql://") -> raw.removePrefix("jdbc:")
                raw.startsWith("postgres://") -> "postgresql://" + raw.removePrefix("postgres://")
                raw.startsWith("postgresql://") -> raw
                else -> return ResolvedDb(raw, fallbackUser, fallbackPass, raw.substringBefore("?"))
            }

            val uri = URI(stripped)
            val host = requireNotNull(uri.host) { "Missing database host in URL" }
            val port = if (uri.port > 0) uri.port else 5432
            val path = if (uri.rawPath.isNullOrEmpty() || uri.rawPath == "/") "/postgres" else uri.rawPath
            val query = uri.rawQuery?.takeIf { it.isNotEmpty() }?.let { "?$it" } ?: ""

            var user = fallbackUser
            var pass = fallbackPass
            val userInfo = uri.rawUserInfo
            if (!userInfo.isNullOrEmpty()) {
                val colonIdx = userInfo.indexOf(':')
                if (colonIdx >= 0) {
                    user = URLDecoder.decode(userInfo.substring(0, colonIdx), StandardCharsets.UTF_8)
                    pass = URLDecoder.decode(userInfo.substring(colonIdx + 1), StandardCharsets.UTF_8)
                } else {
                    user = URLDecoder.decode(userInfo, StandardCharsets.UTF_8)
                }
            }

            val cleanJdbc = "jdbc:postgresql://$host:$port$path$query"
            val safeLog = "jdbc:postgresql://$host:$port$path (user=$user)"
            return ResolvedDb(cleanJdbc, user, pass, safeLog)
        }
    }
}
