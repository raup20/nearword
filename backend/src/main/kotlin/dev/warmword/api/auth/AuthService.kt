package dev.warmword.api.auth

import dev.warmword.api.config.ApiException
import org.springframework.http.HttpStatus
import org.springframework.jdbc.core.simple.JdbcClient
import org.springframework.security.crypto.password.PasswordEncoder
import org.springframework.stereotype.Service
import org.springframework.transaction.annotation.Transactional
import java.security.MessageDigest
import java.security.SecureRandom
import java.sql.Timestamp
import java.time.Duration
import java.time.Instant
import java.util.Base64
import java.util.HexFormat
import java.util.UUID

@Service
class AuthService(
    private val jdbc: JdbcClient,
    private val passwordEncoder: PasswordEncoder,
) {
    private val rng = SecureRandom()
    private val sessionTtl = Duration.ofDays(30)

    // Compared against when the username does not exist, so "unknown user" and "wrong
    // password" take the same BCrypt time and usernames cannot be enumerated by timing.
    private val dummyHash: String by lazy { passwordEncoder.encode("warmword-timing-equalizer")!! }

    companion object {
        /** BCrypt only uses the first 72 bytes. Georgian letters are 3 bytes in UTF-8. */
        const val BCRYPT_MAX_BYTES = 72

        fun passwordBytes(raw: String): Int = raw.toByteArray(Charsets.UTF_8).size
    }

    fun generateOpaqueToken(): String {
        val bytes = ByteArray(32)
        rng.nextBytes(bytes)
        return Base64.getUrlEncoder().withoutPadding().encodeToString(bytes)
    }

    fun sha256Hex(raw: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(raw.toByteArray(Charsets.UTF_8))
        return HexFormat.of().formatHex(digest)
    }

    @Transactional
    fun register(req: RegisterRequest, guestTokenHash: String?): Pair<AuthUser, Pair<String, Int>> {
        if (passwordBytes(req.password) > BCRYPT_MAX_BYTES) {
            // Without this check BCryptPasswordEncoder throws and the user sees a 500
            throw ApiException(
                HttpStatus.BAD_REQUEST,
                "PASSWORD_TOO_LONG",
                "Password is too long (max 72 bytes; Georgian letters count as 3).",
            )
        }
        val cleanUser = req.username.trim()
        val lower = cleanUser.lowercase()
        val existingCount = jdbc.sql("SELECT COUNT(*) FROM users WHERE username_lower = :u")
            .param("u", lower)
            .query(Int::class.java)
            .single()
        if (existingCount > 0) {
            throw ApiException(HttpStatus.CONFLICT, "USERNAME_TAKEN", "That username is already taken.")
        }

        val userId = UUID.randomUUID()
        val now = Instant.now()
        val hash = passwordEncoder.encode(req.password)
        val cleanEmail = req.email?.trim()?.takeIf { it.isNotEmpty() }

        jdbc.sql(
            """
            INSERT INTO users (id, username, username_lower, email, password_hash, created_at)
            VALUES (:id, :username, :lower, :email, :hash, :now)
            """.trimIndent()
        )
            .param("id", userId)
            .param("username", cleanUser)
            .param("lower", lower)
            .param("email", cleanEmail)
            .param("hash", hash)
            .param("now", Timestamp.from(now))
            .update()

        val user = AuthUser(id = userId, username = cleanUser, email = cleanEmail, createdAt = now)
        val rawToken = createSession(userId, now)
        val claimed = claimGuestAttempts(userId, guestTokenHash)
        return user to (rawToken to claimed)
    }

    @Transactional
    fun login(req: LoginRequest, guestTokenHash: String?): Pair<AuthUser, Pair<String, Int>> {
        val lower = req.username.trim().lowercase()
        val row = jdbc.sql(
            """
            SELECT id, username, email, password_hash, created_at
            FROM users WHERE username_lower = :u
            """.trimIndent()
        )
            .param("u", lower)
            .query { rs, _ ->
                Pair(
                    AuthUser(
                        id = UUID.fromString(rs.getString("id")),
                        username = rs.getString("username"),
                        email = rs.getString("email"),
                        createdAt = rs.getTimestamp("created_at").toInstant(),
                    ),
                    rs.getString("password_hash")
                )
            }
            .optional()
            .orElse(null)

        val invalid = ApiException(HttpStatus.UNAUTHORIZED, "INVALID_CREDENTIALS", "Invalid username or password.")
        if (passwordBytes(req.password) > BCRYPT_MAX_BYTES) {
            throw invalid // cannot match any stored hash, and BCrypt would throw
        }
        if (row == null) {
            passwordEncoder.matches(req.password, dummyHash)
            throw invalid
        }
        if (!passwordEncoder.matches(req.password, row.second)) {
            throw invalid
        }

        val user = row.first
        val rawToken = createSession(user.id, Instant.now())
        val claimed = claimGuestAttempts(user.id, guestTokenHash)
        return user to (rawToken to claimed)
    }

    private fun createSession(userId: UUID, now: Instant): String {
        // Housekeeping: expired sessions are never read again, so drop them here
        jdbc.sql("DELETE FROM auth_sessions WHERE expires_at < :now")
            .param("now", Timestamp.from(now))
            .update()
        val rawToken = generateOpaqueToken()
        val tokenHash = sha256Hex(rawToken)
        val expires = now.plus(sessionTtl)
        jdbc.sql(
            """
            INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at)
            VALUES (:th, :uid, :now, :exp)
            """.trimIndent()
        )
            .param("th", tokenHash)
            .param("uid", userId)
            .param("now", Timestamp.from(now))
            .param("exp", Timestamp.from(expires))
            .update()
        return rawToken
    }

    @Transactional
    fun claimGuestAttempts(userId: UUID, guestTokenHash: String?): Int {
        if (guestTokenHash.isNullOrBlank()) return 0
        // Only claim guest attempts where the user doesn't already have an attempt on the same
        // (puzzle_id, is_daily, puzzle_date) — dailies repeat words, so the date matters
        return jdbc.sql(
            """
            UPDATE game_attempts ga
            SET user_id = :uid
            WHERE ga.guest_token_hash = :gth
              AND ga.user_id IS NULL
              AND NOT EXISTS (
                  SELECT 1 FROM game_attempts existing
                  WHERE existing.user_id = :uid
                    AND existing.puzzle_id = ga.puzzle_id
                    AND existing.is_daily = ga.is_daily
                    AND existing.puzzle_date IS NOT DISTINCT FROM ga.puzzle_date
              )
            """.trimIndent()
        )
            .param("uid", userId)
            .param("gth", guestTokenHash)
            .update()
    }

    fun resolveSessionUser(rawSessionToken: String?): AuthUser? {
        if (rawSessionToken.isNullOrBlank()) return null
        val tokenHash = sha256Hex(rawSessionToken)
        return jdbc.sql(
            """
            SELECT u.id, u.username, u.email, u.created_at
            FROM auth_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = :th AND s.expires_at > :now
            """.trimIndent()
        )
            .param("th", tokenHash)
            .param("now", Timestamp.from(Instant.now()))
            .query { rs, _ ->
                AuthUser(
                    id = UUID.fromString(rs.getString("id")),
                    username = rs.getString("username"),
                    email = rs.getString("email"),
                    createdAt = rs.getTimestamp("created_at").toInstant(),
                )
            }
            .optional()
            .orElse(null)
    }

    @Transactional
    fun logout(rawSessionToken: String?) {
        if (rawSessionToken.isNullOrBlank()) return
        jdbc.sql("DELETE FROM auth_sessions WHERE token_hash = :th")
            .param("th", sha256Hex(rawSessionToken))
            .update()
    }
}
