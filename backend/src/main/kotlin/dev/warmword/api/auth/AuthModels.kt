package dev.warmword.api.auth

import jakarta.validation.constraints.Email
import jakarta.validation.constraints.NotBlank
import jakarta.validation.constraints.Pattern
import jakarta.validation.constraints.Size
import java.time.Instant
import java.util.UUID

data class AuthUser(
    val id: UUID,
    val username: String,
    val email: String?,
    val createdAt: Instant,
)

data class CallerIdentity(
    val user: AuthUser?,
    val guestTokenHash: String,
)

data class RegisterRequest(
    @field:NotBlank
    @field:Size(min = 3, max = 24)
    @field:Pattern(regexp = "^[a-zA-Z0-9_]+$", message = "Username may only contain letters, digits, and underscores.")
    val username: String,

    @field:Email(message = "Please enter a valid email address.")
    @field:Size(max = 255)
    val email: String? = null,

    @field:NotBlank
    @field:Size(min = 8, max = 128, message = "Password must be between 8 and 128 characters.")
    val password: String,
)

data class LoginRequest(
    @field:NotBlank
    @field:Size(max = 64)
    val username: String,

    @field:NotBlank
    @field:Size(max = 128)
    val password: String,
)

data class AuthResponse(
    val authenticated: Boolean,
    val user: UserDto? = null,
    val claimedAttempts: Int = 0,
)

data class UserDto(
    val id: String,
    val username: String,
    val email: String?,
)
