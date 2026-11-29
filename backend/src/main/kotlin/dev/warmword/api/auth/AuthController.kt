package dev.warmword.api.auth

import dev.warmword.api.config.CallerContext
import dev.warmword.api.config.WarmwordProperties
import jakarta.servlet.http.HttpServletRequest
import jakarta.servlet.http.HttpServletResponse
import jakarta.validation.Valid
import org.springframework.http.HttpHeaders
import org.springframework.http.ResponseCookie
import org.springframework.web.bind.annotation.GetMapping
import org.springframework.web.bind.annotation.PostMapping
import org.springframework.web.bind.annotation.RequestBody
import org.springframework.web.bind.annotation.RequestMapping
import org.springframework.web.bind.annotation.RestController
import java.time.Duration

@RestController
@RequestMapping("/api/v1/auth")
class AuthController(
    private val authService: AuthService,
    private val props: WarmwordProperties,
) {
    companion object {
        const val SESSION_COOKIE = "ww_session"
        const val GUEST_COOKIE = "ww_guest"
    }

    @PostMapping("/register")
    fun register(
        @Valid @RequestBody req: RegisterRequest,
        request: HttpServletRequest,
        response: HttpServletResponse,
    ): AuthResponse {
        val caller = CallerContext.get(request)
        val (user, tokenAndClaimed) = authService.register(req, caller.guestTokenHash)
        writeSessionCookie(response, tokenAndClaimed.first, Duration.ofDays(30))
        return AuthResponse(
            authenticated = true,
            user = UserDto(user.id.toString(), user.username, user.email),
            claimedAttempts = tokenAndClaimed.second,
        )
    }

    @PostMapping("/login")
    fun login(
        @Valid @RequestBody req: LoginRequest,
        request: HttpServletRequest,
        response: HttpServletResponse,
    ): AuthResponse {
        val caller = CallerContext.get(request)
        val (user, tokenAndClaimed) = authService.login(req, caller.guestTokenHash)
        writeSessionCookie(response, tokenAndClaimed.first, Duration.ofDays(30))
        return AuthResponse(
            authenticated = true,
            user = UserDto(user.id.toString(), user.username, user.email),
            claimedAttempts = tokenAndClaimed.second,
        )
    }

    @PostMapping("/logout")
    fun logout(
        request: HttpServletRequest,
        response: HttpServletResponse,
    ): AuthResponse {
        val raw = request.cookies?.firstOrNull { it.name == SESSION_COOKIE }?.value
        authService.logout(raw)
        writeSessionCookie(response, "", Duration.ZERO)
        return AuthResponse(authenticated = false)
    }

    @GetMapping("/me")
    fun me(request: HttpServletRequest): AuthResponse {
        val caller = CallerContext.get(request)
        val u = caller.user ?: return AuthResponse(authenticated = false)
        return AuthResponse(
            authenticated = true,
            user = UserDto(u.id.toString(), u.username, u.email),
        )
    }

    private fun writeSessionCookie(response: HttpServletResponse, value: String, maxAge: Duration) {
        // Lax, not None: CSRF protection is disabled, so cookies must not ride along on
        // cross-site POSTs (e.g. a hostile page auto-submitting a form to /give-up)
        val cookie = ResponseCookie.from(SESSION_COOKIE, value)
            .httpOnly(true)
            .secure(props.cookieSecure)
            .sameSite("Lax")
            .path("/")
            .maxAge(maxAge)
            .build()
        response.addHeader(HttpHeaders.SET_COOKIE, cookie.toString())
    }
}
