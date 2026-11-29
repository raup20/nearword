package dev.warmword.api.config

import dev.warmword.api.auth.AuthController
import dev.warmword.api.auth.AuthService
import dev.warmword.api.auth.CallerIdentity
import jakarta.servlet.FilterChain
import jakarta.servlet.http.HttpServletRequest
import jakarta.servlet.http.HttpServletResponse
import org.springframework.context.annotation.Bean
import org.springframework.context.annotation.Configuration
import org.springframework.http.HttpHeaders
import org.springframework.http.HttpStatus
import org.springframework.http.ResponseCookie
import org.springframework.security.config.annotation.web.builders.HttpSecurity
import org.springframework.security.config.http.SessionCreationPolicy
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder
import org.springframework.security.crypto.password.PasswordEncoder
import org.springframework.security.web.SecurityFilterChain
import org.springframework.security.web.authentication.UsernamePasswordAuthenticationFilter
import org.springframework.web.cors.CorsConfiguration
import org.springframework.web.cors.CorsConfigurationSource
import org.springframework.web.cors.UrlBasedCorsConfigurationSource
import org.springframework.web.filter.OncePerRequestFilter
import org.springframework.web.servlet.config.annotation.ResourceHandlerRegistry
import org.springframework.web.servlet.config.annotation.ViewControllerRegistry
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import java.time.Duration
import java.util.ArrayDeque
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong

object CallerContext {
    const val ATTR = "WARMWORD_CALLER"

    fun get(request: HttpServletRequest): CallerIdentity =
        request.getAttribute(ATTR) as? CallerIdentity
            ?: throw IllegalStateException("CallerIdentity missing on request")
}

class RateLimitFilter(private val props: WarmwordProperties) : OncePerRequestFilter() {
    private val authBuckets = ConcurrentHashMap<String, ArrayDeque<Long>>()
    private val apiBuckets = ConcurrentHashMap<String, ArrayDeque<Long>>()
    private val requestCounter = AtomicLong()
    private val proxySecretBytes = props.proxySecret.trim().toByteArray(Charsets.UTF_8)

    override fun doFilterInternal(
        request: HttpServletRequest,
        response: HttpServletResponse,
        filterChain: FilterChain,
    ) {
        val path = request.requestURI
        if (path.startsWith("/api/")) {
            val ip: String
            if (proxySecretBytes.isNotEmpty()) {
                val presented = request.getHeader(PROXY_HEADER)?.toByteArray(Charsets.UTF_8) ?: ByteArray(0)
                if (!MessageDigest.isEqual(presented, proxySecretBytes)) {
                    response.status = HttpStatus.FORBIDDEN.value()
                    response.contentType = "application/json"
                    response.writer.write("""{"code":"DIRECT_ACCESS_FORBIDDEN","message":"Use https://warmword.pages.dev."}""")
                    return
                }
                ip = request.getHeader(CLIENT_IP_HEADER)?.trim()?.takeIf { it.isNotEmpty() } ?: "unknown"
            } else {
                // Without the proxy secret, every request that comes through the Cloudflare
                // Pages Function can arrive with Cloudflare's shared Worker egress IP in
                // CF-Connecting-IP, so all players may share one bucket. Set
                // WARMWORD_PROXY_SECRET on both sides to get real per-player limits.
                ip = request.getHeader("CF-Connecting-IP")
                    ?: request.getHeader("X-Forwarded-For")?.substringBefore(',')?.trim()
                    ?: request.remoteAddr
                    ?: "unknown"
            }

            if (requestCounter.incrementAndGet() % 2_000L == 0L) {
                evictIdle(authBuckets)
                evictIdle(apiBuckets)
            }

            val isAuthWrite = path.startsWith("/api/v1/auth/") && request.method == "POST"
            val allowed = if (isAuthWrite) {
                allow(authBuckets, ip, maxRequests = 20, windowMs = 60_000L)
            } else {
                allow(apiBuckets, ip, maxRequests = 240, windowMs = 60_000L)
            }

            if (!allowed) {
                response.status = HttpStatus.TOO_MANY_REQUESTS.value()
                response.contentType = "application/json"
                response.setHeader("Retry-After", "60")
                response.writer.write("""{"code":"RATE_LIMITED","message":"Too many requests. Please slow down."}""")
                return
            }
        }
        filterChain.doFilter(request, response)
    }

    /** Drops buckets with no request in the last window so the maps cannot grow forever. */
    private fun evictIdle(map: ConcurrentHashMap<String, ArrayDeque<Long>>) {
        val cutoff = System.currentTimeMillis() - 60_000L
        map.entries.removeIf { (_, deque) ->
            synchronized(deque) { deque.isEmpty() || deque.peekLast() < cutoff }
        }
    }

    companion object {
        const val PROXY_HEADER = "X-Warmword-Proxy"
        const val CLIENT_IP_HEADER = "X-Warmword-Client-IP"
    }

    private fun allow(
        map: ConcurrentHashMap<String, ArrayDeque<Long>>,
        key: String,
        maxRequests: Int,
        windowMs: Long,
    ): Boolean {
        val now = System.currentTimeMillis()
        val cutoff = now - windowMs
        val deque = map.computeIfAbsent(key) { ArrayDeque() }
        synchronized(deque) {
            while (deque.isNotEmpty() && deque.peekFirst() < cutoff) {
                deque.pollFirst()
            }
            if (deque.size >= maxRequests) return false
            deque.addLast(now)
            return true
        }
    }
}

class CallerIdentityFilter(
    private val authService: AuthService,
    private val props: WarmwordProperties,
) : OncePerRequestFilter() {

    override fun doFilterInternal(
        request: HttpServletRequest,
        response: HttpServletResponse,
        filterChain: FilterChain,
    ) {
        if (request.requestURI.startsWith("/api/")) {
            val cookies = request.cookies.orEmpty()
            val rawSession = cookies.firstOrNull { it.name == AuthController.SESSION_COOKIE }?.value
            val user = authService.resolveSessionUser(rawSession)

            var rawGuest = cookies.firstOrNull { it.name == AuthController.GUEST_COOKIE }?.value
            if (rawGuest.isNullOrBlank() || rawGuest.length < 16) {
                rawGuest = authService.generateOpaqueToken()
                // Lax: the UI calls the API same-origin through the Pages proxy, so cookies
                // never need to travel on cross-site requests (CSRF protection is disabled).
                val guestCookie = ResponseCookie.from(AuthController.GUEST_COOKIE, rawGuest)
                    .httpOnly(true)
                    .secure(props.cookieSecure)
                    .sameSite("Lax")
                    .path("/")
                    .maxAge(Duration.ofDays(365))
                    .build()
                response.addHeader(HttpHeaders.SET_COOKIE, guestCookie.toString())
            }

            val guestHash = authService.sha256Hex(rawGuest)
            request.setAttribute(CallerContext.ATTR, CallerIdentity(user = user, guestTokenHash = guestHash))
        }
        filterChain.doFilter(request, response)
    }
}

@Configuration
class WebAndSecurityConfig(
    private val props: WarmwordProperties,
) : WebMvcConfigurer {

    @Bean
    fun passwordEncoder(): PasswordEncoder = BCryptPasswordEncoder()

    @Bean
    fun corsConfigurationSource(): CorsConfigurationSource {
        val config = CorsConfiguration()
        config.allowedOrigins = props.corsOrigins.split(",").map { it.trim() }.filter { it.isNotEmpty() }
        config.allowedMethods = listOf("GET", "POST", "OPTIONS")
        config.allowedHeaders = listOf("Content-Type", "Accept", "X-Requested-With")
        config.allowCredentials = true
        config.maxAge = 3600L

        val source = UrlBasedCorsConfigurationSource()
        source.registerCorsConfiguration("/api/**", config)
        return source
    }

    @Bean
    fun securityFilterChain(http: HttpSecurity, authService: AuthService): SecurityFilterChain {
        http
            .cors { it.configurationSource(corsConfigurationSource()) }
            .csrf { it.disable() }
            .sessionManagement { it.sessionCreationPolicy(SessionCreationPolicy.STATELESS) }
            .headers { headers ->
                headers.frameOptions { it.deny() }
                headers.contentSecurityPolicy {
                    it.policyDirectives(
                        "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; " +
                            "img-src 'self' data:; connect-src 'self'; object-src 'none'; " +
                            "base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
                    )
                }
            }
            .authorizeHttpRequests { auth ->
                auth.anyRequest().permitAll()
            }
            .addFilterBefore(RateLimitFilter(props), UsernamePasswordAuthenticationFilter::class.java)
            .addFilterAfter(CallerIdentityFilter(authService, props), RateLimitFilter::class.java)

        return http.build()
    }

    override fun addResourceHandlers(registry: ResourceHandlerRegistry) {
        val webPath = Path.of(props.webDir).toAbsolutePath().normalize()
        if (Files.exists(webPath)) {
            val uriLocation = webPath.toUri().toString().let { if (it.endsWith("/")) it else "$it/" }
            registry.addResourceHandler("/**")
                .addResourceLocations(uriLocation)
        }
    }

    override fun addViewControllers(registry: ViewControllerRegistry) {
        registry.addViewController("/").setViewName("forward:/index.html")
        registry.addViewController("/impressum").setViewName("forward:/impressum.html")
    }
}
