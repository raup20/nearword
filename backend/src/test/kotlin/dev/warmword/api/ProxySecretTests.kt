package dev.warmword.api

import org.junit.jupiter.api.Test
import org.springframework.beans.factory.annotation.Autowired
import org.springframework.boot.test.context.SpringBootTest
import org.springframework.boot.webmvc.test.autoconfigure.AutoConfigureMockMvc
import org.springframework.test.context.TestPropertySource
import org.springframework.test.web.servlet.MockMvc
import org.springframework.test.web.servlet.get

@SpringBootTest
@AutoConfigureMockMvc
@TestPropertySource(
    properties = [
        "spring.datasource.url=jdbc:h2:mem:warmword_proxy_test;DB_CLOSE_DELAY=-1;MODE=PostgreSQL;DATABASE_TO_LOWER=TRUE;DEFAULT_NULL_ORDERING=HIGH",
        "warmword.packs-dir=../data/packs",
        "warmword.web-dir=../web",
        "warmword.proxy-secret=test-proxy-secret",
    ]
)
class ProxySecretTests {

    @Autowired lateinit var mockMvc: MockMvc

    @Test
    fun `with a proxy secret configured, direct API calls are refused`() {
        mockMvc.get("/api/v1/languages")
            .andExpect { status { isForbidden() } }
        mockMvc.get("/api/v1/languages") { header("X-Warmword-Proxy", "wrong") }
            .andExpect { status { isForbidden() } }
        mockMvc.get("/api/v1/languages") {
            header("X-Warmword-Proxy", "test-proxy-secret")
            header("X-Warmword-Client-IP", "203.0.113.7")
        }.andExpect { status { isOk() } }
        // Render's health check does not go through the proxy and must keep working
        mockMvc.get("/actuator/health").andExpect { status { isOk() } }
    }
}
