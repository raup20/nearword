package dev.warmword.api

import org.springframework.boot.autoconfigure.SpringBootApplication
import org.springframework.boot.context.properties.ConfigurationPropertiesScan
import org.springframework.boot.runApplication

@SpringBootApplication
@ConfigurationPropertiesScan
class WarmwordApiApplication

fun main(args: Array<String>) {
    runApplication<WarmwordApiApplication>(*args)
}
