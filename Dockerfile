# Stage 1: Build Kotlin + Spring Boot fat JAR
FROM eclipse-temurin:21-jdk-alpine AS build
WORKDIR /workspace/backend

COPY backend/gradlew backend/settings.gradle.kts backend/build.gradle.kts ./
COPY backend/gradle ./gradle
RUN chmod +x gradlew && ./gradlew dependencies --no-daemon

COPY backend/src ./src
RUN ./gradlew bootJar --no-daemon -x test

# Stage 2: Minimal JRE 21 production image with language packs & static UI
FROM eclipse-temurin:21-jre-alpine
WORKDIR /app

RUN addgroup -S warmword && adduser -S warmword -G warmword
COPY --from=build /workspace/backend/build/libs/*.jar /app/app.jar
COPY data/packs /app/data/packs
COPY web /app/web

ENV SPRING_PROFILES_ACTIVE=prod \
    WARMWORD_PACKS_DIR=/app/data/packs \
    WARMWORD_WEB_DIR=/app/web \
    PORT=8080

USER warmword
EXPOSE 8080
ENTRYPOINT ["java", "-XX:+UseSerialGC", "-Xms96m", "-Xmx270m", "-XX:MaxMetaspaceSize=112m", "-XX:ReservedCodeCacheSize=48m", "-Xss512k", "-jar", "/app/app.jar"]
