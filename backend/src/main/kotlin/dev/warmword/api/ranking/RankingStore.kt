package dev.warmword.api.ranking

import dev.warmword.api.config.WarmwordProperties
import jakarta.annotation.PostConstruct
import org.slf4j.LoggerFactory
import org.springframework.stereotype.Component
import tools.jackson.core.type.TypeReference
import tools.jackson.databind.ObjectMapper
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.ConcurrentHashMap

data class ManifestGame(
    val id: Int = 0,
    val word: String = "",
)

data class PackManifest(
    val vocabSize: Int = 0,
    val vocabHash: String = "",
    val totalGames: Int = 0,
    val games: List<ManifestGame> = emptyList(),
)

data class HintMeta(
    val blocked: List<Int> = emptyList(),
    val proper: List<Int> = emptyList(),
)

data class RankingFile(
    val word: String = "",
    val vocabHash: String = "",
    val ranks: IntArray = IntArray(0),
)

data class WordRankData(
    val secretWord: String,
    val rankOrder: IntArray,     // index 0 -> vocabIdx of rank #1
    val rankByVocabIdx: IntArray // vocabIdx -> 1-based rank
)

class LanguagePack(
    val lang: String,
    val packDir: Path,
    val manifest: PackManifest,
    val vocab: List<String>,
    val wordToVocabIdx: Map<String, Int>,
    val stopwords: Set<String>,
    val aliases: Map<String, String>,
    val hintBlocked: Set<Int>,
    val properIndices: Set<Int>,
    private val mapper: ObjectMapper,
) {
    private val rankingCache = ConcurrentHashMap<String, WordRankData>()
    private val validLetterRegex = when (lang) {
        "ka" -> Regex("^[ა-ჰ]+$")
        else -> Regex("^[a-z]+$")
    }

    val totalWords: Int get() = vocab.size

    /** Secret words that currently have a ranking file; DB puzzles outside this set are retired. */
    val activeWords: Set<String> = manifest.games.map { it.word }.toSet()

    fun getRanking(secretWord: String): WordRankData =
        rankingCache.computeIfAbsent(secretWord) { loadRankingFromDisk(it) }

    private fun loadRankingFromDisk(secretWord: String): WordRankData {
        val file = packDir.resolve("rankings").resolve("$secretWord.json")
        require(Files.exists(file)) { "Missing ranking file for '$secretWord' in lang '$lang'" }
        val rf = mapper.readValue(file.toFile(), RankingFile::class.java)
        check(rf.vocabHash == manifest.vocabHash) {
            "vocabHash mismatch for $lang/$secretWord: ${rf.vocabHash} != ${manifest.vocabHash}"
        }
        check(rf.ranks.size == vocab.size) {
            "Ranking size mismatch for $lang/$secretWord: ${rf.ranks.size} != ${vocab.size}"
        }
        val byIdx = IntArray(vocab.size)
        for (i in rf.ranks.indices) {
            byIdx[rf.ranks[i]] = i + 1
        }
        return WordRankData(secretWord = secretWord, rankOrder = rf.ranks, rankByVocabIdx = byIdx)
    }

    sealed interface GuessResolution {
        data class Valid(val canonicalWord: String, val normalizedFrom: String?, val rank: Int) : GuessResolution
        data class Invalid(val code: String, val message: String) : GuessResolution
    }

    fun resolveGuess(rawInput: String, secretWord: String): GuessResolution {
        val trimmed = rawInput.trim().lowercase()
        if (trimmed.isEmpty()) {
            return GuessResolution.Invalid("EMPTY", "Please enter a word.")
        }
        if (trimmed.length > 40) {
            return GuessResolution.Invalid("TOO_LONG", "That word is too long.")
        }

        // Try closed compound normalization when spaces/hyphens are present
        var candidate = trimmed
        if (trimmed.contains(' ') || trimmed.contains('-')) {
            val joined = trimmed.replace(Regex("[\\s-]+"), "")
            if (validLetterRegex.matches(joined)) {
                val joinedCanon = aliases[joined] ?: joined
                if (wordToVocabIdx.containsKey(joinedCanon)) {
                    candidate = joined
                }
            }
        }

        if (candidate.any { it.isWhitespace() }) {
            val msg = if (lang == "ka") {
                "მხოლოდ ერთი სიტყვა შეიყვანეთ (მაგ: 'თბილისი' დასაშვებია, ორი სიტყვა — არა)."
            } else {
                "Single words only — no spaces (e.g. 'miami' is fine, 'new york' is not)."
            }
            return GuessResolution.Invalid("MULTI_WORD", msg)
        }

        if (!validLetterRegex.matches(candidate)) {
            val msg = if (lang == "ka") {
                "გამოიყენეთ მხოლოდ ქართული ასოები (ა–ჰ)."
            } else {
                "Letters only — no numbers, hyphens, or punctuation."
            }
            return GuessResolution.Invalid("INVALID_CHARS", msg)
        }

        if (stopwords.contains(candidate)) {
            val msg = if (lang == "ka") {
                "დამხმარე სიტყვები (მაგ. \"$candidate\") არ ითვლება."
            } else {
                "Common filler words like \"$candidate\" don't count."
            }
            return GuessResolution.Invalid("STOPWORD", msg)
        }

        val canonical = aliases[candidate] ?: candidate
        val vocabIdx = wordToVocabIdx[canonical]
            ?: return GuessResolution.Invalid(
                "NOT_IN_DICTIONARY",
                if (lang == "ka") "„$candidate“ ლექსიკონში არ მოიძებნა."
                else "\"$candidate\" isn't in the game dictionary."
            )

        val rankData = getRanking(secretWord)
        val rank = rankData.rankByVocabIdx[vocabIdx]
        val normalizedFrom = if (canonical != trimmed) trimmed else null
        return GuessResolution.Valid(canonicalWord = canonical, normalizedFrom = normalizedFrom, rank = rank)
    }

    fun selectHint(secretWord: String, alreadyGuessed: Set<String>, bestRankSoFar: Int?): Pair<String, Int>? {
        val rankData = getRanking(secretWord)
        val effectiveBest = bestRankSoFar ?: 600
        if (effectiveBest <= 2) return null

        val targetRank = maxOf(2, effectiveBest / 2)
        val targetVocabIdx = rankData.rankOrder[0]
        val targetIsProper = properIndices.contains(targetVocabIdx)

        fun isGiveawayDerivative(candidateWord: String, rank: Int): Boolean {
            if (rank > 60) return false
            if (secretWord.length >= 4 && (candidateWord.startsWith(secretWord) || candidateWord.endsWith(secretWord))) {
                return true
            }
            if (candidateWord.length >= 4 && (secretWord.startsWith(candidateWord) || secretWord.endsWith(candidateWord))) {
                return true
            }
            return false
        }

        for (offset in 0 until rankData.rankOrder.size) {
            for (candRank in intArrayOf(targetRank - offset, targetRank + offset)) {
                if (candRank in 2..rankData.rankOrder.size) {
                    val vIdx = rankData.rankOrder[candRank - 1]
                    val w = vocab[vIdx]
                    if (
                        !alreadyGuessed.contains(w) &&
                        !hintBlocked.contains(vIdx) &&
                        (targetIsProper || !properIndices.contains(vIdx)) &&
                        !isGiveawayDerivative(w, candRank)
                    ) {
                        return w to candRank
                    }
                }
            }
        }
        return null
    }

    fun topClosestWords(secretWord: String, count: Int = 12): List<Pair<String, Int>> {
        val rankData = getRanking(secretWord)
        val limit = minOf(count + 1, rankData.rankOrder.size)
        val out = ArrayList<Pair<String, Int>>(limit - 1)
        for (i in 1 until limit) {
            out.add(vocab[rankData.rankOrder[i]] to (i + 1))
        }
        return out
    }
}

@Component
class RankingStore(
    private val props: WarmwordProperties,
    private val mapper: ObjectMapper,
) {
    private val log = LoggerFactory.getLogger(javaClass)
    private val packs = ConcurrentHashMap<String, LanguagePack>()

    @PostConstruct
    fun reloadAll() {
        val baseDir = Path.of(props.packsDir).toAbsolutePath().normalize()
        if (!Files.exists(baseDir)) {
            log.warn("Packs directory does not exist yet: {}", baseDir)
            return
        }
        Files.list(baseDir).use { stream ->
            stream.filter { Files.isDirectory(it) }.forEach { dir ->
                val lang = dir.fileName.toString().lowercase()
                val manifestPath = dir.resolve("manifest.json")
                if (Files.exists(manifestPath)) {
                    packs[lang] = loadLanguagePack(lang, dir)
                }
            }
        }
        log.info("Loaded {} language pack(s): {}", packs.size, packs.keys)
    }

    private fun loadLanguagePack(lang: String, dir: Path): LanguagePack {
        val manifest = mapper.readValue(dir.resolve("manifest.json").toFile(), PackManifest::class.java)
        val vocab: List<String> = mapper.readValue(
            dir.resolve("vocab.json").toFile(),
            object : TypeReference<List<String>>() {}
        )
        val stopwordsList: List<String> = mapper.readValue(
            dir.resolve("stopwords.json").toFile(),
            object : TypeReference<List<String>>() {}
        )
        val rawAliases: Map<String, String> = mapper.readValue(
            dir.resolve("aliases.json").toFile(),
            object : TypeReference<Map<String, String>>() {}
        )
        val hintMetaPath = dir.resolve("hint_meta.json")
        val hintMeta = if (Files.exists(hintMetaPath)) {
            mapper.readValue(hintMetaPath.toFile(), HintMeta::class.java)
        } else {
            HintMeta()
        }

        val wordToIdx = HashMap<String, Int>(vocab.size * 4 / 3 + 4)
        vocab.forEachIndexed { idx, w -> wordToIdx[w] = idx }

        // Deduplicate canonical target strings against vocab to save heap on 512MB containers
        val aliases = HashMap<String, String>(rawAliases.size * 4 / 3 + 4)
        for ((inflected, canon) in rawAliases) {
            val idx = wordToIdx[canon]
            aliases[inflected] = if (idx != null) vocab[idx] else canon
        }

        log.info(
            "Pack [{}] ready: vocab={}, aliases={}, games={}, hash={}",
            lang, vocab.size, aliases.size, manifest.games.size, manifest.vocabHash
        )
        return LanguagePack(
            lang = lang,
            packDir = dir,
            manifest = manifest,
            vocab = vocab,
            wordToVocabIdx = wordToIdx,
            stopwords = stopwordsList.toSet(),
            aliases = aliases,
            hintBlocked = hintMeta.blocked.toSet(),
            properIndices = hintMeta.proper.toSet(),
            mapper = mapper,
        )
    }

    fun availableLanguages(): List<String> = packs.keys.sorted()

    fun getPack(lang: String): LanguagePack =
        packs[lang.lowercase()] ?: throw NoSuchElementException("Unsupported language: $lang")

    fun hasPack(lang: String): Boolean = packs.containsKey(lang.lowercase())
}
