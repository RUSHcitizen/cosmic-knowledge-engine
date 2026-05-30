"""
Cosmic Knowledge Retrieval Engine
A Streamlit app that answers space-related questions using live Wikipedia data.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from urllib.parse import quote

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

WIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "CosmicKnowledgeEngine/1.0 (Streamlit educational app)"

SPACE_KEYWORDS = {
    "space", "cosmos", "universe", "galaxy", "galaxies", "star", "stars",
    "planet", "planets", "moon", "moons", "sun", "solar", "astronomy",
    "astrophysics", "cosmology", "nebula", "nebulae", "black hole", "blackhole",
    "supernova", "quasar", "pulsar", "comet", "comets", "asteroid", "asteroids",
    "meteor", "meteors", "orbit", "orbital", "telescope", "nasa", "esa",
    "jupiter", "saturn", "mars", "venus", "mercury", "neptune", "uranus",
    "pluto", "exoplanet", "exoplanets", "light-year", "lightyear", "light years",
    "gravity", "gravitational", "redshift", "big bang", "dark matter",
    "dark energy", "milky way", "andromeda", "constellation", "constellations",
    "eclipse", "eclipses", "rocket", "rockets", "satellite", "satellites",
    "hubble", "james webb", "webb telescope", "iss", "spacex", "lunar",
    "martian", "interstellar", "cosmic", "celestial", "heliosphere",
    "magnetosphere", "aurora", "auroras", "kuiper", "oort", "wormhole",
    "event horizon", "singularity", "neutron", "white dwarf", "red giant",
    "protostar", "accretion", "spectroscopy", "radiation", "photon",
    "quantum", "relativity", "einstein", "hawking", "kepler", "copernicus",
    "hubble constant", "cosmic microwave", "cmb", "seti", "astrobiology",
    "habitable", "terraforming", "spacetime", "multiverse", "supernova",
    "gamma ray", "x-ray", "infrared", "ultraviolet", "radio astronomy",
}

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "just", "and",
    "but", "if", "or", "because", "until", "while", "about", "against",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "it", "its", "i", "me", "my", "we", "our", "you", "your",
    "he", "him", "his", "she", "her", "they", "them", "their", "tell",
    "explain", "describe", "define", "know", "give", "show", "find",
}

SUGGESTED_TOPICS = [
    "What is a black hole?",
    "How far is the Andromeda Galaxy from Earth?",
    "What causes a supernova?",
    "How does the James Webb Space Telescope work?",
    "What is dark matter?",
    "Why do planets orbit the Sun?",
]

READING_SPEED_WPM = 200

# ---------------------------------------------------------------------------
# Wikipedia API
# ---------------------------------------------------------------------------


def wiki_request(params: dict) -> dict:
    """Execute a Wikipedia API request with standard headers."""
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(WIKI_API, params=params, headers=headers, timeout=10)
    response.raise_for_status()
    return response.json()


def search_wikipedia(query: str, limit: int = 5) -> list[dict]:
    """Search Wikipedia for articles matching the query."""
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": limit,
        "format": "json",
    }
    data = wiki_request(params)
    return data.get("query", {}).get("search", [])


def fetch_article_text(title: str) -> str:
    """Fetch plain-text extract for a Wikipedia article title."""
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": True,
        "exsectionformat": "plain",
        "titles": title,
        "format": "json",
    }
    data = wiki_request(params)
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        if "extract" in page:
            return page["extract"]
    return ""


# ---------------------------------------------------------------------------
# Keyword extraction & space relevance
# ---------------------------------------------------------------------------


def extract_keywords(text: str) -> list[str]:
    """Extract meaningful keywords from user input."""
    text = text.lower().strip()
    # Preserve multi-word space terms before tokenizing
    for phrase in sorted(SPACE_KEYWORDS, key=len, reverse=True):
        if " " in phrase and phrase in text:
            text = text.replace(phrase, phrase.replace(" ", "_"))

    tokens = re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)?", text)
    keywords = []
    for token in tokens:
        word = token.replace("_", " ")
        if word not in STOP_WORDS and len(word) > 1:
            keywords.append(word)
    return keywords


def is_space_related(query: str, keywords: list[str]) -> bool:
    """Determine whether the query plausibly relates to space/astronomy."""
    query_lower = query.lower()

    for phrase in SPACE_KEYWORDS:
        if phrase in query_lower:
            return True

    for kw in keywords:
        if kw in SPACE_KEYWORDS:
            return True

    # Search Wikipedia with space context; accept if top results look astronomical
    search_results = search_wikipedia(f"{query} astronomy", limit=3)
    if not search_results:
        return False

    space_hits = 0
    for result in search_results:
        title_lower = result["title"].lower()
        snippet_lower = result.get("snippet", "").lower()
        combined = f"{title_lower} {snippet_lower}"
        if any(term in combined for term in SPACE_KEYWORDS):
            space_hits += 1

    return space_hits >= 1


def build_search_query(keywords: list[str], original: str) -> str:
    """Construct an optimized Wikipedia search string."""
    if keywords:
        return " ".join(keywords[:6])
    return original.strip()


def pick_best_article(query: str, keywords: list[str]) -> dict | None:
    """Search and rank Wikipedia results to find the best article."""
    primary_query = build_search_query(keywords, query)
    results = search_wikipedia(primary_query, limit=8)

    if not results:
        results = search_wikipedia(f"{query} astronomy", limit=5)

    if not results:
        return None

    keyword_set = set(keywords)

    def score_result(result: dict) -> float:
        title = result["title"].lower()
        snippet = re.sub(r"<[^>]+>", "", result.get("snippet", "")).lower()
        score = result.get("size", 0) * 0.0001

        for kw in keyword_set:
            if kw in title:
                score += 10
            if kw in snippet:
                score += 4

        for term in SPACE_KEYWORDS:
            if term in title:
                score += 2

        return score

    results.sort(key=score_result, reverse=True)
    return results[0]


# ---------------------------------------------------------------------------
# Text processing pipeline
# ---------------------------------------------------------------------------


def clean_text(raw: str) -> str:
    """Remove HTML, Markdown artifacts, and bracketed references."""
    text = raw

    # HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Bracketed numeric references [1], [2][3], [citation needed]
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)

    # Markdown bold/italic
    text = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", text)

    # Residual wiki markup
    text = re.sub(r"={2,}\s*([^=]+)\s*={2,}", r"\1", text)
    text = re.sub(r"\(\s*\)", "", text)

    # Whitespace normalization
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_sentences(text: str) -> list[str]:
    """Split cleaned text into distinct sentences."""
    # Split on sentence boundaries while keeping abbreviations reasonable
    chunks = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", text)
    sentences = []
    for chunk in chunks:
        chunk = chunk.strip()
        if len(chunk) >= 30 and not chunk.isupper():
            sentences.append(chunk)
    return sentences


# ---------------------------------------------------------------------------
# Relevance scoring
# ---------------------------------------------------------------------------


def score_sentence(sentence: str, keywords: list[str]) -> float:
    """Score a sentence by keyword density and coverage."""
    sentence_lower = sentence.lower()
    if not keywords:
        return 0.0

    score = 0.0
    matched = 0

    for kw in keywords:
        count = len(re.findall(re.escape(kw), sentence_lower))
        if count:
            matched += 1
            score += count * 3.0
            # Bonus for early occurrence (more likely definitional)
            idx = sentence_lower.find(kw)
            if idx != -1 and idx < 60:
                score += 2.0

    # Reward covering multiple query terms
    coverage = matched / len(keywords)
    score += coverage * 8.0

    # Prefer moderately informative sentences
    word_count = len(sentence.split())
    if 12 <= word_count <= 45:
        score += 2.0
    elif word_count > 60:
        score -= 2.0

    # Penalize list-like or navigational fragments
    if sentence_lower.startswith(("see also", "references", "external links")):
        score -= 20.0

    return score


def rank_sentences(sentences: list[str], keywords: list[str], top_n: int = 5) -> list[str]:
    """Return the top N most relevant sentences."""
    scored = [(score_sentence(s, keywords), s) for s in sentences]
    scored.sort(key=lambda x: x[0], reverse=True)

    top = []
    seen_content = set()
    for score, sentence in scored:
        if score <= 0:
            break
        # Simple dedup by first 50 chars
        key = sentence[:50].lower()
        if key not in seen_content:
            seen_content.add(key)
            top.append(sentence)
        if len(top) >= top_n:
            break

    return top


def build_answer(sentences: list[str]) -> str:
    """Assemble ranked sentences into a coherent answer paragraph."""
    if not sentences:
        return ""
    if len(sentences) == 1:
        return sentences[0]
    return " ".join(sentences)


# ---------------------------------------------------------------------------
# Text mining & analytics (post-processing only)
# ---------------------------------------------------------------------------


def compute_term_frequency(text: str, top_n: int = 10) -> dict[str, int]:
    """Return the top N most frequent non-stop-words in the text."""
    tokens = re.findall(r"[a-zA-Z]{3,}", text.lower())
    filtered = [token for token in tokens if token not in STOP_WORDS]
    return dict(Counter(filtered).most_common(top_n))


def estimate_reading_time(text: str, wpm: int = READING_SPEED_WPM) -> tuple[float, int]:
    """Estimate reading time in minutes and total word count."""
    word_count = len(re.findall(r"\b\w+\b", text))
    minutes = round(word_count / wpm, 1) if word_count else 0.0
    return minutes, word_count


def extract_cosmic_entities(text: str, limit: int = 3) -> list[dict]:
    """Extract distinct years, measurements, and proper nouns from text."""
    candidates: list[dict] = []
    seen: set[str] = set()

    measurement_pattern = (
        r"\b(\d+(?:[.,]\d+)?(?:\s*[×x]\s*10[\^⁻]?\d+)?)"
        r"\s*(light[- ]?years?|parsecs?|AU|km/s|m/s|km|million|billion|trillion|"
        r"solar masses?|M☉|ms|g/cm³|°C|K)\b"
    )
    for match in re.finditer(measurement_pattern, text, re.IGNORECASE):
        value = re.sub(r"\s+", " ", match.group(0)).strip()
        key = value.lower()
        if key not in seen:
            seen.add(key)
            candidates.append({
                "type": "Measurement",
                "value": value,
                "caption": "Quantitative cosmic data",
            })

    for match in re.finditer(r"\b(1[6-9]\d{2}|20\d{2})\b", text):
        year = match.group(1)
        if year not in seen:
            seen.add(year)
            candidates.append({
                "type": "Year",
                "value": year,
                "caption": "Historical or discovery date",
            })

    skip_proper = STOP_WORDS | {"the", "this", "that", "these", "those", "also", "however"}
    for match in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b", text):
        name = match.group(1).strip()
        if len(name) < 4 or name.lower() in skip_proper:
            continue
        key = name.lower()
        if key not in seen:
            seen.add(key)
            candidates.append({
                "type": "Entity",
                "value": name,
                "caption": "Named celestial object or concept",
            })

    # Prefer one of each type, then fill to limit
    picked: list[dict] = []
    for entity_type in ("Measurement", "Year", "Entity"):
        for item in candidates:
            if item["type"] == entity_type and item not in picked:
                picked.append(item)
                break
    for item in candidates:
        if item not in picked:
            picked.append(item)
        if len(picked) >= limit:
            break

    return picked[:limit]


# ---------------------------------------------------------------------------
# Main retrieval pipeline
# ---------------------------------------------------------------------------


def retrieve_cosmic_knowledge(query: str) -> dict:
    """
    End-to-end pipeline: validate, search, fetch, clean, score, answer.
    Returns a result dict with answer, telemetry, and error info.
    """
    start = time.perf_counter()
    result = {
        "answer": "",
        "article_title": None,
        "char_count": 0,
        "elapsed_ms": 0,
        "error": None,
        "keywords": [],
        "cleaned_text": "",
        "sentences": [],
        "term_frequency": {},
        "entities": [],
        "reading_time_min": 0.0,
        "word_count": 0,
    }

    keywords = extract_keywords(query)
    result["keywords"] = keywords

    if not is_space_related(query, keywords):
        result["error"] = "off_topic"
        result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result

    article = pick_best_article(query, keywords)
    if not article:
        result["error"] = "no_results"
        result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result

    title = article["title"]
    result["article_title"] = title

    try:
        raw_text = fetch_article_text(title)
    except requests.RequestException:
        result["error"] = "api_error"
        result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result

    if not raw_text or len(raw_text) < 100:
        result["error"] = "no_content"
        result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result

    result["char_count"] = len(raw_text)
    reading_time, word_count = estimate_reading_time(raw_text)
    result["reading_time_min"] = reading_time
    result["word_count"] = word_count

    cleaned = clean_text(raw_text)
    result["cleaned_text"] = cleaned
    result["term_frequency"] = compute_term_frequency(cleaned)
    result["entities"] = extract_cosmic_entities(cleaned)
    sentences = split_sentences(cleaned)
    result["sentences"] = sentences

    if not sentences:
        result["error"] = "no_content"
        result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result

    top_sentences = rank_sentences(sentences, keywords, top_n=5)
    if len(top_sentences) < 3 and len(sentences) >= 3:
        # Ensure at least 3 sentences when possible
        extra = [s for s in sentences if s not in top_sentences][:3 - len(top_sentences)]
        top_sentences.extend(extra)

    answer = build_answer(top_sentences[:5])
    if not answer:
        result["error"] = "no_content"
    else:
        result["answer"] = answer

    result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


def render_loading_screen(placeholder):
    """Display a full-width loading panel while retrieval runs."""
    placeholder.markdown(
        """
        <div class="loading-screen">
            <div class="loading-panel">
                <div class="loading-spinner"></div>
                <p class="loading-title">Retrieving Knowledge</p>
                <p class="loading-subtitle">Querying Wikipedia and processing article data...</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_telemetry(telemetry: dict | None):
    """Render the live Telemetry Panel in the sidebar."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("Telemetry Panel")

    if telemetry is None:
        st.sidebar.metric("Status", "Standby")
        st.sidebar.caption("Submit a query to begin data retrieval.")
        return

    st.sidebar.metric("Article Retrieved", telemetry.get("article_title") or "—")
    st.sidebar.metric("Raw Characters Parsed", f"{telemetry.get('char_count', 0):,}")
    reading_time = telemetry.get("reading_time_min", 0)
    st.sidebar.metric(
        "Est. Reading Time",
        f"{reading_time} min" if reading_time else "—",
        help=f"Based on {READING_SPEED_WPM} words per minute",
    )
    st.sidebar.metric("Execution Time", f"{telemetry.get('elapsed_ms', 0):,.1f} ms")

    keywords = telemetry.get("keywords", [])
    if keywords:
        st.sidebar.markdown("**Extracted Keywords**")
        st.sidebar.code(", ".join(keywords))

    term_freq = telemetry.get("term_frequency", {})
    if term_freq:
        with st.sidebar.expander("Text Mining Analytics", expanded=False):
            st.markdown("**Top 10 Term Frequencies**")
            chart_data = dict(sorted(term_freq.items(), key=lambda x: x[1]))
            st.bar_chart(chart_data, horizontal=True)
            st.caption("Most frequent non-stop-words in the retrieved article.")


def render_success_result(result: dict):
    """Render answer, deep-dive cards, and raw sentence explorer."""
    st.markdown("### Retrieved Knowledge")
    st.markdown(
        f'<div class="answer-box">{result["answer"]}</div>',
        unsafe_allow_html=True,
    )
    title = result["article_title"]
    wiki_url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
    st.markdown(
        f'<p class="source-link">Source: <a href="{wiki_url}" target="_blank">'
        f"Wikipedia — {title}</a></p>",
        unsafe_allow_html=True,
    )

    entities = result.get("entities", [])
    if entities:
        st.markdown("### Cosmic Deep Dive")
        st.caption("Distinct data points automatically extracted from the article text.")
        cols = st.columns(len(entities))
        for col, entity in zip(cols, entities):
            with col:
                st.metric(
                    label=entity["type"],
                    value=entity["value"],
                    help=entity["caption"],
                )
                st.caption(entity["caption"])

    sentences = result.get("sentences", [])
    if sentences:
        with st.expander("View Raw Cleaned Sentences", expanded=False):
            st.markdown(
                f"*{len(sentences)} sentences passed the length filter before relevance scoring.*"
            )
            for idx, sentence in enumerate(sentences, start=1):
                st.markdown(f"**{idx}.** {sentence}")


def append_mission_log(query: str, article_title: str):
    """Record a successful retrieval in session query history."""
    if "mission_log" not in st.session_state:
        st.session_state.mission_log = []
    st.session_state.mission_log.append({
        "query": query,
        "article": article_title,
        "timestamp": time.strftime("%H:%M:%S"),
    })


def render_mission_log():
    """Render expandable session search history at page bottom."""
    log = st.session_state.get("mission_log", [])
    with st.expander("Mission Log", expanded=False):
        if not log:
            st.caption("No successful retrievals yet this session.")
            return
        st.markdown(f"**{len(log)} entr{'y' if len(log) == 1 else 'ies'} recorded**")
        for idx, entry in enumerate(reversed(log), start=1):
            st.markdown(
                f"**#{len(log) - idx + 1}** · `{entry['timestamp']}`  \n"
                f"**Query:** {entry['query']}  \n"
                f"**Article:** {entry['article']}"
            )
            if idx < len(log):
                st.markdown("---")


def main():
    st.set_page_config(
        page_title="Cosmic Knowledge Retrieval Engine",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Minimal scientific styling
    st.markdown(
        """
        <style>
        .main-header { font-family: 'Georgia', serif; letter-spacing: 0.02em; }
        .answer-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border-left: 4px solid #38bdf8;
            padding: 1.5rem 1.75rem;
            border-radius: 8px;
            color: #e2e8f0;
            line-height: 1.7;
            font-size: 1.05rem;
        }
        .source-link { color: #7dd3fc; font-size: 0.9rem; }
        .loading-screen {
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 220px;
            margin: 2rem 0;
            border-radius: 10px;
            background: linear-gradient(135deg, #0b1220 0%, #1a2744 100%);
            border: 1px solid #334155;
        }
        .loading-panel {
            text-align: center;
            padding: 2rem;
        }
        .loading-spinner {
            width: 48px;
            height: 48px;
            margin: 0 auto 1.25rem;
            border: 3px solid #334155;
            border-top-color: #38bdf8;
            border-radius: 50%;
            animation: spin 0.9s linear infinite;
        }
        .loading-title {
            color: #e2e8f0;
            font-size: 1.25rem;
            font-weight: 600;
            margin: 0 0 0.5rem;
            letter-spacing: 0.02em;
        }
        .loading-subtitle {
            color: #94a3b8;
            font-size: 0.95rem;
            margin: 0;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Cosmic Knowledge Retrieval Engine")
    st.markdown(
        "*A dynamic astronomy knowledge system powered by live Wikipedia data.*"
    )

    with st.sidebar:
        st.header("Mission Control")
        st.markdown(
            "Enter any **space-related question** below. The engine will:\n"
            "1. Extract core keywords from your query\n"
            "2. Search Wikipedia for the most relevant article\n"
            "3. Clean and parse the raw text\n"
            "4. Rank sentences by relevance\n"
            "5. Synthesize a precise factual answer"
        )
        st.markdown("---")
        st.markdown("**Suggested Topics**")
        for topic in SUGGESTED_TOPICS:
            if st.button(topic, key=f"suggest_{topic}", use_container_width=True):
                st.session_state["query_input"] = topic

    default_query = st.session_state.get("query_input", "")
    query = st.text_input(
        "Ask the cosmos anything:",
        value=default_query,
        placeholder="e.g. What is a black hole and how does it form?",
        key="query_field",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        search_clicked = st.button("Retrieve Knowledge", type="primary", use_container_width=True)

    if "mission_log" not in st.session_state:
        st.session_state.mission_log = []

    telemetry = st.session_state.get("telemetry")
    render_sidebar_telemetry(telemetry)

    if search_clicked:
        if not query.strip():
            st.warning("Please enter a space-related question to begin retrieval.")
        else:
            loading_placeholder = st.empty()
            progress_bar = st.progress(0, text="Initializing retrieval...")
            render_loading_screen(loading_placeholder)
            progress_bar.progress(15, text="Connecting to Wikipedia...")
            time.sleep(0.15)
            progress_bar.progress(35, text="Searching and parsing article data...")
            result = retrieve_cosmic_knowledge(query.strip())
            progress_bar.progress(100, text="Retrieval complete.")
            time.sleep(0.2)
            loading_placeholder.empty()
            progress_bar.empty()

            st.session_state["telemetry"] = {
                "article_title": result.get("article_title"),
                "char_count": result.get("char_count", 0),
                "elapsed_ms": result.get("elapsed_ms", 0),
                "keywords": result.get("keywords", []),
                "reading_time_min": result.get("reading_time_min", 0),
                "word_count": result.get("word_count", 0),
                "term_frequency": result.get("term_frequency", {}),
            }
            st.session_state["last_result"] = result
            render_sidebar_telemetry(st.session_state["telemetry"])

            error = result.get("error")
            if error == "off_topic":
                st.error(
                    "**Signal not recognized.** Your query doesn't appear to be "
                    "space-related. This engine specializes in astronomy, astrophysics, "
                    "and cosmic phenomena."
                )
                st.info("**Try one of these cosmic topics instead:**")
                for topic in SUGGESTED_TOPICS:
                    st.markdown(f"- {topic}")

            elif error == "no_results":
                st.warning(
                    "**No matching archives found.** Wikipedia returned no "
                    "relevant articles for your query."
                )
                st.info("**Suggested topics to explore:**")
                for topic in SUGGESTED_TOPICS[:4]:
                    st.markdown(f"- {topic}")

            elif error == "api_error":
                st.error(
                    "**Communication disruption.** Unable to reach the Wikipedia API. "
                    "Please check your network connection and try again."
                )

            elif error == "no_content":
                st.warning(
                    "**Insufficient data.** An article was found but contained too "
                    "little usable text to construct an answer."
                )
                if result.get("article_title"):
                    st.markdown(
                        f"Source attempted: [{result['article_title']}]"
                        f"(https://en.wikipedia.org/wiki/{quote(result['article_title'].replace(' ', '_'))})"
                    )

            elif result.get("answer"):
                append_mission_log(query.strip(), result["article_title"])
                render_success_result(result)
            else:
                st.warning("An unexpected error occurred. Please try rephrasing your question.")

    elif st.session_state.get("last_result") and st.session_state["last_result"].get("answer"):
        render_success_result(st.session_state["last_result"])

    render_mission_log()


if __name__ == "__main__":
    main()
