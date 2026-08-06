"""
agent.py — The "log in and ask in plain English" layer Terrie described.

Pipeline:
    plain-English request
        -> parse_filters_smart()    (tries call_llm_parser() first — a real Anthropic API
                                      call — and falls back to the deterministic keyword
                                      parser, parse_filters(), on any failure: no API key,
                                      network error, bad model output. Always returns
                                      something usable.)
        -> HARD filter companies on structured fields (country / sector / min_employees)
        -> TF-IDF cosine-similarity RANK the surviving companies against the free-text query
           (industry-standard keyword/semantic matching — see TfidfMatcher below)
        -> blend that relevance score with the sentiment-adjusted activity_score from score.py
        -> return top N with a human-readable "reason" built from actual signal evidence,
           each signal tagged with its sentiment label
        -> log the query + results (and which parser handled it) to query_log / query_results
           for auditability

Design choice: structured filters are parsed into an explicit dict BEFORE hitting the
database, and TF-IDF only re-ranks WITHIN that filtered set — this holds whether the
parser was the LLM or the keyword fallback, since call_llm_parser()'s output is validated
against the same fixed vocabulary (_validate_llm_filters()) before it's used anywhere. This
means the agent can never "improvise" a raw SQL query or free-text search across the whole
table from untrusted input — it can only select from a fixed set of filter fields plus a
bounded similarity computation, which is what keeps a privately-hosted agent safe from
doing something unexpected against proprietary data, even when an LLM is in the loop.

Set ANTHROPIC_API_KEY in the environment to enable the LLM parser; without it, this runs
exactly as before on keyword matching alone (see PoC/demo use, no API key required).

Usage:
    python3 agent.py --db matchmaking.db --requester-id 1 \\
        --query "Asia-Pacific software company owners with more than 100 staff, looking for off-sites"
"""
import argparse
import json
import re
import sqlite3

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REGION_KEYWORDS = {
    "asia-pacific": ["Japan", "Singapore", "Hong Kong", "South Korea", "Australia", "China", "India"],
    "japan": ["Japan"],
    "singapore": ["Singapore"],
}

ALL_COUNTRIES = ["Japan", "Singapore", "Hong Kong", "South Korea", "Australia", "China",
                  "India", "Taiwan", "Thailand", "Indonesia", "Vietnam", "Malaysia"]

SECTOR_KEYWORDS = ["software", "healthcare", "travel", "logistics", "real estate", "finance"]

# Must match enrich.py's MockProvider signal_type values. Used to validate any
# signal_types filter (from the keyword parser, the LLM tool, or a manual UI
# drill-down) before it ever reaches SQL.
ALL_SIGNAL_TYPES = ["hiring", "news", "funding", "partnership", "contract_win",
                     "offsite_travel", "patent_ip", "japan_visit"]

# Phrases that imply "I care about off-site / incentive travel activity" even though
# they don't name a country or sector — this is the exact case Terrie flagged
# (a travel agency looking for companies that run staff/customer off-sites).
OFFSITE_PHRASES = ["off-site", "offsite", "off site", "incentive travel", "incentive trip",
                    "retreat", "staff trip", "team trip"]

PATENT_PHRASES = ["patent", "proprietary technology", "unique technology", "ip portfolio",
                   "intellectual property"]

# --- Seniority ranking, for Terrie's "founder level or at very least director level" ---
# Deliberately rule-based and transparent, same philosophy as score.py's activity formula:
# every member's role_title maps to one of three tiers so a request can filter to
# "founder" or "director-and-above" contacts without a black-box classifier.
SENIORITY_TIERS = {
    3: ["founder & ceo", "founder", "co-founder"],
    2: ["ceo", "managing director", "president"],
    1: ["cto", "coo"],
}
MIN_SENIORITY_LEVEL = {"founder": 3, "director": 2}  # "director" also accepts founder-tier (>= 2)


def seniority_rank(role_title: str) -> int:
    """3 = founder-tier, 2 = CEO/director-tier, 1 = other C-suite, 0 = unknown/not senior."""
    if not role_title:
        return 0
    rt = role_title.strip().lower()
    for tier, titles in SENIORITY_TIERS.items():
        if rt in titles:
            return tier
    return 0


def parse_filters(query_text: str) -> dict:
    """
    Default lightweight parser (no external API needed). Good enough for a PoC demo.
    For the real deployment, replace this body with call_llm_parser(query_text) below,
    which asks an LLM to return the same structured dict from richer free text.
    """
    q = query_text.lower()
    filters = {"countries": [], "sectors": [], "min_employees": None, "signal_types": [],
               "min_seniority": None}

    for region, countries in REGION_KEYWORDS.items():
        if region in q:
            filters["countries"].extend(countries)

    for country in ALL_COUNTRIES:
        if country.lower() in q:
            filters["countries"].append(country)

    filters["countries"] = sorted(set(filters["countries"]))

    for sector in SECTOR_KEYWORDS:
        if sector in q:
            filters["sectors"].append(sector)

    if any(p in q for p in OFFSITE_PHRASES):
        filters["signal_types"].append("offsite_travel")
    if any(p in q for p in PATENT_PHRASES):
        filters["signal_types"].append("patent_ip")

    if "founder level" in q or "founder-run" in q or "founder run" in q:
        filters["min_seniority"] = "founder"
    elif "director level" in q or "director-run" in q:
        filters["min_seniority"] = "director"

    m = re.search(r"more than (\d+)\s*staff", q) or re.search(r"(\d+)\+\s*staff", q)
    if m:
        filters["min_employees"] = int(m.group(1))

    return filters


def call_llm_parser(query_text: str) -> dict:
    """
    Production-quality parser: asks an LLM to turn arbitrary free text into the exact
    same {countries, sectors, min_employees} shape parse_filters() produces.

    Safety property this preserves: the LLM's output is a STRUCTURED FILTER, never a
    query itself. It is validated against ALL_COUNTRIES / SECTOR_KEYWORDS below before
    it's allowed anywhere near fetch_candidates()'s SQL — so even if the model returns
    something malformed, hallucinated, or adversarially prompted, the worst case is a
    bad filter value getting dropped, never a new code path or raw SQL. Only the
    free-text query itself is sent to the API; no member/company data leaves this
    process from this function.

    Raises on any failure (no API key, network error, bad JSON, schema violation) so
    callers can fall back to parse_filters() — see parse_filters_smart().
    """
    import os
    from anthropic import Anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    client = Anthropic(api_key=api_key)
    prompt = f'''Extract search filters from this member-matching request.
Respond with ONLY a JSON object, no other text, with exactly these keys:
  "countries": list of strings, chosen only from {ALL_COUNTRIES}
  "sectors": list of strings, chosen only from {SECTOR_KEYWORDS}
  "min_employees": integer or null
  "signal_types": list of strings, chosen only from {ALL_SIGNAL_TYPES} — include "offsite_travel"
    if the request is about companies that run staff/customer off-sites, retreats, or
    incentive travel; include "patent_ip" if it mentions unique/valuable patents or IP.
  "min_seniority": "founder", "director", or null — "founder" if the request wants founder-level
    contacts specifically; "director" if it wants at least director/CEO level.

If the request says "Asia-Pacific" or "APAC", include all of: {ALL_COUNTRIES[:7]}.
If a field isn't mentioned, use an empty list (or null for min_employees/min_seniority).

Request: "{query_text}"'''

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    parsed = json.loads(raw)

    return _validate_llm_filters(parsed)


def _validate_llm_filters(parsed: dict) -> dict:
    """
    Hard schema check on whatever the LLM returned. Anything outside the known,
    fixed vocabulary of countries/sectors is silently dropped rather than passed
    through — this is what stops the parser from ever becoming a way to inject
    arbitrary filter values or fields into the downstream SQL query.
    """
    if not isinstance(parsed, dict):
        raise ValueError("LLM parser did not return a JSON object")

    countries = parsed.get("countries") or []
    sectors = parsed.get("sectors") or []
    signal_types = parsed.get("signal_types") or []
    min_employees = parsed.get("min_employees")
    min_seniority = parsed.get("min_seniority")

    if not isinstance(countries, list) or not isinstance(sectors, list) or not isinstance(signal_types, list):
        raise ValueError("LLM parser returned malformed countries/sectors/signal_types")

    clean_countries = sorted({c for c in countries if isinstance(c, str) and c in ALL_COUNTRIES})
    clean_sectors = [s for s in sectors if isinstance(s, str) and s in SECTOR_KEYWORDS]
    clean_signal_types = sorted({t for t in signal_types if isinstance(t, str) and t in ALL_SIGNAL_TYPES})
    clean_min_seniority = min_seniority if min_seniority in MIN_SENIORITY_LEVEL else None

    if min_employees is not None:
        try:
            min_employees = int(min_employees)
            if min_employees < 0:
                min_employees = None
        except (TypeError, ValueError):
            min_employees = None

    return {"countries": clean_countries, "sectors": clean_sectors, "min_employees": min_employees,
            "signal_types": clean_signal_types, "min_seniority": clean_min_seniority}


def parse_filters_smart(query_text: str, use_llm: bool = True) -> tuple:
    """
    Tries the LLM parser first (handles richer free text like "expanding into
    Southeast Asia" without needing exact keyword matches), and falls back to the
    deterministic keyword parser on any failure — missing API key, network error,
    bad model output — so the agent always returns *something* usable, and a
    demo/offline environment with no API key still works exactly as before.

    Returns (filters, parser_used) so the caller/UI can be honest about which
    parser actually produced the result.
    """
    if use_llm:
        try:
            return call_llm_parser(query_text), "llm"
        except Exception:
            pass
    return parse_filters(query_text), "keyword"


def fetch_candidates(conn: sqlite3.Connection, filters: dict):
    """
    HARD structured filter step. Returns every member/company row that satisfies
    country / sector / min_employees / signal_types, with no ranking applied yet —
    ranking is TF-IDF's job. min_seniority is applied in Python below (small dataset,
    and it depends on the free-text role_title rather than a clean enum column).
    """
    query = """
        SELECT m.member_id, m.full_name, m.company_name, c.company_id,
               s.activity_score, s.growth_trend, c.hq_country, c.industry, c.employee_count_est,
               m.role_title
        FROM members m
        JOIN companies c ON m.company_name = c.company_name
        LEFT JOIN scores s ON s.company_id = c.company_id
        WHERE 1=1
    """
    params = []
    if filters.get("countries"):
        placeholders = ",".join("?" for _ in filters["countries"])
        query += f" AND c.hq_country IN ({placeholders})"
        params.extend(filters["countries"])
    if filters.get("sectors"):
        # naive substring match on industry/sector field
        clauses = " OR ".join("LOWER(c.industry) LIKE ?" for _ in filters["sectors"])
        query += f" AND ({clauses})"
        params.extend(f"%{s}%" for s in filters["sectors"])
    if filters.get("min_employees"):
        query += " AND c.employee_count_est >= ?"
        params.append(filters["min_employees"])
    if filters.get("signal_types"):
        # only keep companies that have at least one signal of a requested type —
        # this is the "signal types drill-down" Terrie asked for, e.g. only show
        # companies with an offsite_travel signal on record.
        placeholders = ",".join("?" for _ in filters["signal_types"])
        query += f" AND c.company_id IN (SELECT DISTINCT company_id FROM signals WHERE signal_type IN ({placeholders}))"
        params.extend(filters["signal_types"])

    rows = conn.execute(query, params).fetchall()

    min_seniority = filters.get("min_seniority")
    if min_seniority in MIN_SENIORITY_LEVEL:
        required = MIN_SENIORITY_LEVEL[min_seniority]
        rows = [r for r in rows if seniority_rank(r[9]) >= required]

    return rows


def company_profile_text(conn: sqlite3.Connection, company_id: int, industry: str, hq_country: str) -> str:
    """
    Build the text document TF-IDF matches the query against: sector/country plus
    the company's most recent public signal summaries. This is what lets a query like
    "looking for off-sites" or "partnership opportunities" surface companies whose
    recent news actually mentions off-sites/expansion/partnerships, not just a
    hardcoded keyword list.
    """
    rows = conn.execute(
        """SELECT summary FROM signals WHERE company_id = ?
           ORDER BY signal_date DESC LIMIT 5""",
        (company_id,),
    ).fetchall()
    signal_text = " ".join(r[0] for r in rows)
    return f"{industry or ''} {hq_country or ''} {signal_text}".strip()


def rank_by_tfidf(query_text: str, candidates: list) -> dict:
    """
    Industry-standard TF-IDF + cosine-similarity keyword/semantic matching.
    Returns {company_id: similarity_score in [0, 1]}. Falls back to all-zero
    similarity (pure activity-score ranking) if the corpus is degenerate
    (e.g. every doc empty, or fewer than 2 non-empty docs).
    """
    if not candidates:
        return {}
    docs = [text for _, text in candidates]
    non_empty = sum(1 for d in docs if d.strip())
    if non_empty < 1:
        return {cid: 0.0 for cid, _ in candidates}

    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        matrix = vectorizer.fit_transform([query_text] + docs)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    except ValueError:
        # e.g. vocabulary ends up empty after stop-word removal
        return {cid: 0.0 for cid, _ in candidates}

    return {cid: float(sim) for (cid, _), sim in zip(candidates, sims)}


def _normalize(values: dict) -> dict:
    if not values:
        return {}
    vals = list(values.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return {k: 0.5 for k in values}  # all equal -> neutral
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def _fetch_signal_type_presence(conn: sqlite3.Connection, company_ids: list, signal_type: str) -> set:
    if not company_ids:
        return set()
    placeholders = ",".join("?" for _ in company_ids)
    rows = conn.execute(
        f"SELECT DISTINCT company_id FROM signals WHERE signal_type = ? AND company_id IN ({placeholders})",
        [signal_type, *company_ids],
    ).fetchall()
    return {r[0] for r in rows}


def _fetch_japan_visit_texts(conn: sqlite3.Connection, company_ids: list) -> dict:
    if not company_ids:
        return {}
    placeholders = ",".join("?" for _ in company_ids)
    rows = conn.execute(
        f"SELECT company_id, summary FROM signals WHERE signal_type = 'japan_visit' AND company_id IN ({placeholders})",
        company_ids,
    ).fetchall()
    out = {}
    for cid, summary in rows:
        out.setdefault(cid, []).append((summary or "").lower())
    return out


REGULAR_VISIT_HINTS = ["regular", "again", "annual", "quarterly", "returned"]


def compute_attractiveness_scores(conn: sqlite3.Connection, company_ids: list, company_industry: dict,
                                   company_role_titles: dict, norm_activity: dict) -> dict:
    """
    Transparent, rule-based "how attractive is this company as a target, relative to the
    others in this result set" score — what Terrie asked for: high growth/profit signal,
    unique IP or sector control, founder-run, senior enough contact, and a Japan-visit
    pattern that suggests they're a live target to bid for (regular visitor) rather than
    someone who already came once and is unlikely to repeat soon.

    Deliberately additive and weighted (not a black-box model), same philosophy as
    score.py's activity formula, so every ranking can be explained by which components
    contributed. Returns {company_id: 0..1}, normalized RELATIVE TO THIS CANDIDATE SET —
    i.e. "attractiveness in relation to each other", not an absolute score.
    """
    if not company_ids:
        return {}

    patent_set = _fetch_signal_type_presence(conn, company_ids, "patent_ip")
    japan_visit_texts = _fetch_japan_visit_texts(conn, company_ids)

    raw = {}
    for cid in company_ids:
        industry = (company_industry.get(cid) or "").lower()
        role_titles = company_role_titles.get(cid, [])

        growth_component = norm_activity.get(cid, 0.0)  # already recency+sentiment-weighted (score.py)
        patent_component = 1.0 if cid in patent_set else 0.0
        # "software companies or specific market sector control or unique patents"
        sector_component = 1.0 if "software" in industry else (0.5 if patent_component else 0.0)
        founder_component = 1.0 if any(seniority_rank(rt) == 3 for rt in role_titles) else 0.0
        seniority_component = max((seniority_rank(rt) for rt in role_titles), default=0) / 3.0

        visit_texts = japan_visit_texts.get(cid, [])
        if not visit_texts:
            visit_component = 0.5  # no signal either way — neutral
        elif any(h in t for t in visit_texts for h in REGULAR_VISIT_HINTS):
            visit_component = 1.0  # comes to Japan regularly -> live target to bid for
        else:
            visit_component = 0.2  # already made a one-off visit -> unlikely to repeat soon

        raw[cid] = (
            0.35 * growth_component + 0.20 * patent_component + 0.15 * sector_component +
            0.15 * founder_component + 0.05 * seniority_component + 0.10 * visit_component
        )

    return _normalize(raw)


def find_matches(conn: sqlite3.Connection, filters: dict, query_text: str, top_n: int = 5,
                  relevance_weight: float = 0.5):
    """
    Two-stage matching:
      1. fetch_candidates() — hard structured filter (country / sector / min_employees /
                              signal_types / min_seniority)
      2. rank_by_tfidf()    — keyword/semantic relevance of the free-text query against
                              each candidate company's sector+country+recent-signals text
    Final ranking blends normalized TF-IDF relevance with normalized (sentiment-adjusted)
    activity_score, so a company that's both a good keyword match AND currently active
    outranks one that's only one or the other. A separate, transparent "attractiveness"
    score (see compute_attractiveness_scores) is also attached to each result for display —
    it doesn't change the ranking, it's an additional lens on the same candidate set.
    """
    rows = fetch_candidates(conn, filters)
    if not rows:
        return []

    candidates = []
    row_by_company = {}
    company_industry = {}
    company_role_titles = {}
    for (member_id, full_name, company_name, company_id, activity_score,
         trend, hq_country, industry, employee_count_est, role_title) in rows:
        text = company_profile_text(conn, company_id, industry, hq_country)
        candidates.append((company_id, text))
        row_by_company.setdefault(company_id, []).append(
            (member_id, full_name, company_name, activity_score, trend)
        )
        company_industry[company_id] = industry
        company_role_titles.setdefault(company_id, []).append(role_title)

    similarity = rank_by_tfidf(query_text, candidates)
    norm_sim = _normalize(similarity)
    norm_activity = _normalize({cid: (row_by_company[cid][0][3] or 0.0) for cid in row_by_company})
    attractiveness = compute_attractiveness_scores(
        conn, list(row_by_company.keys()), company_industry, company_role_titles, norm_activity,
    )

    scored = []
    for cid, members in row_by_company.items():
        combined = relevance_weight * norm_sim.get(cid, 0.0) + (1 - relevance_weight) * norm_activity.get(cid, 0.0)
        for member_id, full_name, company_name, activity_score, trend in members:
            scored.append({
                "member_id": member_id, "full_name": full_name, "company_name": company_name,
                "company_id": cid, "activity_score": activity_score, "trend": trend,
                "match_score": round(similarity.get(cid, 0.0), 3),
                "combined_score": combined,
                "attractiveness_score": round(attractiveness.get(cid, 0.5) * 100),
            })

    scored.sort(key=lambda r: r["combined_score"], reverse=True)
    return scored[:top_n]


def build_reason(conn: sqlite3.Connection, company_id: int) -> str:
    rows = conn.execute(
        """SELECT signal_type, summary, sentiment_label FROM signals
           WHERE company_id = ? ORDER BY signal_date DESC LIMIT 2""",
        (company_id,),
    ).fetchall()
    if not rows:
        return "No recent public signals found."
    return "; ".join(
        f"[{t}/{sent or 'neutral'}] {summ}" for t, summ, sent in rows
    )


def _clean_summary(summary: str, company_name: str) -> str:
    """Strip the 'CompanyName: ' prefix enrich.py adds, so bullets read naturally."""
    prefix = f"{company_name}: "
    return summary[len(prefix):] if summary.startswith(prefix) else summary


def build_reason_bullets(conn: sqlite3.Connection, company_id: int, company_name: str,
                          filters: dict, match_score: float) -> list:
    """
    Turn raw signal evidence into short, plain-English "recommended because" bullets —
    the same underlying evidence build_reason() uses, just phrased for a person reading
    a recommendation instead of an evidence log. Still fully traceable: every bullet
    comes directly from a signals row or a matched filter, nothing is invented.
    """
    rows = conn.execute(
        """SELECT signal_type, summary, sentiment_label FROM signals
           WHERE company_id = ? ORDER BY signal_date DESC LIMIT 4""",
        (company_id,),
    ).fetchall()

    bullets = []

    if filters.get("countries"):
        bullets.append(f"Matches your region filter ({', '.join(filters['countries'][:3])})")
    if filters.get("sectors"):
        bullets.append(f"Sector matches your request ({', '.join(filters['sectors'])})")
    if filters.get("signal_types"):
        bullets.append(f"Has a recent {', '.join(filters['signal_types'])} signal on record")
    if match_score and match_score > 0.15:
        bullets.append("Recent activity closely matches the wording of your request")

    seen_text = set()
    for sig_type, summary, sentiment in rows:
        text = _clean_summary(summary, company_name)
        if sentiment == "negative" or not text or text in seen_text:
            continue  # don't use negative or duplicate evidence as a reason to recommend
        seen_text.add(text)
        bullets.append(text[:1].upper() + text[1:])
        if len(bullets) >= 5:
            break

    if not bullets:
        bullets.append("No recent public signals found for this company.")
    return bullets[:5]


def get_company_profile(conn: sqlite3.Connection, company_id: int, filters: dict = None,
                         match_score: float = 0.0) -> dict:
    """
    Full profile for the "Company Summary" modal shown when a name is clicked in the UI.
    Pulls everything from data already computed by enrich.py / score.py — no new
    computation, just assembled for display.
    """
    row = conn.execute(
        """SELECT c.company_name, c.industry, c.hq_country, c.employee_count_est,
                  s.activity_score, s.growth_trend
           FROM companies c LEFT JOIN scores s ON s.company_id = c.company_id
           WHERE c.company_id = ?""",
        (company_id,),
    ).fetchone()
    if not row:
        return {"error": "company not found"}
    company_name, industry, hq_country, employee_count, activity_score, growth_trend = row

    signal_rows = conn.execute(
        """SELECT signal_type, signal_date, summary, sentiment_label, source_type
           FROM signals WHERE company_id = ? ORDER BY signal_date DESC LIMIT 8""",
        (company_id,),
    ).fetchall()

    news, hiring = [], []
    for sig_type, sig_date, summary, sentiment, source_type in signal_rows:
        entry = {
            "date": sig_date,
            "summary": _clean_summary(summary, company_name),
            "sentiment": sentiment or "neutral",
            "source_type": source_type,
        }
        if sig_type == "hiring":
            hiring.append(entry)
        else:
            news.append(entry)

    bullets = build_reason_bullets(conn, company_id, company_name, filters or {}, match_score)

    return {
        "company_id": company_id,
        "company_name": company_name,
        "industry": industry,
        "hq_country": hq_country,
        "employee_count": employee_count,
        "growth_trend": growth_trend or "stable",
        "activity_score": activity_score,
        "recent_news": news[:5],
        "hiring_signals": hiring[:5],
        "why_recommended": bullets,
    }


def _build_output_rows(conn: sqlite3.Connection, filters: dict, query_text: str, top_n: int) -> list:
    """
    Shared row-building helper used by both the one-shot run_query() and the
    multi-turn chat_turn() agent, so the two entry points can never drift apart
    in what a "match" looks like to the front end.
    """
    results = find_matches(conn, filters, query_text, top_n)
    output = []
    for rank, r in enumerate(results, start=1):
        reason = build_reason(conn, r["company_id"])
        bullets = build_reason_bullets(conn, r["company_id"], r["company_name"], filters, r["match_score"])
        output.append({
            "rank": rank, "member_id": r["member_id"], "name": r["full_name"], "company": r["company_name"],
            "company_id": r["company_id"],
            "activity_score": r["activity_score"], "trend": r["trend"],
            "match_score": r["match_score"],
            # combined_score is already a 0..1 blend of relevance + activity (see find_matches);
            # surfaced as a plain percentage since that reads far more clearly than a raw score.
            "overall_match": round(max(0.0, min(1.0, r["combined_score"])) * 100),
            # relative attractiveness (growth, IP, sector, founder-run, seniority, Japan-visit
            # pattern) — see compute_attractiveness_scores(). Separate lens from overall_match.
            "attractiveness_score": r.get("attractiveness_score"),
            "reason": reason,
            "why_recommended": bullets,
        })
    return output


def _log_and_search(conn: sqlite3.Connection, requester_member_id: int, query_text: str,
                     filters: dict, parser_used: str, top_n: int) -> list:
    """Log the query, run the two-stage search, log each result row, commit. Used by
    both run_query() and chat_turn() so every search — one-shot or chat-driven — is
    equally auditable in query_log / query_results."""
    cur = conn.execute(
        "INSERT INTO query_log (requester_member_id, query_text, parsed_filters_json) VALUES (?, ?, ?)",
        (requester_member_id, query_text, json.dumps({**filters, "_parser_used": parser_used})),
    )
    query_id = cur.lastrowid
    output = _build_output_rows(conn, filters, query_text, top_n)
    for row in output:
        conn.execute(
            "INSERT INTO query_results (query_id, rank, member_id, reason) VALUES (?, ?, ?, ?)",
            (query_id, row["rank"], row["member_id"], row["reason"]),
        )
    conn.commit()
    return output


def run_query(conn: sqlite3.Connection, requester_member_id: int, query_text: str, top_n: int = 5,
              use_llm: bool = True, manual_signal_types: list = None):
    filters, parser_used = parse_filters_smart(query_text, use_llm=use_llm)
    if manual_signal_types:
        # A signal-types chip the person clicked directly in the UI always applies,
        # regardless of what the parser did or didn't pick up from the free text —
        # this is the drill-down control Terrie asked for.
        filters["signal_types"] = sorted(set(filters.get("signal_types") or []) | set(manual_signal_types))
    output = _log_and_search(conn, requester_member_id, query_text, filters, parser_used, top_n)
    filters_with_meta = {**filters, "parser_used": parser_used}
    return filters_with_meta, output


# ---------------------------------------------------------------------------
# Real multi-turn conversational agent — "Ask AI" chat, not a one-shot search.
#
# chat_turn() gives the model a search_members TOOL rather than a fixed pipeline
# step. On each turn the model decides, based on the whole conversation so far,
# whether it already knows enough to search or should ask one short clarifying
# question first — the same judgment call a human matchmaker would make. This is
# what makes it an actual agent instead of a search box with a chat skin.
#
# Same safety property as call_llm_parser(): the model can only ever emit a
# STRUCTURED filter + free-text query through the tool schema below (validated
# against the fixed country/sector vocabulary before it touches SQL) — it can
# never issue a raw query against the database, whether it's parsing one-shot
# text or holding a multi-turn conversation.
# ---------------------------------------------------------------------------

SEARCH_MEMBERS_TOOL = {
    "name": "search_members",
    "description": (
        "Search the TiE/EO member database for members whose company matches the given "
        "filters and free-text intent. Call this as soon as you have enough to run a useful "
        "search — every field is optional except search_query, and the search degrades "
        "gracefully with fewer filters (it just returns a broader set of candidates). If the "
        "request describes MORE THAN ONE distinct target group (e.g. 'partners' vs 'clients', "
        "or 'suppliers' vs 'buyers'), call this tool ONCE PER GROUP in the same turn, each with "
        "its own segment_label and its own filters — don't try to cram two different kinds of "
        "target into one call."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "segment_label": {
                "type": "string",
                "description": (
                    "Short label for what this particular call is searching for, e.g. "
                    "'Potential Partners' or 'Potential Clients'. Only needs to be distinctive "
                    "if you're making more than one search_members call this turn; otherwise "
                    "something simple like 'Matches' is fine."
                ),
            },
            "countries": {
                "type": "array",
                "items": {"type": "string", "enum": ALL_COUNTRIES},
                "description": (
                    "HQ countries to filter to, e.g. ['Japan','Singapore']. Omit or leave "
                    "empty for any country. If the person says 'Asia-Pacific' or 'APAC', "
                    "include the main APAC countries from the enum."
                ),
            },
            "sectors": {
                "type": "array",
                "items": {"type": "string", "enum": SECTOR_KEYWORDS},
                "description": "Industry sectors to filter to. Omit or leave empty for any sector.",
            },
            "min_employees": {
                "type": "integer",
                "description": "Minimum employee count filter. Omit entirely if not mentioned.",
            },
            "signal_types": {
                "type": "array",
                "items": {"type": "string", "enum": ALL_SIGNAL_TYPES},
                "description": (
                    "Only include companies with at least one recent signal of these types. "
                    "Use 'offsite_travel' for companies that run staff/customer off-sites, "
                    "retreats, or incentive travel. Use 'patent_ip' for companies described as "
                    "having unique or highly valuable patents/IP. Use 'japan_visit' to require "
                    "some signal about visiting Japan (check the result's evidence for whether "
                    "it reads as a one-off visit or a regular/repeat pattern — a regular visitor "
                    "is a better live target to bid for than someone who already visited once). "
                    "Omit or leave empty for any signal type."
                ),
            },
            "min_seniority": {
                "type": "string",
                "enum": ["founder", "director"],
                "description": (
                    "'founder' to require a founder-level contact specifically; 'director' to "
                    "require at least director/CEO level. Omit if seniority wasn't mentioned."
                ),
            },
            "search_query": {
                "type": "string",
                "description": (
                    "A short free-text phrase capturing the intent behind THIS group's search, "
                    "e.g. 'expanding into Southeast Asia', 'high growth software company with "
                    "unique patents', 'looking for off-site venues'. Used to rank companies by "
                    "how well their recent public activity matches this intent — always include "
                    "this even if filters are empty."
                ),
            },
        },
        "required": ["search_query"],
    },
}


# ---------------------------------------------------------------------------
# Web search enrichment layer
# Uses Anthropic's built-in web_search tool to enrich each matched company
# with live public data: news, founder profiles, LinkedIn, Crunchbase, etc.
# Only called when LLM_PARSER_ENABLED=true and ANTHROPIC_API_KEY is set.
# Falls back silently (returns empty dict) if search fails for any reason.
# ---------------------------------------------------------------------------

WEB_ENRICH_SYSTEM = """You are a business research assistant. You will be given a company name
and a founder/director name. Search for recent public information about them and return a JSON
object with exactly these keys:
  "company_summary": 1-2 sentence description of what the company does today
  "growth_signals": list of up to 3 short strings — recent funding, revenue growth, valuation, expansion news
  "japan_connection": string or null — any evidence they have visited Japan, plan to, or have Japan operations
  "leadership_profile": 1 sentence about the named person's background and seniority
  "offsite_likelihood": "high" | "medium" | "low" — likelihood this company spends on incentive/offsite travel based on signals
  "sources": list of up to 3 URLs you found useful

Return ONLY valid JSON, no markdown fences, no preamble."""


def web_enrich_company(company_name: str, person_name: str) -> dict:
    """
    Search the web for live public signals about a company and its founder/director.
    Returns a dict with enrichment fields, or {} on any failure.
    Called per matched company after DB results are assembled.
    """
    import os
    try:
        from anthropic import Anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return {}

        client = Anthropic(api_key=api_key)
        query = (
            f'Research this company and person for a business matchmaking report:\n'
            f'Company: {company_name}\n'
            f'Person: {person_name}\n\n'
            f'Find: recent news, funding rounds, growth signals, Japan business connections, '
            f'incentive/offsite travel spending history, and the person\'s seniority/background. '
            f'Return the JSON object described in the system prompt.'
        )

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=800,
            system=WEB_ENRICH_SYSTEM,
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            messages=[{"role": "user", "content": query}],
        )

        # Extract the final text block (after tool use)
        text_blocks = [b for b in response.content if hasattr(b, "type") and b.type == "text"]
        if not text_blocks:
            return {}

        raw = text_blocks[-1].text.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception:
        return {}


def enrich_results_with_web(results: list, top_n: int = 5) -> list:
    """
    Takes the top_n DB results and appends web enrichment data to each.
    Enriches in parallel using threads to keep latency reasonable.
    Returns the same list with a 'web_enrichment' key added to each item.
    """
    import concurrent.futures

    def enrich_one(r):
        data = web_enrich_company(r.get("company", ""), r.get("name", ""))
        r["web_enrichment"] = data
        return r

    enriched = results[:top_n]
    rest = results[top_n:]

    use_web = os.environ.get("WEB_ENRICH_ENABLED", "false").lower() == "true"
    if not use_web:
        for r in enriched:
            r["web_enrichment"] = {}
        return enriched + rest

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        enriched = list(ex.map(enrich_one, enriched))

    return enriched + rest


# ---------------------------------------------------------------------------
# Updated system prompt — now references web enrichment in card display
# ---------------------------------------------------------------------------

CHAT_SYSTEM_PROMPT = f"""You are the AI matchmaking assistant embedded in the TiE Global member portal.
A logged-in member is chatting with you to find other members worth meeting.

How to behave:
- Be warm, concise, and conversational — a couple of sentences per turn, not a report.
- If the member's message already gives you enough to search on (a region, a sector, or an \
intent like "expanding", "hiring", "looking for partners"), call the search_members tool right \
away. Don't interrogate them turn after turn chasing a "perfect" query — a partial filter is \
fine, since search_members degrades gracefully with fewer filters.
- Only ask a clarifying question first if the message is genuinely too vague to search on at \
all (e.g. just a greeting, or "help me find someone" with no other detail). Ask at most one \
short question, then search on the next message.
- Dense, multi-part requests are normal — read the whole message carefully and pull out every \
distinct criterion mentioned (region, sector, growth/profit signals, IP/patents, founder-run, \
seniority of contact, signal types like off-sites or Japan-visit patterns) into the filters, \
rather than defaulting to just the first thing mentioned. If the person describes more than one \
distinct target group in the same message (e.g. companies to partner WITH vs. companies to sell \
TO), make one search_members call per group as instructed in the tool description, so each group \
gets its own clearly-labeled set of results.
- After the search_members call(s) return, you'll be shown the matches found for each group, \
including an attractiveness_score (0-100) and web_enrichment data from live public searches. \
Write a brief, natural framing of what was found (a few sentences, covering each group if \
there's more than one). The match cards render separately below your message — don't re-list \
every result, and never invent a member, company, or fact that isn't in the tool result.
- If web_enrichment is present for a result, weave in the live signals naturally in your \
framing — e.g. mention if a company recently raised funding or has Japan connections.
- Known sectors: {SECTOR_KEYWORDS}. Known countries: {ALL_COUNTRIES}. Known signal types: \
{ALL_SIGNAL_TYPES}.
"""


def _chat_turn_keyword(conn: sqlite3.Connection, requester_member_id: int, user_message: str,
                        top_n: int, manual_signal_types: list = None) -> dict:
    """Fallback: keyword parser, no LLM, no web enrichment."""
    filters = parse_filters(user_message)
    if manual_signal_types:
        filters["signal_types"] = sorted(set(filters.get("signal_types") or []) | set(manual_signal_types))
    output = _log_and_search(conn, requester_member_id, user_message, filters, "keyword-chat", top_n)
    for r in output:
        r["web_enrichment"] = {}

    if not output:
        reply = (
            "I couldn't find anyone matching that in the current sample data — try mentioning "
            "a region (e.g. Japan, Singapore) or a sector (e.g. software, healthcare, real estate)."
        )
    else:
        top_names = ", ".join(r["name"] for r in output[:3])
        reply = (
            f"Here's what I found based on that — {len(output)} match(es), including {top_names}. "
            f"Take a look at the cards below for why each one was suggested."
        )
    return {
        "reply": reply, "results": output,
        "filters": {**filters, "parser_used": "keyword-chat"}, "mode": "keyword",
        "segments": [{"label": "Matches", "filters": {**filters, "parser_used": "keyword-chat"}, "results": output}],
    }


def _chat_turn_llm(conn: sqlite3.Connection, requester_member_id: int, history: list,
                    user_message: str, top_n: int, manual_signal_types: list = None) -> dict:
    """
    Real multi-turn agent turn with Claude + web search enrichment.
    1. Claude decides to search_members (possibly multiple segments)
    2. DB results assembled per segment
    3. Web enrichment appended to top results per segment
    4. Claude writes a framing reply grounded in real results + web signals
    """
    import os
    from anthropic import Anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    client = Anthropic(api_key=api_key)

    messages = [{"role": h["role"], "content": h["content"]} for h in history]
    messages.append({"role": "user", "content": user_message})

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=800,
        system=CHAT_SYSTEM_PROMPT,
        tools=[SEARCH_MEMBERS_TOOL],
        messages=messages,
    )

    tool_uses = [b for b in response.content if b.type == "tool_use"]
    preamble = " ".join(b.text.strip() for b in response.content if b.type == "text" and b.text.strip())

    if not tool_uses:
        return {
            "reply": preamble or "Could you tell me a bit more about who you're looking to meet?",
            "results": None, "filters": None, "segments": None, "mode": "llm",
        }

    segments = []
    tool_results_content = []

    for tool_use in tool_uses:
        raw = tool_use.input or {}
        filters = _validate_llm_filters({
            "countries": raw.get("countries"),
            "sectors": raw.get("sectors"),
            "min_employees": raw.get("min_employees"),
            "signal_types": raw.get("signal_types"),
            "min_seniority": raw.get("min_seniority"),
        })
        if manual_signal_types:
            filters["signal_types"] = sorted(set(filters.get("signal_types") or []) | set(manual_signal_types))
        search_query = raw.get("search_query") or user_message
        label = raw.get("segment_label") or "Matches"

        output = _log_and_search(conn, requester_member_id, search_query, filters, "llm-chat", top_n)

        # ── Web enrichment: search public web for each top result ──
        output = enrich_results_with_web(output, top_n=min(5, top_n))

        segments.append({"label": label, "filters": {**filters, "parser_used": "llm-chat"}, "results": output})

        tool_results_content.append({
            "type": "tool_result",
            "tool_use_id": tool_use.id,
            "content": json.dumps({
                "segment_label": label,
                "result_count": len(output),
                "results": [
                    {
                        "name": r["name"], "company": r["company"],
                        "overall_match": r["overall_match"],
                        "attractiveness_score": r["attractiveness_score"],
                        "trend": r["trend"],
                        "why_recommended": r["why_recommended"],
                        "web_enrichment": r.get("web_enrichment", {}),
                    }
                    for r in output
                ],
            }),
        })

    messages.append({"role": "assistant", "content": response.content})
    messages.append({"role": "user", "content": tool_results_content})

    followup = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=600,
        system=CHAT_SYSTEM_PROMPT,
        tools=[SEARCH_MEMBERS_TOOL],
        messages=messages,
    )
    followup_text = " ".join(b.text.strip() for b in followup.content if b.type == "text" and b.text.strip())
    if not followup_text:
        total = sum(len(s["results"]) for s in segments)
        followup_text = (
            f"I found {total} match(es) across {len(segments)} group(s) — see the cards below for details."
            if total else "I didn't find any matches for that in the current sample data — "
                          "want to try a different region or sector?"
        )

    return {
        "reply": followup_text,
        "results": segments[0]["results"] if segments else [],
        "filters": segments[0]["filters"] if segments else None,
        "segments": segments,
        "mode": "llm",
    }



def chat_turn(conn: sqlite3.Connection, requester_member_id: int, history: list, user_message: str,
              use_llm: bool = True, top_n: int = 5, manual_signal_types: list = None) -> dict:
    """
    One turn of the real multi-turn "Ask AI" agent.

    history: list of {"role": "user"|"assistant", "content": str} from prior turns in THIS
        conversation (plain text only — the UI/backend resends the whole history each call,
        since this process holds no session state between HTTP requests).
    manual_signal_types: signal-type chips the person clicked directly in the UI drill-down
        (see ALL_SIGNAL_TYPES) — always applied on top of whatever the parser inferred.
    Returns: {"reply": str, "results": list|None, "filters": dict|None, "mode": "llm"|"keyword"}
        results/filters are None when the agent asked a clarifying question instead of searching.

    Falls back to the deterministic keyword agent (always searches, no clarifying questions)
    on any LLM failure — missing API key, network error, bad output — same fallback contract
    as parse_filters_smart(), so this always returns something usable.
    """
    if use_llm:
        try:
            return _chat_turn_llm(conn, requester_member_id, history, user_message, top_n,
                                   manual_signal_types=manual_signal_types)
        except Exception:
            pass
    return _chat_turn_keyword(conn, requester_member_id, user_message, top_n,
                               manual_signal_types=manual_signal_types)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="matchmaking.db")
    parser.add_argument("--requester-id", type=int, required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--no-llm", action="store_true",
                         help="Skip the LLM parser and use keyword matching only")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    filters, results = run_query(conn, args.requester_id, args.query, args.top_n,
                                  use_llm=not args.no_llm)

    print(f"Parsed filters ({filters['parser_used']} parser): {filters}\n")
    if not results:
        print("No matches found.")
    for r in results:
        print(f"#{r['rank']} {r['name']} — {r['company']} "
              f"(activity_score={r['activity_score']}, trend={r['trend']}, match_score={r['match_score']})")
        print(f"    reason: {r['reason']}\n")


if __name__ == "__main__":
    main()
