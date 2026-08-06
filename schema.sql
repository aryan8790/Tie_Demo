-- TiE/EO Matchmaking Engine — Schema
-- Design notes:
--   * "members" holds only what the org already gives you (name, company, sector, country).
--   * "companies" and "signals" hold ENRICHED public data, kept separate from raw member
--     records so you can prove exactly what came from the org vs. what your pipeline added.
--   * "signals" is an append-only event log (news, hiring, funding, partnerships) rather than
--     a single mutable "score" column — this is what lets you show *evidence* for a ranking,
--     not just a black-box number.
--   * "matches" stores the output of a query, so results are auditable and reusable.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS members (
    member_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name       TEXT NOT NULL,
    org             TEXT NOT NULL,             -- 'TiE Tokyo' or 'EO Tokyo' etc.
    email           TEXT,
    sector          TEXT,
    country         TEXT,
    company_name    TEXT,
    role_title      TEXT,                      -- e.g. Founder, CEO
    profile_form_json TEXT,                    -- raw JSON blob of whatever profile form fields exist
    created_at      TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS companies (
    company_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    company_name    TEXT NOT NULL UNIQUE,
    website         TEXT,
    hq_country      TEXT,
    industry        TEXT,
    employee_count_est INTEGER,
    last_enriched_at TEXT
);

CREATE TABLE IF NOT EXISTS member_company_link (
    member_id       INTEGER REFERENCES members(member_id),
    company_id      INTEGER REFERENCES companies(company_id),
    PRIMARY KEY (member_id, company_id)
);

-- Append-only enrichment events. source_type distinguishes evidence quality.
CREATE TABLE IF NOT EXISTS signals (
    signal_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id      INTEGER REFERENCES companies(company_id),
    signal_type     TEXT NOT NULL,   -- 'news' | 'hiring' | 'funding' | 'partnership' | 'contract_win'
    signal_date     TEXT NOT NULL,   -- ISO date of the underlying event, not ingestion date
    source_url      TEXT,
    source_type     TEXT,            -- 'company_site' | 'news_outlet' | 'job_board' | 'press_release'
    summary         TEXT,
    weight          REAL DEFAULT 1.0, -- editable per signal_type in score.py
    sentiment_score REAL,             -- -1.0 (negative) .. 1.0 (positive), from sentiment.py
    sentiment_label TEXT,             -- 'positive' | 'neutral' | 'negative'
    ingested_at     TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS scores (
    company_id      INTEGER PRIMARY KEY REFERENCES companies(company_id),
    activity_score  REAL,
    growth_trend    TEXT,   -- 'rising' | 'stable' | 'declining'
    last_scored_at  TEXT
);

-- Every agent query + its results, so Terrie/you can review what was asked and returned.
CREATE TABLE IF NOT EXISTS query_log (
    query_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    requester_member_id INTEGER REFERENCES members(member_id),
    query_text      TEXT NOT NULL,
    parsed_filters_json TEXT,
    run_at          TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS query_results (
    query_id        INTEGER REFERENCES query_log(query_id),
    rank            INTEGER,
    member_id       INTEGER REFERENCES members(member_id),
    reason          TEXT,   -- human-readable evidence summary shown to requester
    PRIMARY KEY (query_id, rank)
);
