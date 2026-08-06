# TiE/EO Matchmaking Agent — Proof of Concept

Built for: Terrie Lloyd (TiE Tokyo / EO Tokyo)
Status: **working PoC on synthetic sample data** — not yet run against real member data.

## What this is

A member logs in, types a plain-English request ("Asia-Pacific software company owners
with more than 100 staff, looking for off-sites"), and the agent returns ranked matches
from the member base along with the public evidence behind each ranking (recent hiring,
funding, contract wins, partnerships, etc.) — so the requester sees *why* someone was
suggested, not just a score.

## Architecture

```
member CSV (from org)  --ingest.py-->  SQLite DB (members, companies)
                                              |
                                        enrich.py  (pulls public signals per company:
                                              |     news, hiring, funding, partnerships —
                                              |     each signal also scored for sentiment
                                              |     by sentiment.py)
                                              v
                                        score.py   (explainable, sentiment-adjusted
                                              |     activity/growth score — recency-weighted,
                                              |     not a black box)
                                              v
                                        agent.py   (NL request -> structured filters ->
                                                     TF-IDF keyword/semantic re-ranking ->
                                                     evidence-backed, sentiment-tagged
                                                     results, fully logged)
```

Every query and its results are logged (`query_log` / `query_results` tables), so any
match the agent suggests can be reviewed and traced back to its evidence.

## Matching approach (keyword + sentiment)

`agent.py` now matches in two stages, on purpose — never one giant free-text search
against the whole table:

1. **Hard structured filters** (`fetch_candidates()`) — country, sector, and now
   `min_employees` (this was parsed before but silently unused; it's wired up now)
   narrow the candidate pool using normal SQL `WHERE` clauses.
2. **TF-IDF + cosine similarity re-ranking** (`rank_by_tfidf()`, via scikit-learn) —
   the free-text query is compared against a per-company document built from its
   sector, country, and 5 most recent signal summaries. This is the actual
   industry-standard technique for keyword/semantic relevance (not a hardcoded
   keyword list), and it's what lets a query like "looking for off-sites" or
   "recent funding" surface companies whose real signal text matches, not just
   whichever company has the highest raw activity score.

The final ranking blends normalized TF-IDF relevance with the normalized,
sentiment-adjusted activity score (`find_matches()`, `relevance_weight=0.5` by
default — tune this constant to favor keyword relevance vs. general activity).

**Sentiment** (`sentiment.py`) is a lexicon + rule-based scorer (same family as
VADER — polarity word list, negation handling, intensifiers) rather than a
pretrained model, since this dev environment has no network access to pull one and
since every other scoring step here is deliberately explainable. `enrich.py` scores
every signal's summary text at ingestion time; `score.py` uses that to weight the
activity formula (positive news boosts a company's score up to 1.5x, negative news
discounts it to as low as 0.5x); the demo UI shows a positive/neutral/negative tag
on every piece of evidence. Swap `sentiment.py`'s `score_sentiment()` for a real
model (HuggingFace pipeline, or an Anthropic API call) later — same input/output
shape, no other file needs to change.

## Why it's built this way

- **Raw member data touches only `ingest.py`.** Every other script works off derived
  `company_id`s, never the org's raw export. That keeps the one proprietary-data step
  small, isolated, and easy to audit.
- **Scoring is rule-based, not an opaque model.** `score.py` uses a transparent formula
  (recency-decayed, weighted signal sum) specifically so you can show Terrie *why* a
  company scored well — this also tends to go over better in a project defense than an
  unexplainable ML score would.
- **The agent can't run arbitrary queries against the data.** `agent.py` parses free
  text into a fixed set of filters *before* touching the database — it can widen who
  it searches for, but it can't be tricked into pulling something outside those filters.
- **Enrichment sourcing avoids ToS-risk scraping.** `enrich.py` is built as swappable
  "providers." The `MockProvider` (used below for testing) is fake data so you can build
  and demo the pipeline with zero API keys. Before running on real data, swap in
  providers backed by sources that are actually safe to use at scale: licensed news
  APIs, company press pages, job-board APIs with programmatic access terms, public
  company registries. Scraping LinkedIn directly is against their Terms of Service and
  carries real legal risk — don't build a provider around that.

## Running it (already tested in this environment)

```bash
# (Optional) regenerate the large synthetic dataset — 180 rows across 10 sectors,
# 12 APAC countries. Already included at sample_data/members_large.csv.
python3 generate_dataset.py --n 180 --out sample_data/members_large.csv --seed 42

python3 ingest.py --csv sample_data/members_large.csv --db matchmaking.db
python3 enrich.py --db matchmaking.db --provider mock
python3 score.py --db matchmaking.db
python3 agent.py --db matchmaking.db --requester-id 1 \
    --query "Asia-Pacific software company owners with more than 100 staff, looking for off-sites"
```

This ran successfully end to end against the 180-row synthetic dataset — 180 members,
180 companies, 735 signal events, all sentiment-scored, all 180 companies scored — and
returned ranked, evidence-backed, sentiment-tagged matches with TF-IDF relevance scores.
The original 6-row `sample_data/members_sample.csv` still works too, if you want a
smaller/faster smoke test.

## Before touching real TiE/EO member data

1. **Get written consent from TiE Tokyo and EO** (not just Terrie) confirming they're
   comfortable with (a) your team processing the member list, and (b) enriching it with
   public data about members/companies. Document this — it's good practice and also
   strengthens the "data governance" section of your final project report.
2. **Swap `MockProvider` for real, compliant providers** in `enrich.py` (news API,
   job-board API, company registries — see sourcing note above).
3. **Do the login walkthrough Terrie proposed** once you've validated on a small real
   sample (50–100 people), not the full ~3k list, so you're debugging on a manageable
   set first.
4. **Host privately.** This SQLite PoC is fine for development; for the pilot, move to
   a properly access-controlled DB (e.g. Postgres) on infrastructure you control, and if
   you wire in an LLM for parsing (`call_llm_parser()` in `agent.py`), make sure member
   data isn't sent to any third-party service beyond your own private API calls.

## UI update (feedback-driven)

`demo_tie_branded.html` was reworked around a chat-style "Ask AI" panel instead of a plain
search box, plus:
- "Early Proof of Concept" badge instead of "Pilot build - not yet connected"
- "Find Best Matches" button instead of "Search"
- Match score shown as **Overall Match XX%** instead of a raw activity-score number
- Clicking a name opens a **Company Summary** modal (industry, employees, growth,
  recent news, hiring, why AI recommended) — powered by a new `agent.get_company_profile()`
  and `GET /api/company/<id>` in `backend.py`
- Each result shows plain-English **"Recommended because:"** bullets
  (`agent.build_reason_bullets()`) instead of raw sentiment tags

None of the underlying pipeline changed — same filters, same TF-IDF + activity scoring,
same evidence. Only how it's parsed into percentages/bullets and presented changed.

## Live demo (for presenting to Terrie)

Three demo options are included:

- **`demo.html`** — standalone, works by double-clicking, uses hardcoded sample data.
  Good for a quick look with zero setup, but not connected to the real pipeline.
- **`demo_live.html`** — generic-styled live demo (double-click, points at `localhost:8765`).
- **`demo_tie_branded.html`** — TiE-branded live demo. This is what you want for Terrie,
  and as of this update `backend.py` serves it directly, so you don't even need to
  double-click the file — see below.

To run the live demo locally:

```bash
# 1. Build the database first if you haven't already
python3 ingest.py --csv sample_data/members_large.csv --db matchmaking.db
python3 enrich.py --db matchmaking.db --provider mock
python3 score.py --db matchmaking.db

# 2. Start the backend (leave this terminal running during the demo)
python3 backend.py --db matchmaking.db --port 8765

# 3. Open http://localhost:8765/ in your browser — backend.py now serves the branded
#    demo directly from that URL, so there's no separate .html file to open.
```

The page shows a connection indicator at the top — green dot means it's live and reading
real data from `matchmaking.db`. The stat bar and every search result come straight from
your database, so if you re-run `enrich.py` with real data later, the same page reflects
it with no code changes. `demo_tie_branded.html` additionally shows a keyword-match %
bar and a sentiment tag (positive/neutral/negative) on each piece of evidence.

## Deploying this as a real website (to present to Terrie)

Right now the demo only works on your own laptop (`localhost`). To turn it into a real
link you can send Terrie or open in a meeting, you need it hosted somewhere. The code is
already set up for this — `backend.py` now serves the front end itself (open
`http://localhost:8765/` instead of double-clicking the `.html` file, even locally), reads
the `PORT` environment variable most hosts set automatically, and auto-builds the database
on first boot if it's missing. So deploying doesn't require any extra rewriting — just
hosting.

**Recommended: [Render](https://render.com) — free tier, no credit card, browser-only setup.**

1. **Put the project on GitHub** (Render deploys from a Git repo):
   - Create a free GitHub account at github.com if you don't have one.
   - Click **"New repository"**, name it something like `tie-matchmaking-demo`, and make
     it **Public** (simplest for the free tier — nothing sensitive is in here, it's all
     synthetic data).
   - On the new repo's page, click **"uploading an existing file"** and drag in every file
     from this project folder (you don't need Git installed — GitHub's website supports
     drag-and-drop upload). Commit the upload.

2. **Create the Render web service:**
   - Sign up at render.com (free), then **New + → Web Service**.
   - Connect it to the GitHub repo you just created.
   - Set:
     - **Runtime:** Python 3
     - **Build Command:** `pip install -r requirements.txt`
     - **Start Command:** `python3 backend.py`
   - Leave everything else default and click **Create Web Service**.

3. **Wait for the first deploy** (a few minutes). Render will show build logs — you should
   see the same `Ingested 180 members...` / `Enriched...` / `Scored...` lines you saw
   locally, since the database auto-builds on first boot, followed by
   `Matchmaking backend running at http://0.0.0.0:<port>`.

4. **Your live URL** appears at the top of the Render dashboard, something like
   `https://tie-matchmaking-demo.onrender.com`. Open it — that's the whole demo, live,
   at one link. Send that link to Terrie or pull it up in your meeting.

Notes:
- Render's free tier "sleeps" a service after 15 minutes of no traffic and takes ~30-60
  seconds to wake back up on the next visit — fine for a scheduled demo, just open the
  link a minute before you actually need it.
- If you ever push new code to the GitHub repo, Render automatically redeploys.

**Faster alternative for a single live call (no hosting account needed): ngrok.**
If you just want a temporary public link for one presentation and don't want to set up
Render, you can run the backend locally as usual and use [ngrok](https://ngrok.com) to
expose it:
```
python3 backend.py --db matchmaking.db --port 8765
```
then, in a second terminal, after installing ngrok and signing up for their free tier:
```
ngrok http 8765
```
ngrok prints a public `https://...ngrok-free.app` URL that forwards to your laptop. It
only works while both your laptop and that ngrok command stay running, and the URL
changes each time you restart it on the free plan — good for "share a link during this
call," not for a permanent demo link.



## Extending `agent.py` with a real LLM parser

`parse_filters()` currently uses simple keyword matching — good enough to demo, too
rigid for production. `agent.py` includes a `call_llm_parser()` stub showing exactly
where to plug in an Anthropic API call to handle much richer free-text requests. Swap
the function call in `run_query()` once you have an API key configured.

## Files

| File | Purpose |
|---|---|
| `schema.sql` | Database schema (now includes sentiment columns on `signals`, employee count on `companies`) |
| `generate_dataset.py` | Generates a large synthetic member/company dataset for load-testing |
| `sample_data/members_large.csv` | Synthetic test data (180 members, 10 sectors, 12 countries) |
| `sample_data/members_sample.csv` | Original small synthetic test data (6 members) |
| `ingest.py` | Loads member CSV into the DB (now also captures employee counts) |
| `enrich.py` | Attaches public signal events per company, each scored for sentiment (pluggable providers) |
| `sentiment.py` | Lexicon/rule-based sentiment scorer for signal text |
| `score.py` | Computes explainable, sentiment-adjusted activity/growth scores |
| `agent.py` | NL query -> structured filters -> TF-IDF re-ranking -> evidence-backed matches, fully logged |
| `backend.py` | HTTP server exposing the live pipeline AND serving the front end — this is the deployable entry point |
| `requirements.txt` | Python dependencies to install when deploying (scikit-learn) |
| `.gitignore` | Excludes the generated `matchmaking.db` and `__pycache__` when pushing to GitHub |
| `demo_tie_branded.html` | Live demo skinned to match TiE's branding, with match-score + sentiment UI |
| `demo_live.html` | Live demo, generic styling |
| `demo.html` | Static demo with hardcoded sample data, zero setup |
