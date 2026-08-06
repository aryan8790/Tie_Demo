"""
enrich.py — Attach public "signal" events (news, hiring, funding, partnerships) to each
company already in the database.

IMPORTANT SOURCING NOTE
------------------------
Scraping platforms like LinkedIn directly violates their Terms of Service and carries real
legal risk (LinkedIn has litigated this repeatedly). Build enrichment on sources that are
actually fine to pull from at scale:
    - Company's own website / press page (public, no ToS issue)
    - Licensed news APIs (e.g. a news-search API you pay for / register for)
    - Official job-board APIs that allow programmatic access (many do; check each one's terms)
    - Public company registries (e.g. gov't corporate registries) for incorporation/size data
    - Press-release wire services (PR Newswire, Business Wire, etc.)

This script is written as pluggable "providers" — swap MockProvider for a RealNewsProvider /
RealJobsProvider once you've picked and registered for compliant data sources. That's a config
change, not a rewrite.

Usage:
    python3 enrich.py --db matchmaking.db --provider mock
"""
import argparse
import random
import sqlite3
from datetime import datetime, timedelta

from sentiment import score_sentiment


class SignalProvider:
    """Base interface. Real providers (news API, job board API, etc.) implement this."""

    def get_signals(self, company_name: str, industry: str):
        """Return a list of dicts: signal_type, signal_date, source_url, source_type, summary, weight"""
        raise NotImplementedError


class MockProvider(SignalProvider):
    """
    Deterministic fake data so the pipeline can be demoed/tested without any live API keys
    or network access. Replace with a real provider before using on actual member data.
    """

    # Mostly positive/neutral templates (real activity signals skew positive by nature —
    # companies that are growing generate more of these events), plus a handful of
    # negative ones so sentiment scoring and the "declining" trend path both get exercised.
    SIGNAL_TEMPLATES = [
        ("hiring", "job_board", "Posted {n} new engineering roles in the last quarter", 1.2),
        ("news", "news_outlet", "Featured in local press for regional expansion", 1.0),
        ("funding", "press_release", "Announced a new funding round and record growth", 2.0),
        ("partnership", "company_site", "Announced a strategic partnership with a major client", 1.5),
        ("contract_win", "news_outlet", "Won a notable new client contract", 1.3),
        ("news", "news_outlet", "Recognized with an industry award for innovation", 1.1),
        ("hiring", "job_board", "Significantly expanding the team with {n} open roles", 1.2),
        ("news", "news_outlet", "Reported strong quarterly results and profitable growth", 1.4),
        # a minority of negative/neutral events, weighted lower so they don't dominate
        ("news", "news_outlet", "Announced a round of layoffs amid restructuring", 0.9),
        ("news", "news_outlet", "Facing a lawsuit and regulatory investigation", 0.8),
        ("news", "news_outlet", "Delayed product launch due to weak demand", 0.7),
        # Off-site / incentive travel signals — requested by Terrie so the travel-agency
        # use case (finding companies that run staff/customer off-sites or incentive trips)
        # has real evidence to match against. Sourced from job listings and social posts
        # for now (LinkedIn/Facebook, per his note), since that's where this kind of
        # activity actually gets announced publicly.
        ("offsite_travel", "job_board", "Job listing mentions an annual company off-site retreat as a benefit", 1.1),
        ("offsite_travel", "linkedin", "Posted a hiring ad highlighting company off-site trips for staff", 1.2),
        ("offsite_travel", "linkedin", "Leadership post about an upcoming staff incentive trip abroad", 1.3),
        ("offsite_travel", "facebook", "Shared photos from a recent staff off-site retreat", 1.1),
        ("offsite_travel", "news_outlet", "Announced an international incentive travel program to reward top customers", 1.6),
        ("offsite_travel", "company_site", "Case study describing an off-site event held for partners and clients", 1.3),
        # Patent / unique-IP signals — Terrie's "unique and highly valuable patents" criterion
        # for judging how attractive a target company is.
        ("patent_ip", "news_outlet", "Granted a new patent for a proprietary core technology", 1.7),
        ("patent_ip", "company_site", "Highlighted a unique, patent-protected product feature on the company site", 1.4),
        ("patent_ip", "press_release", "Filed for international patent protection on a key innovation", 1.5),
        # Japan-visit-frequency signals — lets the pipeline distinguish "already came to Japan
        # once" (unlikely to repeat soon) from "comes to Japan regularly" (a live target to
        # bid for), per Terrie's note.
        ("japan_visit", "news_outlet", "Leadership visited Japan for a one-off business trip", 0.9),
        ("japan_visit", "linkedin", "Executive posted about a first-time visit to Tokyo for a conference", 0.9),
        ("japan_visit", "linkedin", "Team returned to Japan again this year for their annual planning offsite", 1.4),
        ("japan_visit", "news_outlet", "Company reported making regular quarterly trips to its Japan office", 1.4),
    ]

    def get_signals(self, company_name: str, industry: str):
        random.seed(company_name)  # deterministic per company for repeatable demos
        num_signals = random.randint(2, 6)
        signals = []
        for _ in range(num_signals):
            sig_type, source_type, template, weight = random.choice(self.SIGNAL_TEMPLATES)
            days_ago = random.randint(5, 400)
            signal_date = (datetime.now() - timedelta(days=days_ago)).date().isoformat()
            summary = template.format(n=random.randint(2, 15))
            signals.append({
                "signal_type": sig_type,
                "signal_date": signal_date,
                "source_url": f"https://example-source.invalid/{company_name.lower().replace(' ', '-')}",
                "source_type": source_type,
                "summary": f"{company_name}: {summary}",
                "weight": weight,
            })
        return signals


PROVIDERS = {
    "mock": MockProvider,
    # "news_api": RealNewsProvider,      # TODO: implement once you've chosen a licensed news API
    # "jobs_api": RealJobsProvider,      # TODO: implement once you've chosen a compliant job-board API
}


def enrich_all_companies(conn: sqlite3.Connection, provider: SignalProvider):
    companies = conn.execute("SELECT company_id, company_name, industry FROM companies").fetchall()
    total_signals = 0
    for company_id, company_name, industry in companies:
        signals = provider.get_signals(company_name, industry)
        for s in signals:
            sentiment = score_sentiment(s["summary"])
            conn.execute(
                """INSERT INTO signals
                   (company_id, signal_type, signal_date, source_url, source_type, summary, weight,
                    sentiment_score, sentiment_label)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (company_id, s["signal_type"], s["signal_date"], s["source_url"],
                 s["source_type"], s["summary"], s["weight"],
                 sentiment["score"], sentiment["label"]),
            )
            total_signals += 1
        conn.execute(
            "UPDATE companies SET last_enriched_at = datetime('now') WHERE company_id = ?",
            (company_id,),
        )
    conn.commit()
    return len(companies), total_signals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="matchmaking.db")
    parser.add_argument("--provider", default="mock", choices=list(PROVIDERS.keys()))
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    provider = PROVIDERS[args.provider]()
    n_companies, n_signals = enrich_all_companies(conn, provider)
    print(f"Enriched {n_companies} companies with {n_signals} signal events using '{args.provider}' provider")


if __name__ == "__main__":
    main()
