"""
backend.py — HTTP server exposing the REAL matchmaking pipeline (matchmaking.db)
AND serving the browser front end (demo_tie_branded.html) from the same server.

This is what turns the demo from "looks real" into "is real": every search in the browser
runs parse_filters() / find_matches() / build_reason() from agent.py against your actual
SQLite database, built by ingest.py + enrich.py + score.py.

Serving the HTML from this same process (instead of double-clicking the file separately)
is what makes this deployable as one website with one URL: locally it's
http://localhost:8765/, and on a host like Render it becomes
https://your-app-name.onrender.com/ — same code, no changes needed.

Only external dependency: scikit-learn (used by agent.py for TF-IDF matching).
See requirements.txt.

Local run (from the project folder, same place matchmaking.db lives):
    python3 backend.py --db matchmaking.db --port 8765
Then open http://localhost:8765/ in your browser (not the .html file directly).
Leave this terminal window running while you present; Ctrl+C stops the server.

Cloud deploy: Start Command = `python3 backend.py`
(no --port needed — reads the $PORT env var most hosts set automatically; if the
database file doesn't exist yet, it's built automatically from sample_data/members_large.csv
on first boot — see ensure_db() below.)
"""
import argparse
import json
import os
import sqlite3
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import agent  # reuses parse_filters / find_matches / build_reason / run_query as-is

DB_PATH = "matchmaking.db"
FRONTEND_FILE = "demo_tie_branded.html"


def ensure_db(db_path: str, csv_path: str = "sample_data/members_large.csv"):
    """Build the database automatically on first boot if it doesn't exist yet.
    This is what lets a fresh cloud deploy work with just a Start Command — no separate
    build step required to run ingest/enrich/score by hand."""
    if os.path.exists(db_path):
        return
    print(f"{db_path} not found — building it from {csv_path} ...")
    subprocess.run([sys.executable, "ingest.py", "--csv", csv_path, "--db", db_path], check=True)
    subprocess.run([sys.executable, "enrich.py", "--db", db_path, "--provider", "mock"], check=True)
    subprocess.run([sys.executable, "score.py", "--db", db_path], check=True)
    print("Database build complete.")


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except FileNotFoundError:
            self._send_json({"error": f"{path} not found on server"}, 404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send_json({})

    def do_GET(self):
        path = urlparse(self.path).path

        # Serve the front end itself at the root, so the whole demo is one URL.
        if path in ("/", "/demo", "/demo_tie_branded.html"):
            self._send_html(FRONTEND_FILE)
            return

        conn = sqlite3.connect(DB_PATH)
        try:
            if path == "/api/stats":
                members = conn.execute("SELECT COUNT(*) FROM members").fetchone()[0]
                companies = conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0]
                signals = conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
                sig_types = conn.execute("SELECT COUNT(DISTINCT signal_type) FROM signals").fetchone()[0]
                self._send_json({
                    "members": members, "companies": companies,
                    "signals": signals, "signal_types": sig_types,
                })
            elif path.startswith("/api/company/"):
                # Company profile modal: "Industry / Employees / Growth / Recent News /
                # Hiring / Why AI Recommended" — all assembled from data enrich.py + score.py
                # already computed, see agent.get_company_profile().
                try:
                    company_id = int(path.rsplit("/", 1)[-1])
                except ValueError:
                    self._send_json({"error": "invalid company id"}, 400)
                    return
                profile = agent.get_company_profile(conn, company_id)
                if "error" in profile:
                    self._send_json(profile, 404)
                else:
                    self._send_json(profile)
            elif path.startswith("/api/list/"):
                # Raw drill-down lists behind each stat tile ("Members Indexed", "Companies",
                # etc.) and the signal-types chip row — requested by Terrie so the stats
                # aren't just numbers, you can click through to what's actually behind them.
                list_type = path.rsplit("/", 1)[-1]
                self._send_json(self._fetch_raw_list(conn, list_type))
            else:
                self._send_json({"error": "not found"}, 404)
        finally:
            conn.close()

    def _fetch_raw_list(self, conn, list_type):
        if list_type == "members":
            rows = conn.execute(
                """SELECT m.full_name, m.company_name, m.sector, m.country, m.role_title
                   FROM members m ORDER BY m.full_name LIMIT 500"""
            ).fetchall()
            return {"type": "members",
                    "items": [{"name": r[0], "company": r[1], "sector": r[2],
                               "country": r[3], "role": r[4]} for r in rows]}
        elif list_type == "companies":
            rows = conn.execute(
                """SELECT c.company_name, c.industry, c.hq_country, c.employee_count_est,
                          s.activity_score, s.growth_trend
                   FROM companies c LEFT JOIN scores s ON s.company_id = c.company_id
                   ORDER BY c.company_name LIMIT 500"""
            ).fetchall()
            return {"type": "companies",
                    "items": [{"company": r[0], "industry": r[1], "country": r[2],
                               "employees": r[3], "activity_score": r[4], "trend": r[5]} for r in rows]}
        elif list_type == "signals":
            rows = conn.execute(
                """SELECT c.company_name, s.signal_type, s.signal_date, s.summary,
                          s.sentiment_label, s.source_type
                   FROM signals s JOIN companies c ON c.company_id = s.company_id
                   ORDER BY s.signal_date DESC LIMIT 500"""
            ).fetchall()
            return {"type": "signals",
                    "items": [{"company": r[0], "signal_type": r[1], "date": r[2],
                               "summary": r[3], "sentiment": r[4], "source": r[5]} for r in rows]}
        elif list_type == "signal_types":
            # Distinct signal types with counts — this is what powers the drill-down chip
            # row so the person can fine-tune a search to only companies with a given
            # signal type (e.g. "offsite_travel") on record, per Terrie's request.
            rows = conn.execute(
                """SELECT signal_type, COUNT(*) FROM signals
                   GROUP BY signal_type ORDER BY COUNT(*) DESC"""
            ).fetchall()
            return {"type": "signal_types",
                    "items": [{"signal_type": r[0], "count": r[1]} for r in rows]}
        else:
            return {"error": f"unknown list type '{list_type}'"}

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/query":
            self._handle_query()
        elif path == "/api/chat":
            self._handle_chat()
        else:
            self._send_json({"error": "not found"}, 404)

    def _handle_query(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send_json({"error": "invalid JSON"}, 400)
            return

        query_text = payload.get("query", "")
        requester_id = payload.get("requester_id", 1)
        signal_types = payload.get("signal_types", [])
        if not isinstance(signal_types, list):
            signal_types = []
        clean_signal_types = [s for s in signal_types if isinstance(s, str) and s in agent.ALL_SIGNAL_TYPES]

        conn = sqlite3.connect(DB_PATH)
        try:
            # LLM_PARSER_ENABLED is an explicit opt-in via environment variable (set it on
            # Render, or export it locally) — keeps "does this call an external API" a
            # deliberate deploy-time choice rather than something that silently turns on
            # just because a key happens to be present. agent.parse_filters_smart() falls
            # back to the keyword parser automatically if this is off or the call fails.
            use_llm = os.environ.get("LLM_PARSER_ENABLED", "false").lower() == "true"
            filters, results = agent.run_query(conn, requester_id, query_text, top_n=10, use_llm=use_llm,
                                                manual_signal_types=clean_signal_types)
            self._send_json({"filters": filters, "results": results})
        except Exception as e:
            self._send_json({"error": str(e)}, 500)
        finally:
            conn.close()

    def _handle_chat(self):
        """The real 'Ask AI' endpoint: one turn of the multi-turn conversational agent.
        The browser resends the whole conversation history each call (this process holds
        no session state between requests) and gets back either a clarifying question
        (results: null) or a reply plus a fresh set of ranked matches."""
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send_json({"error": "invalid JSON"}, 400)
            return

        message = payload.get("message", "")
        history = payload.get("history", [])
        requester_id = payload.get("requester_id", 1)

        if not isinstance(history, list):
            history = []
        # keep only well-formed {role, content} string entries — never trust client input
        # blindly into the LLM message list.
        clean_history = [
            {"role": h.get("role"), "content": h.get("content")}
            for h in history
            if isinstance(h, dict) and h.get("role") in ("user", "assistant")
            and isinstance(h.get("content"), str)
        ]

        signal_types = payload.get("signal_types", [])
        if not isinstance(signal_types, list):
            signal_types = []
        clean_signal_types = [s for s in signal_types if isinstance(s, str) and s in agent.ALL_SIGNAL_TYPES]

        conn = sqlite3.connect(DB_PATH)
        try:
            # Same explicit opt-in as /api/query — the chat agent only calls the Anthropic
            # API if LLM_PARSER_ENABLED=true is set; otherwise agent.chat_turn() falls back
            # to the deterministic keyword agent (always searches immediately, no
            # clarifying questions), same fallback contract as everywhere else in agent.py.
            use_llm = os.environ.get("LLM_PARSER_ENABLED", "false").lower() == "true"
            result = agent.chat_turn(conn, requester_id, clean_history, message,
                                      use_llm=use_llm, top_n=10, manual_signal_types=clean_signal_types)
            self._send_json(result)
        except Exception as e:
            self._send_json({"error": str(e)}, 500)
        finally:
            conn.close()

    def log_message(self, format, *args):
        print(f"[backend] {self.address_string()} - {format % args}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="matchmaking.db")
    parser.add_argument("--port", type=int, default=8765,
                         help="Ignored if the $PORT environment variable is set (most cloud hosts set this).")
    parser.add_argument("--host", default="0.0.0.0",
                         help="0.0.0.0 so the server is reachable from outside the container/machine, not just itself.")
    args = parser.parse_args()

    global DB_PATH
    DB_PATH = args.db
    port = int(os.environ.get("PORT", args.port))

    ensure_db(DB_PATH)

    server = ThreadingHTTPServer((args.host, port), Handler)
    print(f"Matchmaking backend running at http://{args.host}:{port}")
    print(f"Serving data from: {DB_PATH}")
    print(f"Open http://localhost:{port}/ in your browser now. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
