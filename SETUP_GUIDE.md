# TiE Matchmaking — VS Code Setup Guide

## Project Structure

```
tie-matchmaking/
├── demo_tie_branded.html   ← Frontend (served by backend.py)
├── backend.py              ← HTTP server + API routes
├── agent.py                ← AI matchmaking pipeline (TF-IDF + Claude)
├── ingest.py               ← Load CSV data into SQLite
├── enrich.py               ← Add signals/enrichment to companies
├── score.py                ← Compute sentiment-adjusted activity scores
├── sentiment.py            ← Sentiment helpers
├── generate_dataset.py     ← Generate synthetic sample data
├── schema.sql              ← Database schema
├── matchmaking.db          ← SQLite database (auto-built on first run)
├── members_large.csv       ← Member data CSV
├── sample_data.csv         ← Sample data
├── requirements.txt        ← Python dependencies
└── .gitignore
```

---

## Step-by-Step Setup in VS Code

### Step 1 — Open the project
1. Open VS Code
2. File → Open Folder → select the `tie-matchmaking` folder
3. You should see all the files in the Explorer panel on the left

### Step 2 — Create a Python virtual environment
Open the VS Code terminal (Ctrl + ` or Terminal → New Terminal) and run:

```bash
# Create virtual environment
python -m venv venv

# Activate it:
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt.

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

This installs: `anthropic`, `scikit-learn`, and other required packages.

### Step 4 — (First time only) Build the database
If `matchmaking.db` is NOT already in the folder, run these three commands in order:

```bash
python ingest.py --csv members_large.csv --db matchmaking.db
python enrich.py --db matchmaking.db --provider mock
python score.py --db matchmaking.db
```

If `matchmaking.db` already exists in the folder, skip this step.

### Step 5 — Run the backend server
```bash
python backend.py --db matchmaking.db --port 8765
```

You should see:
```
Matchmaking backend running at http://0.0.0.0:8765
Serving data from: matchmaking.db
Open http://localhost:8765/ in your browser now. Press Ctrl+C to stop.
```

### Step 6 — Open the app
Open your browser and go to:
```
http://localhost:8765/
```

The TiE-branded matchmaking page will load with live data from your database.

---

## Enable AI Mode (Optional)
By default the app uses keyword matching. To enable full Claude AI understanding:

```bash
# Set your Anthropic API key before starting the server:
# Windows:
set ANTHROPIC_API_KEY=your-key-here
set LLM_PARSER_ENABLED=true

# Mac/Linux:
export ANTHROPIC_API_KEY=your-key-here
export LLM_PARSER_ENABLED=true

# Then start the server:
python backend.py --db matchmaking.db --port 8765
```

---

## Daily Usage (after setup)
1. Open VS Code terminal
2. Activate venv: `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac)
3. Run: `python backend.py --db matchmaking.db --port 8765`
4. Open browser at `http://localhost:8765/`
5. Press Ctrl+C in the terminal to stop the server when done

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'sklearn'` | Run `pip install -r requirements.txt` |
| `matchmaking.db not found` | Run the 3 ingest commands in Step 4 |
| Page shows "Not connected" | Make sure backend.py is running in the terminal |
| Port 8765 already in use | Change `--port 8765` to `--port 8766` (or any free port) |
