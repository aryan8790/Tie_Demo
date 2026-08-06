# GitHub Push Guide — TiE Matchmaking

## Prerequisites
- Git installed: https://git-scm.com/download/win
- GitHub account: https://github.com
- VS Code with the project open

---

## Step 1 — Create a GitHub repository

1. Go to https://github.com/new
2. Fill in:
   - **Repository name:** `tie-matchmaking` (or any name)
   - **Visibility:** Private (recommended — contains DB and API logic)
   - **DO NOT** tick "Add README" or "Add .gitignore" (you already have them)
3. Click **Create repository**
4. GitHub shows you a page with commands — keep this tab open

---

## Step 2 — Configure Git in VS Code terminal

Open the VS Code terminal (Ctrl + `) and run:

```powershell
# Set your GitHub identity (one-time setup)
git config --global user.name "Your Name"
git config --global user.email "your@email.com"
```

---

## Step 3 — Initialise Git in your project folder

Make sure you are inside the `tie_project` folder:

```powershell
cd C:\Users\ASUS\Desktop\TIE\tie_project
```

Then run:

```powershell
git init
git add .
git commit -m "Initial commit — TiE matchmaking with web enrichment"
```

---

## Step 4 — Connect to GitHub and push

Replace `YOUR_USERNAME` with your actual GitHub username:

```powershell
git remote add origin https://github.com/YOUR_USERNAME/tie-matchmaking.git
git branch -M main
git push -u origin main
```

GitHub will ask for your username + password.
**Note:** Use a Personal Access Token as your password, not your GitHub password.
Get one at: https://github.com/settings/tokens → Generate new token (classic) → tick `repo`

---

## Step 5 — Verify

Go to `https://github.com/YOUR_USERNAME/tie-matchmaking` in your browser.
You should see all your project files listed.

---

## Daily push (after making changes)

```powershell
git add .
git commit -m "Describe what you changed"
git push
```

---

## Important: Keep secrets out of GitHub

Your `.gitignore` already excludes:
- `*.db` — the matchmaking database
- `*.env` — your API key file
- `venv/` — the Python virtual environment
- `__pycache__/`

**Never commit your ANTHROPIC_API_KEY directly into any file.**
Use environment variables or the `.env` pattern (`.env` is gitignored).

---

## Enable full AI + Web enrichment mode (environment variables)

Set these before starting the server each session:

```powershell
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "sk-ant-your-key-here"
$env:LLM_PARSER_ENABLED = "true"
$env:WEB_ENRICH_ENABLED = "true"

python backend.py --db matchmaking.db --port 8765
```

With both flags true, the chatbot will:
1. Use Claude to understand complex natural-language queries (multi-segment, founder filters, Japan-visit logic)
2. Search the live web for each matched company and append real-time signals (funding, growth, Japan connections, offsite likelihood, leadership profiles) to every result card

