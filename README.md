# Reddit Opportunity Scanner

On-demand CLI that scans Reddit for recurring small-business pain points and
recommends scrappy, solo-founder-buildable SaaS opportunities.

## Setup

1. Register a Reddit "script" OAuth app at https://www.reddit.com/prefs/apps
   to get `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET`.
2. Get an Anthropic API key (`ANTHROPIC_API_KEY`) and a Voyage AI API key
   (`VOYAGE_API_KEY`).
3. `cp .env.example .env` and fill in the values.
4. `uv sync`

## Run

```bash
set -a && source .env && set +a
uv run python -m scanner.cli --subreddits saas,smallbusiness,sysadmin --limit 50
```

Report is written to `reports/scan-report.md` by default.
