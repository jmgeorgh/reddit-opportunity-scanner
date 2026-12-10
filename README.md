# Reddit Opportunity Scanner

On-demand CLI that scans Reddit for recurring small-business pain points and
recommends scrappy, solo-founder-buildable SaaS opportunities, with the evidence
behind each one.

Reddit evidence is a starting hypothesis, not validation: before building, talk to
5–10 businesses that have the problem.

## How it works

1. **Sweep.** Every post in each subreddit for the last `--days` comes from the free
   public [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift) Reddit archive,
   listed by date. No keyword search (the archive's search is loose and times out) and no
   Reddit API app (Reddit's self-serve app creation is closed).
2. **Triage.** Claude Haiku reads every post's title and opening in batches and flags the
   ones describing an operational problem. This replaces keyword lists, so "is there an
   app", "tired of" and "wish there were" are all caught.
3. **Deep read.** For flagged posts the comment thread is fetched and Haiku extracts the
   problem, a short "who: problem" summary, whether the author has the problem or is
   selling a fix, a 0–3 money signal with a quote, commenters who say "same here", and
   tools people mention. Promoters and off-target posts are dropped.
4. **Cluster and tier.** Voyage embeddings group the short summaries. Each cluster counts
   distinct **people** (posters plus "same here" commenters), subreddits, weeks and money
   signals, and gets a tier:
   - **Strong:** ≥8 people, ≥2 subreddits, ≥3 weeks, ≥1 money signal. Can be recommended.
   - **Emerging:** ≥3 people across ≥2 posts. Shown as "needs validation".
   - **Lead:** fewer. Listed only.
5. **Recommend.** Claude Sonnet proposes solutions for Strong and Emerging clusters,
   checks competition with a short web search, and picks up to 3 (or none).
6. **Report.** Starts with a Coverage block: posts scanned per subreddit, what failed,
   what is still queued.

Everything is cached in `data/scanner.db`, so each run only fetches and reads what is new
and the sample grows across runs. `--max-extract` caps new deep reads per run; the rest
wait for the next run and the report says how many.

Arctic Shift is a free, best-effort community service: requests are spaced about a second
apart and retried when it is busy. Scores and comment counts read 0 or 1 until a post is
about 36 hours old, and comment threads are re-read once a post is two days old.

## Setup

1. Get an Anthropic API key (`ANTHROPIC_API_KEY`) and a Voyage AI API key (`VOYAGE_API_KEY`).
2. `cp .env.example .env` and fill in the values.
3. `uv sync`

## Run

```bash
set -a && source .env && set +a
uv run python -m scanner.cli                      # default subreddits, last 30 days
uv run python -m scanner.cli --subreddits HVAC,CleaningBusiness --days 60
uv run python -m scanner.cli --since 2026-10-01 --until 2026-11-15   # a fixed date range
```

`--since` and `--until` are inclusive UTC dates. With only `--until`, the window is the
`--days` before it. A range outside what has already been swept also sweeps the gap
between them, because coverage is kept as one contiguous range per subreddit.

The report is written to `reports/scan-YYYY-MM-DD.md`. Useful flags: `--days`, `--since`, `--until`,
`--max-extract`, `--workers`, `--strong-people`, `--emerging-people`, `--similarity`,
`--db`, `--output`.

The first run over the default 20 subreddits is the slow one: it lists every post in the
window and triages all of them. Later runs only process what is new.

## Tests

```bash
uv run pytest -q && uv run ruff check .
```

All network services (archive, Anthropic, Voyage, web search) are replaced by fakes in the
tests, so they run offline and cost nothing.

## Data source and responsible use

- This tool does not call Reddit. Posts and comments come from
  [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift), a free community archive
  of public Reddit data run by volunteers. Keep the built-in pacing (about one request a
  second) and don't run many scans in parallel. If you rely on the tool, consider supporting
  the project.
- It is meant for personal market research. You are responsible for complying with
  [Reddit's User Agreement](https://redditinc.com/policies/user-agreement), its
  [Public Content Policy](https://support.reddithelp.com/hc/en-us/articles/26410290525844-Public-Content-Policy)
  and Arctic Shift's terms in how you use the data.
- Don't redistribute the cached data (`data/`) or publish reports (`reports/`). Reports
  quote posts and link to their authors; both folders are gitignored for that reason.
- Post and comment text is sent to Anthropic and Voyage AI for analysis, under your own
  API keys and their terms.

## Contributing

Issues and pull requests are welcome. Please include tests (`tests/` has fakes for every
external service) and keep `ruff` clean. Ideas that would help most: better subreddit
lists for specific industries, other evidence sources, and cheaper runs.

## License

MIT. See [LICENSE](LICENSE).

