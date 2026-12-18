# Portfolio Analytics Agent

A small agent that answers plain-English questions about a set of investment portfolios. It uses Gemini to decide how to answer each question:

- **SQL tool**: Gemini writes a read-only SQLite query, which I check and run against the data.
- **Exposure calculator**: for "what are the sector exposures of fund X" questions, I compute the breakdown in Python from the holding weights, leaving out bonds.

There is a command-line agent, a Streamlit app, an evaluation script that scores the agent against the ground-truth questions, and a test suite. The original brief is in [`TASK.md`](TASK.md).

---

## Running it

### 1. Set up a virtual environment

From the project folder:

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\Activate.ps1
```

On Windows, if PowerShell refuses to run the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. In cmd, use `.venv\Scripts\activate.bat` instead.

### 2. Install and add your key

```bash
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
```

Put your Gemini key (from [Google AI Studio](https://ai.google.dev/gemini-api/docs)) in `.env`:

```
GEMINI_API_KEY=your-api-key-here
```

Everything else has a sensible default (see [Configuration](#configuration)). I developed and tested this on Python 3.13.

### 3. Use it

| What | Command |
|---|---|
| Ask one question | `python agent.py "How many portfolios do we have in total?"` |
| Ask questions interactively | `python agent.py` (type `exit` to quit) |
| See what the agent is doing | `python agent.py -v "..."` |
| Web interface | `streamlit run app.py` |
| Score against the ground truth | `python evaluate.py` |
| Run the tests (no API key needed) | `pytest` |

Example:

```
$ python agent.py "Calculate the sector exposure breakdown for international equity"
Tool: exposure_calculator  (model: gemini-3.6-flash)
Portfolio: International Equity Fund (id 7)
Equities: 100.0% of portfolio, bonds excluded: 0.0%

          sector  exposure_pct  portfolio_weight_pct
          Energy          38.0                  38.0
      Technology          36.0                  36.0
      Automotive          15.0                  15.0
Consumer Staples          11.0                  11.0
```

---

## How it works

```mermaid
flowchart TD
    Q[Question] --> V[Check the input: empty? too long?]
    V --> C{Answered before?}
    C -- yes --> R[Return cached answer]
    C -- no --> G[Gemini picks a tool<br/>prompt has the schema + real column values]
    G -- sql_query --> S[Validate SQL<br/>compile only, read-only check]
    S --> X[Run with bound params,<br/>timeout and row limit]
    S -- invalid --> F[Send error back to Gemini once]
    X -- fails --> F
    F --> G
    G -- exposure_calculator --> E[Find the portfolio, drop bonds,<br/>sum weights by sector]
    G -- text reply --> T[Show the reply]
    X --> A[Answer]
    E --> A
    A --> K[Store in cache]
```

### Project layout

```
agent.py       the agent (PortfolioAgent) and the command-line interface
llm.py         Gemini wrapper: tool declarations, model fallback, retries
prompts.py     builds the system prompt from the live database
tools.py       the two tools: sql_query and exposure_calculator
database.py    loads the CSVs into in-memory SQLite; validates and runs queries
cache.py       in-memory cache with a size limit and expiry time
config.py      all settings (from .env) and the logging setup
evaluate.py    the evaluator (command line), also used by the app
app.py         Streamlit interface
tests/         pytest suite; runs offline with a fake model
```

Imports only go one way: `config` → `database` → `tools` → `prompts`/`llm` → `agent` → `evaluate` → `app`. The agent receives the model as a parameter, so the tests can pass in a fake and never touch the network.

### The database

When the agent starts, it builds an in-memory SQLite database from `database_schema.sql` and the CSVs in `data/`. Loading takes about 30 ms. I load the tables in foreign-key order, turn foreign keys on, and run `PRAGMA foreign_key_check` afterwards, so bad data fails at startup rather than giving wrong answers later. I also check each CSV's header against its table.

One detail mattered: by default pandas turns strings like `"NA"` or `"null"` into missing values. I told it to treat only empty cells as missing. Bonds have an empty `sector_id` and `market_cap`, and those load as proper `NULL`s.

### Choosing a tool

I declare both tools as Gemini function declarations. In one call, the model chooses the tool and fills in its arguments. Function calling is set to `AUTO`, not `ANY`, so for a question the data can't answer ("what's the weather?") the model can say so instead of inventing a query.

The system prompt is built from the database itself:

- **Table definitions** come from `sqlite_master`, so they always match what was loaded.
- **The actual values of the text columns**: portfolio names, statuses, risk levels, sector names, symbols and so on. Without these, the model might filter on `'high'` when the data says `'High'`. That returns nothing and looks like a valid answer.
- **A few data notes**: bonds have no sector; `current_weight` is a fraction; market value is quantity × current price; and `portfolios.benchmark_index` joins to `benchmarks.benchmark_symbol` (not a declared foreign key, but that's how the data links up).

I deliberately did not put any ground-truth questions or SQL into the prompt as examples. That would make the evaluation meaningless.

If the model's SQL fails (wrong column name, syntax error), I send the error back once and run the corrected query. One retry fixes most mistakes, and more retries mostly burn API quota.

### The exposure calculator

Following the brief, it takes the portfolio's holdings, keeps only `asset_type = 'Stock'`, and adds up `current_weight` per sector. The brief doesn't say what "ignore bonds" means for the denominator, so I report both:

- `exposure_pct`: share of the **equity** holdings (adds up to 100%). This is the main number.
- `portfolio_weight_pct`: share of the **whole** portfolio, bonds included in the base.

For an all-equity fund the two are the same. For the Balanced Portfolio (64% bonds), Technology is 61.11% of the equities but 22% of the portfolio, and the output shows both, along with how much bond weight was excluded.

Users rarely type exact fund names (one ground-truth question says "international equity"), so the portfolio lookup accepts:

- the exact name in any case;
- a unique partial name;
- a close misspelling;
- a `portfolio_id`.

If a name matches several funds ("Total" matches three) or nothing, it returns an error listing the options instead of guessing.

---

## SQL safety

The model writes SQL, so I treat that SQL as untrusted. Every query, including the ones my own code builds, goes through `database.validate_query` and then `database.run_select`:

| Check | How |
|---|---|
| Only reads are possible | A SQLite authorizer allows only SELECT, read, function and recursive-CTE actions. INSERT/UPDATE/DELETE/DROP/ATTACH/PRAGMA are refused by SQLite itself, even inside a CTE. |
| Validate before running | The query is compiled with `EXPLAIN QUERY PLAN` under that authorizer. Syntax errors, unknown tables or columns, wrong parameter counts and forbidden actions are all caught before anything runs. |
| One statement only | `SELECT 1; DROP TABLE x` is rejected. |
| Parameterized queries | My own queries use `?` placeholders. The model is told to do the same for every text value from the question and to pass the values separately in `params`, so a name with a quote in it can't break or change the query. |
| Size limits | Questions are capped at 500 characters and SQL at 5,000 characters. |
| Runaway queries | A progress handler stops any query that runs longer than 10 seconds. |
| Huge results | Results are cut off at 10,000 rows and marked as truncated. |

When something fails, the error has a category (`not_allowed`, `syntax`, `unknown_object`, `parameters`, `timeout`, ...) and a plain message for the user, such as "The query uses a table, column or function that does not exist". SQLite's original message is kept separately; it goes into the log and back to the model so it can fix the query.

Table and column names can't be bound as parameters. The one place my code puts them into SQL (listing column values for the prompt), they're checked against the real schema first.

---

## Error handling

| Situation | What happens |
|---|---|
| Empty, non-text or very long question | Rejected with a message before any API call |
| Missing API key or invalid setting | The CLI exits with a clear message (exit code 1); the app shows an error |
| Gemini overloaded (503), out of quota (429) or unreachable | Tries the next model straight away (`gemini-3.5-flash-lite`, then `gemini-3.1-flash-lite`). Only when all are busy does it wait 5 s, 15 s, then 30 s and try again. |
| A model name that no longer exists (404) | Dropped from the list for that session |
| Invalid key or bad request (400) | Reported immediately; retrying wouldn't help |
| Model writes bad SQL | Validation catches it; the model gets one chance to fix it |
| Unknown or ambiguous portfolio | Message listing the matching or known portfolios |
| A bug in my code | Caught, logged with the full traceback, and the user sees a short message instead of a crash |

Each Gemini model has its own capacity and free-tier quota, which is why falling back to another model works better than waiting on a busy one. The answer always says which model produced it, because the Flash-Lite fallbacks are smaller and occasionally write weaker SQL.

---

## Logging

Logs go to `logs/agent.log` (rotated at 1 MB, three old files kept). By default only warnings and errors also appear in the terminal; `-v` prints everything. Each question gets a short request ID, so one request can be followed through the log:

```
2026-12-18 06:50:25,113 INFO    portfolio_agent.agent: [57e5f119] Question: How many portfolios do we have in total?
2026-12-18 06:50:25,113 INFO    portfolio_agent.agent: [57e5f119] Attempt 1: sql_query {'sql': 'SELECT COUNT(*) FROM portfolios;'}
2026-12-18 06:50:25,113 INFO    portfolio_agent.agent: [57e5f119] Done in 0.00s: tool=sql_query model=gemini-3.6-flash rows=1 error=None
```

The log records the question, the model used and how long it took, the tool and its arguments (the SQL and params), SQL failures with SQLite's message, fallbacks and retries, cache hits, and the outcome.

## Caching

Successful answers are kept in memory: up to 256 answers, each for an hour. Questions that differ only in case, spacing or a trailing `?` share an entry, so "How many portfolios?" and "how many portfolios" cost one API call.

- Errors are never cached, so a temporary 503 doesn't stick.
- The evaluator always bypasses the cache, so it measures the model rather than earlier answers.
- In the Streamlit app the cache is shared by all browser sessions. The sidebar shows hits and misses and has a button to clear it.
- `CACHE_MAX_ENTRIES=0` turns caching off.

I chose to cache whole answers rather than only SQL results because the expensive, rate-limited part is the Gemini call. Running a query against this data takes milliseconds.

## Streamlit app

`streamlit run app.py` opens two tabs:

- **Ask**: a chat. Example questions from the ground truth are in the sidebar. Answers show as tables or single numbers, with the SQL and its parameters in an expander. Exposure answers also get a bar chart.
- **Evaluate**: runs the full evaluation with a progress bar, then shows the scores, a per-question table, and expected vs. actual rows for each question. The report can be downloaded as JSON.

The database, Gemini client and cache are created once and shared by all sessions (`st.cache_resource`). Queries go through a lock because the SQLite safety hooks belong to the shared connection.

---

## Evaluation

The ground truth gives SQL for the text-to-SQL questions and a tool name plus parameters for the exposure questions, not literal answers. So `evaluate.py` produces the expected answer itself (it runs the ground-truth SQL, or runs the calculator with the given parameters) and compares that to what the agent returned. A question passes when:

1. the agent picked the right tool (`text2sql` → `sql_query`, `exposure_calculator` → `exposure_calculator`), and
2. the results match.

I compare **results**, not SQL text, because many different queries are equally correct. The matching rules:

- column names, column order and row order don't matter;
- extra columns are fine, but every expected column must be there;
- the number of rows must match;
- numbers can differ by up to 0.01, so rounding to 2 decimals is fine, but 0.47 vs 47.2 is not;
- text is compared ignoring case.

The matcher finds which of the agent's columns line up with each expected column and checks that **whole rows** match, not just each column separately.

A result can also be **PARTIAL**: the agent returned correct data but left out some expected columns (for example, no `holding_id`). It still counts as a fail, but it's reported separately because it's a different problem from a wrong answer.

Every run prints a per-question report and saves a full JSON report, including the SQL the model wrote and the expected and actual rows, to `reports/evaluation_<timestamp>.json`.

### Results

Latest full run: **7 / 10**.

| | Score |
|---|---|
| Overall | 7/10 (70%) |
| text2sql | 5/8 |
| exposure_calculator | 2/2 |
| Easy | 3/3 |
| Medium | 4/5 |
| Hard | 0/2 |

All easy and exposure questions pass. Both hard questions (Q7, Q8) and one of the medium SQL questions (Q4–Q6) fail.

Looking at the ground truth, a few questions can only be matched exactly by guessing a particular interpretation:

- **Q7** ("for each portfolio, total Technology value and its percentage"): the expected SQL uses inner joins, so it returns only the 8 portfolios that hold Technology stocks. An answer that lists all 13 portfolios, with 0 for the other five, reads the question just as reasonably but fails on row count.
- **Q8** ("show their diversification metrics"): the expected answer defines one specific metric, sector count ÷ total holdings. It counts sectors over stocks only but holdings including bonds. Nothing in the question says that, so a model has to guess both the metric and the columns.
- **Q5** expects `holding_id`, an internal key, as one of the columns. An answer without it now shows as PARTIAL rather than as a plain fail.
- **Q6**: a `LEFT JOIN` that also lists sectors with no securities (Industrials, Real Estate, Utilities) gives 10 rows instead of 7.

I kept the evaluator strict rather than loosening it to fit these cases. The JSON report shows exactly what the model wrote for each one.

---

## Tests

```bash
pytest
```

85 tests, about 2 seconds, no network or API key needed. The agent tests use a fake model that returns scripted tool calls. The fallback tests use the real Gemini SDK's response and error objects with the network call replaced.

| File | Covers |
|---|---|
| `test_database.py` | loading, NULL handling, every ground-truth query, blocked writes and multi-statement SQL, validation categories, bound parameters (including an injection-style value), timeout, row limit |
| `test_tools.py` | exposure numbers for all-equity, mixed and bond-only funds; name lookup (partial, typo, id, ambiguous, unknown, bad types) |
| `test_agent.py` | routing, the SQL retry, text replies, input validation, caching (including that errors aren't cached), bad tool arguments, unexpected exceptions |
| `test_llm.py` | fallback on 503/429/network errors, waiting only when all models are busy, dropping unknown models, failing fast on a bad key |
| `test_evaluate.py` | the matching rules (pass, partial and fail cases), the evaluation flow, summaries, rejecting malformed datasets |

---

## Configuration

All settings are optional except the key. Put them in `.env` (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | (required) | Gemini API key |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Main model |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.5-flash-lite,gemini-3.1-flash-lite` | Tried in order when the main model is busy; empty = none |
| `MAX_QUESTION_CHARS` | `500` | Longest question accepted |
| `QUERY_TIMEOUT_SECONDS` | `10` | A query running longer than this is stopped |
| `MAX_RESULT_ROWS` | `10000` | Rows returned before a result is cut off |
| `CACHE_MAX_ENTRIES` | `256` | Answers kept in the cache; `0` turns it off |
| `CACHE_TTL_SECONDS` | `3600` | How long a cached answer is reused |
| `LOG_LEVEL` | `INFO` | Level written to the log file |
| `LOG_FILE` | `logs/agent.log` | Log file location |

Invalid values (say `QUERY_TIMEOUT_SECONDS=abc`) stop the program at startup with a message naming the setting.

---

## Notes on the data

- The five bonds have no sector and no market cap. They drop out of any join with `sectors`, and the exposure calculator excludes them explicitly.
- Holding weights add up to 1.00 for every portfolio except the Total Stock Market Index Fund (0.98). Reporting exposure as a share of the equity weight handles that.
- `current_weight` doesn't match quantity × price. The exposure calculator uses weights, as the brief asks; Q7's ground truth uses quantity × price for "value".
- Performance and risk metrics exist only for portfolios 1–4.

## Limitations and next steps

- Each question is answered on its own; there is no memory of earlier questions, so "and for the Growth fund?" won't work.
- Questions that need both tools at once (for example, comparing a fund's exposure with its returns) aren't supported.
- The cache lives in memory, so it's empty again after a restart.
- The Streamlit app has no login. It's meant to run locally.
- `requirements.txt` uses minimum versions. To make installs exactly repeatable, I'd freeze the working set with `pip freeze > requirements-lock.txt`.
