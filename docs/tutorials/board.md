# Dashboard (`srdiscovery board`)

A self-hosted web dashboard for your runs, in the spirit of TensorBoard. Point it at a
directory; every study and fit below it is listed and updates live while it runs.

```bash
pip install "sr-ecosystem[board]"          # FastAPI + uvicorn
srdiscovery board --logdir runs            # then open http://localhost:6006
```

| Option | Default | Meaning |
|---|---|---|
| `--logdir` | `runs` | directory searched (recursively) for runs |
| `--host` | `127.0.0.1` | bind address; `0.0.0.0` shares it on your network |
| `--port` | `6006` | port |
| `--poll` | `2` | seconds between checks for changes on disk |
| `--open` | off | open a browser tab |

![Overview of a running study](../assets/board-overview.png)

The moon button in the header switches to the dark theme:

![Illustration of the dark theme with a trial open](../assets/board-dark.png)

*Illustration of the dark theme; the screenshots above and below are of the real board.*
{ .caption }

## What it shows

The board is one page with two sections, switched in the header: **Runs** (a run list on
the left, a run view with two tabs, and a trial panel that slides in from the right) and
**Docs** (this documentation).

- **Run list.** Every study (`study run --output …`) and fit (`fit --output …`) found
  below the log directory, with its status, progress and last update. Filter by name.
- **Overview.** Stat tiles (trials, completed, running, failed, compute time), a
  progress bar by trial status, **Running now** (one live convergence chart per running
  trial), **Results by condition** (one dot per trial and seed for any metric, grouped
  by any study axis, with the median), and the resolved study, environment and history.
- **Trials.** A sortable, filterable table of every trial: status, condition, seed,
  selected equation, complexity, a chosen metric and run time.
- **Trial panel.** The selected equation (copy as LaTeX), search convergence (best and
  median objective per generation), the candidate archive as complexity against
  validation objective with the Pareto front and the selected equation, a candidates
  table, every metric record, workflow details, seeds and the error traceback for
  failed trials.

![Trial panel](../assets/board-trial.png)

Fit runs open directly on the trial panel. Links are shareable: the URL encodes the run,
tab and open trial (`#/run/<run>/~trials/~trial/<trial_id>`).

## Documentation inside the board

**Docs** in the header opens the library documentation in the same page: the guides,
the examples and the API reference, with search and an outline of each page. It needs
no internet connection and always matches the installed version, because the pages ship
inside the package and the API reference is generated from the installed code's
docstrings and signatures. Pages have their own links (`#/docs/tutorials/board.md`),
so you can share them like run views.

## Live updates

Runs write `events.jsonl` while they work (TensorBoard's event files, as JSON lines):
the trial's stage and one line per search generation. The board watches the log
directory and pushes changes to the page over server-sent events, so curves grow and
statuses change without reloading. A trial counts as *running* while its attempt keeps
changing, and as *interrupted* when it stopped without a result.

Your own code can log the same events:

```python
from srdiscovery.progress import log_to

with log_to("runs/my-fit/events.jsonl"):
    res = srdiscovery.fit(X, y)
res.save("runs/my-fit")
```

## API

The page uses a small read-only JSON API that you can also script against (interactive
docs at `/api/docs`):

| Endpoint | Returns |
|---|---|
| `GET /api/runs` | every run with status, trial counts and axes |
| `GET /api/runs/{run}` | run detail: resolved study, environment, history, report link |
| `GET /api/runs/{run}/trials` | trial rows with status, equation and metrics |
| `GET /api/runs/{run}/trials/{trial}` | candidates, search trace, metrics, details, error |
| `GET /api/runs/{run}/live` | running trials with their live search curves |
| `GET /api/runs/{run}/files/{path}` | report files of a run (html, md, csv, json, png, svg, …) |
| `GET /api/stream` | server-sent `change` events |
| `GET /api/manual` | documentation navigation |
| `GET /api/manual/page/{page}` | one documentation page, rendered (HTML, outline, previous/next) |
| `GET /api/manual/search?q=` | documentation search |

The board never writes to the log directory, and serves only report-style files from
inside runs. It binds to `localhost` by default; it has no authentication, so put it
behind your own proxy before exposing it beyond a trusted network.

## Developing the front end

The documentation pages are the MkDocs sources (`docs/`, navigation from `mkdocs.yml`);
the wheel packages them under `srdiscovery/_docs`, and a source checkout reads them from
the repository. Edit a page once and both the MkDocs site and the board show it.


The page is plain JavaScript (`src/srdiscovery/board/static/app.js`, `charts.js`) styled
with Tailwind CSS. The compiled stylesheet `app.css` is committed, so users need no
Node.js. After changing classes, rebuild it with `tools/board/build.sh` (Node 18+).
