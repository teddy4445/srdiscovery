"""FastAPI application: JSON API over a log directory, live updates and the web page.

Read-only by design: the board never writes into the log directory, and file serving is
limited to report-style files inside a run.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .._version import __version__
from .manual import Manual
from .store import LogdirStore, RunNotFound

STATIC = Path(__file__).parent / "static"
#: files of a run the browser may open (reports, tables, figures)
SERVABLE = {".html", ".md", ".csv", ".json", ".jsonl", ".png", ".svg", ".tex", ".txt", ".yaml"}


def create_app(logdir: str | Path, *, poll_seconds: float = 2.0) -> FastAPI:
    """Build the board for ``logdir`` (every run found below it is listed)."""
    store = LogdirStore(logdir)
    app = FastAPI(title="srdiscovery board", version=__version__, docs_url="/api/docs",
                  redoc_url=None, openapi_url="/api/openapi.json")
    app.state.store = store
    manual = Manual()
    app.state.manual = manual

    def _guard(fn, *args):
        try:
            return fn(*args)
        except RunNotFound as exc:
            raise HTTPException(404, f"not found: {exc.args[0]}") from None

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {"version": __version__, "logdir": str(store.logdir),
                "poll_seconds": poll_seconds}

    @app.get("/api/runs")
    def runs() -> list[dict]:
        return store.list_runs()

    @app.get("/api/runs/{run_id:path}/trials/{trial_id}")
    def trial(run_id: str, trial_id: str) -> dict:
        return _guard(store.trial_detail, run_id, trial_id)

    @app.get("/api/runs/{run_id:path}/trials")
    def trials(run_id: str) -> list[dict]:
        return _guard(store.trials, run_id)

    @app.get("/api/runs/{run_id:path}/live")
    def live(run_id: str) -> list[dict]:
        return _guard(store.live, run_id)

    @app.get("/api/runs/{run_id:path}/files/{rel:path}")
    def run_file(run_id: str, rel: str):
        ref = _guard(store.ref, run_id)
        p = (ref.path / rel).resolve()
        if ref.path not in p.parents or p.suffix.lower() not in SERVABLE or not p.is_file():
            raise HTTPException(404, "file not available")
        media = mimetypes.guess_type(p.name)[0] or "text/plain"
        return FileResponse(p, media_type=media)

    @app.get("/api/runs/{run_id:path}")
    def run(run_id: str) -> dict:
        return _guard(store.run_detail, run_id)

    # ------------------------------------------------------------ documentation
    @app.get("/api/manual")
    def manual_nav() -> dict[str, Any]:
        return {"available": manual.available, "nav": manual.nav, "version": __version__}

    @app.get("/api/manual/search")
    def manual_search(q: str = "") -> list[dict]:
        return manual.search(q) if manual.available else []

    @app.get("/api/manual/page/{rel:path}")
    def manual_page(rel: str) -> dict:
        if not manual.available:
            raise HTTPException(404, "documentation is not installed")
        try:
            return manual.render(rel)
        except FileNotFoundError:
            raise HTTPException(404, f"no page {rel!r}") from None

    @app.get("/api/manual/assets/{rel:path}")
    def manual_asset(rel: str):
        try:
            return FileResponse(manual.asset(rel))
        except (FileNotFoundError, AssertionError):
            raise HTTPException(404, "asset not found") from None

    @app.get("/api/stream")
    async def stream(request: Request):
        """Server-sent events: ``change`` whenever any run on disk changes."""

        async def gen():
            last = None
            yield "retry: 3000\n\n"
            while not await request.is_disconnected():
                sig = await asyncio.to_thread(store.signature)
                if sig != last:
                    if last is not None:
                        yield f"event: change\ndata: {json.dumps({'signature': sig})}\n\n"
                    last = sig
                else:
                    yield ": keep-alive\n\n"
                await asyncio.sleep(poll_seconds)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    return app


def serve(logdir: str | Path, *, host: str = "127.0.0.1", port: int = 6006,
          poll_seconds: float = 2.0, open_browser: bool = False) -> None:
    """Run the board with uvicorn (blocking)."""
    import uvicorn

    app = create_app(logdir, poll_seconds=poll_seconds)
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    print(f"srdiscovery board {__version__}: serving {Path(logdir).resolve()} at {url}")
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
