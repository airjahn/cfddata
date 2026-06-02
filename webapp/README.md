# Minimal WSL Web UI (MVP)

This is a minimal, runnable template that hosts a web UI in WSL and can call your OpenFOAM + assimilation pipeline.

## Run

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

Open in Windows: `http://localhost:8000`

## Where to plug in OpenFOAM

Replace the `_simulate_job` function in `backend/app.py` with your real pipeline call (e.g., `subprocess.run`).

## Notes

- This uses an in-memory job store for simplicity.
- For long jobs, you can expand to a task queue or persistent store later.
