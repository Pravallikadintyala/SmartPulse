# Repository Guidelines

## Structure

Keep browser code in `frontend/` and Python application code in `backend/`. The REST API is in `backend/api.py`; SQLite setup is in `backend/db.py`; `backend/wsgi.py` is the Gunicorn entry point. Model files belong in `backend/models/`, legacy ML scripts in `backend/scripts/`, and uploaded images in `backend/uploads/`. Root-level Docker and Compose files define the runtime.

## Development

Run the whole application from the repository root with `docker compose up --build`, then open `http://localhost:5000`. For API-only local work, use Python 3.13, install `backend/requirements.txt`, and run `python backend/run.py`. The serialized model requires scikit-learn 1.6.1.

## Conventions

Use four spaces and `snake_case` in Python. Keep REST responses in JSON with appropriate HTTP status codes. Use parameterized SQL, hash passwords, validate uploads, and read secrets from environment configuration. Keep frontend API calls same-origin through the Nginx proxy.

## Data and Secrets

Do not commit `.env`, SQLite database files, private uploads, or credentials. The named Compose volume stores the database; `backend/uploads/` stores ECG images. `docker compose down -v` removes the database volume and all saved accounts/history.

## Verification

No automated test suite is configured. Check `docker compose config` after Compose changes, and build the services after changing Dockerfiles or dependencies. Add future tests under `backend/tests/` and cover authentication, access control, upload validation, and user-scoped history.
