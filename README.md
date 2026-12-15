# SmartPulse

SmartPulse is a Dockerized ECG image classification web app. Create an account, sign in, upload a JPG or PNG ECG image, view the bundled machine learning model's prediction, and revisit saved uploads in your profile. Predictions are informational only and are not medical diagnoses.

## Tech stack

- **Frontend:** HTML, CSS, and browser JavaScript; served by Nginx. The frontend calls the API through Nginx at `/api`, so the browser uses one origin.
- **Backend:** Python 3.13, Flask 3, Flask-WTF CSRF protection, and Gunicorn. The REST API handles signup, sign-in/out, profile, image upload, predictions, and per-user history.
- **Machine learning and image processing:** scikit-learn 1.6.1, joblib, NumPy, and headless OpenCV. The app loads the bundled Random Forest model from `backend/models/ecg_rf_model.pkl`; you do not need the training dataset to run it.
- **Database and files:** SQLite stores accounts and prediction records. Uploaded images are saved under `backend/uploads/` when using Docker Compose.
- **Containers:** Docker Compose builds and runs separate frontend (Nginx) and backend (Flask/Gunicorn) services. The backend listens on its internal port 8000; the app is exposed at `http://localhost:5000`.

## Start after cloning

Install Git and Docker Desktop, start Docker Desktop, then run these commands from PowerShell:

```powershell
git clone https://github.com/Pravallikadintyala/SmartPulse.git
cd SmartPulse
Copy-Item .env.example .env
notepad .env
```

In `.env`, replace the example `SECRET_KEY` with a long, random private value and save the file. Then build and start the app:

```powershell
docker compose up --build -d
```

Open [http://localhost:5000](http://localhost:5000). Create an account on the sign-up page, then sign in to upload an ECG. Docker downloads the base images and installs the Python dependencies during the first build; no local Python installation or separate database setup is needed. Uploads must be JPG or PNG and no larger than 5 MB.

Useful commands, run from the repository root:

```powershell
docker compose logs -f          # Follow frontend and backend logs
docker compose down             # Stop and remove the containers
docker compose up -d            # Start again after stopping
docker compose up --build -d    # Rebuild after changing app code or dependencies
```

The Compose project uses a named Docker volume, `smartpulse-data`, for SQLite data. Accounts and prediction history remain after stopping containers or rebuilding. Uploaded images are stored in `backend/uploads/`. To intentionally erase the database and all saved accounts/history, run `docker compose down -v`; this cannot be undone.

## Repository layout

```text
SmartPulse/
├── backend/
│   ├── api.py                 # Flask REST API and prediction flow
│   ├── db.py                  # SQLite connection and schema initialization
│   ├── run.py                 # Optional local API entry point
│   ├── wsgi.py                # Gunicorn application entry point
│   ├── requirements.txt       # Pinned Python dependencies
│   ├── models/                # Bundled serialized ECG classifier
│   ├── scripts/               # Legacy training and standalone prediction scripts
│   ├── data/                  # Legacy dataset reference; not needed to run
│   └── uploads/               # Uploaded ECG images (runtime data)
├── frontend/
│   ├── index.html             # Sign-in landing page
│   ├── signup.html            # Account creation
│   ├── dashboard.html         # Authenticated upload and home page
│   ├── profile.html           # Account details and upload history
│   ├── result.html            # Prediction result and safety notice
│   ├── *.js, style.css        # Browser behavior and shared styling
│   ├── Dockerfile             # Nginx frontend image
│   ├── nginx.conf             # Static serving and API reverse proxy
│   └── archive/               # Older frontend files, excluded from image
├── Dockerfile                 # Python/Gunicorn backend image
├── compose.yaml               # Frontend, backend, and persistent DB volume
├── .env.example               # Local environment variable template
└── .dockerignore              # Files excluded from Docker build contexts
```

## Configuration and safety

Keep `.env` private and never commit secrets. Compose reads `SECRET_KEY` from that file; set `COOKIE_SECURE=1` only when serving through HTTPS (the local Compose setup uses HTTP). SQLite is initialized automatically by the backend. SmartPulse is a research/demo project: a model prediction can be incorrect and must not guide treatment or other medical decisions. Consult a qualified cardiologist about ECG results; seek urgent care for urgent symptoms.
