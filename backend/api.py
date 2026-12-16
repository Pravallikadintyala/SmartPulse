import os
import re
import sqlite3
import uuid
from functools import wraps
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, session
from flask_wtf.csrf import CSRFProtect, generate_csrf
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from .db import connect, init_db


ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", BACKEND_DIR / "uploads"))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BACKEND_DIR / "models" / "ecg_rf_model.pkl"))
CATEGORIES = ["Abnormal_Heartbeat", "History_of_MI", "Myocardial_Infarction", "Normal"]
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def create_app():
    app = Flask(__name__, static_folder=str(ROOT / "frontend"), static_url_path="")
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY", "local-only-change-this-secret"),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "0") == "1",
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,
    )
    CSRFProtect(app)
    init_db()

    import joblib
    model = joblib.load(MODEL_PATH)

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/api/health")
    def health():
        return jsonify(status="ok")

    @app.get("/api/auth/csrf")
    def csrf_token():
        return jsonify(csrfToken=generate_csrf())

    def login_required(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not session.get("user_id"):
                return jsonify(error="Sign in to continue."), 401
            return fn(*args, **kwargs)
        return wrapped

    @app.post("/api/auth/signup")
    def signup():
        data = request.get_json(silent=True) or {}
        name = str(data.get("name", "")).strip()
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))
        if not name or len(name) > 100:
            return jsonify(error="Enter a name (up to 100 characters)."), 400
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
            return jsonify(error="Enter a valid email address."), 400
        if len(password) < 8 or len(password) > 128:
            return jsonify(error="Password must be between 8 and 128 characters."), 400
        try:
            with connect() as db:
                cursor = db.execute("INSERT INTO users(name,email,password_hash) VALUES(?,?,?)",
                                    (name, email, generate_password_hash(password)))
                user_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            return jsonify(error="An account with that email already exists."), 409
        return jsonify(message="Account created. Sign in to continue.", user={"id": user_id, "name": name, "email": email}), 201

    @app.post("/api/auth/login")
    def login():
        data = request.get_json(silent=True) or {}
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))
        if len(password) > 128:
            return jsonify(error="Email or password is incorrect."), 401
        with connect() as db:
            user = db.execute("SELECT id,name,email,password_hash FROM users WHERE email=?", (email,)).fetchone()
        if user is None or not check_password_hash(user["password_hash"], password):
            return jsonify(error="Email or password is incorrect."), 401
        session.clear()
        session["user_id"] = user["id"]
        return jsonify(user={"id": user["id"], "name": user["name"], "email": user["email"]})

    @app.post("/api/auth/logout")
    def logout():
        session.clear()
        return jsonify(message="Signed out.")

    @app.get("/api/auth/me")
    @login_required
    def me():
        with connect() as db:
            user = db.execute("SELECT id,name,email,created_at FROM users WHERE id=?", (session["user_id"],)).fetchone()
        if user is None:
            session.clear()
            return jsonify(error="Account not found."), 401
        return jsonify(user=dict(user))

    @app.get("/api/predictions")
    @login_required
    def prediction_history():
        with connect() as db:
            rows = db.execute("SELECT id,original_filename,result,created_at FROM predictions WHERE user_id=? ORDER BY id DESC",
                               (session["user_id"],)).fetchall()
        return jsonify(items=[dict(row) for row in rows])

    @app.post("/api/predictions")
    @login_required
    def predict():
        uploaded = request.files.get("ecgFile")
        safe_name = secure_filename(uploaded.filename or "") if uploaded else ""
        ext = Path(safe_name).suffix.lower()
        if not uploaded or not safe_name:
            return jsonify(error="Choose an image to upload."), 400
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify(error="Upload a JPG or PNG image."), 400
        image_bytes = uploaded.read()
        if not image_bytes:
            return jsonify(error="The selected image is empty."), 400
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return jsonify(error="The selected file is not a readable image."), 400
        image = cv2.resize(image, (128, 128)).reshape(1, -1)
        result = CATEGORIES[int(model.predict(image)[0])]
        stored_name = f"{uuid.uuid4().hex}{ext}"
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        (UPLOAD_DIR / stored_name).write_bytes(image_bytes)
        with connect() as db:
            cursor = db.execute("INSERT INTO predictions(user_id,original_filename,stored_filename,result) VALUES(?,?,?,?)",
                                (session["user_id"], safe_name, stored_name, result))
            prediction_id = cursor.lastrowid
        return jsonify(id=prediction_id, filename=safe_name, result=result), 201

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="Image must be smaller than 5 MB."), 413

    @app.errorhandler(400)
    def bad_request(_error):
        return jsonify(error="Request could not be validated. Refresh and try again."), 400

    return app
