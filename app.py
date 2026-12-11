from flask import (
    Flask, render_template, redirect, url_for,
    request, session, make_response, jsonify,
    send_from_directory
)
import sqlite3
import csv
import io
import json
import os
import base64
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# 1. APPLICATION CONFIGURATION
# ---------------------------------------------------------

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "exam_secret_key")

DATABASE = "exam.db"
EVIDENCE_FOLDER = os.path.join(app.root_path, "evidence")
os.makedirs(EVIDENCE_FOLDER, exist_ok=True)

face_absence_tracking = {}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Could not load Haar Cascade face detector")


# ---------------------------------------------------------
# 2. DATABASE CONNECTION
# ---------------------------------------------------------

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            score INTEGER,
            total INTEGER,
            percentage REAL,
            result TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS exam_sessions (
            session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            start_time TEXT,
            end_time TEXT,
            status TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS session_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            username TEXT,
            event_type TEXT,
            timestamp TEXT,
            question_no INTEGER,
            details TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS face_absence_intervals (
            absence_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            username TEXT,
            absence_start TEXT,
            presence_return TEXT,
            duration_seconds REAL,
            question_no INTEGER,
            status TEXT
        )
    """)

    conn.commit()
    conn.close()


# ---------------------------------------------------------
# 3. QUESTION BANK
# ---------------------------------------------------------

questions = {
    1: {
        "question": "Which is an Operating System?",
        "options": ["CPU", "Windows", "RAM", "Keyboard"],
        "answer": "Windows"
    },
    2: {
        "question": "Which database is used in Flask?",
        "options": ["MySQL", "MongoDB", "SQLite", "Oracle"],
        "answer": "SQLite"
    },
    3: {
        "question": "Which of the following best describes Git?",
        "options": ["Hardware", "Software", "Platform", "Device"],
        "answer": "Software"
    },
    4: {
        "question": "Which programming language is commonly used with Flask?",
        "options": ["Java", "Python", "C++", "PHP"],
        "answer": "Python"
    },
    5: {
        "question": "What does CPU stand for?",
        "options": [
            "Central Processing Unit",
            "Computer Personal Unit",
            "Central Program Utility",
            "Control Processing User"
        ],
        "answer": "Central Processing Unit"
    },
    6: {
        "question": "Which data type stores True or False values in Python?",
        "options": ["String", "Integer", "Boolean", "Float"],
        "answer": "Boolean"
    },
    7: {
        "question": "Which symbol is used for comments in Python?",
        "options": ["//", "#", "/*", "--"],
        "answer": "#"
    },
    8: {
        "question": "Which HTML tag is used to create a hyperlink?",
        "options": ["<p>", "<img>", "<a>", "<h1>"],
        "answer": "<a>"
    },
    9: {
        "question": "What does RAM stand for?",
        "options": [
            "Read Access Memory",
            "Random Access Memory",
            "Run Active Memory",
            "Remote Access Module"
        ],
        "answer": "Random Access Memory"
    },
    10: {
        "question": "Which command initializes a Git repository?",
        "options": [
            "git start", "git create", "git init", "git new"
        ],
        "answer": "git init"
    },
    11: {
        "question": "Which SQL command is used to retrieve data?",
        "options": ["INSERT", "UPDATE", "DELETE", "SELECT"],
        "answer": "SELECT"
    },
    12: {
        "question": "What does URL stand for?",
        "options": [
            "Uniform Resource Locator",
            "Universal Reference Link",
            "Unified Resource Language",
            "User Related Location"
        ],
        "answer": "Uniform Resource Locator"
    },
    13: {
        "question": "Which Python function displays output?",
        "options": ["input()", "print()", "type()", "len()"],
        "answer": "print()"
    },
    14: {
        "question": "Which protocol is commonly used for secure websites?",
        "options": ["HTTP", "FTP", "HTTPS", "SMTP"],
        "answer": "HTTPS"
    },
    15: {
        "question": "Which data structure follows FIFO?",
        "options": ["Stack", "Queue", "Tree", "Graph"],
        "answer": "Queue"
    },
    16: {
        "question": "What is Flask's default development-server port?",
        "options": ["3000", "8080", "5000", "8000"],
        "answer": "5000"
    },
    17: {
        "question": "Which keyword defines a function in Python?",
        "options": ["function", "define", "def", "func"],
        "answer": "def"
    },
    18: {
        "question": "Which of these is a version control system?",
        "options": ["Git", "Flask", "SQLite", "Bootstrap"],
        "answer": "Git"
    },
    19: {
        "question": "Which CSS property changes the background color?",
        "options": [
            "font-style", "background-color", "text-align", "border"
        ],
        "answer": "background-color"
    },
    20: {
        "question": "What does AI stand for?",
        "options": [
            "Automated Internet",
            "Artificial Intelligence",
            "Advanced Information",
            "Applied Integration"
        ],
        "answer": "Artificial Intelligence"
    }
}


# ---------------------------------------------------------
# 4. COMMON HELPER FUNCTIONS
# ---------------------------------------------------------

def login_required():
    return "user" in session


def get_session_ids(conn):
    return conn.execute("""
        SELECT session_id FROM exam_sessions
        UNION
        SELECT session_id FROM session_events
        UNION
        SELECT session_id FROM face_absence_intervals
        ORDER BY session_id DESC
    """).fetchall()


def save_face_absence_at_exam_end(session_id):

    absence = face_absence_tracking.pop(session_id, None)

    if absence is None:
        return

    now = datetime.now()
    duration = (now - absence["start_time"]).total_seconds()

    conn = get_db_connection()

    try:
        conn.execute("""
            INSERT INTO face_absence_intervals (
                session_id, username, absence_start,
                presence_return, duration_seconds,
                question_no, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id,
            absence["username"],
            absence["start_time"].strftime("%Y-%m-%d %H:%M:%S"),
            None,
            duration,
            absence["question_no"],
            "ONGOING_AT_END"
        ))

        conn.commit()

    finally:
        conn.close()


# ---------------------------------------------------------
# 5. SESSION ANALYSIS
# ---------------------------------------------------------

def get_session_analysis(session_id):

    conn = get_db_connection()

    event_rows = conn.execute("""
        SELECT event_type, COUNT(*) AS event_count
        FROM session_events
        WHERE session_id = ?
        GROUP BY event_type
    """, (session_id,)).fetchall()

    total_face_absence = conn.execute("""
        SELECT COALESCE(SUM(duration_seconds), 0)
        FROM face_absence_intervals
        WHERE session_id = ?
    """, (session_id,)).fetchone()[0]

    conn.close()

    event_counts = {
        row["event_type"]: row["event_count"]
        for row in event_rows
    }

    tab_switches = event_counts.get("TAB_SWITCH", 0)
    focus_losses = event_counts.get("FOCUS_LOSS", 0)
    fullscreen_exits = event_counts.get("FULLSCREEN_EXIT", 0)

    suspicious_events = []

    if total_face_absence >= 10:
        suspicious_events.append("Prolonged face absence detected")

    if tab_switches > 3:
        suspicious_events.append("Excessive tab switching")

    if focus_losses > 3:
        suspicious_events.append("Excessive focus loss")

    if fullscreen_exits >= 1:
        suspicious_events.append("Fullscreen exit detected")

    status = "SUSPICIOUS" if suspicious_events else "NORMAL"

    return {
        "session_id": session_id,
        "event_counts": event_counts,
        "total_face_absence": round(total_face_absence, 2),
        "suspicious_events": suspicious_events,
        "status": status
    }


def get_integrity_score(session_id):

    analysis = get_session_analysis(session_id)
    event_counts = analysis["event_counts"]

    tab_switches = event_counts.get("TAB_SWITCH", 0)
    focus_losses = event_counts.get("FOCUS_LOSS", 0)
    fullscreen_exits = event_counts.get("FULLSCREEN_EXIT", 0)

    score = 100
    score -= tab_switches * 5
    score -= focus_losses * 3
    score -= fullscreen_exits * 10
    score -= int(analysis["total_face_absence"] // 10)

    score = max(score, 0)

    if score >= 90:
        risk = "LOW"
    elif score >= 70:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    return {
        "session_id": session_id,
        "integrity_score": score,
        "risk_level": risk,
        "event_counts": event_counts
    }


# ---------------------------------------------------------
# 6. HOME AND AUTHENTICATION
# ---------------------------------------------------------

@app.route("/")
def home():
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():

    if login_required():
        return redirect(url_for("instructions"))

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if username == "admin" and password == "1234":
            session.clear()
            session["user"] = username
            return redirect(url_for("instructions"))

        return render_template(
            "login.html",
            error="Invalid username or password"
        )

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/instructions")
def instructions():

    if not login_required():
        return redirect(url_for("login"))

    return render_template(
        "instructions.html",
        user=session["user"]
    )


@app.route("/confirm")
def confirm():

    if not login_required():
        return redirect(url_for("login"))

    return render_template(
        "confirm.html",
        user=session["user"]
    )


# ---------------------------------------------------------
# 7. EXAM START AND QUESTION FLOW
# ---------------------------------------------------------

@app.route("/exam", methods=["GET", "POST"])
def exam():

    if not login_required():
        return redirect(url_for("login"))

    if "exam_started" not in session:

        session["exam_started"] = True
        session["warnings"] = 0
        session["answers"] = {}
        session["q_no"] = 1

        conn = get_db_connection()

        start_time = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        cursor = conn.execute("""
            INSERT INTO exam_sessions (
                username, start_time, status
            )
            VALUES (?, ?, ?)
        """, (
            session["user"],
            start_time,
            "ACTIVE"
        ))

        session["session_id"] = cursor.lastrowid

        conn.commit()
        conn.close()

    q_no = session.get("q_no", 1)

    if request.method == "POST":

        selected_answer = request.form.get("answer")
        session["answers"][str(q_no)] = selected_answer
        session.modified = True

        q_no += 1
        session["q_no"] = q_no

    if q_no <= len(questions):

        return render_template(
            "exam.html",
            question=questions[q_no],
            q_no=q_no
        )

    return redirect(url_for("result"))


@app.route("/next_question", methods=["POST"])
def next_question():

    if not login_required() or "exam_started" not in session:
        return jsonify({"error": "Exam not started"}), 400

    q_no = session.get("q_no", 1)
    selected_answer = request.form.get("answer")

    session["answers"][str(q_no)] = selected_answer
    session.modified = True

    q_no += 1
    session["q_no"] = q_no

    if q_no <= len(questions):

        return jsonify({
            "finished": False,
            "q_no": q_no,
            "question": questions[q_no]["question"],
            "options": questions[q_no]["options"]
        })

    return jsonify({"finished": True})


# ---------------------------------------------------------
# 8. WARNING SYSTEM
# ---------------------------------------------------------

@app.route("/warning", methods=["POST"])
def warning():

    if "exam_started" not in session:
        return jsonify({
            "warnings": 0,
            "submit": False
        })

    warnings = session.get("warnings", 0) + 1

    session["warnings"] = warnings
    session.modified = True

    if warnings >= 3:
        return jsonify({
            "warnings": warnings,
            "submit": True
        })

    return jsonify({
        "warnings": warnings,
        "submit": False
    })


# ---------------------------------------------------------
# 9. BROWSER EVENT LOGGING
# ---------------------------------------------------------

@app.route("/log_event", methods=["POST"])
def log_event():

    if "exam_started" not in session:
        return jsonify({"error": "Exam not started"}), 400

    data = request.get_json(silent=True) or {}

    event_type = data.get("event_type")
    details = data.get("details", "")

    if not event_type:
        return jsonify({"error": "Event type is required"}), 400

    session_id = session.get("session_id")

    if session_id is None:
        return jsonify({"error": "Session ID missing"}), 400

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_connection()

    conn.execute("""
        INSERT INTO session_events (
            session_id, username, event_type,
            timestamp, question_no, details
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        session_id,
        session.get("user"),
        event_type,
        timestamp,
        session.get("q_no", 1),
        str(details)
    ))

    conn.commit()
    conn.close()

    return jsonify({"success": True})


# ---------------------------------------------------------
# 10. WEBCAM FACE PRESENCE MONITORING
# ---------------------------------------------------------

@app.route("/face_status", methods=["POST"])
def face_status():

    if "exam_started" not in session:
        return jsonify({"error": "Exam not started"}), 400

    if "frame" not in request.files:
        return jsonify({"error": "No camera frame received"}), 400

    session_id = session.get("session_id")

    if session_id is None:
        return jsonify({"error": "Session ID missing"}), 400

    image_bytes = request.files["frame"].read()

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        return jsonify({"error": "Could not read camera frame"}), 400

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(30, 30)
    )

    status = "FACE_PRESENT" if len(faces) > 0 else "FACE_ABSENT"

    now = datetime.now()
    username = session.get("user", "unknown")
    question_no = session.get("q_no", 1)

    absence = face_absence_tracking.get(session_id)

    if status == "FACE_ABSENT" and absence is None:

        face_absence_tracking[session_id] = {
            "start_time": now,
            "username": username,
            "question_no": question_no
        }

    elif status == "FACE_PRESENT" and absence is not None:

        duration = (
            now - absence["start_time"]
        ).total_seconds()

        conn = get_db_connection()

        try:
            conn.execute("""
                INSERT INTO face_absence_intervals (
                    session_id, username, absence_start,
                    presence_return, duration_seconds,
                    question_no, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                absence["username"],
                absence["start_time"].strftime("%Y-%m-%d %H:%M:%S"),
                now.strftime("%Y-%m-%d %H:%M:%S"),
                duration,
                absence["question_no"],
                "COMPLETED"
            ))

            conn.commit()
            face_absence_tracking.pop(session_id, None)

        finally:
            conn.close()

    return jsonify({
        "success": True,
        "status": status,
        "session_id": session_id,
        "question_no": question_no
    })


# ---------------------------------------------------------
# 11. ANALYSIS ROUTE
# ---------------------------------------------------------

@app.route("/analyze_session/<int:session_id>")
def analyze_session(session_id):

    if not login_required():
        return redirect(url_for("login"))

    return jsonify(get_session_analysis(session_id))


# ---------------------------------------------------------
# 12. INTEGRITY SCORE ROUTE
# ---------------------------------------------------------

@app.route("/integrity_score/<int:session_id>")
def integrity_score(session_id):

    if not login_required():
        return redirect(url_for("login"))

    return jsonify(get_integrity_score(session_id))


# ---------------------------------------------------------
# 13. AI REPORT GENERATION
# ---------------------------------------------------------

def generate_ai_report(analysis):

    prompt = f"""
    Write a short, professional online exam integrity report.

    Use only the following verified session data:

    Session ID: {analysis['session_id']}
    Event Counts: {analysis['event_counts']}
    Face Absence Duration: {analysis['total_face_absence']} seconds
    Suspicious Events: {analysis['suspicious_events']}
    Session Status: {analysis['status']}

    Rules:
    - Mention only the information supplied above.
    - TAB_SWITCH means the browser tab or window lost active status.
    - FOCUS_LOSS means the browser window lost focus.
    - FULLSCREEN_EXIT means fullscreen mode was exited.
    - Face absence indicates that the face monitoring system
      did not detect a face during the recorded interval.
    - Do not invent timings, actions, intentions, or evidence.
    - Do not claim that cheating occurred or is proven.
    - Recommend invigilator review.
    - If information is unavailable, state that it is unavailable.

    Use these headings:
    Session Summary
    Recorded Events
    Recommended Follow-up
    """

    llm = ChatOllama(
        model="llama3.2:1b",
        temperature=0
    )

    response = llm.invoke(prompt)

    return response.content


@app.route("/ai_report/<int:session_id>")
def ai_report(session_id):

    if not login_required():
        return redirect(url_for("login"))

    try:
        analysis = get_session_analysis(session_id)
        report = generate_ai_report(analysis)

        return jsonify({
            "session_id": session_id,
            "ai_report": report,
            "analysis": analysis
        })

    except Exception as error:
        return jsonify({
            "error": "AI report generation failed",
            "details": str(error)
        }), 500


@app.route("/ai_report_page/<int:session_id>")
def ai_report_page(session_id):

    if not login_required():
        return redirect(url_for("login"))

    try:
        analysis = get_session_analysis(session_id)
        score_data = get_integrity_score(session_id)
        report = generate_ai_report(analysis)

        return render_template(
            "ai_report.html",
            session_id=session_id,
            analysis=analysis,
            score=score_data["integrity_score"],
            risk=score_data["risk_level"],
            ai_report=report
        )

    except Exception as error:
        return (
            "Unable to generate AI report. "
            "Please check that Ollama is running and the model is available. "
            f"Details: {error}",
            500
        )


# ---------------------------------------------------------
# 14. EXAM RESULT
# ---------------------------------------------------------

@app.route("/result")
def result():

    if not login_required():
        return redirect(url_for("login"))

    if "exam_started" not in session:
        return redirect(url_for("instructions"))

    session_id = session.get("session_id")

    if session_id is not None:
        save_face_absence_at_exam_end(session_id)

    score = 0
    answers = session.get("answers", {})

    for question_number, user_answer in answers.items():

        question_number = int(question_number)

        if user_answer == questions[question_number]["answer"]:
            score += 1

    total = len(questions)
    correct = score
    wrong = total - score

    percentage = round((score / total) * 100, 2)

    status = "PASS ✅" if percentage >= 40 else "FAIL ❌"

    conn = get_db_connection()

    conn.execute("""
        INSERT INTO results (
            username, score, total, percentage, result
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        session.get("user"),
        score,
        total,
        percentage,
        status
    ))

    if session_id:

        end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn.execute("""
            UPDATE exam_sessions
            SET end_time = ?, status = ?
            WHERE session_id = ?
        """, (
            end_time,
            "COMPLETED",
            session_id
        ))

    conn.commit()
    conn.close()

    session.pop("exam_started", None)
    session.pop("warnings", None)
    session.pop("q_no", None)
    session.pop("answers", None)
    session.pop("session_id", None)

    return render_template(
        "result.html",
        score=score,
        total=total,
        correct=correct,
        wrong=wrong,
        percentage=percentage,
        status=status
    )


# ---------------------------------------------------------
# 15. SESSION DETAILS
# ---------------------------------------------------------

@app.route("/session_details/<int:session_id>")
def session_details(session_id):

    if not login_required():
        return redirect(url_for("login"))

    conn = get_db_connection()

    records = conn.execute("""
        SELECT *
        FROM face_absence_intervals
        WHERE session_id = ?
        ORDER BY absence_id DESC
    """, (session_id,)).fetchall()

    events = conn.execute("""
        SELECT *
        FROM session_events
        WHERE session_id = ?
        ORDER BY event_id DESC
    """, (session_id,)).fetchall()

    conn.close()

    analysis = get_session_analysis(session_id)
    score_data = get_integrity_score(session_id)

    return render_template(
        "session_details.html",
        session_id=session_id,
        records=records,
        events=events,
        analysis=analysis,
        score=score_data["integrity_score"],
        risk=score_data["risk_level"]
    )


# ---------------------------------------------------------
# 16. INVIGILATOR DASHBOARD
# ---------------------------------------------------------

@app.route("/dashboard")
def dashboard():

    if not login_required():
        return redirect(url_for("login"))

    conn = get_db_connection()

    sessions = get_session_ids(conn)

    selected_session = request.args.get("session_id", "all")

    valid_sessions = [
        str(row["session_id"])
        for row in sessions
    ]

    if selected_session not in valid_sessions:
        selected_session = "all"

    if selected_session == "all":

        records = conn.execute("""
            SELECT *
            FROM face_absence_intervals
            ORDER BY absence_id DESC
        """).fetchall()

        events = conn.execute("""
            SELECT *
            FROM session_events
            ORDER BY event_id DESC
        """).fetchall()

        selected_sessions = sessions

    else:

        records = conn.execute("""
            SELECT *
            FROM face_absence_intervals
            WHERE session_id = ?
            ORDER BY absence_id DESC
        """, (selected_session,)).fetchall()

        events = conn.execute("""
            SELECT *
            FROM session_events
            WHERE session_id = ?
            ORDER BY event_id DESC
        """, (selected_session,)).fetchall()

        selected_sessions = [
            row for row in sessions
            if str(row["session_id"]) == selected_session
        ]

    # Session-level analysis.
    session_analysis = []

    for row in selected_sessions:

        sid = row["session_id"]

        score_data = get_integrity_score(sid)
        analysis = get_session_analysis(sid)

        session_analysis.append({
            "session_id": sid,
            "score": score_data["integrity_score"],
            "risk": score_data["risk_level"],
            "status": analysis["status"]
        })

    # K-Means session clustering.
    cluster_data = []

    for row in sessions:

        sid = row["session_id"]

        score = get_integrity_score(sid)["integrity_score"]

        event_count = conn.execute("""
            SELECT COUNT(*)
            FROM session_events
            WHERE session_id = ?
        """, (sid,)).fetchone()[0]

        absence_count = conn.execute("""
            SELECT COUNT(*)
            FROM face_absence_intervals
            WHERE session_id = ?
        """, (sid,)).fetchone()[0]

        cluster_data.append({
            "session_id": sid,
            "integrity_score": score,
            "event_count": event_count,
            "absence_count": absence_count
        })

    # Retrieve screenshot evidence.
    evidence_files = []

    for filename in os.listdir(EVIDENCE_FOLDER):

        if not filename.startswith("evidence_"):
            continue

        parts = filename.split("_")

        if len(parts) < 3:
            continue

        try:
            evidence_session_id = int(parts[1])
        except ValueError:
            continue

        if (
            selected_session == "all"
            or str(evidence_session_id) == selected_session
        ):
            evidence_files.append({
                "filename": filename,
                "session_id": evidence_session_id
            })

    evidence_files.sort(
        key=lambda item: item["filename"],
        reverse=True
    )

    conn.close()

    cluster_analysis = []

    if len(cluster_data) >= 2:

        df = pd.DataFrame(cluster_data)

        features = df[[
            "integrity_score",
            "event_count",
            "absence_count"
        ]]

        scaled_features = StandardScaler().fit_transform(features)

        distinct_count = len(
            np.unique(scaled_features, axis=0)
        )

        cluster_count = min(3, distinct_count)

        if cluster_count >= 2:

            model = KMeans(
                n_clusters=cluster_count,
                random_state=42,
                n_init=10
            )

            df["cluster"] = model.fit_predict(scaled_features)

            cluster_analysis = df.to_dict(orient="records")

    return render_template(
        "dashboard.html",
        records=records,
        events=events,
        sessions=sessions,
        session_analysis=session_analysis,
        selected_session=selected_session,
        cluster_analysis=cluster_analysis,
        evidence_files=evidence_files
    )


# ---------------------------------------------------------
# 17. STUDENT EXAM HISTORY
# ---------------------------------------------------------

@app.route("/history")
def history():

    if not login_required():
        return redirect(url_for("login"))

    username = session.get("user")

    conn = get_db_connection()

    results = conn.execute("""
        SELECT *
        FROM results
        WHERE username = ?
        ORDER BY id DESC
    """, (username,)).fetchall()

    conn.close()

    return render_template(
        "history.html",
        results=results
    )


# ---------------------------------------------------------
# 18. CSV EXPORT
# ---------------------------------------------------------

@app.route("/export_csv")
def export_csv():

    if not login_required():
        return redirect(url_for("login"))

    conn = get_db_connection()
    sessions = get_session_ids(conn)

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Session ID",
        "Integrity Score",
        "Risk Level",
        "Session Status",
        "Event Count",
        "Face Absence Count"
    ])

    for row in sessions:

        sid = row["session_id"]

        score_data = get_integrity_score(sid)
        analysis = get_session_analysis(sid)

        event_count = conn.execute("""
            SELECT COUNT(*)
            FROM session_events
            WHERE session_id = ?
        """, (sid,)).fetchone()[0]

        absence_count = conn.execute("""
            SELECT COUNT(*)
            FROM face_absence_intervals
            WHERE session_id = ?
        """, (sid,)).fetchone()[0]

        writer.writerow([
            sid,
            score_data["integrity_score"],
            score_data["risk_level"],
            analysis["status"],
            event_count,
            absence_count
        ])

    conn.close()

    response = make_response(output.getvalue())

    response.headers["Content-Disposition"] = (
        "attachment; filename=examguard_analytics.csv"
    )

    response.headers["Content-Type"] = (
        "text/csv; charset=utf-8"
    )

    return response


# ---------------------------------------------------------
# 19. JSON EXPORT
# ---------------------------------------------------------

@app.route("/export_json")
def export_json():

    if not login_required():
        return redirect(url_for("login"))

    conn = get_db_connection()
    sessions = get_session_ids(conn)

    export_data = []

    for row in sessions:

        sid = row["session_id"]

        score_data = get_integrity_score(sid)
        analysis = get_session_analysis(sid)

        events = conn.execute("""
            SELECT *
            FROM session_events
            WHERE session_id = ?
            ORDER BY event_id
        """, (sid,)).fetchall()

        absences = conn.execute("""
            SELECT *
            FROM face_absence_intervals
            WHERE session_id = ?
            ORDER BY absence_id
        """, (sid,)).fetchall()

        export_data.append({
            "session_id": sid,
            "integrity_score": score_data["integrity_score"],
            "risk_level": score_data["risk_level"],
            "session_status": analysis["status"],
            "event_counts": analysis["event_counts"],
            "suspicious_events": analysis["suspicious_events"],
            "events": [dict(event) for event in events],
            "face_absence_intervals": [
                dict(absence) for absence in absences
            ]
        })

    conn.close()

    response = make_response(
        json.dumps(export_data, indent=4)
    )

    response.headers["Content-Disposition"] = (
        "attachment; filename=examguard_analytics.json"
    )

    response.headers["Content-Type"] = (
        "application/json; charset=utf-8"
    )

    return response


# ---------------------------------------------------------
# 20. SCREENSHOT EVIDENCE
# ---------------------------------------------------------

@app.route("/save_evidence", methods=["POST"])
def save_evidence():

    if "user" not in session or "exam_started" not in session:
        return jsonify({"status": "unauthorized"}), 401

    session_id = session.get("session_id")

    if session_id is None:
        return jsonify({"status": "missing session"}), 400

    data = request.get_json(silent=True) or {}
    image = data.get("image")

    if not image or "," not in image:
        return jsonify({"status": "invalid image"}), 400

    try:
        image_data = image.split(",", 1)[1]
        image_bytes = base64.b64decode(image_data, validate=True)

        filename = (
            f"evidence_{session_id}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        )

        filepath = os.path.join(EVIDENCE_FOLDER, filename)

        with open(filepath, "wb") as file:
            file.write(image_bytes)

        return jsonify({
            "status": "saved",
            "filename": filename
        })

    except Exception as error:
        print("Evidence save error:", error)
        return jsonify({"status": "failed"}), 500


@app.route("/evidence/<filename>")
def view_evidence(filename):

    if not login_required():
        return redirect(url_for("login"))

    return send_from_directory(
        EVIDENCE_FOLDER,
        filename
    )


# ---------------------------------------------------------
# 21. APPLICATION START
# ---------------------------------------------------------

if __name__ == "__main__":

    init_db()

    app.run(debug=True)