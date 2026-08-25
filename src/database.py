"""
Database Layer for Spam Email Detection System
Uses SQLite to manage users, authentication, prediction history, and analytics.
"""

import os
import json
import sqlite3
from datetime import datetime
from typing import List, Dict, Optional, Any
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "app.db")


def get_db_connection() -> sqlite3.Connection:
    """Returns a SQLite connection with Row factory enabled."""
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes database tables if they do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Users Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        full_name TEXT DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Predictions / Email History Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        email_text TEXT NOT NULL,
        subject TEXT DEFAULT '',
        is_spam INTEGER NOT NULL,
        verdict TEXT NOT NULL,
        confidence_pct REAL NOT NULL,
        spam_prob_pct REAL NOT NULL,
        ham_prob_pct REAL NOT NULL,
        keywords_json TEXT DEFAULT '[]',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    """)

    # Indices for fast search
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_history_user ON history(user_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_history_date ON history(created_at);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_history_spam ON history(is_spam);")

    conn.commit()
    conn.close()


def create_user(username: str, email: str, password: str, full_name: str = '') -> Dict[str, Any]:
    """Registers a new user with hashed password."""
    username = username.strip().lower()
    email = email.strip().lower()
    
    if len(username) < 3:
        return {"success": False, "error": "Username must be at least 3 characters long."}
    if len(password) < 4:
        return {"success": False, "error": "Password must be at least 4 characters long."}

    password_hash = generate_password_hash(password)
    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            "INSERT INTO users (username, email, password_hash, full_name) VALUES (?, ?, ?, ?)",
            (username, email, password_hash, full_name.strip())
        )
        conn.commit()
        user_id = cursor.lastrowid
        return {
            "success": True,
            "user": {
                "id": user_id,
                "username": username,
                "email": email,
                "full_name": full_name
            }
        }
    except sqlite3.IntegrityError as e:
        err_msg = str(e).lower()
        if "username" in err_msg:
            return {"success": False, "error": "Username is already taken. Please choose another."}
        elif "email" in err_msg:
            return {"success": False, "error": "Email is already registered. Please login."}
        return {"success": False, "error": "Account registration failed. Please try again."}
    finally:
        conn.close()


def authenticate_user(username_or_email: str, password: str) -> Optional[Dict[str, Any]]:
    """Validates login credentials and returns user dict if valid."""
    query_val = username_or_email.strip().lower()
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM users WHERE username = ? OR email = ?",
        (query_val, query_val)
    )
    user_row = cursor.fetchone()
    conn.close()

    if user_row and check_password_hash(user_row['password_hash'], password):
        return {
            "id": user_row['id'],
            "username": user_row['username'],
            "email": user_row['email'],
            "full_name": user_row['full_name'],
            "created_at": user_row['created_at']
        }
    return None


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Retrieves user profile data by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, email, full_name, created_at FROM users WHERE id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return dict(row)
    return None


def extract_subject_preview(text: str) -> str:
    """Extracts a subject line or clean snippet preview from text."""
    lines = text.strip().splitlines()
    for line in lines:
        if line.lower().startswith('subject:'):
            return line[8:].strip()
    # Fallback to first line
    first_line = lines[0] if lines else "Email scan"
    return first_line[:60] + ("..." if len(first_line) > 60 else "")


def save_prediction(user_id: Optional[int], email_text: str, explanation: dict) -> int:
    """Saves a prediction result into the history database."""
    subject = extract_subject_preview(email_text)
    is_spam = 1 if explanation.get('is_spam') else 0
    verdict = explanation.get('prediction', 'ham').upper()
    confidence = float(explanation.get('confidence_pct', 0.0))
    spam_prob = float(explanation.get('spam_probability_pct', 0.0))
    ham_prob = float(explanation.get('ham_probability_pct', 0.0))
    keywords_json = json.dumps(explanation.get('keywords', []))

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO history (
            user_id, email_text, subject, is_spam, verdict,
            confidence_pct, spam_prob_pct, ham_prob_pct, keywords_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (user_id, email_text, subject, is_spam, verdict, confidence, spam_prob, ham_prob, keywords_json))
    
    conn.commit()
    history_id = cursor.lastrowid
    conn.close()
    return history_id


def get_user_history(
    user_id: Optional[int] = None,
    search_query: Optional[str] = None,
    filter_type: Optional[str] = None,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """
    Retrieves prediction history with search query filtering,
    verdict filtering (all, spam, ham), and sorting.
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    conditions = []
    params = []

    if user_id is not None:
        conditions.append("user_id = ?")
        params.append(user_id)

    if filter_type == 'spam':
        conditions.append("is_spam = 1")
    elif filter_type == 'ham':
        conditions.append("is_spam = 0")

    if search_query:
        search_like = f"%{search_query.strip()}%"
        conditions.append("(email_text LIKE ? OR subject LIKE ? OR keywords_json LIKE ?)")
        params.extend([search_like, search_like, search_like])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
        SELECT * FROM history
        {where_clause}
        ORDER BY created_at DESC
        LIMIT ?
    """
    params.append(limit)

    cursor.execute(sql, params)
    rows = cursor.fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        try:
            item['keywords'] = json.loads(item['keywords_json'])
        except Exception:
            item['keywords'] = []
        item['preview'] = item['email_text'][:120] + ("..." if len(item['email_text']) > 120 else "")
        results.append(item)

    return results


def get_user_stats(user_id: Optional[int] = None) -> Dict[str, Any]:
    """Computes aggregate scan stats (total scans, spam count, ham count, spam percentage)."""
    conn = get_db_connection()
    cursor = conn.cursor()

    if user_id is not None:
        cursor.execute("SELECT COUNT(*) as total, SUM(is_spam) as spam_count FROM history WHERE user_id = ?", (user_id,))
    else:
        cursor.execute("SELECT COUNT(*) as total, SUM(is_spam) as spam_count FROM history")

    row = cursor.fetchone()
    conn.close()

    total = row['total'] if row and row['total'] else 0
    spam_count = row['spam_count'] if row and row['spam_count'] else 0
    ham_count = total - spam_count
    spam_ratio = round((spam_count / total * 100), 1) if total > 0 else 0.0

    return {
        "total_scans": total,
        "spam_count": spam_count,
        "ham_count": ham_count,
        "spam_ratio_pct": spam_ratio,
        "ham_ratio_pct": round(100.0 - spam_ratio, 1) if total > 0 else 0.0
    }


def delete_history_item(history_id: int, user_id: Optional[int] = None) -> bool:
    """Deletes a specific history record."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if user_id is not None:
        cursor.execute("DELETE FROM history WHERE id = ? AND user_id = ?", (history_id, user_id))
    else:
        cursor.execute("DELETE FROM history WHERE id = ?", (history_id,))
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted


def clear_user_history(user_id: Optional[int] = None) -> bool:
    """Clears all history records for a user or globally."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if user_id is not None:
        cursor.execute("DELETE FROM history WHERE user_id = ?", (user_id,))
    else:
        cursor.execute("DELETE FROM history")
    conn.commit()
    conn.close()
    return True
