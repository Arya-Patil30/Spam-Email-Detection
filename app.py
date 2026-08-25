"""
Enhanced Flask Web Application for Spam Email Detection System
Includes:
1. KNN Spam / Ham Classifier with OTP & Phishing Domain Heuristics
2. User Registration, Login, and Profile Management
3. Persistent Prediction History with SQLite database
4. Real-time Search and Filter System
"""

import os
import sys
import joblib
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash, send_from_directory

# Ensure UTF-8 output on Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from src.database import (
    init_db,
    create_user,
    authenticate_user,
    get_user_by_id,
    save_prediction,
    get_user_history,
    get_user_stats,
    delete_history_item,
    clear_user_history
)
from src.knn_explainer import KNNExplainer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODEL_PATH = os.path.join(MODELS_DIR, "spam_knn_pipeline.joblib")

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'spam-shield-super-secret-key-2026')

# Initialize SQLite database tables
init_db()

# Global variables for model pipeline
pipeline_data = None
explainer = None


def load_model_if_needed():
    global pipeline_data, explainer
    if os.path.exists(MODEL_PATH):
        try:
            pipeline_data = joblib.load(MODEL_PATH)
            explainer = KNNExplainer(
                model=pipeline_data['model'],
                vectorizer=pipeline_data['vectorizer'],
                train_texts=pipeline_data['train_texts'],
                train_labels=pipeline_data['train_labels']
            )
            print("[INFO] Model pipeline loaded successfully.")
        except Exception as e:
            print(f"[ERROR] Error loading model pipeline: {e}")


# ============================================================================
# MAIN APPLICATION ROUTES
# ============================================================================

@app.route('/')
def index():
    """Main Detector Page."""
    load_model_if_needed()
    user_id = session.get('user_id')
    stats = get_user_stats(user_id)
    return render_template('index.html', stats=stats)


# ============================================================================
# AUTHENTICATION ROUTES (REGISTRATION / LOGIN / LOGOUT / PROFILE)
# ============================================================================

@app.route('/register', methods=['GET', 'POST'])
def register():
    """User Registration Route."""
    if session.get('user_id'):
        return redirect(url_for('profile'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '').strip()
        full_name = request.form.get('full_name', '').strip()

        if not username or not email or not password:
            flash("Please fill in all required fields.", "danger")
            return render_template('register.html')

        res = create_user(username=username, email=email, password=password, full_name=full_name)
        if res['success']:
            user = res['user']
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['email'] = user['email']
            flash("Account registered successfully! Welcome to Spam Shield.", "success")
            return redirect(url_for('profile'))
        else:
            flash(res['error'], "danger")

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """User Login Route."""
    if session.get('user_id'):
        return redirect(url_for('profile'))

    if request.method == 'POST':
        username_or_email = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if not username_or_email or not password:
            flash("Please enter both username/email and password.", "danger")
            return render_template('login.html')

        user = authenticate_user(username_or_email, password)
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['email'] = user['email']
            flash(f"Welcome back, {user.get('full_name') or user['username']}!", "success")
            return redirect(url_for('profile'))
        else:
            flash("Invalid username or password. Please try again.", "danger")

    return render_template('login.html')


@app.route('/logout')
def logout():
    """User Logout Route."""
    session.clear()
    flash("You have been successfully logged out.", "info")
    return redirect(url_for('login'))


@app.route('/profile')
def profile():
    """User Profile Page."""
    user_id = session.get('user_id')
    if not user_id:
        flash("Please log in to view your profile.", "info")
        return redirect(url_for('login'))

    user = get_user_by_id(user_id)
    if not user:
        session.clear()
        return redirect(url_for('login'))

    stats = get_user_stats(user_id)
    recent_items = get_user_history(user_id=user_id, limit=5)
    return render_template('profile.html', user=user, stats=stats, recent_items=recent_items)


# ============================================================================
# HISTORY & SEARCH ROUTES
# ============================================================================

@app.route('/history')
def history():
    """Dedicated History & Search Page."""
    user_id = session.get('user_id')
    search_q = request.args.get('q', '').strip()
    filter_type = request.args.get('filter', 'all').strip()

    history_items = get_user_history(user_id=user_id, search_query=search_q, filter_type=filter_type)
    stats = get_user_stats(user_id)
    return render_template('history.html', history_items=history_items, stats=stats, search_q=search_q)


# ============================================================================
# PREDICTION & HISTORY JSON APIs
# ============================================================================

@app.route('/api/predict', methods=['POST'])
def predict_api():
    """Real-time Prediction Endpoint + Auto DB Persistence."""
    load_model_if_needed()
    if explainer is None:
        return jsonify({
            "error": "Model is not trained yet. Please run `python train.py` first."
        }), 400

    data = request.get_json() or {}
    text = data.get('text', '').strip()
    k = int(data.get('k', 5))

    if not text:
        return jsonify({"error": "Please enter or paste email content."}), 400

    explanation = explainer.explain_prediction(text, k=k)
    
    # Save to SQLite database
    user_id = session.get('user_id')
    try:
        history_id = save_prediction(user_id=user_id, email_text=text, explanation=explanation)
        explanation['history_id'] = history_id
    except Exception as e:
        print(f"[WARN] Failed to save prediction to DB: {e}")

    return jsonify({
        "success": True,
        "data": explanation
    })


@app.route('/api/history', methods=['GET'])
def api_history():
    """Returns JSON list of past scans with search query filtering."""
    user_id = session.get('user_id')
    query = request.args.get('q', None)
    filter_type = request.args.get('filter', None)
    limit = int(request.args.get('limit', 100))

    items = get_user_history(user_id=user_id, search_query=query, filter_type=filter_type, limit=limit)
    return jsonify({
        "success": True,
        "history": items
    })


@app.route('/api/history/<int:item_id>/delete', methods=['POST'])
def api_delete_history(item_id):
    """Deletes a specific history record."""
    user_id = session.get('user_id')
    success = delete_history_item(item_id, user_id=user_id)
    return jsonify({"success": success})


@app.route('/api/history/clear', methods=['POST'])
def api_clear_history():
    """Clears all history records."""
    user_id = session.get('user_id')
    success = clear_user_history(user_id=user_id)
    return jsonify({"success": success})


@app.route('/reports/<path:filename>')
def serve_report(filename):
    return send_from_directory(REPORTS_DIR, filename)


@app.errorhandler(500)
def internal_server_error(e):
    import traceback
    traceback.print_exc()
    return f"""
    <div style="font-family: sans-serif; max-width: 600px; margin: 50px auto; padding: 24px; border: 1px solid #fca5a5; border-radius: 12px; background: #fef2f2; color: #991b1b;">
      <h2>⚠️ Server Notice</h2>
      <p>An unexpected error occurred while loading this page: <code>{str(e)}</code></p>
      <a href="/" style="display: inline-block; margin-top: 12px; padding: 8px 16px; background: #4f46e5; color: white; border-radius: 6px; text-decoration: none; font-weight: 600;">Return to Spam Detector</a>
    </div>
    """, 500


@app.errorhandler(404)
def not_found_error(e):
    return redirect(url_for('index'))


if __name__ == '__main__':
    load_model_if_needed()
    print("\n" + "=" * 60)
    print(" [RUNNING] Spam Email Detection Web App:")
    print(" >> Local URL:   http://127.0.0.1:5000")
    print(" >> Network URL: http://192.168.1.53:5000")
    print("=" * 60 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
