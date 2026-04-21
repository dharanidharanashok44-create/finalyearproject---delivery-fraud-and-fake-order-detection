from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3
import joblib
import hashlib
import pandas as pd

app = Flask(__name__)
app.secret_key = "shopzone123"

model = joblib.load("fraud_model.pkl")

def get_db():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    db = get_db()
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            name     TEXT,
            email    TEXT UNIQUE,
            password TEXT,
            phone    TEXT,
            address  TEXT
        );
        CREATE TABLE IF NOT EXISTS orders (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id            INTEGER,
            user_name          TEXT,
            product_name       TEXT,
            order_value        INTEGER,
            payment_type       INTEGER,
            payment_label      TEXT,
            cancellation_count INTEGER,
            order_frequency    INTEGER,
            address_repetition INTEGER,
            fraud_prediction   INTEGER,
            fraud_probability  REAL,
            status             TEXT DEFAULT 'Confirmed',
            address            TEXT,
            created_at         TEXT DEFAULT CURRENT_TIMESTAMP
        );
    """)
    db.commit()
    db.close()

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def current_user():
    if 'user_id' not in session:
        return None
    db   = get_db()
    user = db.execute("SELECT * FROM users WHERE id=?",
                      (session['user_id'],)).fetchone()
    db.close()
    return user

def get_user_stats(user_id):
    db = get_db()
    cancel = db.execute(
        "SELECT COUNT(*) as c FROM orders WHERE user_id=? AND status='Cancelled'",
        (user_id,)).fetchone()['c']
    total = db.execute(
        "SELECT COUNT(*) as c FROM orders WHERE user_id=?",
        (user_id,)).fetchone()['c']
    db.close()
    return cancel, total + 1

# ── Home ────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template("index.html", user=current_user())

# ── Signup ──────────────────────────────────────────────────────
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name    = request.form['name']
        email   = request.form['email']
        pw      = request.form['password']
        phone   = request.form['phone']
        address = request.form['address']
        db = get_db()
        if db.execute("SELECT id FROM users WHERE email=?",
                      (email,)).fetchone():
            flash("Email already registered!", "danger")
            db.close()
            return render_template("signup.html")
        db.execute(
            "INSERT INTO users(name,email,password,phone,address) VALUES(?,?,?,?,?)",
            (name, email, hash_pw(pw), phone, address))
        db.commit()
        user = db.execute("SELECT * FROM users WHERE email=?",
                          (email,)).fetchone()
        db.close()
        session['user_id'] = user['id']
        flash("Account created successfully!", "success")
        return redirect(url_for('products'))
    return render_template("signup.html")

# ── Login ───────────────────────────────────────────────────────
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email'].strip().lower()
        pw    = request.form['password']
        role  = request.form.get('role', 'customer')
        db    = get_db()
        user  = db.execute(
            "SELECT * FROM users WHERE email=? AND password=?",
            (email, hash_pw(pw))).fetchone()
        db.close()

        if user:
            # Admin trying to login as customer
            if user['email'] == 'admin@shopzone.com' and role == 'customer':
                flash("You are Admin! Please use Admin Login.", "danger")
                return render_template("login.html")

            # Customer trying to login as admin
            if user['email'] != 'admin@shopzone.com' and role == 'admin':
                flash("You are not an Admin!", "danger")
                return render_template("login.html")

            session['user_id'] = user['id']
            flash(f"Welcome, {user['name']}!", "success")

            # Redirect based on role
            if user['email'] == 'admin@shopzone.com':
                return redirect(url_for('admin'))
            else:
                return redirect(url_for('products'))

        flash("Wrong email or password!", "danger")
    return render_template("login.html")

# ── Logout ──────────────────────────────────────────────────────
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

# ── Products ────────────────────────────────────────────────────
@app.route('/products')
def products():
    user = current_user()
    if not user:
        flash("Please login first!", "warning")
        return redirect(url_for('login'))

    # Block admin from products page
    if user['email'] == 'admin@shopzone.com':
        flash("Admins cannot purchase products!", "danger")
        return redirect(url_for('admin'))

    return render_template("products.html", user=current_user())

# ── Place Order ─────────────────────────────────────────────────
@app.route('/order', methods=['POST'])
def order():
    user = current_user()
    if not user:
        return redirect(url_for('login'))

    # Block admin from placing orders
    if user['email'] == 'admin@shopzone.com':
        flash("Admins cannot place orders!", "danger")
        return redirect(url_for('admin'))

    product_name     = request.form['product_name']
    order_value      = int(request.form['order_value'])
    payment_type     = int(request.form['payment_type'])
    payment_label    = "COD" if payment_type == 1 else "Online"
    delivery_address = request.form['delivery_address'].strip().lower()

    # ── Auto check address repetition (similarity matching) ──
    from difflib import SequenceMatcher

    db = get_db()
    # Get current user's own registered address
    own_address = (user['address'] or '').strip().lower()

    # Get all other users' addresses
    other_users = db.execute(
        "SELECT address FROM users WHERE id != ? AND address IS NOT NULL",
        (user['id'],)).fetchall()
    db.close()

    address_rep = 0

    # Check 1: Does delivery address match ANOTHER user's address?
    # e.g. Dharani types Raj's address → address_rep = 1
    for other in other_users:
        other_addr = (other['address'] or '').strip().lower()
        if not other_addr:
            continue
        ratio = SequenceMatcher(None, delivery_address, other_addr).ratio()
        if ratio >= 0.80:
            address_rep = 1
            break

    # Check 2: Does delivery address NOT match user's own registered address?
    # e.g. Dharani types "chengalpattu 66" which is not her address
    # and not any other user's address → still flag as suspicious
    if address_rep == 0 and own_address:
        own_ratio = SequenceMatcher(None, delivery_address, own_address).ratio()
        if own_ratio < 0.60:
            # Delivery address is very different from user's own address
            # AND does not match any registered user
            # → treat as unverified address → address_rep = 1
            address_rep = 1

    # ── Get stats from database ─────────────────────────────
    cancel_count, order_freq = get_user_stats(user['id'])

    # ── ML Fraud Detection ──────────────────────────────────
    features = pd.DataFrame(
        [[order_value, payment_type, cancel_count,
          order_freq, address_rep]],
        columns=['order_value', 'payment_type',
                 'cancellation_count', 'order_frequency',
                 'address_repetition']
    )

    prediction = int(model.predict(features)[0])
    proba      = round(float(
        model.predict_proba(features)[0][1]) * 100, 1)

    # ── Save to Database ────────────────────────────────────
    db = get_db()
    db.execute("""
        INSERT INTO orders
        (user_id, user_name, product_name, order_value,
         payment_type, payment_label, cancellation_count,
         order_frequency, address_repetition,
         fraud_prediction, fraud_probability,
         status, address)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (user['id'], user['name'], product_name,
          order_value, payment_type, payment_label,
          cancel_count, order_freq, address_rep,
          prediction, proba, 'Confirmed',
          delivery_address))
    order_id = db.execute(
        "SELECT last_insert_rowid()").fetchone()[0]
    db.commit()
    db.close()

    return render_template("order_success.html",
        user=user,
        order_id=order_id,
        product_name=product_name,
        order_value=order_value,
        payment_label=payment_label,
        prediction=prediction,
        proba=proba)

# ── Cancel Order ────────────────────────────────────────────────
@app.route('/cancel_order/<int:order_id>', methods=['POST'])
def cancel_order(order_id):
    user = current_user()
    if not user:
        return redirect(url_for('login'))
    db = get_db()
    db.execute(
        "UPDATE orders SET status='Cancelled' WHERE id=? AND user_id=?",
        (order_id, user['id']))
    db.commit()
    db.close()
    flash("Order cancelled!", "info")
    return redirect(url_for('my_orders'))

# ── My Orders ───────────────────────────────────────────────────
@app.route('/my_orders')
def my_orders():
    user = current_user()
    if not user:
        return redirect(url_for('login'))

    # Block admin from my orders page
    if user['email'] == 'admin@shopzone.com':
        flash("Admins cannot view orders here!", "danger")
        return redirect(url_for('admin'))

    db     = get_db()
    orders = db.execute(
        "SELECT * FROM orders WHERE user_id=? ORDER BY created_at DESC",
        (user['id'],)).fetchall()
    db.close()
    return render_template("my_orders.html", user=user, orders=orders)

# ── Admin ───────────────────────────────────────────────────────
@app.route('/admin')
def admin():
    user = current_user()
    if not user or user['email'] != 'admin@shopzone.com':
        flash("Admin access only!", "danger")
        return redirect(url_for('login'))

    db     = get_db()
    orders = db.execute("""
        SELECT o.*, u.email as user_email,
               u.phone as user_phone
        FROM orders o
        JOIN users u ON o.user_id = u.id
        ORDER BY o.created_at DESC
    """).fetchall()
    db.close()

    total     = len(orders)
    fraud     = sum(1 for o in orders if o['fraud_prediction'] == 1)
    genuine   = total - fraud
    cancelled = sum(1 for o in orders if o['status'] == 'Cancelled')
    revenue   = sum(o['order_value'] for o in orders
                    if o['status'] != 'Cancelled')

    return render_template("admin.html",
        user=user, orders=orders,
        total=total, fraud=fraud, genuine=genuine,
        cancelled=cancelled, revenue=revenue)

# ── Seed Admin ──────────────────────────────────────────────────
def seed_admin():
    db = get_db()
    if not db.execute(
        "SELECT id FROM users WHERE email='admin@shopzone.com'"
    ).fetchone():
        db.execute(
            "INSERT INTO users(name,email,password,phone,address) VALUES(?,?,?,?,?)",
            ("Admin", "admin@shopzone.com", hash_pw("admin123"),
             "9999999999", "ShopZone HQ"))
        db.commit()
    db.close()

if __name__ == '__main__':
    init_db()
    seed_admin()
    print("Running at http://127.0.0.1:5000")
    app.run(debug=True)