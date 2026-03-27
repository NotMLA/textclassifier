import sqlite3

DB_NAME = "hiring_classifier.db"

def create_tables():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    # Users table
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            email TEXT PRIMARY KEY,
            password TEXT
        )
    """)

    # Results table
    c.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT,
            text TEXT,
            prediction TEXT,
            confidence REAL,
            gender TEXT,
            bias REAL
        )
    """)

    conn.commit()
    conn.close()


def add_user(email, password):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    try:
        c.execute("INSERT INTO users VALUES (?, ?)", (email, password))
        conn.commit()
        return True
    except:
        return False
    finally:
        conn.close()


def login_user(email, password):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    c.execute("SELECT * FROM users WHERE email=? AND password=?", (email, password))
    user = c.fetchone()

    conn.close()
    return user


def insert_result(email, text, prediction, confidence, gender, bias):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    c.execute("""
        INSERT INTO results (email, text, prediction, confidence, gender, bias)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (email, text, prediction, confidence, gender, bias))

    conn.commit()
    conn.close()


def get_user_results(email):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    c.execute("SELECT * FROM results WHERE email=?", (email,))
    data = c.fetchall()

    conn.close()
    return data