
import sqlite3
import os

# Database file location
DB_PATH = os.path.join(
    os.path.dirname(__file__),
    "smartissue.db"
)

# Create database and issues table
def initialize_database():

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS issues (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            priority TEXT NOT NULL,
            status TEXT DEFAULT 'Open',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


# Save a submitted issue
def save_issue(title, description, priority):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO issues (title, description, priority)
        VALUES (?, ?, ?)
    """, (title, description, priority))

    connection.commit()
    connection.close()


# Retrieve all submitted issues
def get_all_issues():

    connection = sqlite3.connect(DB_PATH)

    query = """
        SELECT id, title, description, priority, status, created_at
        FROM issues
        ORDER BY
            CASE priority
                WHEN 'High' THEN 1
                WHEN 'Medium' THEN 2
                WHEN 'Low' THEN 3
                ELSE 4
            END,
            created_at DESC
    """

    cursor = connection.cursor()
    cursor.execute(query)

    issues = cursor.fetchall()

    connection.close()

    return issues


def delete_issue(issue_id):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute(
        "DELETE FROM issues WHERE id = ?",
        (issue_id,)
    )

    connection.commit()
    connection.close()