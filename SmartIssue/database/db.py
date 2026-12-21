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

    # Columns added in v2. Older databases are upgraded in place,
    # so issues that were already saved are kept.
    existing = {row[1] for row in cursor.execute("PRAGMA table_info(issues)")}
    if "assignee" not in existing:
        cursor.execute("ALTER TABLE issues ADD COLUMN assignee TEXT DEFAULT 'Unassigned'")
    if "updated_at" not in existing:
        cursor.execute("ALTER TABLE issues ADD COLUMN updated_at TIMESTAMP")

    connection.commit()
    connection.close()


# Save a submitted issue
def save_issue(title, description, priority):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO issues (title, description, priority, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
    """, (title, description, priority))

    new_id = cursor.lastrowid
    connection.commit()
    connection.close()

    return new_id


# Retrieve all submitted issues
def get_all_issues():

    connection = sqlite3.connect(DB_PATH)

    query = """
        SELECT id, title, description, priority, status, created_at,
               COALESCE(assignee, 'Unassigned'),
               COALESCE(updated_at, created_at)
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


# Update the status and assigned team of an issue
def update_issue(issue_id, status, assignee):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute(
        """
        UPDATE issues
        SET status = ?, assignee = ?, updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
        """,
        (status, assignee, issue_id)
    )

    connection.commit()
    connection.close()


# Change only the status of an issue (Open / In Progress / Resolved)
def update_status(issue_id, status):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute(
        "UPDATE issues SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        (status, issue_id)
    )

    connection.commit()
    connection.close()


# Replace the predicted priority (used after training a new model)
def update_priority(issue_id, priority):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute(
        "UPDATE issues SET priority = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        (priority, issue_id)
    )

    connection.commit()
    connection.close()


def delete_issue(issue_id):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute(
        "DELETE FROM issues WHERE id = ?",
        (issue_id,)
    )

    connection.commit()
    connection.close()
