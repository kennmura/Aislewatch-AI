"""Reset a local store owner's password and sign that account out everywhere."""
from argparse import ArgumentParser
import getpass
import os
from pathlib import Path
from .db import Storage, audit, password_record


def reset(home, username, password):
    db_store = Storage(home)
    if not db_store.db_path.is_file():
        raise ValueError("No store database found. Check AISLEWATCH_HOME.")
    if not 12 <= len(password) <= 128:
        raise ValueError("Use a password between 12 and 128 characters.")
    with db_store.open(True) as db:
        owner = db.execute("SELECT id,username FROM users WHERE username=? AND role='owner'",
                           (username.strip().lower(),)).fetchone()
        if not owner:
            raise ValueError("Local owner not found.")
        db.execute("UPDATE users SET password_hash=? WHERE id=?", (password_record(password), owner["id"]))
        db.execute("DELETE FROM sessions WHERE user_id=?", (owner["id"],))
        audit(db, "Local administrator", "Reset owner password", owner["username"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("username", help="Local owner username")
    args = parser.parse_args()
    password = getpass.getpass("New password (12 to 128 characters): ")
    if password != getpass.getpass("Repeat password: "):
        parser.error("Passwords did not match.")
    try:
        reset(os.environ.get("AISLEWATCH_HOME") or Path.home()/".aislewatch", args.username, password)
    except ValueError as exc:
        parser.error(str(exc))
    print("Password reset. Existing sessions for this owner were revoked.")


if __name__ == "__main__":
    main()
