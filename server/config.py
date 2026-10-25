"""Paths and limits shared by the server modules."""

from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = PROJECT_ROOT / "site"
ADMIN_DIR = PROJECT_ROOT / "admin"
DATA_DIR = Path(os.environ.get("RBT_DATA_DIR", PROJECT_ROOT / "data"))
MODEL_DIR = Path(os.environ.get("RBT_MODEL_DIR", PROJECT_ROOT / "models"))
REPORT_DIR = PROJECT_ROOT / "ml" / "experiment" / "reports"

DATABASE_PATH = Path(os.environ.get("RBT_DATABASE_PATH", DATA_DIR / "rbt_bank.db"))
BEHAVIOR_MODEL_PATH = Path(
    os.environ.get("RBT_BEHAVIOR_MODEL_PATH", MODEL_DIR / "behavior_fraud_model.joblib")
)

MAX_BATCH_ROWS = 1_000
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
DEFAULT_DAILY_LIMIT = 100_000.0
MIN_DAILY_LIMIT = 0.0
MAX_DAILY_LIMIT = 5_000_000.0
DEFAULT_BALANCE = 125_000.0
REGISTRATION_BALANCE = 50_000.0
LOCAL_TIMEZONE = "Asia/Qyzylorda"

# The bank is a closed money system: exactly this amount is issued into the
# treasury on first start. Client balances can only be funded from the
# treasury, so the sum of all balances never exceeds the issued supply.
# The administrator can later issue or withdraw money through the admin API.
INITIAL_MONEY_SUPPLY = float(os.environ.get("RBT_MONEY_SUPPLY", 10_000_000))
MAX_SUPPLY_OPERATION = 1_000_000_000.0

# Automatic account freeze (server/security_rules.py). Any triggered rule
# blocks the whole client account; only an administrator can unblock it.
AUTO_BLOCK_ENABLED = os.environ.get("RBT_AUTO_BLOCK", "1") != "0"
AUTO_BLOCK_SUSPICIOUS_24H = 3       # REVIEW/BLOCKED operations within 24 hours
AUTO_BLOCK_VELOCITY_COUNT = 5       # outgoing transfers ...
AUTO_BLOCK_VELOCITY_MINUTES = 10    # ... within this many minutes
AUTO_BLOCK_FANOUT_RECIPIENTS = 4    # distinct recipients ...
AUTO_BLOCK_FANOUT_MINUTES = 60      # ... within this many minutes

# Money-splitting (structuring / smurfing) and mule detection. These rules do
# not freeze the account at once: they hold the transfer for manual review in
# the admin panel. Repeated holds then trigger REPEATED_SUSPICIOUS above.
STRUCTURING_THRESHOLD = float(os.environ.get("RBT_STRUCTURING_THRESHOLD", 50_000))
STRUCTURING_WINDOW_HOURS = 24       # parts are collected over this window
STRUCTURING_MIN_PARTS = 3           # at least this many parts ...
STRUCTURING_MIN_PART_SHARE = 0.10   # ... each >= 10% of the threshold (ignore small payments)
FAN_IN_SENDERS = 4                  # distinct senders paying one recipient ...
FAN_IN_MINUTES = 60                 # ... within this many minutes
PASS_THROUGH_MINUTES = 60           # money received and sent on within this window ...
PASS_THROUGH_SHARE = 0.8            # ... at least this share of what came in ...
PASS_THROUGH_MIN_AMOUNT = 20_000.0  # ... when at least this much came in
CHAIN_MATCH_SHARE = 0.5             # A→B→C chain: next hop carries >= 50% of the previous one

# Protection against social engineering ("переведите на безопасный счёт"):
# the first large transfer to someone new waits for the bank's check, and so
# does the total sent to new recipients within a day.
NEW_RECIPIENT_HOLD_AMOUNT = float(os.environ.get("RBT_NEW_RECIPIENT_HOLD", 30_000))
NEW_RECIPIENT_DAILY_LIMIT = float(os.environ.get("RBT_NEW_RECIPIENT_DAILY", 50_000))

# Scheme report: one browser used by several client accounts, and young accounts.
SHARED_DEVICE_ACCOUNTS = 2          # distinct accounts on one device_id
NEW_ACCOUNT_DAYS = 7                # accounts younger than this are flagged when risky
IGNORED_DEVICE_IDS = {"demo-browser"}  # server placeholder, not a real device

# Admin test lab (bank clock, acting as a client, fraud scenarios). Handy for
# demos and tests; switch it off for anything resembling production.
LAB_ENABLED = os.environ.get("RBT_LAB", "1") != "0"

# Demo credentials created only when the database is initialised.
DEMO_CLIENT_USERNAME = "demo"
DEMO_CLIENT_PASSWORD = "Demo123!"
DEFAULT_ADMIN_USERNAME = os.environ.get("RBT_ADMIN_USERNAME", "admin")
DEFAULT_ADMIN_PASSWORD = os.environ.get("RBT_ADMIN_PASSWORD", "Admin123!")

# Authentication secrets themselves are generated once and stored in SQLite.
# Only token lifetimes are configured here so restarting either API does not
# invalidate sessions unexpectedly.
CLIENT_TOKEN_MAX_AGE = 12 * 60 * 60
ADMIN_TOKEN_MAX_AGE = 8 * 60 * 60
