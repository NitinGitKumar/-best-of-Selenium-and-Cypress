import os

# --- Database Configuration ---
# DSN should be the TLS connection string (e.g., specific to Autonomous Database)
DB_USER = os.environ.get("DB_USER", "admin")
DB_PASS = os.environ.get("DB_PASS", "your_password_here")
DB_DSN = os.environ.get("DB_DSN", "your_tls_connection_string_here")

# --- OCI Object Storage Configuration ---
BUCKET_NAME = os.environ.get("BUCKET_NAME", "your_bucket_name")
FILE_NAME = os.environ.get("FILE_NAME", "manual.pdf")
NAMESPACE = os.environ.get("NAMESPACE", "your_namespace")

# --- Model Configuration ---
CHAT_MODEL = "llama3"
EMBED_MODEL = "nomic-embed-text"
