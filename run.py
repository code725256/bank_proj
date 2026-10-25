"""Run the RBT Bank MVP from the repository root."""

import os

from server.app import create_app


app = create_app()


if __name__ == "__main__":
    # 127.0.0.1 — only this computer; 0.0.0.0 — every device in the local network.
    app.run(host=os.environ.get("RBT_HOST", "127.0.0.1"), port=8000, debug=False)
