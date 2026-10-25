"""Run the RBT Bank administrator API from the repository root."""

import os

from server.admin_app import create_admin_app


app = create_admin_app()


if __name__ == "__main__":
    # The admin panel stays local unless RBT_ADMIN_HOST is set explicitly.
    app.run(host=os.environ.get("RBT_ADMIN_HOST", "127.0.0.1"), port=8001, debug=False)
