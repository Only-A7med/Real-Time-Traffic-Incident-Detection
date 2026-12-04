"""Start the service: python -m incident_detection.service"""

from __future__ import annotations

import os

import uvicorn

from incident_detection.config import load_dotenv_if_present


def main() -> None:
    load_dotenv_if_present()
    uvicorn.run(
        "incident_detection.service.app:app",
        host=os.environ.get("TID_SERVICE_HOST", "127.0.0.1"),
        port=int(os.environ.get("TID_SERVICE_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
