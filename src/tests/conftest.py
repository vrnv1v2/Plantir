"""Every test runs offline: a .env with real model settings is never loaded here."""

import os

os.environ["FAULTLAB_NO_DOTENV"] = "1"
