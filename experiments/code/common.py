"""Load the settings for the cached adaptation protocol."""
import json
from pathlib import Path

P = json.loads(Path(__file__).with_name("protocol.json").read_text())
