"""Repository paths. Raw data are read from $LDI_DATA (default: ./data)."""
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = os.environ.get("LDI_DATA", str(ROOT / "data"))
LOGS = str(ROOT / "logs")
FIGS = str(ROOT / "figures")
TABLES = str(ROOT / "paper" / "tables")

for _d in (LOGS, FIGS):
    os.makedirs(_d, exist_ok=True)
