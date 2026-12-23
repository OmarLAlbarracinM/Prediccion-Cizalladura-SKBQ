"""Permite importar ``app`` y ``pipelines`` al ejecutar pytest desde la raíz."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
