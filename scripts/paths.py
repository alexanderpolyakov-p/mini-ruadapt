import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv('RUADAPT_DATA', ROOT / 'data'))
ART = Path(os.getenv('RUADAPT_ART', ROOT / 'artifacts'))
CHECK = Path(os.getenv('RUADAPT_ART', ROOT / 'checkpoints'))
RESULTS = ROOT / 'results'     