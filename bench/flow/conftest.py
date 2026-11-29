"""Make the benchmark modules and the perception package importable in the tests."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parents[1] / 'src' / 'rapid_nav_perception'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
