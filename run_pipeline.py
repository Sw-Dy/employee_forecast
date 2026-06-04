from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from workforce_intelligence import AppConfig, WorkforceIntelligencePlatform


def main() -> None:
    platform = WorkforceIntelligencePlatform(AppConfig())
    result = platform.run_all()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
