"""Convenience entry point to run the DermVision AI Flask dashboard."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from acne_detector.web import create_app  # noqa: E402

app = create_app(
    artifacts_dir=ROOT / "artifacts",
    data_dir=ROOT / "data" / "synthetic",
)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
