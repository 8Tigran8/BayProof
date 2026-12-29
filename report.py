"""Generate an offline inspection page from a recorded batch."""
from pathlib import Path
import json
import sys

def render(rows):
    template = Path(__file__).with_name("report.html").read_text()
    return template.replace("/*DATA*/[]", json.dumps(rows,ensure_ascii=False).replace("<",r"\u003c"))

if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1] if len(sys.argv)>1 else "runs.json").read_text())
    Path("BayProof.html").write_text(render(rows))
