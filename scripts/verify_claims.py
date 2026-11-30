"""One CPU verifier pass; outputs are advisory until independent evaluation."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.custom_infer import classify
request=json.load(sys.stdin)
result=classify(request['claims'],Path(request['checkpoint']))
sys.stdout.reconfigure(encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
