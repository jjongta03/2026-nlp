import json
from pathlib import Path
import re
import subprocess
import sys
from run_native_checked import hashes

ROOT=Path(__file__).resolve().parent
expected=hashes()
run=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-q'],cwd=ROOT,
                   capture_output=True,text=True,encoding='utf-8')
assert hashes()==expected
match=re.search(r'Ran (\d+) tests',run.stderr)
result=dict(returncode=run.returncode,count=int(match[1]) if match else None,
            policy_files_sha256=expected)
(ROOT/'output/unit_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
(ROOT/'output/unit_results.log').write_text(run.stdout+run.stderr,encoding='utf-8')
print(json.dumps(result))
if run.returncode:raise SystemExit(run.returncode)
