"""Assemble the already-public WASM examples beneath the guarded docs site."""
from pathlib import Path
import hashlib
import json
import shutil
import re

ROOT = Path(__file__).resolve().parents[1]
# Exact legacy publisher output inventory, including chessboard vendor notices.
FILES = {
    "index.html": "whisper.wasm/index.html",
    "main.js": "whisper.wasm/main.js",
    "helpers.js": "whisper.wasm/helpers.js",
    "libmain.js": "libmain.js",
}
for example, lib in (("command","libcommand"),("bench","libbench"),("stream","libstream")):
    sub = example+".wasm/"
    for name in ("index.html",example+".js","helpers.js"):
        FILES[sub+name] = sub+name
    FILES[sub+lib+".js"] = lib+".js"
chess = "wchess.wasm/"
for name in ("index.html","css/chessboard-1.0.0.css","css/chessboard-1.0.0.min.css",
             "js/chessboard-1.0.0.js","js/chessboard-1.0.0.min.js","js/jquery-3.7.1.min.js",
             "js/chess.js","js/helpers.js",
             "js/chessboard-1.0.0/CHANGELOG.md","js/chessboard-1.0.0/LICENSE.md",
             "js/chessboard-1.0.0/README.md","js/chessboard-1.0.0/package.json"):
    FILES[chess+name] = chess+name
for color in "bw":
    for piece in "BKN PQR".replace(" ",""):
        name = chess+"img/chesspieces/wikipedia/"+color+piece+".png"
        FILES[name] = name
FILES[chess+"wchess.wasm.js"] = "wchess.wasm.js"

# Retire the previously root-scoped worker on browser update. Never intercept
# requests or unregister a different registration. The real worker lives in
# playground/ and retains its original source bytes.
RETIRE_WORKER = """self.addEventListener('install', event => event.waitUntil(self.skipWaiting()));
self.addEventListener('activate', event => event.waitUntil(self.registration.unregister()));
"""

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inventory(path):
    result = {}
    for p in path.rglob("*"):
        if p.is_symlink():
            raise ValueError("Symlink in published tree")
        if p.is_file():
            result[p.relative_to(path).as_posix()] = sha(p)
    return result

def assemble(site, build, worker):
    site, build, worker = Path(site), Path(build), Path(worker)
    original = inventory(site)
    if "index.html" not in original or "Recover from output loops" not in (site/"index.html").read_text(encoding="utf-8"):
        raise ValueError("Documentation root missing")
    if any((site/p).exists() for p in ("playground","coi-serviceworker.js")):
        raise ValueError("Destination collision")
    if not worker.is_file() or worker.is_symlink():
        raise ValueError("Invalid reviewed service worker source")
    for rel in FILES.values():
        src = build/rel
        if not src.is_file() or src.is_symlink() or not src.resolve().is_relative_to(build.resolve()):
            raise ValueError("Missing or unsafe generated example asset: "+rel)
    playground = site/"playground"
    playground.mkdir()
    for dest, rel in sorted(FILES.items()):
        target = playground/dest
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(build/rel,target)
    shutil.copyfile(worker,playground/"coi-serviceworker.js")
    main = playground/"index.html"
    html = main.read_text(encoding="utf-8")
    if not re.search(r'<script\b[^>]*src=["\']coi-serviceworker\.js["\']',html):
        raise ValueError("Playground worker is not relative")
    if len(re.findall(r"<body(?:\s[^>]*)?>",html,re.I)) != 1:
        raise ValueError("Unexpected playground body")
    html = re.sub(r"<body(?:\s[^>]*)?>",lambda m: m.group(0)+'\n<p><a href="../">Back to scientific documentation</a> | Browser WASM example (not the adaptive controller)</p>',html,count=1,flags=re.I)
    main.write_bytes(html.encode("utf-8"))
    (site/"coi-serviceworker.js").write_bytes(RETIRE_WORKER.encode("utf-8"))
    actual = inventory(playground)
    if set(actual) != set(FILES)|{"coi-serviceworker.js"}:
        raise ValueError("Unexpected playground output")
    if any(inventory(site).get(p)!=h for p,h in original.items()):
        raise ValueError("Documentation files changed during playground assembly")
    receipt = {"schema":"whispercpp/combined-pages-wasm/v1","files_sha256":actual,
               "docs_root_unchanged":True,"generated_from_public_wasm_examples":True,
               "adaptive_controller_included":False}
    (playground/"artifact-manifest.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    final = set(inventory(site))
    allowed = set(original)|{"coi-serviceworker.js","playground/artifact-manifest.json"}|{"playground/"+p for p in actual}
    if final != allowed:
        raise ValueError("Unexpected final artifact")
    return receipt

if __name__=="__main__":
    print(json.dumps(assemble(ROOT/"site",ROOT/"build-em/bin",ROOT/"examples/coi-serviceworker.js"),indent=2))
