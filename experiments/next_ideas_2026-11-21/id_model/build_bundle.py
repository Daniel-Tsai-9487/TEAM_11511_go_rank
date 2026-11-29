# -*- coding: utf-8 -*-
"""筆電端：把程式、資料子集與 README 組成伺服器任務包 id_model_bundle.zip（先跑過 prepare_data.py）。
輸出：<GO_DATA_ROOT>\\server_bundles\\id_model\\id_model_bundle.zip（解壓後得到 id_model_bundle\\ 資料夾）與 staging 資料夾。
--no-zip：只更新 staging（程式、bat、README、manifest.json），不重新壓縮。"""
import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.config import DATA_ROOT  # noqa: E402
ROOT = DATA_ROOT
STAGE = ROOT / "server_bundles" / "id_model" / "id_model_bundle"
ZIP = ROOT / "server_bundles" / "id_model" / "id_model_bundle.zip"
ap = argparse.ArgumentParser()
ap.add_argument("--no-zip", action="store_true")
args = ap.parse_args()
assert (STAGE / "data" / "games.npz").exists(), "請先執行 prepare_data.py"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


(STAGE / "code").mkdir(exist_ok=True)
for f in (HERE / "code").glob("*.py"):
    shutil.copyfile(f, STAGE / "code" / f.name)
for name in ("setup_env.bat", "run_server.bat", "pack_result.bat", "status.bat"):
    src = HERE / name
    if src.exists():
        txt = src.read_bytes().replace(b"\r\n", b"\n")
        if name.endswith(".bat"):
            txt = txt.replace(b"\n", b"\r\n")
        (STAGE / name).write_bytes(txt)

man = {"created": time.strftime("%Y-%m-%d %H:%M"), "files": {}}
for f in sorted((STAGE / "data").iterdir()):
    if f.is_file():
        e = {"size": f.stat().st_size}
        if f.stat().st_size < 50e6:
            e["md5"] = md5(f)
        man["files"][f.name] = e
(STAGE / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"manifest：{len(man['files'])} 個資料檔", flush=True)
if args.no_zip:
    sys.exit(0)

files = []
for f in sorted(STAGE.rglob("*")):
    if not f.is_file():
        continue
    rel = f.relative_to(STAGE)
    if rel.parts[0] in ("run", "venv") or "__pycache__" in rel.parts or f.suffix == ".pyc" or f.name.endswith(".zip"):
        continue
    files.append((f, rel))
tmp = str(ZIP) + ".tmp"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f, rel in files:
        z.write(f, str(Path("id_model_bundle") / rel))
        if f.stat().st_size > 5e6:
            print(f"  + {rel}  {f.stat().st_size / 1e6:.1f} MB", flush=True)
Path(tmp).replace(ZIP)
print(f"完成：{ZIP}（{ZIP.stat().st_size / 1e6:.0f} MB，{len(files)} 個檔案）")
