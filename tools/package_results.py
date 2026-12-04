"""Package this machine's small result files into one zip for the human to copy (the GPU machines cannot push to GitHub).

Included: the files under logs/ and results/ with the extensions below (never checkpoints, data or symlinks), each at
most 50 MB, plus STATUS_<TAG>.md and three generated files so the analysis knows exactly what produced the results:
code.txt (commit, recent log, local changes, stashes), code.diff (uncommitted changes to tracked files; empty when the
code is unmodified), stash.diff (the latest stash, if any) and machine.txt (time, GPU, driver).

Usage, from anywhere:  uv run python tools/package_results.py <TAG>        (or python3 tools/package_results.py <TAG>)
Writes results/package_<TAG>_<YYYYMMDD-HHMM>.zip and prints its absolute path."""

from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import zipfile

EXT = (".csv", ".json", ".log", ".txt", ".md", ".diff")
MAX_FILE = 50 * 2**20

parser = argparse.ArgumentParser()
parser.add_argument("tag", help="machine tag, e.g. A or B")
args = parser.parse_args()
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(root)


def out_of(cmd: list[str], merge_err: bool = True) -> str:
    """Output of a command; its error text (or why it could not run) instead of failing."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        return f"[{' '.join(cmd)}: {e}]"
    return p.stdout + (p.stderr if merge_err or p.returncode else "")


now = datetime.datetime.now().astimezone()
stamp = now.strftime("%Y%m%d-%H%M")
top = f"results-{args.tag}-{stamp}"
out = os.path.join(root, "results", f"package_{args.tag}_{stamp}.zip")

files, skipped = [], []
for base in ("logs", "results"):
    for dirpath, dirnames, filenames in os.walk(base):  # does not enter symlinked directories
        dirnames.sort()
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            if os.path.islink(path) or not name.endswith(EXT):
                continue
            if os.path.getsize(path) > MAX_FILE:
                skipped.append(path)
            else:
                files.append(path)

code = "\n".join((
    "HEAD: " + out_of(["git", "rev-parse", "HEAD"]).strip(),
    "\ngit log -5 --oneline:\n" + out_of(["git", "log", "-5", "--oneline"]).rstrip(),
    "\nlocal changes to tracked files (git status --porcelain --untracked-files=no):\n"
    + (out_of(["git", "status", "--porcelain", "--untracked-files=no"]).rstrip() or "(none: the code is unmodified)"),
    "\ngit stash list:\n" + (out_of(["git", "stash", "list"]).rstrip() or "(none)"),
)) + "\n"
diff = out_of(["git", "diff", "HEAD"], merge_err=False)
has_stash = bool(out_of(["git", "stash", "list"]).strip())
gpu = out_of(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]).strip()
machine = f"{now.strftime('%Y-%m-%d %H:%M:%S %Z')}\nGPU: {gpu}\n"

os.makedirs(os.path.dirname(out), exist_ok=True)
with zipfile.ZipFile(out + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
    for path in files:
        z.write(path, f"{top}/{path}")
    status = f"STATUS_{args.tag}.md"
    if os.path.exists(status):
        z.write(status, f"{top}/STATUS.md")
    z.writestr(f"{top}/code.txt", code)
    z.writestr(f"{top}/code.diff", diff)
    if has_stash:
        z.writestr(f"{top}/stash.diff", out_of(["git", "stash", "show", "-p", "stash@{0}"], merge_err=False))
    z.writestr(f"{top}/machine.txt", machine)
os.replace(out + ".tmp", out)

print(f"code: {code.splitlines()[0]}; local changes: {'yes, see code.diff' if diff.strip() else 'none'}")
print(f"GPU: {gpu}")
if skipped:
    print("left out (over 50 MB):", ", ".join(skipped))
print(f"wrote {out} ({len(files)} result files, {os.path.getsize(out) / 2**20:.1f} MB)")
