#!/usr/bin/env python3
"""Upload committed files (git HEAD) to a PRIVATE Hugging Face dataset repo.

Dry run (default, no network):  .venv/bin/python publish_hf.py
Upload:                         .venv/bin/python publish_hf.py --upload
"""
import io, re, subprocess, sys, tarfile, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OWNER, REPO_ID = "Hamjeth", "Hamjeth/loop-or-drop"
SKIP_DIRS = ("data/", "outreach/", "docs/", "paper/tmlr/")
SKIP_PARTS = {".env", ".anchor", ".vscode", ".gitignore", "NOTES.md", "PUBLICATION_IDEA.md"}
SECRET = re.compile(rb"HFAK[A-Za-z0-9]{12,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}"
                    rb"|BEGIN [A-Z ]*PRIVATE KEY|ZENODO_ACCESS_TOKEN=\S{20,}")
CARD = b"---\npretty_name: Loop or Drop (code, results and paper)\nlicense:\n- mit\n- cc-by-4.0\nviewer: false\n---\n\n"


def wanted(name):
    p = Path(name)
    return not (name.startswith(SKIP_DIRS) or SKIP_PARTS & set(p.parts)
                or p.name.startswith(("ZENODO_UPLOAD", ".env")) or p.suffix in (".log", ".pt"))


def stage(dest):
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT,
                         check=True, capture_output=True).stdout
    files = []
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        for m in t.getmembers():
            if not (m.isfile() and wanted(m.name)):
                continue
            data = t.extractfile(m).read()
            if SECRET.search(data):
                sys.exit(f"STOP: secret-like string in {m.name}; nothing uploaded")
            out = dest / m.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(CARD + data if m.name == "README.md" else data)
            files.append(m.name)
    return files


def token():
    m = re.search(r"^HF_TOKEN=(.+)$", (ROOT / ".env").read_text(), re.M)
    if not m:
        sys.exit("STOP: no HF_TOKEN in .env")
    return m.group(1).strip().strip("\"'")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp))
        size = sum(f.stat().st_size for f in Path(tmp).rglob("*") if f.is_file())
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              check=True, capture_output=True, text=True).stdout.strip()
        print(f"{len(files)} files, {size / 1e6:.1f} MB from commit {head} -> {REPO_ID} (private dataset)")
        if "--upload" not in sys.argv[1:]:
            print("\n".join(sorted({n.split('/')[0] for n in files})))
            print("Dry run only. Add --upload to send.")
            return
        from huggingface_hub import HfApi
        api = HfApi(token=token())
        user = api.whoami()["name"]
        if user != OWNER:
            sys.exit(f"STOP: token belongs to {user}, expected {OWNER}")
        api.create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)
        # exist_ok keeps an existing repo's visibility, so check before sending anything
        if api.repo_info(REPO_ID, repo_type="dataset").private is not True:
            sys.exit(f"STOP: {REPO_ID} is not private; nothing uploaded")
        api.upload_folder(repo_id=REPO_ID, repo_type="dataset", folder_path=tmp,
                          commit_message=f"Upload from git commit {head}")
        remote = set(api.list_repo_files(REPO_ID, repo_type="dataset"))
        missing = set(files) - remote
        if missing:
            sys.exit(f"INCOMPLETE: {len(missing)} files missing on the Hub")
        print(f"Done and verified: https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
