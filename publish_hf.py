#!/usr/bin/env python3
"""Upload committed files (git HEAD) to a private or access-gated Hugging Face dataset repo.

Dry run (default, no network):  .venv/bin/python publish_hf.py
Upload:                         .venv/bin/python publish_hf.py --upload
GitHub Actions passes the HF_TOKEN secret instead of .env. HF_OIDC_RESOURCE still selects a Trusted Publisher.
"""
import io, os, re, subprocess, sys, tarfile, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OWNER, REPO_ID = "Hamjeth", "Hamjeth/loop-or-drop"
SKIP_DIRS = ("data/", "outreach/", "docs/", "paper/tmlr/", "release/", ".idea/")
SKIP_PARTS = {".env", ".anchor", ".vscode", ".gitignore", "NOTES.md", "PUBLICATION_IDEA.md"}
SECRET = re.compile(rb"HFAK[A-Za-z0-9]{12,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}"
                    rb"|BEGIN [A-Z ]*PRIVATE KEY|ZENODO_ACCESS_TOKEN=\S{20,}")
CARD = b"---\npretty_name: Loop or Drop (code, results and paper)\nlicense:\n- mit\n- cc-by-4.0\nviewer: false\n---\n\n"


def wanted(name):
    p = Path(name)
    return not (name.startswith(SKIP_DIRS) or SKIP_PARTS & set(p.parts)
                or p.name.startswith(("ZENODO_UPLOAD", ".env")) or p.suffix in (".log", ".pt", ".onnx", ".data"))


def stage(dest):
    # model weights (ONNX exports) are not part of the dataset
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD", "--", ".",
                          ":(exclude)*.onnx", ":(exclude)*.onnx.data"], cwd=ROOT,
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
    if os.environ.get("HF_TOKEN", "").strip():
        return os.environ["HF_TOKEN"].strip()
    env = ROOT / ".env"
    m = re.search(r"^HF_TOKEN=(.+)$", env.read_text() if env.exists() else "", re.M)
    if not m:
        sys.exit("STOP: no HF_TOKEN in the environment or .env")
    return m.group(1).strip().strip("\"'")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp))
        size = sum(f.stat().st_size for f in Path(tmp).rglob("*") if f.is_file())
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              check=True, capture_output=True, text=True).stdout.strip()
        print(f"{len(files)} files, {size / 1e6:.1f} MB from commit {head} -> {REPO_ID} (private or gated dataset)")
        if "--upload" not in sys.argv[1:]:
            print("\n".join(sorted({n.split('/')[0] for n in files})))
            print("Dry run only. Add --upload to send.")
            return
        from huggingface_hub import HfApi
        resource = os.environ.get("HF_OIDC_RESOURCE")
        if resource:
            # CI: huggingface_hub exchanges the GitHub OIDC token for one scoped to this existing repo
            if resource != f"datasets/{REPO_ID}":
                sys.exit(f"STOP: HF_OIDC_RESOURCE must be datasets/{REPO_ID}")
            api = HfApi()
            # ask for upload permission first: the uploader itself hides the Hub's reason for a refusal
            from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status
            hf_raise_for_status(get_session().get(
                f"{api.endpoint}/api/{resource}/xet-write-token/main", headers=build_hf_headers()))
        else:
            api = HfApi(token=token())
            user = api.whoami()["name"]
            if user != OWNER:
                sys.exit(f"STOP: token belongs to {user}, expected {OWNER}")
            api.create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)
        # check visibility before sending anything (create_repo keeps an existing repo's setting)
        # a public repo must at least require access approval (gated); a fully open one is refused
        info = api.repo_info(REPO_ID, repo_type="dataset")
        if info.private is not True and info.gated not in ("auto", "manual"):
            sys.exit(f"STOP: {REPO_ID} is neither private nor gated; nothing uploaded")
        api.upload_folder(repo_id=REPO_ID, repo_type="dataset", folder_path=tmp,
                          commit_message=f"Upload from git commit {head}")
        remote = set(api.list_repo_files(REPO_ID, repo_type="dataset"))
        missing = set(files) - remote
        if missing:
            sys.exit(f"INCOMPLETE: {len(missing)} files missing on the Hub")
        print(f"Done and verified: https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
