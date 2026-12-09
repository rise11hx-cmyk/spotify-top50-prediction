"""Restore byte-identical duplicate files omitted from the compact ZIP."""
from pathlib import Path
from contextlib import ExitStack
import hashlib
import json
import shutil
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent

def restore_archived(root, package):
    manifest = package / "archived_duplicates.json"
    if not manifest.is_file():
        return
    with ExitStack() as files:
        archives = {}
        for item in json.loads(manifest.read_text(encoding="utf-8")):
            target = (root / item["destination"]).resolve()
            source = (package / item["archive"]).resolve()
            if not target.is_relative_to(root) or not source.is_relative_to(package):
                raise ValueError("Archive mapping leaves the project")
            if target.exists():
                data = target.read_bytes()
            else:
                if source not in archives:
                    archives[source] = files.enter_context(ZipFile(source))
                data = archives[source].read(item["member"])
            if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Historical file changed: {item['destination']}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)


def restore(root=ROOT, package=None):
    root = root.resolve()
    restore_archived(root, root if package is None else package.resolve())
    mapping=root/"duplicate_files.json"
    if not mapping.exists():
        return
    for item in json.loads(mapping.read_text(encoding="utf-8")):
        source=(root/item["source"]).resolve()
        dest=(root/item["destination"]).resolve()
        if not source.is_relative_to(root) or not dest.is_relative_to(root):
            raise ValueError("Input path leaves the project directory")
        if hashlib.sha256(source.read_bytes()).hexdigest()!=item["sha256"]:
            raise ValueError(f"Frozen input changed: {source}")
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(source,dest)
        elif hashlib.sha256(dest.read_bytes()).hexdigest()!=item["sha256"]:
            raise ValueError(f"Materialized input changed: {dest}")

if __name__=="__main__":
    restore()
    print("Duplicate input copies restored.")

