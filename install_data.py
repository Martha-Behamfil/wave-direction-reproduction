"""Verify GitHub release assets and install selected study data sets."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def group(name):
    if name.startswith("era5-south-china-sea-"):
        return "scs"
    if name.startswith("era5-us-west-coast."):
        return "west"
    if name.startswith("historical-ecmwf-"):
        return "ecmwf"
    if name.startswith("verified-dl-checkpoints."):
        return "checkpoints"
    if name=="revision3-checkpoints.zip":return "revision3"
    raise ValueError(name)


def install(asset_dir, output, groups):
    config = json.loads((ROOT/"data/release_assets.json").read_text(encoding="utf-8"))
    installed = {}
    for record in config["assets"]:
        name = record["name"]
        if group(name) not in groups:
            continue
        archive = asset_dir / name
        if not archive.is_file():
            raise FileNotFoundError(f"Download the GitHub Release asset {name} into {asset_dir}")
        assert archive.stat().st_size == record["bytes"] and digest(archive) == record["sha256"], name
        with ZipFile(archive) as z:
            for entry in record["files"]:
                filename = PurePosixPath(entry["path"])
                if filename.is_absolute() or ".." in filename.parts:
                    raise ValueError(filename)
                path = output / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.is_file():
                    if digest(path) != entry["sha256"]:
                        raise ValueError(f"Existing study input differs from this release: {filename}")
                    continue
                checksum = sha256()
                tmp = path.with_suffix(path.suffix+".part")
                with z.open(str(filename)) as f, tmp.open("wb") as out:
                    for chunk in iter(lambda:f.read(8*1024*1024),b""):
                        checksum.update(chunk)
                        out.write(chunk)
                assert checksum.hexdigest() == entry["sha256"], filename
                tmp.replace(path)
        installed[name] = len(record["files"])
        print(f"{name}: {installed[name]} inputs verified",flush=True)
    assert installed
    return installed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,default=ROOT.parent/"release-assets")
    p.add_argument("--output",type=Path,default=ROOT)
    groups=("scs","west","ecmwf","checkpoints","revision3")
    p.add_argument("--groups",nargs="+",choices=groups,default=groups)
    args=p.parse_args()
    install(args.assets,args.output,args.groups)


if __name__=="__main__":
    main()
