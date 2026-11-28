#!/usr/bin/env python3
"""Upload bounded profiler artifacts using PAI's injected role credentials.

No credential is written to an artifact or printed. The cloud-only upload runs
after training, outside the training interval used for throughput comparisons.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
from urllib.parse import urlparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--endpoint", default="https://oss-us-southeast-1-internal.aliyuncs.com")
    parser.add_argument("--extra-root", action="append", default=[], type=Path,
                        help="also preserve small metric/policy artifacts from a completed run")
    parser.add_argument("--allow-no-trace", action="store_true",
                        help="export metrics and policy artifacts without enabling the profiler")
    args = parser.parse_args()
    root = args.root.resolve()
    allowed_names = {
        "trace.json", "operators.json", "doremi_weights.jsonl", "odm_weights.jsonl",
        "doremi_average_weights.json", "train_results.json", "all_results.json",
        "trainer_state.json", "training_args.bin", "training_args.json",
        "dataflex_tokenized.json", "input_manifest.json",
        "steady_state_timing.json",
    }
    roots = [root] + [path.resolve() for path in args.extra_root]
    artifacts = [(index, base, path) for index, base in enumerate(roots)
                 for path in sorted(base.rglob("*"))
                 if path.is_file() and path.name in allowed_names]
    if not artifacts or (not args.allow_no_trace and not any(path.name == "trace.json" for _, _, path in artifacts)):
        raise RuntimeError("no profiler trace found under requested artifact root")
    destination = urlparse(args.destination)
    if destination.scheme != "oss" or not destination.netloc:
        raise ValueError("destination must be oss://bucket/prefix")
    bucket_name = destination.netloc.split(".oss-", 1)[0]
    run_id = os.getenv("DLC_JOB_ID", "local-profile")
    prefix = "/".join(filter(None, [destination.path.strip("/"), run_id]))

    from alibabacloud_credentials.client import Client
    from alibabacloud_credentials.models import Config
    import oss2

    credentials_uri = os.getenv("ALIBABA_CLOUD_CREDENTIALS_URI")
    client = Client(Config(type="credentials_uri", credentials_uri=credentials_uri)) if credentials_uri else Client()
    credentials = client.get_credential()
    if credentials.security_token:
        auth = oss2.StsAuth(credentials.access_key_id, credentials.access_key_secret, credentials.security_token)
    else:
        auth = oss2.Auth(credentials.access_key_id, credentials.access_key_secret)
    bucket = oss2.Bucket(auth, args.endpoint, bucket_name, connect_timeout=30)
    manifest = {"job_id": run_id, "source_roots": [str(path) for path in roots], "files": []}
    with tempfile.TemporaryDirectory(prefix="dataflex-profile-") as temporary:
        archive = Path(temporary) / "profile.tgz"
        with tarfile.open(archive, "w:gz") as output:
            for index, base, path in artifacts:
                relative = f"root-{index}/{path.relative_to(base).as_posix()}"
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                manifest["files"].append({"path": relative, "bytes": path.stat().st_size, "sha256": digest})
                output.add(path, arcname=relative, recursive=False)
        manifest["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        manifest["archive_bytes"] = archive.stat().st_size
        bucket.put_object_from_file(f"{prefix}/profile.tgz", str(archive))
        bucket.put_object(f"{prefix}/manifest.json", json.dumps(manifest, indent=2).encode())
    print(f"[profile-upload] uploaded {len(artifacts)} files to oss://{bucket_name}/{prefix}/profile.tgz", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Credential SDK exceptions can contain endpoint responses. Keep them
        # out of the public job log; the exception class is enough to triage.
        print(f"[profile-upload] failed ({type(error).__name__}); check trace paths, injected role, and OSS PutObject access", flush=True)
        raise SystemExit(1)
