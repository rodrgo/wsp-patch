"""Small, dependency-free record helpers shared by launcher and remote smoke job."""
import csv
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def immutable_json(path, value):
    """Exclusive create: completed evidence must never be silently overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def append_event(path, event, **fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(canonical_json({"utc": utc_now(), "event": event, **fields}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_csv(path, rows):
    if not rows:
        raise ValueError("Do not fabricate evaluation rows for work not run")
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    payload=stream.getvalue().encode('utf-8');path=Path(path)
    if path.exists():
        if path.read_bytes()!=payload:raise FileExistsError('Existing CSV differs; preserve it and use a new artifact path')
        return
    with path.open('xb') as output:
        output.write(payload);output.flush();os.fsync(output.fileno())


def completed_job(directory, config_hash):
    directory = Path(directory)
    record_path = directory / "job_record.json"
    if not record_path.exists():
        return None
    record = json.loads(record_path.read_text())
    if record["config_sha256"] != config_hash:
        raise RuntimeError("Cannot reuse a completed job with a different configuration")
    for filename, expected in record["output_sha256"].items():
        path = directory / filename
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Completed output checksum mismatch: {filename}")
    return record
