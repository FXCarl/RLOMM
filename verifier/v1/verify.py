from __future__ import annotations
import compileall
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
VERSION = Path(__file__).resolve().parent
ARTIFACTS = ROOT/".verifier_artifacts"
RUN_LOG = ROOT/"verifier"/"runs"/"v1.jsonl"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(command):
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    return {"command": command, "exit_code": completed.returncode,
            "stdout": completed.stdout[-12000:], "stderr": completed.stderr[-12000:]}


def require(result):
    if result["exit_code"] != 0:
        raise AssertionError(json.dumps(result, indent=2))
    return result["stdout"]


def main():
    started = datetime.now(timezone.utc).isoformat()
    checks, values = [], {}
    try:
        assert compileall.compile_dir(ROOT, quiet=1, force=True)
        checks.append("A1.syntax")
        require(execute([sys.executable, "-c", "import main; import map_matching.decoder; import map_matching.osm_adapter"]))
        checks.append("A1.imports")
        missing = execute([sys.executable, "-m", "data_preprocess.pipeline", "--city", "definitely_missing"])
        assert missing["exit_code"] != 0 and "Required input is missing" in missing["stderr"]
        checks.append("A2.fail_fast")
        if ARTIFACTS.exists():
            shutil.rmtree(ARTIFACTS)
        ARTIFACTS.mkdir(parents=True)
        require(execute([sys.executable, str(VERSION/"make_synthetic.py"), "--root", str(ROOT)]))
        preprocess = [sys.executable, "-m", "data_preprocess.pipeline", "--city", "synthetic",
                      "--downsample-rate", "0.5", "--seed", "12418"]
        require(execute(preprocess))
        dataset = ROOT/"data"/"synthetic"/"data0.5_0.1"
        serialized = [dataset/"train_data"/"train.json", dataset/"val_data"/"val.json", dataset/"test_data"/"test.json"]
        first_hashes = [digest(p) for p in serialized]
        manifest = json.loads((dataset/"manifest.json").read_text())
        require(execute(preprocess))
        assert first_hashes == [digest(p) for p in serialized]
        assert manifest["candidate_mode"] == "oracle_ground_truth_neighborhood"
        assert (ROOT/"data"/"synthetic"/"connectivity_distances.pkl").is_file()
        values["split_sha256"] = first_hashes
        checks.extend(["A3.deterministic", "A4.artifacts", "A8.oracle_labeled"])
        tests = require(execute([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                 "tests/test_track_a.py", "tests/test_track_b.py"]))
        values["structural_tests"] = tests.strip().splitlines()[-1]
        checks.extend(["A5.reward", "B1.osm", "B2.interface", "B3.hard_fpr", "B4.max_marginal",
                       "B5.scorers", "B6.online_state", "B7.metrics"])
        training = require(execute([sys.executable, "main.py", "--config", "config/synthetic_config.json",
                                    "--gpus", "", "--checkpoint-dir", str(ARTIFACTS/"checkpoints")]))
        checkpoints = list((ARTIFACTS/"checkpoints").glob("best_model_*.pt"))
        assert len(checkpoints) == 1
        import torch
        state = torch.load(checkpoints[0], map_location="cpu", weights_only=True)
        assert isinstance(state, dict) and state
        assert "Best Accuracy:" in training and "Average RL Loss:" in training
        accuracy = float(training.split("Best Accuracy:")[1].split()[0])
        assert 0.0 <= accuracy <= 1.0
        values.update({"synthetic_accuracy": accuracy, "checkpoint_tensors": len(state)})
        checks.extend(["A6.checkpoint_reload", "A7.end_to_end"])
        exported = json.loads(require(execute([sys.executable, "-m", "map_matching.export_candidates",
            "--road-file", "data/synthetic_road.txt", "--trace-file", "data/synthetic/synthetic_trace.txt",
            "--output", str(ARTIFACTS/"gnss_candidates.json"), "--k", "10"])))
        assert exported["points"] > 0 and exported["recall_at_k"] is not None
        values["gnss_candidate_recall_at_10"] = exported["recall_at_k"]
        checks.append("B2.gnss_export")
        values.update({"checks": checks, "status": "passed"})
        exit_code = 0
    except Exception as exc:
        values.update({"checks": checks, "status": "failed", "error": repr(exc)})
        exit_code = 1
    finally:
        (VERSION/"results.json").write_text(json.dumps(values, indent=2, sort_keys=True)+"\n")
        with RUN_LOG.open("a") as f:
            f.write(json.dumps({"timestamp": started, "command": "python3 verifier/v1/verify.py",
                                "exit_code": exit_code, "values": values}, sort_keys=True)+"\n")
    if exit_code:
        raise SystemExit(exit_code)
    print(json.dumps(values, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
