"""Resume the replacement-data experiment with the audited drawer gate correction."""
from pathlib import Path
import shutil
import signal

import run_strategy_replacement_pipeline as pipeline

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'vla/runs/grasp_strategy_replacement_v3_20261204'
COLLECTOR = ROOT / 'lightwheel_rby1_transfer/vla_lab/scripts/collect_strategy_replacement_v3.py'
RESUME = ROOT / 'vla/resume_strategy_replacement_v3.sh'
original_freeze = pipeline.freeze


def freeze(run):
    manifest = original_freeze(run)
    # The base freeze already includes all *strategy*.py modules. Its shell
    # allowlist predates this additive launcher, so pin the launcher as well.
    manifest['source_sha256'][str(RESUME)] = pipeline.sha(RESUME)
    target = run / 'source' / RESUME.relative_to(ROOT)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RESUME, target)
    evidence_path = run / 'revision_evidence.json'
    evidence = pipeline.read(evidence_path)
    for name, expected in evidence['sha256'].items():
        pipeline.require(pipeline.sha(name) == expected, 'Revision evidence changed: ' + name)
        manifest['input_sha256'][name] = expected
    manifest['input_sha256'][str(evidence_path)] = pipeline.sha(evidence_path)
    pipeline.verify(manifest)
    pipeline.write(run / 'immutable_manifest.json', manifest)
    return manifest


def main():
    pipeline.RUN = RUN
    pipeline.COLLECTOR = COLLECTOR
    # Resolve the remaining task-specific method risks before repeating T3/T4.
    pipeline.REPLACED = ('T7', 'T10', 'T3', 'T4')
    pipeline.freeze = freeze
    signal.signal(signal.SIGINT, pipeline.interrupted)
    signal.signal(signal.SIGTERM, pipeline.interrupted)
    pipeline.main()


if __name__ == '__main__':
    main()
