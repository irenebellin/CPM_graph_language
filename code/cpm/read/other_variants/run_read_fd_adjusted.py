# -*- coding: utf-8 -*-
"""Run the READ variant adjusted for mean FD only.

This model is unadjusted for age and education.
"""

import sys
from pathlib import Path


CPM_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = CPM_DIR.parent.parent

if str(CPM_DIR) not in sys.path:
    sys.path.insert(0, str(CPM_DIR))

from cpm_common import parse_common_args, run_one_variant


DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs" / "cpm" / "read"

DEFAULT_N_PERMUTATIONS = 1000
TASK_LABEL = "READ"
VARIANT = "fd_adjusted"

if __name__ == "__main__":
    args = parse_common_args(default_n_permutations=DEFAULT_N_PERMUTATIONS)
    data_dir = Path(args.data_dir).expanduser().resolve() if args.data_dir else DATA_DIR
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else OUTPUT_DIR
    run_one_variant(
        variant_label=VARIANT,
        task_label=TASK_LABEL,
        data_dir=data_dir,
        output_dir=output_dir,
        n_permutations=args.n_permutations,
        force_rebuild_cache=args.force_rebuild_cache,
    )
