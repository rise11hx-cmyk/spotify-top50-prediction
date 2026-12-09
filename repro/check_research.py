"""Verify a newly computed research directory against the frozen follow-up."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recomputed", type=Path)
    args = parser.parse_args()
    original = ROOT / "research/results"
    tables = sorted(original.rglob("*.csv")) + sorted(original.rglob("*.csv.gz"))
    verified = {}
    for path in tables:
        name = path.relative_to(original)
        frozen = pd.read_csv(path, float_precision="round_trip")
        rebuilt = pd.read_csv(args.recomputed / name, float_precision="round_trip")
        pd.testing.assert_index_equal(frozen.columns, rebuilt.columns)
        pd.testing.assert_index_equal(frozen.index, rebuilt.index)
        diff = {}
        for col in frozen:
            if pd.api.types.is_float_dtype(frozen[col]):
                np.testing.assert_allclose(frozen[col], rebuilt[col], atol=1e-10, rtol=0, err_msg=f"{name}:{col}")
                diff[col] = float((frozen[col] - rebuilt[col]).abs().max())
            else:
                pd.testing.assert_series_equal(frozen[col], rebuilt[col], check_exact=True, check_dtype=False)
        verified[name.as_posix()] = {"rows": len(frozen), "largest_abs_float_delta": max(diff.values(), default=0.)}
    print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()
