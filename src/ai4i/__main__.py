import argparse
from .orchestration import run_project

parser = argparse.ArgumentParser(description="Run the AI4I predictive maintenance study.")
parser.add_argument("--data", default="data/raw/ai4i2020.csv")
parser.add_argument("--output", default="outputs")
parser.add_argument("--skip-hash-check", action="store_true")
args = parser.parse_args()
result = run_project(args.data, args.output, verify_hash=not args.skip_hash_check)
print(result["context"]["comparison"][["Model", "CV_F1", "Precision", "Recall", "F1", "AP"]].to_string(index=False))
