import argparse

from flpa.cli import run

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
args = parser.parse_args()
for seed in args.seeds:
    print(run(args.config, seed))

