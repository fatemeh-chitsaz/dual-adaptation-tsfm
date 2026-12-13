"""Stability / transferability of the learned adapter weights.

* stability      -- similarity of the adapter updates across the 5 training runs
* transferability -- similarity between adapters trained on different stocks

Example:
    python scripts/analyze_weights.py --runs checkpoints/dual/run0 checkpoints/dual/run1 ... \
        --method dual --out results/dual_stability.csv
"""

import argparse

from dual_adaptation import config, data, pipeline, training, weight_analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", default="dual", choices=pipeline.METHODS)
    parser.add_argument("--runs", nargs="+", required=True, help="checkpoint directories to compare")
    parser.add_argument("--data", default="data/sp500.csv")
    parser.add_argument("--filter", default="adapter", help="only parameters whose path contains this")
    parser.add_argument("--out", default="results/weight_similarity.csv")
    args = parser.parse_args()

    stocks = data.build_datasets(args.data, config.SP100_TICKERS)
    tfm = training.load_pretrained_timesfm()
    method = pipeline.build_method(args.method, tfm)
    trainer = training.Trainer(training.build_task(method.model_cfg, method.learner()), stocks.num_ts)
    init = pipeline.init_from_pretrained(method, trainer, stocks, tfm._train_state.mdl_vars["params"])
    runs = [training.restore(init, path).mdl_vars["params"] for path in args.runs]

    table = weight_analysis.cross_run_similarity(init.mdl_vars["params"], runs, args.filter)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
