"""Evaluate a saved checkpoint (e.g. the released weights from Hugging Face).

Example:
    python scripts/evaluate.py --method dual --checkpoint weights/dual_adaptation --universe ood
"""

import argparse

from dual_adaptation import config, data, pipeline, training


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=pipeline.METHODS)
    parser.add_argument("--checkpoint", required=True, help="directory that contains checkpoint_<step>/")
    parser.add_argument("--data", default="data/sp500.csv")
    parser.add_argument("--universe", default="sp100", choices=["sp100", "ood"])
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--backend", default="gpu", choices=["gpu", "cpu", "tpu"])
    args = parser.parse_args()

    tickers = config.SP100_TICKERS if args.universe == "sp100" else config.OOD_TICKERS
    stocks = data.build_datasets(args.data, tickers)
    tfm = training.load_pretrained_timesfm(args.backend)
    method = pipeline.build_method(args.method, tfm)
    trainer = training.Trainer(training.build_task(method.model_cfg, method.learner()), stocks.num_ts)
    states = pipeline.init_from_pretrained(method, trainer, stocks, tfm._train_state.mdl_vars["params"])
    states = training.restore(states, args.checkpoint)
    mse = pipeline.evaluate_states(method, trainer, states, tfm, stocks, args.split)
    print(f"{args.method} | {args.universe} {args.split} MSE: {mse:.4f}")


if __name__ == "__main__":
    main()
