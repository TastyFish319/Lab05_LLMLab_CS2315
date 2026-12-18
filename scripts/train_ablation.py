"""Train one TinyStories architecture variant with the optimized training loop."""

from cs336_basics.ablations import ABLATIONS

if __package__:
    from .train_loop_optimized import build_parser, parse_args, train
else:
    from train_loop_optimized import build_parser, parse_args, train


def main():
    parser = build_parser()
    parser.add_argument("--ablation", choices=ABLATIONS, default="baseline",
                        help="Architecture variant. SiLU uses d_ff = 4 * d_model.")
    parser.set_defaults(experiments_dir="experiments/ablations")
    train(parse_args(parser))


if __name__ == "__main__":
    main()
