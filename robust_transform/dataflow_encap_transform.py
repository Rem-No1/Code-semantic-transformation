import random
from pathlib import Path
from typing import List, Tuple

from srcml_transforms import DATAFLOW_TRANSFORMS
from transform_utils import (
    build_augmented_dataset,
    default_parser,
    load_dataset,
    save_dataset,
    transform_code_by_pool,
)


# DEFAULT_INPUT = Path("dataset_v1/BaseCodeFilesReason.json")
# DEFAULT_OUTPUT = Path("dataset_v1_dataflow/BaseCodeFilesReason_dataflow.json")

DEFAULT_INPUT = Path("dataset_v2/BaseCodeFilesReason.json")
DEFAULT_OUTPUT = Path("dataset_v2_dataflow/BaseCodeFilesReason_dataflow.json")

DEFAULT_VARIANTS_PER_SAMPLE = 1
DEFAULT_MAX_TRANSFORMS_PER_VARIANT = 3
DEFAULT_SEED = 42
DEFAULT_DROP_ORIGINAL = True


def parse_args():
    parser = default_parser(
        "Data-flow and encapsulation semantic-preserving C transforms powered by srcML",
        default_input=DEFAULT_INPUT,
        default_output=DEFAULT_OUTPUT,
    )
    parser.set_defaults(
        variants_per_sample=DEFAULT_VARIANTS_PER_SAMPLE,
        max_transforms_per_variant=DEFAULT_MAX_TRANSFORMS_PER_VARIANT,
        seed=DEFAULT_SEED,
        drop_original=DEFAULT_DROP_ORIGINAL,
    )
    parser.add_argument(
        "--transforms",
        nargs="+",
        default=list(DATAFLOW_TRANSFORMS.keys()),
        choices=list(DATAFLOW_TRANSFORMS.keys()),
        help="Enabled dataflow and encapsulation transforms",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_dataset(args.input)

    def _transform(code: str, rng: random.Random) -> Tuple[str, List[str]]:
        return transform_code_by_pool(
            code=code,
            enabled_transforms=args.transforms,
            transform_pool=DATAFLOW_TRANSFORMS,
            rng=rng,
            max_transforms_per_variant=max(1, args.max_transforms_per_variant),
        )

    augmented = build_augmented_dataset(
        data=data,
        variants_per_sample=max(1, args.variants_per_sample),
        transform_fn=_transform,
        seed=args.seed,
        include_original=not args.drop_original,
        category="dataflow_encapsulation",
    )

    save_dataset(args.output, augmented)
    transformed_count = sum(1 for x in augmented if x.get("is_transformed"))
    print(f"Input samples: {len(data)}")
    print(f"Output samples: {len(augmented)}")
    print(f"Transformed samples: {transformed_count}")
    print(f"Output path: {args.output}")


if __name__ == "__main__":
    main()
