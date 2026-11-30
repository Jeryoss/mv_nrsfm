"""Small command-line entry points; video dependencies are imported on demand."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(prog="nrsfm-pose")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8770)
    prep = commands.add_parser("prepare-local")
    prep.add_argument("--workspace", required=True)
    commands.add_parser("install-models")
    demo = commands.add_parser("prepare-demo")
    demo.add_argument("--accept-dataset-terms", action="store_true")
    demo.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    demo.add_argument(
        "--cache", help="Directory for the verified Panoptic source files"
    )
    demo.add_argument("--offline", action="store_true", help="Use cached sources only")
    commands.add_parser("fetch-h36m-fixture")
    register = commands.add_parser("register-model")
    register.add_argument("checkpoint")
    register.add_argument("--id", required=True)
    register.add_argument("--label")
    register.add_argument("--mode", choices=["single", "multiview"], default="single")
    register.add_argument("--views", type=int, default=1)
    convert = commands.add_parser("convert-h36m")
    convert.add_argument("--poses", required=True)
    convert.add_argument("--camera", required=True)
    convert.add_argument("--output", required=True)
    convert.add_argument("--fps", type=float, default=50)
    training = commands.add_parser("train")
    training.add_argument("--data", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--epochs", type=int, default=1)
    training.add_argument("--batch-size", type=int, default=16)
    training.add_argument("--checkpoint")
    training.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    training.add_argument("--tiny", action="store_true")
    commands.add_parser("smoke")
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn
        from .checkpoints import install_bundled_models

        install_bundled_models()
        uvicorn.run(
            "nrsfm_pose.studio.app:create_app",
            host=args.host,
            port=args.port,
            factory=True,
        )
    elif args.command == "install-models":
        from .checkpoints import install_bundled_models

        print(json.dumps(install_bundled_models(), indent=2))
    elif args.command == "prepare-demo":
        from .checkpoints import install_bundled_models
        from .panoptic import prepare_demo

        if not args.accept_dataset_terms:
            parser.error(
                "review https://github.com/CMU-Perceptual-Computing-Lab/"
                "panoptic-toolbox#license and pass --accept-dataset-terms"
            )
        install_bundled_models()
        print(
            json.dumps(
                prepare_demo(
                    accept_terms=True,
                    device=args.device,
                    cache=args.cache,
                    offline=args.offline,
                ),
                indent=2,
            )
        )
    elif args.command == "prepare-local":
        from .prepare import prepare_habitat

        print(json.dumps(prepare_habitat(args.workspace), indent=2))
    elif args.command == "fetch-h36m-fixture":
        from .prepare import fetch_h36m_fixture

        print(json.dumps(fetch_h36m_fixture(), indent=2))
    elif args.command == "register-model":
        from .checkpoints import register_model

        print(
            json.dumps(
                register_model(
                    args.checkpoint,
                    args.id,
                    label=args.label,
                    mode=args.mode,
                    views=args.views,
                ),
                indent=2,
            )
        )
    elif args.command == "convert-h36m":
        from .datasets import convert_h36m_cdf

        convert_h36m_cdf(args.poses, args.output, fps=args.fps, camera=args.camera)
    elif args.command == "train":
        from .training import train

        if args.epochs < 1 or args.batch_size < 1:
            parser.error("epochs and batch size must be positive")
        print(
            json.dumps(
                train(
                    args.data,
                    args.output,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    checkpoint=args.checkpoint,
                    device=args.device,
                    tiny=args.tiny,
                ),
                indent=2,
            )
        )
    elif args.command == "smoke":
        import numpy as np
        import torch
        from .config import NRSfMConfig
        from .lifter import PoseLifter
        from .model import NRSfMNet

        torch.set_num_threads(1)
        net = NRSfMNet(
            NRSfMConfig(num_atoms=32, num_dictionaries=3, num_atoms_bottleneck=8)
        )
        result = PoseLifter(net).lift(np.random.default_rng(42).normal(size=(17, 2)))
        assert result.shape3d.shape == (17, 3) and np.isfinite(result.shape3d).all()
        print(
            json.dumps(
                {
                    "status": "ok",
                    "shape": list(result.shape3d.shape),
                    "torch": torch.__version__,
                }
            )
        )


if __name__ == "__main__":
    main()
