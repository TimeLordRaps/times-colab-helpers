"""Command-line entry points. No cloud operation occurs while parsing help."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def main(argv: list[str] | None = None) -> int:
    from . import __version__

    parser = argparse.ArgumentParser(prog="times-colab", description="Explicit, reproducible Colab helpers")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("profiles", help="List bundled workflow profiles")
    doctor = commands.add_parser("doctor", help="Observe hardware; never load a model")
    doctor.add_argument("--path", default=".")
    doctor.add_argument("--no-gpu", action="store_true")
    prepare = commands.add_parser("prepare", help="Materialize verified readable profile files")
    prepare.add_argument("--profile", default="rl43d-v6621")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--native-manifest", help="Owner-supplied native source manifest")
    for operation in ("plan", "setup", "run"):
        child = commands.add_parser(
            operation,
            help={
                "plan": "Preview requested workflow actions",
                "setup": "Install one isolated environment",
                "run": "Run/resume the configured release and RL workflow",
            }[operation],
        )
        child.add_argument("--profile", default="rl43d-v6621")
        child.add_argument("--work-dir")
        child.add_argument("--drive-root")
        child.add_argument("--native-manifest", help="Owner-supplied native source manifest")
        if operation == "setup":
            child.add_argument(
                "--mode", choices=("operator", "native", "render", "conversion", "rl"), default="operator"
            )
            child.add_argument("--with-system-deps", action="store_true")
            child.add_argument("--torch-backend", choices=("cu130", "cpu"), default="cu130")
        else:
            child.add_argument("--no-rl", action="store_true")
            child.add_argument("--no-publish", action="store_true")
            child.add_argument("--gguf", action="store_true")
            child.add_argument("--mirror-benchmarks", action="store_true")
            if operation == "run":
                child.add_argument("--campaign-folder-id")
                child.add_argument("--no-system-deps", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "profiles":
        from .profiles import Profile, available_profiles

        _print([Profile.bundled(name).describe() for name in available_profiles()])
    elif args.command == "doctor":
        from .runtime import hardware_info

        _print(hardware_info(args.path, include_gpu=not args.no_gpu))
    elif args.command == "prepare":
        from .profiles import Profile

        profile = Profile.bundled(args.profile)
        if args.native_manifest:
            profile = profile.with_external_files(
                {"release_tools/native_source_manifest.json": args.native_manifest}
            )
        _print({"source_directory": profile.materialize(args.output)})
    else:
        from .workflow import ColabWorkflow

        profile_files = (
            {"release_tools/native_source_manifest.json": args.native_manifest}
            if args.native_manifest
            else None
        )
        workflow = ColabWorkflow(
            args.work_dir, drive_root=args.drive_root, profile=args.profile, profile_files=profile_files
        )
        if args.command == "setup":
            _print(
                {
                    "python": workflow.setup(
                        args.mode, with_system_deps=args.with_system_deps, torch_backend=args.torch_backend
                    )
                }
            )
        else:
            options = {
                "rl": not args.no_rl,
                "publish": not args.no_publish,
                "gguf": args.gguf,
                "mirror_benchmarks": args.mirror_benchmarks,
            }
            if args.command == "plan":
                _print(workflow.plan(**options))
            else:
                result = workflow.run_all(
                    **options,
                    campaign_folder_id=args.campaign_folder_id,
                    with_system_deps=not args.no_system_deps,
                )
                _print({"status": result.status, "report_path": result.report_path})
    return 0


def mcp_main(argv: list[str] | None = None) -> int:
    """Pass stdio directly to the profile server; never print CLI progress there."""
    parser = argparse.ArgumentParser(prog="times-colab-mcp")
    parser.add_argument("--package-root", required=True, help="Prepared profile/model repository root")
    parser.add_argument("--python", help="Isolated operator interpreter")
    parser.add_argument("--worker-python")
    parser.add_argument("--model-dir")
    parser.add_argument("--backend", choices=("native", "gguf"), default="native")
    parser.add_argument("--gguf-manifest")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--context-size", type=int)
    parser.add_argument("--validate-render", action="store_true")
    parser.add_argument("--print-client-config", action="store_true")
    args = parser.parse_args(argv)
    from .mcp import MCPServer

    server = MCPServer(
        Path(args.package_root),
        args.model_dir,
        python=args.python,
        worker_python=args.worker_python,
        backend=args.backend,
        gguf_manifest=args.gguf_manifest,
        max_new_tokens=args.max_new_tokens,
        max_seconds=args.max_seconds,
        context_size=args.context_size,
        validate_render=args.validate_render,
    )
    if args.print_client_config:
        _print(server.client_config())
        return 0
    return server.serve()


if __name__ == "__main__":
    sys.exit(main())
