"""Shared launcher for the case-specific LGNO implementations.

The numerical implementations intentionally remain case-specific. This module
only resolves a case name, translates a small set of uniform CLI aliases, and
starts the original implementation in its original working directory.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class LGNOCase:
    key: str
    case_dir: str
    implementation: str
    description: str
    aliases: tuple[str, ...] = ()
    train_flag: str | None = None
    test_flag: str | None = None
    output_flag: str | None = None
    option_aliases: tuple[tuple[str, str], ...] = ()

    @property
    def directory(self) -> Path:
        return ROOT / self.case_dir

    @property
    def script(self) -> Path:
        return self.directory / self.implementation


CASES: tuple[LGNOCase, ...] = (
    LGNOCase(
        key="laplacian-1d-2d",
        aliases=("laplacian", "laplacian-1d", "laplacian-2d"),
        case_dir="1D & 2D Analytic Laplacian",
        implementation="run_laplacian_lbfgs.py",
        description="1D and 2D analytic Laplacian stencil recovery (Adam+L-BFGS)",
        output_flag="--output",
    ),
    LGNOCase(
        key="wave-1d",
        aliases=("dissipative-wave", "1d-wave"),
        case_dir="1D Dissipative Wave",
        implementation="run_dissipative_wave.py",
        description="1D periodic dissipative wave propagation (RK4 rollout & integrator sweep)",
        output_flag="--output",
    ),
    LGNOCase(
        key="burgers-2d",
        aliases=("burgers", "2d-burgers"),
        case_dir="2D Burgers",
        implementation="run_burgers_2d.py",
        description="2D periodic Burgers operator (512^2, uniform 5-seed strict >=DOF)",
        train_flag="--train-data",
        test_flag="--test-data",
        output_flag="--output",
    ),
    LGNOCase(
        key="gpe-2d-folded",
        aliases=("gpe", "gpe-folded", "2d-gpe-folded"),
        case_dir="2D Gross-Pitaevskii",
        implementation="run_gpe_2d.py",
        description="2D Gross-Pitaevskii folded LGNO (64^2, FP64 Adam+L-BFGS, 5-seed)",
        train_flag="--train-data",
        test_flag="--test-data",
        output_flag="--output",
    ),
    LGNOCase(
        key="navier-stokes-2d",
        aliases=("navier", "navier-stokes", "2d-navier-stokes"),
        case_dir="2D Navier-Stokes",
        implementation="run_autonomous_ns_2d.py",
        description="2D autonomous incompressible Navier-Stokes vorticity-streamfunction (32^2, leakage-free)",
        output_flag="--output",
    ),
    LGNOCase(
        key="gray-scott-2d",
        aliases=("gray-scott", "2d-gray-scott"),
        case_dir="2D Gray-Scott",
        implementation="run_gray_scott.py",
        description="2D Gray-Scott reaction-diffusion rate learning and RK4 rollout",
        output_flag="--output",
    ),
    LGNOCase(
        key="snlse-2d",
        aliases=("snlse", "2d-snlse", "saturable-nlse-2d"),
        case_dir="2D Saturable Nonlinear Schrodinger",
        implementation="run_snlse_2d.py",
        description="2D saturable nonlinear Schrodinger 18-evaluation benchmark",
        output_flag="--output",
    ),
    LGNOCase(
        key="spectral-schrodinger-3d",
        aliases=("spectral-3d", "3d-spectral-schrodinger"),
        case_dir="3D Spectral Schrodinger",
        implementation="run_spectral_schrodinger.py",
        description="3D Fourier spectral Schrodinger matched-DOF and capacity benchmark",
        output_flag="--output",
    ),
    LGNOCase(
        key="noise-robustness-3d",
        aliases=("noise-3d", "robustness-3d"),
        case_dir="3D Spectral Schrodinger",
        implementation="run_noise_robustness.py",
        description="3D observation-noise robustness ablation (Protocols A, B1, and B2)",
        output_flag="--output",
    ),
    LGNOCase(
        key="perturbed-harmonic-3d",
        aliases=("harmonic-3d", "schrodinger-3d", "discrete-schrodinger-3d"),
        case_dir="3D Schrodinger (Perturbed Harmonic)",
        implementation="run_discrete_schrodinger_3d.py",
        description="3D discrete perturbed-harmonic Schrodinger operator (prior-free folded LGNO, held-out 1000-4999)",
        train_flag="--train-data",
        test_flag="--test-data",
        output_flag="--output",
    ),
    LGNOCase(
        key="ablations-audits",
        aliases=("ols-audits", "stability", "mechanism"),
        case_dir=".",
        implementation="run_ablations_and_audits.py",
        description="Exact FP64 OLS audits, 1D Wave stability diagnostics, and mechanism ablations",
        output_flag="--output",
    ),
    LGNOCase(
        key="controls-scaling",
        aliases=("zcal-mlp", "data-resampling", "capacity-scaling"),
        case_dir=".",
        implementation="run_controls_and_scaling.py",
        description="Factorial zero-cal MLP controls, 20-IC multi-trajectory resampling, and multi-capacity scaling with latency",
    ),
    LGNOCase(
        key="statistics",
        aliases=("stats", "welch"),
        case_dir=".",
        implementation="compute_statistics.py",
        description="Independent Welch t-tests, exact Mann-Whitney U tests, and Holm-Bonferroni corrections",
        output_flag="--output",
    ),
)


def _normalized_name(value: str) -> str:
    return (
        value.strip()
        .lower()
        .replace("_", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace(" ", "-")
    )


def get_case(name: str) -> LGNOCase:
    wanted = _normalized_name(name)
    for spec in CASES:
        names = (spec.key, *spec.aliases, spec.case_dir)
        if wanted in {_normalized_name(item) for item in names}:
            return spec
    available = ", ".join(spec.key for spec in CASES)
    raise ValueError(f"Unknown LGNO case '{name}'. Available cases: {available}")


def _replace_option(argument: str, source: str, target: str) -> str | None:
    if argument == source:
        return target
    prefix = source + "="
    if argument.startswith(prefix):
        return target + "=" + argument[len(prefix) :]
    return None


def translate_uniform_args(spec: LGNOCase, arguments: Sequence[str]) -> list[str]:
    """Translate documented uniform aliases without changing legacy arguments."""

    mappings: list[tuple[str, str | None]] = [
        ("--train-data", spec.train_flag),
        ("--test-data", spec.test_flag),
        ("--output", spec.output_flag),
        *spec.option_aliases,
    ]
    translated: list[str] = []
    for argument in arguments:
        replacement = None
        matched_source = None
        for source, target in mappings:
            candidate = _replace_option(argument, source, target or source)
            if candidate is not None:
                matched_source = source
                if target is None:
                    raise ValueError(
                        f"{source} is not supported by case '{spec.key}'. "
                        "Use that implementation's native configuration."
                    )
                replacement = candidate
                break
        translated.append(replacement if matched_source is not None else argument)
    return translated


def build_command(
    case: str | LGNOCase,
    arguments: Sequence[str] = (),
) -> tuple[LGNOCase, list[str]]:
    spec = get_case(case) if isinstance(case, str) else case
    if not spec.script.is_file():
        raise FileNotFoundError(f"Missing LGNO implementation: {spec.script}")
    child_args = translate_uniform_args(spec, arguments)
    return spec, [sys.executable, "-u", str(spec.script), *child_args]


def format_command(command: Iterable[str]) -> str:
    return subprocess.list2cmdline(list(command))


def run_case(
    case: str | LGNOCase,
    arguments: Sequence[str] = (),
    *,
    dry_run: bool = False,
) -> int:
    spec, command = build_command(case, arguments)
    if dry_run:
        print(f"cwd: {spec.directory}")
        print(f"command: {format_command(command)}")
        return 0
    completed = subprocess.run(command, cwd=os.fspath(spec.directory), check=False)
    return int(completed.returncode)


def run_case_entry(case: str, arguments: Sequence[str] | None = None) -> int:
    return run_case(case, sys.argv[1:] if arguments is None else arguments)


def print_case_list() -> None:
    width = max(len(spec.key) for spec in CASES)
    for spec in CASES:
        print(f"{spec.key:<{width}}  {spec.description}")


def print_usage() -> None:
    print(
        "Usage:\n"
        "  python run_lgno.py --list\n"
        "  python run_lgno.py [--dry-run] CASE [LGNO arguments...]\n\n"
        "Uniform aliases (translated only when supported):\n"
        "  --train-data PATH   training data directory/path\n"
        "  --test-data PATH    test data directory/path\n"
        "  --output PATH       result directory\n\n"
        "All original case-specific arguments remain valid and are forwarded unchanged.\n"
        "Put --help after CASE to display the original implementation's help."
    )


def main(arguments: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if arguments is None else arguments)
    if not args or args[0] in {"-h", "--help"}:
        print_usage()
        return 0
    if args[0] == "--list":
        print_case_list()
        return 0

    dry_run = False
    if args[0] == "--dry-run":
        dry_run = True
        args.pop(0)
    if not args:
        print_usage()
        return 2

    case = args.pop(0)
    try:
        return run_case(case, args, dry_run=dry_run)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
