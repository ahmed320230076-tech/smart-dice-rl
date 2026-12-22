"""Command line: smartdice run | figures | report."""

import argparse
import json
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .experiments import EXPERIMENTS, Config, quick_config

DEEP_KEYS = ("main", "unseen")  # the keys that train networks


def cpu_model() -> str:
    if sys.platform == "win32":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def write_environment(out: Path) -> None:
    """Library versions and CPU model only: no user name, host name or paths."""
    info = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "matplotlib", "gymnasium", "torch", "stable-baselines3"):
        try:
            info[name] = version(name)
        except PackageNotFoundError:
            info[name] = "not installed"
    info |= {"os": platform.system(), "cpu": cpu_model(), "torch_threads": 1}
    text = json.dumps(info, indent=2) + "\n"
    (out / "environment.json").write_text(text, encoding="utf-8", newline="\n")


def has_deep() -> bool:
    try:
        version("torch")
        version("stable-baselines3")
    except PackageNotFoundError:
        return False
    return True


def save(frame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")


def run(keys: list[str], cfg: Config, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_environment(out)
    for key in EXPERIMENTS:
        if key not in keys:
            continue
        if key == "reproduce" and cfg != Config():
            print("reproduce: skipped, it only makes sense with the full settings")
            continue
        start = time.time()
        for name, frame in EXPERIMENTS[key](cfg).items():
            save(frame, out / name)
        print(f"{key}: done in {time.time() - start:.0f}s", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="smartdice", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="run experiments and save CSV files")
    p_run.add_argument("--only", help=f"comma-separated keys from: {', '.join(EXPERIMENTS)}")
    p_run.add_argument("--quick", action="store_true", help="tiny smoke-test settings")
    p_run.add_argument("--out", type=Path)
    for name, text in (("figures", "draw figures"), ("report", "write summary tables")):
        p = sub.add_parser(name, help=f"{text} from the saved CSV files")
        p.add_argument("--quick", action="store_true", help="read results_quick")
        p.add_argument("--out", type=Path)
        if name == "report":
            p.add_argument("--readme", type=Path, help="refresh the tables inside this README")
    args = parser.parse_args(argv)
    out = args.out or Path("results_quick" if args.quick else "results")

    if args.command == "run":
        keys = list(EXPERIMENTS)
        if args.only is not None:
            keys = [key.strip() for key in args.only.split(",") if key.strip()]
            if not keys:
                parser.error("--only names no experiment")
        unknown = sorted(set(keys) - set(EXPERIMENTS))
        if unknown:
            parser.error(f"unknown experiment(s): {', '.join(unknown)}")
        if set(keys) & set(DEEP_KEYS) and not has_deep():
            parser.error('main and unseen need torch: pip install -e ".[deep]", or use --only')
        run(keys, quick_config() if args.quick else Config(), out)
        return
    if not out.is_dir() or not any(out.glob("*.csv")):  # checked first, so nothing is created
        parser.error(f"no results in {out}; run `smartdice run` first")
    if args.command == "figures":
        from .plots import make_figures

        made = make_figures(out)
    else:
        from .report import write_report

        if args.readme and not args.readme.is_file():
            parser.error(f"file not found: {args.readme}")
        made = write_report(out, args.readme)
    if not made:  # none of the CSV files that are there is enough for anything
        parser.error(f"nothing to make from {out}; has `smartdice run` finished?")


if __name__ == "__main__":
    main()
