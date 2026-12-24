"""Command line:  python -m afhe <command> [--profile P] [--variant V] [--set k=v ...] [--force]"""
import argparse, faulthandler, json, os, subprocess, sys, time
from . import backup
from . import config as C
from . import s1_data, s2_protocol, s3_embed
from .db import STAGE_ORDER, Db, db_path
from .log import Logger

STAGES = {"data": s1_data, "protocol": s2_protocol, "embed": s3_embed}
BACKED_UP = ("tune", "train", "eval", "analyze", "stats", "diagnose")      # the long-running commands that take periodic database snapshots
COMMANDS = {"data": "stage 1: raw reviews -> filtered interactions, items, item text", "protocol": "stage 2: split, cold items, segments",
            "embed": "stage 3: frozen text embeddings", "prepare": "stages 1-3", "tune": "stage 5: equal-budget hyper-parameter search (validation)",
            "train": "stage 5: final runs (variants x seeds), weights stored in the database", "eval": "stage 6: full-ranking evaluation of all final runs",
            "diagnose": "diagnostic phase D0-D8 (thesis 9.2): implementation and protocol checks from the database",
            "restore": "put the newest healthy snapshot of --backup-dir in place of this profile's database (after a lost Colab session)",
            "freeze": "write the freeze manifest before confirmatory runs (thesis 9.8); --tag also sets a git tag", "deviation": "append a change + reason to the deviation log",
            "synthesis": "cross-data-set synthesis of several profiles (H9, H22): --profiles A,B,C", "analyze": "stage 7: gate analysis + behaviour analyses + efficiency",
            "stats": "stage 8: endpoints P1-P4, accuracy endpoints, hypotheses H1-H23, tournament",
            "report": "stage 9: results report in the browser (from the database)", "fit": "(internal) one training job in its own process", "status": "what is done / stale",
            "config": "show the resolved configuration", "doctor": "check the environment", "selftest": "end-to-end check on synthetic data"}


def _stage_line(name, info):
    f = {"data": lambda i: f"users={i['final']['users']:,} items={i['final']['items']:,} interactions={i['final']['interactions']:,}",
         "protocol": lambda i: f"train={i['train_users']:,} val={i['val_instances']:,} test={i['test_instances']:,} sparse test {i['sparse_test_pct']}%",
         "embed": lambda i: f"{i['model']} dim={i['dim']} truncated {i['truncated_pct']}%",
         "tune": lambda i: f"{len(i['models'])} models tuned: " + ", ".join(f"{k} {v['objective']}" for k, v in list(i['models'].items())[:4]) + " ...",
         "train": lambda i: f"{i['runs']} final runs for {len(i['variants'])} variants",
         "eval": lambda i: f"{i['runs_total']} runs, {i['test_users']:,} test users, ks={i['ks']}",
         "analyze": lambda i: f"gate statistics for {i['gate_runs']} runs, efficiency of {i['efficiency_variants']} variants",
         "stats": lambda i: f"{i['tests']} tests, strongest P1 baseline {i['strongest'].get('P1')}, " + ", ".join(f"{k} {v.split()[0]}" for k, v in i["hypotheses"].items())}.get(name)
    try:
        return f(info) if f else ""
    except KeyError:
        return ""


def cmd_status(cfg, db):
    print(f"profile {cfg.profile} | database {os.path.abspath(db.path)} ({os.path.getsize(db.path) / 1e6:.1f} MB)")
    for s in STAGE_ORDER:
        r = db.stage_get(s)
        print(f"  {s:9s} {(r['status'] if r else 'pending'):8s} {(r['finished'] if r else ''):20s} {(str(int(r['seconds'])) + 's') if r else '':>7s}  {_stage_line(s, db.stage_info(s)) if r else ''}")


def cmd_config(cfg):
    cur = None
    for k, v in C.flat(cfg).items():
        if k.split(".")[0] != cur:
            cur = k.split(".")[0]
            print(f"\n[{cur}]")
        print(f"  {k} = {v}")


def make_spawn(args):
    """Callable that runs one job in a fresh Python process with the same config / profile / overrides."""
    def spawn(variant, job):
        cmd = [sys.executable, "-m", "afhe", "fit", "--config", args.config, "--variant", variant, "--job", json.dumps(job)]
        cmd += (["--profile", args.profile] if args.profile else []) + (["--set", *args.set] if args.set else [])
        return subprocess.run(cmd).returncode == 0
    return spawn


def cmd_models(args, cfg, db):
    """Stage 5: tune / train. `--variant X` restricts the run to one variant."""
    from . import s5_train
    from .data import load_data
    log, cfg_of = Logger(db, args.cmd), lambda v: C.load(args.config, args.profile, v, args.set)
    t0, full, spawn = time.time(), args.variant is None, make_spawn(args) if cfg.compute.isolate else None
    names = [args.variant] if args.variant else (cfg.tune.models if args.cmd == "tune" else cfg.train.variants)
    if getattr(args, "tier", "all") == "core" and not args.variant:
        names = [v for v in names if v in cfg.tiers.core]
    try:
        data = load_data(db, cfg)
        if args.cmd == "tune":
            info = {"models": s5_train.tune(cfg, cfg_of, db, log, data, names, spawn)}
        else:
            s5_train.train(cfg, cfg_of, db, log, data, names, cfg.train.seeds, spawn)
            info = {"runs": db.scalar("SELECT COUNT(*) FROM runs WHERE kind='final' AND status='done' AND data_id=?", (data.id,)), "variants": names}
    except (AssertionError, FileNotFoundError, KeyError) as e:
        log.error(str(e))
        sys.exit(1)
    if full:
        db.stage_finish(args.cmd, C.fingerprint(cfg, "model", "train", "tune", extra=data.id), time.time() - t0, info)


def cmd_report(args, cfg):
    from . import s9_report
    if not os.path.exists(db_path(cfg)):
        sys.exit(f"no database for profile {cfg.profile} ({os.path.abspath(db_path(cfg))}); run  python -m afhe prepare  first")
    if args.export or args.markdown:
        db = Db(db_path(cfg))
        rep = s9_report.Report(db)
        page = rep.page()
        if args.export:
            open(args.export, "w", encoding="utf-8").write(page)
            print(f"wrote {args.export} ({os.path.getsize(args.export) / 1e3:.0f} kB)")
        if args.markdown:
            open(args.markdown, "w", encoding="utf-8").write(rep.markdown())
            print(f"wrote {args.markdown}")
        return db.close()
    s9_report.serve(cfg, cfg.report.host, args.port or cfg.report.port, not args.no_open)


def cmd_doctor(args):
    import importlib, platform
    print(f"python {platform.python_version()} | {platform.platform()} | cpu cores {os.cpu_count()}")
    for mod in ("numpy", "pandas", "yaml", "tqdm", "torch", "sentence_transformers"):
        try:
            m = importlib.import_module(mod)
            extra = ""
            if mod == "torch":
                extra = f" | cuda {'yes: ' + m.cuda.get_device_name(0) + ' ' + str(m.cuda.get_arch_list()) if m.cuda.is_available() else 'NO (CPU-only build or no GPU)'}"
            print(f"  ok       {mod} {getattr(m, '__version__', '')}{extra}")
        except ImportError:
            print(f"  MISSING  {mod}" + ("  (needed from stage 3 with a real encoder / stage 4)" if mod in ("torch", "sentence_transformers") else ""))
    try:
        cfg = C.load(args.config, args.profile, None, args.set)
    except (KeyError, ValueError, AssertionError) as e:
        return print(f"  config error: {e}")
    for meta in (False, True):
        try:
            print(f"  ok       {'metadata' if meta else 'reviews '} file: {s1_data.find_file(cfg.paths.raw, (cfg.data.meta_category if meta else None) or cfg.data.category, meta)}")
        except FileNotFoundError as e:
            print(f"  MISSING  {e}")
    print(f"  database: {os.path.abspath(db_path(cfg))}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m afhe", description="AFHE-Rec pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=C.CONFIG_PATH)
    common.add_argument("--profile", help="profile(s) from Part B of the config, e.g. cpu or colab+main")
    common.add_argument("--variant", help="variant from Part C of the config")
    common.add_argument("--set", nargs="*", default=[], metavar="K=V")
    common.add_argument("--force", action="store_true", help="redo the stage even if it is up to date (restore: replace a local database that is not older than the snapshot)")
    common.add_argument("--backup-dir", help="directory for verified periodic SQLite snapshots (default: backup.dir), e.g. on Google Drive")
    common.add_argument("--backup-interval", type=float, help="seconds between snapshots (default: backup.interval)")
    common.add_argument("--backup-keep", type=int, help="snapshots to keep (default: backup.keep)")
    for name, text in COMMANDS.items():
        sub.add_parser(name, parents=[common], help=text)
    sub.choices["fit"].add_argument("--job", required=True)
    sub.choices["freeze"].add_argument("--tag", action="store_true", help="also set the git tag confirmatory-freeze-<profile>")
    sub.choices["deviation"].add_argument("text", help="what changed")
    sub.choices["deviation"].add_argument("--reason", required=True)
    sub.choices["synthesis"].add_argument("--profiles", required=True, help="comma-separated profiles; the first is the data set the configuration was tuned on")
    sub.choices["synthesis"].add_argument("--out", metavar="FILE", help="also write the Markdown to this file")
    for name in ("train", "tune"):
        sub.choices[name].add_argument("--tier", choices=("core", "all"), default="all", help="core = the starred experiments of thesis 5.6 only")
    rp = sub.choices["report"]
    rp.add_argument("--port", type=int, help="default: report.port")
    rp.add_argument("--no-open", action="store_true", help="do not open the browser")
    rp.add_argument("--export", metavar="FILE", help="write one self-contained HTML file instead of serving")
    rp.add_argument("--markdown", metavar="FILE", help="write the tables as Markdown (for the thesis) instead of serving")
    faulthandler.enable()  # a native crash prints the Python stack instead of vanishing
    args = ap.parse_args(argv)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "selftest":
        from .selftest import run as selftest
        return selftest()
    try:
        cfg = C.load(args.config, args.profile, None if args.cmd in ("tune", "train") else args.variant, args.set)
    except (KeyError, ValueError, AssertionError) as e:
        sys.exit(f"config error: {e}")
    if args.cmd == "config":
        return cmd_config(cfg)
    if args.cmd == "synthesis":
        from . import governance
        return print(governance.synthesis(args.config, args.profiles.split(","), args.out))
    if args.cmd == "restore":                    # before the database is opened: opening would create an empty one
        directory = args.backup_dir or cfg.backup.dir
        if not directory:
            sys.exit("restore needs --backup-dir (or backup.dir in the config)")
        try:
            return backup.restore_latest(directory, db_path(cfg), overwrite=args.force) and None
        except (FileNotFoundError, RuntimeError) as e:
            sys.exit(f"restore: {e}")
    if args.cmd == "status" and not os.path.exists(db_path(cfg)):
        return print(f"profile {cfg.profile}: no database yet ({os.path.abspath(db_path(cfg))}); run  python -m afhe prepare")
    if args.cmd == "report":
        return cmd_report(args, cfg)
    db = Db(db_path(cfg))
    db.save_config(cfg)
    snapshots = None
    try:
        directory = args.backup_dir or cfg.backup.dir
        if directory and args.cmd in BACKED_UP:
            interval = args.backup_interval or cfg.backup.interval
            if interval <= 0:
                sys.exit("--backup-interval must be greater than zero")
            snapshots = backup.AutoBackup(db.path, directory, interval, args.backup_keep or cfg.backup.keep).start()
        if args.cmd == "status":
            return cmd_status(cfg, db)
        if args.cmd == "fit":
            from . import s5_train
            from .data import load_data
            return s5_train.run_job(cfg, db, Logger(db, f"fit {cfg.variant}"), load_data(db, cfg), json.loads(args.job))
        if args.cmd in ("tune", "train"):
            return cmd_models(args, cfg, db)
        if args.cmd in ("freeze", "deviation"):
            from . import governance
            if args.cmd == "freeze":
                path, h = governance.freeze(cfg, db, args.tag)
                return print(f"freeze manifest written to {path} (config hash {h}); every later change goes to the deviation log: python -m afhe deviation \"...\" --reason \"...\"")
            path, frozen = governance.deviation(cfg, db, args.text, args.reason)
            return print(f"appended to {path}" + ("" if frozen else "  (no freeze recorded for this profile yet: run python -m afhe freeze first)"))
        if args.cmd == "diagnose":
            from . import diagnose
            log = Logger(db, "diagnose")
            try:
                diagnose.run(cfg, db, log, args.force)
            except (AssertionError, FileNotFoundError, KeyError) as e:
                log.error(str(e))
                sys.exit(1)
            return
        if args.cmd in ("eval", "analyze", "stats"):
            from . import s6_eval, s7_analyze, s8_stats
            log = Logger(db, args.cmd)
            try:
                {"eval": s6_eval, "analyze": s7_analyze, "stats": s8_stats}[args.cmd].run(cfg, db, log, args.force)
            except (AssertionError, FileNotFoundError, KeyError) as e:
                log.error(str(e))
                sys.exit(1)
            return
        for name in (["data", "protocol", "embed"] if args.cmd == "prepare" else [args.cmd]):
            log = Logger(db, name)
            try:
                STAGES[name].run(cfg, db, log, args.force)
            except (AssertionError, FileNotFoundError, KeyError) as e:
                log.error(str(e))
                sys.exit(1)
    finally:
        try:
            if snapshots is not None:
                snapshots.stop(final=True)
        finally:
            db.close()
