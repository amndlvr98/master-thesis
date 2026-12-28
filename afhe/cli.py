"""Command line:  python -m afhe <command> [--profile P] [--variant V] [--set k=v ...] [--force]"""
import argparse, faulthandler, json, os, subprocess, sys, time
from . import config as C
from . import s1_data, s2_protocol, s3_embed
from .db import STAGE_ORDER, Db, db_path
from .log import Logger

STAGES = {"data": s1_data, "protocol": s2_protocol, "embed": s3_embed}
COMMANDS = {"data": "stage 1: raw reviews -> filtered interactions, items, item text", "protocol": "stage 2: split, cold items, segments",
            "embed": "stage 3: frozen text embeddings", "prepare": "stages 1-3", "tune": "stage 5: equal-budget hyper-parameter search (validation)",
            "train": "stage 5: final runs (variants x seeds), weights stored in the database", "eval": "stage 6: full-ranking evaluation of all final runs",
            "analyze": "stage 7: gate analysis + efficiency", "stats": "stage 8: endpoints P1-P4, accuracy endpoints, hypotheses H1-H7",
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
         "stats": lambda i: f"{i['tests']} tests, best baseline {i['best_baseline']}, " + ", ".join(f"{k} {v.split()[0]}" for k, v in i["hypotheses"].items())}.get(name)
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


def make_spawn(args, cfg, parallel=1):
    """Callable that runs one job in a fresh Python process with the same config / profile / overrides."""
    def spawn(variant, job):
        cmd = [sys.executable, "-u", "-m", "afhe", "fit", "--config", args.config, "--variant", variant, "--job", json.dumps(job)]
        overrides = list(args.set)
        # Avoid CPU oversubscription when several model processes share the host.
        # An explicit compute.threads setting always takes precedence.
        if not cfg.compute.threads and not any(x.startswith("compute.threads=") for x in overrides):
            overrides.append(f"compute.threads={max(1, (os.cpu_count() or 1) // max(1, parallel))}")
        # Give each CUDA worker an equal allocator budget, leaving 10% headroom
        # for the display/runtime and CUDA context. Explicit config/CLI values win.
        has_mem_override = any(x.startswith("compute.gpu_mem_fraction=") for x in overrides)
        if (parallel > 1 and cfg.compute.device in ("cuda", "auto")
                and cfg.compute.gpu_mem_fraction is None and not has_mem_override):
            overrides.append(f"compute.gpu_mem_fraction={0.9 / parallel:.6f}")
        cmd += (["--profile", args.profile] if args.profile else []) + (["--set", *overrides] if overrides else [])
        # Set native-library limits before Python imports NumPy/PyTorch. This
        # prevents every worker from creating its own large BLAS/OpenMP pool.
        worker_threads = str(cfg.compute.threads or max(1, (os.cpu_count() or 1) // max(1, parallel)))
        env = os.environ.copy()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[name] = worker_threads
        env["MALLOC_ARENA_MAX"] = "2"
        # Workers emit structured progress events; the coordinator is the sole TTY renderer.
        progress_file = job.get("_progress_file")
        if progress_file:
            env["AFHE_PROGRESS_FILE"] = progress_file
        else:
            env["AFHE_NO_BAR"] = "1"
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env["PYTHONUNBUFFERED"] = "1"
        # Child output is relayed by the coordinator, never written directly
        # to the shared terminal where it would corrupt the fixed bar block.
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
        try:
            for line in proc.stdout:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                try:
                    from tqdm import tqdm
                    tqdm.write(line, file=sys.stdout)
                except ImportError:
                    print(line, flush=True)
            return proc.wait() == 0
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    return spawn


def cmd_models(args, cfg, db):
    """Stage 5: tune / train. `--variant X` restricts the run to one variant."""
    from . import s5_train
    from .data import load_data
    log, cfg_of = Logger(db, args.cmd), lambda v: C.load(args.config, args.profile, v, args.set)
    parallel = args.parallel if args.parallel is not None else getattr(cfg.compute, "parallel", 1)
    if parallel < 1:
        raise ValueError("--parallel must be >= 1")
    t0, full = time.time(), args.variant is None
    # Parallel jobs must be isolated processes. Also preserve the existing isolate
    # behavior when the requested worker count is one.
    spawn = make_spawn(args, cfg, parallel) if cfg.compute.isolate or parallel > 1 else None
    names = [args.variant] if args.variant else (cfg.tune.models if args.cmd == "tune" else cfg.train.variants)
    try:
        data = load_data(db, cfg)
        if args.cmd == "tune":
            info = {"models": s5_train.tune(cfg, cfg_of, db, log, data, names, spawn, parallel)}
        else:
            s5_train.train(cfg, cfg_of, db, log, data, names, cfg.train.seeds, spawn, parallel)
            info = {"runs": db.scalar("SELECT COUNT(*) FROM runs WHERE kind='final' AND status='done' AND data_id=?", (data.id,)), "variants": names}
    except (AssertionError, FileNotFoundError, KeyError, ValueError, RuntimeError) as e:
        log.error(str(e))
        sys.exit(1)
    if full:
        db.stage_finish(args.cmd, C.fingerprint(cfg, "model", "train", "tune", extra=data.id), time.time() - t0, info)


def cmd_report(args, cfg):
    from . import s9_report
    if not os.path.exists(db_path(cfg)):
        sys.exit(f"no database for profile {cfg.profile} ({os.path.abspath(db_path(cfg))}); run  python -m afhe prepare  first")
    if args.export or args.save_html or args.markdown or args.save_md:
        db = Db(db_path(cfg))
        try:
            rep = s9_report.Report(db, compact=args.compact, semantic_html=args.semantic_html)
            page = rep.page(include_ai=args.ai_readable)
            html_path = args.export or (os.path.join(os.getcwd(), "report.html") if args.save_html else None)
            if html_path:
                with open(html_path, "w", encoding="utf-8") as f:
                    f.write(page)
                print(f"wrote HTML report: {os.path.abspath(html_path)} ({os.path.getsize(html_path) / 1e3:.0f} kB)")
            md_path = args.markdown or (os.path.join(os.getcwd(), "report.md") if args.save_md else None)
            if md_path:
                with open(md_path, "w", encoding="utf-8") as f:
                    f.write(rep.markdown())
                print(f"wrote Markdown report: {os.path.abspath(md_path)} ({os.path.getsize(md_path) / 1e3:.0f} kB)")
        finally:
            db.close()
        return
    s9_report.serve(cfg, args.host or '0.0.0.0', args.port or cfg.report.port, not args.no_open, compact=args.compact, include_ai=args.ai_readable, semantic_html=args.semantic_html)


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
            print(f"  ok       {'metadata' if meta else 'reviews '} file: {s1_data.find_file(cfg.paths.raw, cfg.data.category, meta)}")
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
    common.add_argument("--parallel", type=int, default=None, help="maximum concurrent tuning/training jobs (overrides compute.parallel; default: config)")
    common.add_argument("--set", nargs="*", default=[], metavar="K=V")
    common.add_argument("--force", action="store_true", help="redo the stage even if it is up to date")
    common.add_argument("--backup-dir", help="directory for verified periodic SQLite snapshots (recommended on Google Drive)")
    common.add_argument("--backup-interval", type=float, default=120, help="seconds between SQLite snapshots (default: 120)")
    for name, text in COMMANDS.items():
        sub.add_parser(name, parents=[common], help=text)
    sub.choices["fit"].add_argument("--job", required=True)
    rp = sub.choices["report"]
    rp.add_argument("--port", type=int, help="default: report.port")
    rp.add_argument("--host", help="interface to bind (default: 0.0.0.0 for remote access)")
    rp.add_argument("--no-open", action="store_true", help="do not open the browser")
    rp.add_argument("--export", metavar="FILE", help="write one self-contained HTML file instead of serving")
    rp.add_argument("--save-html", action="store_true", help="save report.html in the current project directory instead of serving")
    rp.add_argument("--save-md", action="store_true", help="save report.md in the current project directory instead of serving")
    rp.add_argument("--ai-readable", action="store_true", help="embed structured AI-readable JSON in the HTML report")
    rp.add_argument("--semantic-html", action="store_true", help="add descriptive HTML semantics to tables and charts without embedding extra data")
    rp.add_argument("--compact", action="store_true", help="make exports lighter by reducing displayed logs and minifying report CSS")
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
    if args.cmd == "status" and not os.path.exists(db_path(cfg)):
        return print(f"profile {cfg.profile}: no database yet ({os.path.abspath(db_path(cfg))}); run  python -m afhe prepare")
    if args.cmd == "report":
        return cmd_report(args, cfg)
    db = Db(db_path(cfg))
    db.save_config(cfg)
    try:
        if args.backup_dir and args.cmd in ("tune", "train", "eval", "analyze", "stats"):
            if args.backup_interval <= 0:
                sys.exit("--backup-interval must be greater than zero")
            db.start_auto_backup(args.backup_dir, interval=args.backup_interval)
        if args.cmd == "status":
            return cmd_status(cfg, db)
        if args.cmd == "fit":
            from . import s5_train
            from .data import load_data
            job = json.loads(args.job)
            # Use the coordinator's resolved snapshot before loading data too;
            # otherwise even data loading can observe a different profile / --set.
            worker_cfg = C.from_json(job["_config"]) if job.get("_config") else cfg
            return s5_train.run_job(worker_cfg, db, Logger(db, f"fit {worker_cfg.variant}"), load_data(db, worker_cfg), job)
        if args.cmd in ("tune", "train"):
            return cmd_models(args, cfg, db)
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
            if getattr(db, "_backup_stop", None) is not None:
                db.stop_auto_backup(final=True)
        finally:
            db.close()
