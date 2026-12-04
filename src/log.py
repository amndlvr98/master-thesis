"""Console + file logging with elapsed time. Log file: <paths.results>/logs/<name>.log (appended, so resumed runs keep one file).
Use: setup(name, cfg) once per script; log(msg); `with step("what"):` logs start/done/FAILED with duration. ASCII only (Windows consoles)."""
import contextlib, logging, os, sys, time
from tqdm import tqdm

_T0 = time.time()


class _Elapsed(logging.Filter):
    def filter(self, r):
        s = int(time.time() - _T0)
        r.elapsed = f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"
        return True


class _TqdmHandler(logging.StreamHandler):  # keeps progress bars intact while logging
    def emit(self, r):
        try:
            tqdm.write(self.format(r), file=sys.stdout)
        except Exception:
            self.handleError(r)


def setup(name, cfg=None):
    global _T0
    _T0 = time.time()
    d = os.path.join(cfg["paths"]["results"] if cfg else "results", "logs")
    os.makedirs(d, exist_ok=True)
    lg = logging.getLogger("afhe")
    lg.setLevel(logging.INFO)
    lg.propagate = False
    for h in list(lg.handlers):
        lg.removeHandler(h)
    fm = logging.Formatter("%(asctime)s [%(elapsed)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    path = os.path.join(d, f"{name}.log")
    for h in (_TqdmHandler(), logging.FileHandler(path, "a", encoding="utf-8")):
        h.setFormatter(fm)
        h.addFilter(_Elapsed())
        lg.addHandler(h)
    lg.info(f"===== {name} started | log file: {path} =====")


def log(msg):
    lg = logging.getLogger("afhe")
    lg.info(msg) if lg.handlers else tqdm.write(str(msg))


@contextlib.contextmanager
def step(msg):
    log(f"[start] {msg} ...")
    t = time.time()
    try:
        yield
    except BaseException:
        log(f"[FAILED] {msg} after {time.time() - t:.1f}s")
        raise
    log(f"[done] {msg} in {time.time() - t:.1f}s")
