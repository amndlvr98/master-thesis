"""Logging: one clean line per event, printed and stored in the database (table `log`)."""
import contextlib, sys, time


def _echo(line):
    try:
        from tqdm import tqdm
        tqdm.write(line, file=sys.stdout)  # keeps progress bars intact
    except Exception:
        print(line, flush=True)


class Logger:
    def __init__(self, db=None, stage="-", run_id=None, quiet=False):
        self.db, self.stage, self.run_id, self.quiet = db, stage, run_id, quiet

    def child(self, stage=None, run_id=None):
        return Logger(self.db, stage or self.stage, self.run_id if run_id is None else run_id, self.quiet)

    def _emit(self, level, msg):
        if not self.quiet:
            _echo(f"{time.strftime('%H:%M:%S')} [{self.stage}] {'' if level == 'INFO' else level + ': '}{msg}")
        if self.db is not None:
            self.db.run("INSERT INTO log(ts, stage, level, msg, run_id) VALUES (?,?,?,?,?)",
                        (time.strftime("%Y-%m-%d %H:%M:%S"), self.stage, level, msg, self.run_id))
            self.db.commit()

    def info(self, msg):
        self._emit("INFO", msg)

    def warn(self, msg):
        self._emit("WARN", msg)

    def error(self, msg):
        self._emit("ERROR", msg)

    @contextlib.contextmanager
    def step(self, name):
        t = time.time()
        yield
        self.info(f"{name} ({time.time() - t:.1f}s)")
