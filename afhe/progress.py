"""Progress helpers. Worker processes report structured events to the coordinator when configured."""
import json
import os
import sys


class _Off:
    def __init__(self, it=None):
        self.it = it

    def __iter__(self):
        return iter(self.it if self.it is not None else [])

    def update(self, n=1):
        pass

    def set_postfix(self, *a, **k):
        pass

    def close(self):
        pass


class _Reporter(_Off):
    """Structured progress reporter; never writes terminal control sequences."""
    def __init__(self, path, iterable, total, desc, unit, level):
        super().__init__(iterable)
        self.path, self.total, self.desc, self.unit, self.level, self.n = path, total, desc, unit, level, 0
        self._emit()

    def __iter__(self):
        for item in self.it if self.it is not None else ():
            yield item
            self.update(1)

    def _emit(self):
        event = {"total": self.total, "desc": self.desc, "unit": self.unit, "level": self.level, "n": self.n}
        with open(self.path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")
            stream.flush()

    def update(self, n=1):
        self.n += n
        self._emit()

    def set_postfix(self, *a, **k):
        pass

    def close(self):
        self._emit()


def bar(iterable=None, total=None, desc="", unit="it", leave=True, position=0, level="batch"):
    # Isolated workers send progress data to the parent; only the parent owns the TTY.
    report_path = os.environ.get("AFHE_PROGRESS_FILE")
    if report_path:
        if total is None and iterable is not None:
            try:
                total = len(iterable)
            except (TypeError, AttributeError):
                pass
        return _Reporter(report_path, iterable, total, desc, unit, level)
    if os.environ.get("AFHE_NO_BAR"):
        return _Off(iterable)
    try:
        from tqdm import tqdm
    except ImportError:
        return _Off(iterable)
    return tqdm(iterable, total=total, desc=desc, unit=unit, leave=leave, position=position, file=sys.stdout, mininterval=0.5,
                dynamic_ncols=True, bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")


def fmt_time(sec):
    s = int(sec)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"
