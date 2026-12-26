"""Progress bars with elapsed time and ETA for every long computation (tqdm; silent fallback). Set AFHE_NO_BAR=1 to disable."""
import os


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


def bar(iterable=None, total=None, desc="", unit="it", leave=True, position=0):
    if os.environ.get("AFHE_NO_BAR"):
        return _Off(iterable)
    try:
        from tqdm import tqdm
    except ImportError:
        return _Off(iterable)
    return tqdm(iterable, total=total, desc=desc, unit=unit, leave=leave, position=position, mininterval=0.5, dynamic_ncols=True,
                bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")


def fmt_time(sec):
    s = int(sec)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"
