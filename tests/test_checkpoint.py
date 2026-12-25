"""afhe/checkpoint.py: atomic save / load, hierarchical keys, tolerance of unreadable and legacy payloads, dropping a whole step tree."""
import io
import torch
from afhe.checkpoint import Checkpoints
from afhe.db import Db


def _ck(tmp_path):
    return Checkpoints(Db(str(tmp_path / "afhe.db")), "run-1")


def test_round_trip_and_overwrite(tmp_path):
    ck = _ck(tmp_path)
    ck.save({"w": torch.arange(3.0), "ep": 1}, 1)
    ck.save({"w": torch.arange(3.0) + 1, "ep": 2}, 2)
    state = ck.load()
    assert state["ep"] == 2 and state["w"].tolist() == [1.0, 2.0, 3.0] and state["format"] >= 2
    assert ck.db.scalar("SELECT COUNT(*) FROM ckpt") == 1 and ck.db.scalar("SELECT epoch FROM ckpt") == 2


def test_children_have_their_own_state_and_drop_removes_the_tree(tmp_path):
    ck = _ck(tmp_path)
    ck.save({"ep": 1}, 1)
    ck.child("gate").child("cv0").save({"ep": 5}, 5)
    ck.child("f0").save({"ep": 3}, 3)
    other = Checkpoints(ck.db, "run-10")                        # a sibling whose key merely starts with the same characters
    other.save({"ep": 9}, 9)
    assert ck.child("gate").child("cv0").load()["ep"] == 5 and ck.child("gate").load() is None
    ck.drop()
    assert ck.load() is None and ck.child("f0").load() is None and other.load()["ep"] == 9


def test_unreadable_and_newer_payloads_restart_the_step(tmp_path):
    ck = _ck(tmp_path)
    ck.db.run("INSERT INTO ckpt(key, epoch, data) VALUES (?,?,?)", ("run-1", 1, b"corrupt"))
    ck.db.commit()
    assert ck.load() is None
    buf = io.BytesIO()
    torch.save({"format": 999}, buf)
    ck.db.run("INSERT OR REPLACE INTO ckpt(key, epoch, data) VALUES (?,?,?)", ("run-1", 1, buf.getvalue()))
    ck.db.commit()
    assert ck.load() is None


def test_payloads_written_before_the_module_existed_still_load(tmp_path):
    ck = _ck(tmp_path)
    buf = io.BytesIO()
    torch.save({"ep": 33, "model": {}, "opt": {}, "best": {}, "bad": 0, "hist": [], "best_epoch": 30, "spent": 1.0}, buf)
    ck.db.run("INSERT INTO ckpt(key, epoch, data) VALUES (?,?,?)", ("run-1", 33, buf.getvalue()))
    ck.db.commit()
    assert ck.load()["ep"] == 33


def test_disabled_checkpoints_are_a_no_op():
    ck = Checkpoints(None, None)
    ck.save({"ep": 1}, 1)
    assert ck.load() is None and not ck.enabled and ck.child("x").load() is None
    ck.drop()
