"""Regression tests for the job queue in scripts/run_main.py (no subprocesses are started)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import run_main as rm  # noqa: E402


def J(jid, stage, after=()):
    return dict(id=jid, stage=stage, after=set(after), heavy=False, est=1, cmd=["true"])


def runner(tmp_path, jobs):
    rm.OUT = tmp_path
    return rm.Runner(jobs, workers=1)


def test_chain_is_blocked_transitively(tmp_path):
    r = runner(tmp_path, [J("prep", "k65_thinprep"), J("feat", "k65_thinfeat", ["k65_thinprep"]),
                          J("thin", "k65_thin", ["k65_thinfeat"]), J("other", "k65_cf")])
    j, _ = r.take()
    assert j["id"] == "prep"
    with r.lock:                         # simulate the failure of the first stage (as worker() does)
        r.failed.add("k65_thinprep")
        r.left["k65_thinprep"] -= 1
    j, _ = r.take()
    assert j["id"] == "other"            # independent work continues
    assert {"k65_thinfeat", "k65_thin"} <= r.failed
    assert not r.pending                 # both dependants were removed, none dispatched
    assert r.take() == (None, 0)


def test_dependant_waits_until_stage_completes(tmp_path):
    r = runner(tmp_path, [J("a1", "A"), J("a2", "A"), J("b", "B", ["A"])])
    assert r.take()[0]["id"] == "a1"
    assert r.take()[0]["id"] == "a2"
    assert r.take() == (None, 1)         # b waits: stage A not finished
    with r.lock:
        r.left["A"] -= 2
    assert r.take()[0]["id"] == "b"


def test_post_jobs_need_selected_stages():
    post = rm.jobs_for("post")
    ev3 = next(j for j in post if j["id"] == "post_eval3")
    assert ev3["after"] == {"main"}
    assert "recalibrate.py" in ev3["cmd"][-1].split(";")[0] or "recalibrate.py" in " ".join(ev3["cmd"])


def test_order_jobs_skips_post_of_unselected_stages(capsys):
    jobs = rm.order_jobs(["main", "post"], rm.jobs_for)
    ids = {j["id"] for j in jobs}
    assert {"post_eval3", "post_h100", "post_verify"} <= ids
    assert not ids & {"post_lodo", "post_xcal", "post_abl", "post_L"}
    assert "atlandı" in capsys.readouterr().out


def test_post_job_depending_on_post_stage_is_kept():
    """K90: a comparison job that waits for the post jobs' own stage (k65_compare_r2 <- k65_post) must not be skipped."""
    post = [J("ev", "k65_post", ["S"]), J("cmp", "k65_final", ["S", "k65_post"])]
    make = lambda st: post if st == "post" else [J("s1", "S")]  # noqa: E731
    ids = [j["id"] for j in rm.order_jobs(["S", "post"], make)]
    assert ids == ["s1", "ev", "cmp"]
    ids = [j["id"] for j in rm.order_jobs(["T", "post"], lambda st: post if st == "post" else [J("t1", "T")])]
    assert ids == ["t1"]                 # prerequisite stage S not selected -> both post jobs skipped
