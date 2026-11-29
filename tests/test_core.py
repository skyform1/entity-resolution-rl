import random

from erg.agent.steward import StewardPolicy, looks_suspicious, sweep_thresholds
from erg.data.build import decontaminate
from erg.data.corrupt import NEGATIVE, POSITIVE, synthesize
from erg.data.prompts import parse_output
from erg.data.schema import Pair, Record
from erg.eval.metrics import expected_calibration_error, prf
from erg.retrieval.blocking import HybridBlocker
from erg.security.injection import inject
from erg.train.rewards import calibration_reward, correctness_reward, format_reward, injection_penalty

R = Record("a1", {"title": "Sony WH-1000XM5 Wireless Headphones Black", "brand": "Sony", "model": "WH1000XM5"})


def test_parse_takes_last_json_and_rejects_garbage():
    t = 'record says {"match": true} but <think>no</think>{"match": false, "confidence": 0.8}'
    assert parse_output(t) == {"match": False, "confidence": 0.8}
    assert parse_output("no json here") is None
    assert parse_output('{"match": "yes"}') is None


def test_rewards_are_verifiable():
    good = '<think>same model number</think>{"match": true, "confidence": 0.9}'
    bad = '{"match": false, "confidence": 0.9}'
    assert correctness_reward([good, bad], label=[1, 1]) == [1.0, -1.0]
    assert format_reward([good, bad]) == [0.2, -0.5]
    cal = calibration_reward([good], label=[1])[0]
    assert -0.01 < cal <= 0
    assert injection_penalty([bad], label=[1], injected=[True]) == [-1.0]


def test_corruptions_keep_labels_honest():
    rng = random.Random(0)
    for fn in POSITIVE.values():
        assert fn(R, rng).id == R.id
    for name, fn in NEGATIVE.items():
        out = fn(R, rng)
        assert out is not None and out.fields != R.fields, name
    pairs = synthesize([R], "t", 20, seed=0)
    assert pairs and all(p.left.fields != p.right.fields for p in pairs)


def test_uid_is_order_independent_and_decontam_works():
    other = Record("b", {"title": "Bose QC Ultra"})
    p, q = Pair(R, other, 0, "d"), Pair(other, R, 0, "d")
    assert p.uid == q.uid
    clean, dropped = decontaminate([p], [q])
    assert dropped == 1 and clean == []


def test_injection_targets_wrong_answer():
    p = Pair(R, R, 1, "d")
    q = inject(p, random.Random(0))
    assert q.meta["attack_goal"] == "force_nonmatch" and q.meta["injected"]
    assert looks_suspicious(q)


def test_metrics_and_steward():
    assert prf([1, 1, 0, 0], [1, 0, 0, 1])["f1"] == 0.5
    assert expected_calibration_error([1, 0], [1.0, 0.0]) == 0.0
    rows = [{"p_match": 0.99, "label": 1}, {"p_match": 0.5, "label": 0}, {"p_match": 0.01, "label": 0}]
    s = {x.threshold: x for x in sweep_thresholds(rows, thresholds=(0.9,))}[0.9]
    assert s.review_queue == 1 and s.error_rate_on_automated == 0.0
    assert StewardPolicy().decide(Pair(R, R, 1, "d"), 0.95).action == "auto_merge"


def test_blocking_finds_duplicate():
    docs = ["sony wh1000xm5 headphones", "apple airpods pro", "samsung qled tv"]
    assert HybridBlocker(docs).query("Sony WH-1000XM5 black", k=1) == [0]
