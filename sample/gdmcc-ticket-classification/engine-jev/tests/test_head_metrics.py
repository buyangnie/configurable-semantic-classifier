from engine_jev.head_metrics import compute_head_metrics


def _rec(exp: str, s2_ids: list[str]) -> dict:
    return {
        "expected_level2": exp,
        "choice_level2": s2_ids[0],
        "stage2_scores": [{"id": i, "score": 0.1} for i in s2_ids],
    }


def test_compute_head_metrics_counts_and_tiers():
    records = [
        _rec("H1", ["H1", "X"]),                 # correct top1
        _rec("H1", ["X1", "H1", "Y"]),           # wrong top1, top5 hit
        _rec("H1", ["X1", "X2", "X3", "X4", "X5", "H1"]),  # top10 hit only
        _rec("H1", ["X9"] + [f"Z{i}" for i in range(10)]), # miss all
        _rec("H2", ["H2"]),                      # H2 1/1
        _rec("TAIL", ["X"]),                     # outside head50, inside categories
    ]
    m = compute_head_metrics(
        records,
        head50=["H1", "H2", "EMPTY"],
        head30=["H1", "H2"],
        categories=["H1", "H2", "EMPTY", "TAIL"],
    )
    # head50 rows: 4 of H1 plus 1 of H2 = 5 rows.
    assert m["head50"]["eval_total"] == 5
    assert m["head50"]["top1_correct"] == 2 and m["head50"]["top1"] == 0.4
    assert m["head50"]["top5"] == 0.6  # H1 rows 1 & 2, plus H2
    assert m["head50"]["top10"] == 0.8  # + H1 row 3
    assert m["head50_ge90_min10"] == {"met_90": 0, "eligible": 0}
    assert m["head50_ge90_min15"] == {"met_90": 0, "eligible": 0}
    # strong_head auto = classes with >=0.75 -> H2 (1/1); H1 is 0.5
    assert m["strong_head_candidates_ge75"]["labels"] == ["H2"]
    assert m["strong_head"]["eval_total"] == 1
    assert m["all_classes_covered"] == 3
    assert m["zero_support_labels"] == ["EMPTY"]


def test_explicit_strong_head_preserves_membership():
    records = [_rec("H1", ["X1"]), _rec("H1", ["H1"])]
    m = compute_head_metrics(
        records,
        head50=["H1"],
        head30=["H1"],
        strong_head=["H1"],
        categories=["H1", "ZERO"],
    )
    assert m["strong_head"]["top1"] == 0.5
    assert m["zero_support_labels"] == ["ZERO"]
