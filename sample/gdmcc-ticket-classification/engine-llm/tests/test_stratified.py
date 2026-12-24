import pytest

from engine_llm.dataset import TicketCase, parse_bands, stratified_quota_select


def make_cases():
    cases = []
    for label, n in (("甲", 12), ("乙", 8), ("丙", 2)):
        for i in range(n):
            cases.append(TicketCase(f"{label}-{i:02d}", f"t{i}", f"d{i}", "L", label))
    return cases


def test_parse_bands_validation():
    assert parse_bands("100:20, 40:10, 0:3") == [(100, 20), (40, 10), (0, 3)]
    for bad in ("", "10:5", "5:0,0:2", "-1:2,0:1", "abc,0:2"):
        with pytest.raises(ValueError):
            parse_bands(bad)


def test_stratified_quota_select_deterministic_and_ordered():
    cases = make_cases()
    selected, meta = stratified_quota_select(cases, "10:6,5:4,0:1", seed=42)
    again, meta2 = stratified_quota_select(cases, "10:6,5:4,0:1", seed=42)
    assert selected == again
    assert meta == meta2

    # quotas: 甲 6, 乙 4, 丙 1 -> 11 samples in original dataset order
    assert len(selected) == 11
    positions = [cases.index(c) for c in selected]
    assert positions == sorted(positions)
    assert meta["eligible_by_min_support"] == {"1": 3, "3": 2, "5": 1, "10": 0, "20": 0}
