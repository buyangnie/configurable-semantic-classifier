"""Du Ming's ticket-route domain decision, without routing or report generation."""

import json
import re
from functools import lru_cache
from importlib.resources import files

EXCLUDED_DOMAINS = ("集团/政企", "家庭宽带/固网", "缴费/账务/发票")
UNKNOWN = "未明确业务"


class _DomainRules:
    def __init__(self, taxonomy: dict):
        self.prefixes = sorted(taxonomy["no_prefix_domain"].items())
        self.strip_patterns = [re.compile(p) for p in taxonomy["fields"]["core_strip"]]
        self.domains = [(r["domain"], re.compile(r["pattern"])) for r in taxonomy["domain_rules"]]
        self.biz = re.compile(taxonomy["fields"]["title"]["biz"])
        self.fallback = taxonomy["biz_fallback"]
        self.overrides = taxonomy["scene_domain_force"]
        self.tiers = [
            [(r["scene"], re.compile(r["pattern"])) for r in tier["rules"]]
            for tier in taxonomy["tiers"]
        ]
        self.override_patterns = [
            rx for tier in self.tiers for scene, rx in tier if scene in self.overrides
        ]

    @staticmethod
    def _skip_tier3(core: str) -> bool:
        # ticket-route classify.py: get_tpl + label, using the bundled quality_flags.
        # This gate only prevents a T3 override. It never drops a row by itself.
        # In this version a short (<12) text is already covered by the <25
        # unmatched-scene threshold. T1 and T2 have already run at this point.
        if len(core) < 25:
            return True
        if "xx" in core and any(s in core for s in ("（业务名称）", "（按公告解释", "（扣费时间")):
            return True
        return "****" in core and len(re.sub(r"[^0-9A-Za-z一-龥]", "", core)) < 25

    def _scene_domain(self, core: str) -> str | None:
        # Only two scenes can change the domain. A candidate still has to win
        # against every earlier rule in the original T1 / T2 / T3 order.
        if not any(rx.search(core) for rx in self.override_patterns):
            return None
        for level, tier in enumerate(self.tiers, start=1):
            if level == 3 and self._skip_tier3(core):
                return None
            for scene, rx in tier:
                if rx.search(core):
                    return self.overrides.get(scene)
        return None

    def resolve(self, number: str, title: str, description: str) -> str:
        for prefix, domain in self.prefixes:
            if number.startswith(prefix):
                return domain

        core = description
        for pattern in self.strip_patterns:
            core = pattern.sub(" ", core)
        core = re.sub(r"\s+", " ", core).strip()
        domain = next((name for name, rx in self.domains if rx.search(core)), UNKNOWN)
        if domain == UNKNOWN:
            match = self.biz.search(title)
            domain = self.fallback.get(match.group(1) if match else "", UNKNOWN)
        return self._scene_domain(core) or domain


@lru_cache(maxsize=1)
def _rules() -> _DomainRules:
    snapshot = files(__package__).joinpath("taxonomy.json")
    return _DomainRules(json.loads(snapshot.read_text(encoding="utf-8")))


def resolve_domain(number: str, title: str, description: str) -> str:
    """Return the final business domain; inputs remain unchanged."""
    return _rules().resolve(number, title, description)
