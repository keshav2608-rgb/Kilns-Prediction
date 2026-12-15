"""Rule loading and validation for Phase 7 siting compliance screening."""

import json
from pathlib import Path

REQUIRED_FLAG_PHRASE = "potential violation, needs field verification"
DEFAULT_RULES_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "rules" / "delhi_nct_rules.json"
)


def load_rules(path=DEFAULT_RULES_PATH):
    """Load and validate an official-rule configuration JSON."""
    rules_path = Path(path)
    config = json.loads(rules_path.read_text(encoding="utf-8"))
    if config.get("required_flag_phrase") != REQUIRED_FLAG_PHRASE:
        raise ValueError(
            f"Rule config must require exact flag phrase '{REQUIRED_FLAG_PHRASE}'"
        )
    if not config.get("rules"):
        raise ValueError("Rule config contains no rules")
    for rule in config["rules"]:
        if "rule_id" not in rule or "type" not in rule:
            raise ValueError(f"Malformed rule entry: {rule}")
        if not rule.get("source_url", "").startswith("https://") or not rule.get("checked_on"):
            raise ValueError(f"Rule lacks dated source provenance: {rule['rule_id']}")
        if rule["type"] in ("min_distance_to_receptor", "min_inter_kiln_distance"):
            if float(rule.get("threshold_m", 0)) <= 0:
                raise ValueError(f"Distance rule must have positive threshold_m: {rule['rule_id']}")
    return config
