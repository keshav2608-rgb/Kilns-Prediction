"""Uncertainty-aware screening diagnostics & Experiment A sensitivity analysis (Module 9).

Maintains detection confidence, positional sensitivity, OSM completeness, and
rule applicability as separate transparent signals—never merging them into an
arbitrary probability of legal violation.
"""

from .screening import screen_detections


def evaluate_proximity_uncertainty(distance_m, threshold_m, sigma_m=15.0):
    """Classify a single metric distance relative to threshold ± sigma_m."""
    if distance_m is None:
        return {
            "status": "unknown_no_feature",
            "distance_m": None,
            "threshold_m": float(threshold_m),
            "sigma_m": float(sigma_m),
            "decision_sensitive_to_error": None,
        }
    d = float(distance_m)
    thresh = float(threshold_m)
    sig = abs(float(sigma_m))
    margin = d - thresh
    if abs(margin) <= sig:
        status = "boundary_ambiguous"
        sensitive = True
    elif margin < 0:
        status = "confirmed_within_threshold"
        sensitive = False
    else:
        status = "beyond_threshold_band"
        sensitive = False
    return {
        "status": status,
        "distance_m": round(d, 2),
        "threshold_m": thresh,
        "sigma_m": sig,
        "margin_m": round(margin, 2),
        "decision_sensitive_to_error": sensitive,
    }


def assess_kiln_reliability(screened_feature, sigma_m=15.0):
    """Build separated uncertainty & reliability dimensions for one screened feature."""
    props = screened_feature.get("properties", {})
    conf = float(props.get("confidence", 0.0))
    if conf >= 0.50:
        conf_tier = "high (>=0.50)"
    elif conf >= 0.35:
        conf_tier = "moderate (>=0.35, dev peak F1 band)"
    else:
        conf_tier = "low (<0.35)"

    hab = props.get("nearest_habitation_or_orchard") or {}
    kiln = props.get("nearest_detected_kiln") or {}
    hab_sens = evaluate_proximity_uncertainty(hab.get("distance_m"), 800.0, sigma_m=sigma_m)
    kiln_sens = evaluate_proximity_uncertainty(kiln.get("distance_m"), 1000.0, sigma_m=sigma_m)

    borderline = bool(
        hab_sens.get("decision_sensitive_to_error")
        or kiln_sens.get("decision_sensitive_to_error")
    )
    has_receptors = bool(props.get("receptor_data_present"))
    triggered = bool(props.get("triggered_rules"))

    review_reasons = []
    if triggered:
        review_reasons.append("regulatory_proximity_or_jurisdiction_trigger")
    if borderline:
        review_reasons.append(f"near_threshold_within_plus_minus_{sigma_m:.0f}m")
    if not has_receptors:
        review_reasons.append("missing_osm_receptors")
    if conf < 0.50:
        review_reasons.append("sub_0.50_detection_confidence")

    return {
        "detection_confidence": {
            "score": round(conf, 4),
            "tier": conf_tier,
            "note": "Model score is NOT probability of legal non-compliance.",
        },
        "positional_sensitivity": {
            "assumed_localisation_sigma_m": float(sigma_m),
            "habitation_800m": hab_sens,
            "inter_kiln_1000m": kiln_sens,
            "any_borderline_threshold": borderline,
        },
        "reference_data_completeness": {
            "receptor_data_present": has_receptors,
            "status": "osm_proxy_unverified" if has_receptors else "missing_receptors",
        },
        "rule_applicability": {
            "inside_delhi_nct_research_boundary": bool(props.get("inside_delhi_nct_research_boundary")),
            "legal_status": props.get("legal_applicability", "unverified; screening only"),
        },
        "requires_human_verification": bool(review_reasons),
        "human_review_reasons": review_reasons,
    }


def run_experiment_a_sensitivity(
    detections_geojson,
    receptor_scenarios,
    rules_config=None,
    boundary_geojson=None,
    sigma_m=15.0,
):
    """Experiment A: evaluate how missing/varying OSM layers & ±sigma_m localisation flip decisions."""
    if not receptor_scenarios:
        raise ValueError("At least one named receptor scenario is required")

    scenario_summaries = {}
    kiln_states_across_scenarios = {}

    for name, receptors in receptor_scenarios.items():
        screened = screen_detections(
            detections_geojson,
            receptors_geojson=receptors,
            rules_config=rules_config,
            boundary_geojson=boundary_geojson,
        )
        borderline_count = 0
        requires_human = 0
        flagged_ids = set()
        for feat in screened["features"]:
            kid = feat.get("id")
            rel = assess_kiln_reliability(feat, sigma_m=sigma_m)
            if rel["positional_sensitivity"]["any_borderline_threshold"]:
                borderline_count += 1
            if rel["requires_human_verification"]:
                requires_human += 1
            state = feat["properties"]["assessment_state"]
            kiln_states_across_scenarios.setdefault(kid, {})[name] = state
            if feat["properties"].get("triggered_rules"):
                flagged_ids.add(kid)

        scenario_summaries[name] = {
            "receptor_features": len((receptors or {}).get("features", [])),
            "total_detections": screened["metadata"]["total_detections"],
            "flagged_potential_violations": screened["metadata"]["flagged_potential_violations"],
            "borderline_within_sigma_m": borderline_count,
            "requires_human_verification": requires_human,
            "flagged_ids": sorted(flagged_ids),
        }

    flips = [
        {"kiln_id": kid, "states": states}
        for kid, states in sorted(kiln_states_across_scenarios.items())
        if len(set(states.values())) > 1
    ]
    return {
        "experiment": "Experiment A — Uncertainty-Aware Compliance Screening",
        "sigma_m": float(sigma_m),
        "scenarios": scenario_summaries,
        "outcome_flips_count": len(flips),
        "outcome_flips": flips,
    }
