export type VerificationDecision = "Human verified" | "Human rejected" | "Pending review";

export type AssessmentState =
  | "Potential proximity concern"
  | "Data insufficient for assessment"
  | "No proximity concern identified"
  | "Human verified"
  | "Human rejected";

export interface NearestFeature {
  receptor_id?: string;
  kiln_id?: string;
  category?: string;
  amenity?: string | null;
  name?: string;
  distance_m: number;
}

export interface TriggeredRule {
  rule_id: string;
  authority: string;
  flag: string;
  measured_distance_m?: number;
  threshold_m?: number;
  reason: string;
  caveat: string;
}

export interface UncertaintyBreakdown {
  detection_confidence: {
    score: number;
    tier: string;
    note: string;
  };
  positional_sensitivity: {
    assumed_localisation_sigma_m: number;
    habitation_800m: { status: string; distance_m: number | null; margin_m?: number; decision_sensitive_to_error: boolean | null };
    inter_kiln_1000m: { status: string; distance_m: number | null; margin_m?: number; decision_sensitive_to_error: boolean | null };
    any_borderline_threshold: boolean;
  };
  reference_data_completeness: {
    receptor_data_present: boolean;
    status: string;
  };
  rule_applicability: {
    inside_delhi_nct_research_boundary: boolean;
    legal_status: string;
  };
  requires_human_verification: boolean;
  human_review_reasons: string[];
}

export interface KilnProperties {
  kiln_id: string;
  class_name: string;
  confidence: number;
  centroid_lon?: number;
  centroid_lat?: number;
  district?: string;
  inside_delhi_nct_research_boundary?: boolean;
  jurisdiction_match?: string;
  jurisdiction_coverage?: string;
  compliance_status: string;
  assessment_state?: AssessmentState | string;
  human_review?: VerificationDecision;
  human_reviewer?: string;
  human_notes?: string;
  measurement_method?: string;
  receptor_data_present?: boolean;
  nearest_habitation_or_orchard?: NearestFeature | null;
  nearest_sensitive_location?: NearestFeature | null;
  nearest_residential_building?: NearestFeature | null;
  nearest_road?: NearestFeature | null;
  nearest_detected_kiln?: NearestFeature | null;
  triggered_rules: TriggeredRule[];
  uncertainty_breakdown?: UncertaintyBreakdown;
  georeference_source?: string;
  disclaimer?: string;
}

export interface KilnFeature {
  type: "Feature";
  id?: string;
  geometry: {
    type: "Polygon";
    coordinates: number[][][];
  };
  properties: KilnProperties;
}

export interface ScreenedCollection {
  type: "FeatureCollection";
  metadata: {
    crs?: string;
    metric_crs?: string;
    measurement_method?: string;
    total_detections: number;
    flagged_potential_violations: number;
    receptor_count?: number;
    is_synthetic_fixture?: boolean;
    fixture_notice?: string;
    validation_notice?: string;
    scene_id?: string;
    scene_datetime?: string;
    skipped_windows_cloud_or_nodata?: number;
  };
  features: KilnFeature[];
}

export interface ReceptorsCollection {
  type: "FeatureCollection";
  metadata?: Record<string, unknown>;
  features: Array<{
    type: "Feature";
    id?: string;
    geometry: { type: string; coordinates: unknown };
    properties: {
      category?: string;
      amenity?: string;
      name?: string;
    };
  }>;
}

export interface NearbyReceptorItem {
  receptor_id: string;
  category: string;
  amenity?: string | null;
  name: string;
  distance_m: number;
}

export interface RulesConfig {
  jurisdiction: string;
  metric_crs: string;
  required_flag_phrase: string;
  rules: Array<{
    rule_id: string;
    authority: string;
    summary: string;
    threshold_m?: number;
    caveat: string;
  }>;
  mandatory_disclaimers: string[];
}

export interface ReportPayload {
  total_detections: number;
  by_class: Record<string, number>;
  by_assessment_state: Record<string, number>;
  rules_jurisdiction?: string;
  mandatory_disclaimers?: string[];
  benchmark_summary?: {
    selected_model?: string;
    baseline_generalisation?: {
      pooled_val?: { raw_metrics?: Record<string, number> };
      regional_val?: Record<
        string,
        {
          images?: number;
          negative_images?: number;
          raw_metrics?: Record<string, number>;
          per_class?: Record<string, { boxes: number; AP50: number | null; AP50_95: number | null }>;
        }
      >;
    };
    final_test?: {
      tiles_evaluated?: number;
      raw_metrics?: Record<string, number>;
    } | null;
  };
  threshold_sweep?: {
    best_f1_confidence?: number;
    thresholds?: Record<string, { precision: number; recall: number; f1: number; negative_tile_unmatched_rate?: number }>;
  } | null;
  experiment_a_sensitivity?: {
    sigma_m?: number;
    outcome_flips_count?: number;
  } | null;
}

export interface ValPreviewPayload {
  samples: Array<{
    filename: string;
    tile_name: string;
    state_iso: string;
    gt_boxes: number;
    pred_boxes: number;
  }>;
  source?: string;
}
