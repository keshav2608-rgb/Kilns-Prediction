# Third-Party Licences, Attribution, and Research Notices

No single blanket open-source licence is applied across all source code, upstream
datasets, model weights, and geographic boundaries in this project.

## 1. Upstream Dataset — SentinelKilnDB

- **Source:** `SustainabilityLabIITGN/SentinelKilnDB` (pinned revision `48242579f58fbec5b40316f9eb03aac573676f2e`)
- **Hugging Face Dataset Card:** `CC BY-NC 4.0` ([Hugging Face](https://huggingface.co/datasets/SustainabilityLabIITGN/SentinelKilnDB))
- **Authors' Benchmark GitHub README:** `CC BY-NC-SA 4.0` ([GitHub](https://github.com/rishabh-mondal/SENTINELKILNDB_NeurIPS_2025))
- **Project Policy:** This licence discrepancy is documented and unresolved. The dataset is
  used strictly for **noncommercial research and portfolio demonstration**, with attribution
  retained and raw dataset bytes excluded from repository redistribution.

## 2. Model Framework & Pretrained Weights

- **Ultralytics (`ultralytics==8.3.228`) & `yolo11n-obb.pt`:** Dual-licensed under
  **AGPL-3.0** and commercial licences ([Ultralytics Licensing](https://www.ultralytics.com/license)).
  Pretrained OBB weights have DOTA provenance; inspect release terms before any redistribution.

## 3. Geographic Boundaries & Receptors

- **Administrative Boundaries (`geoBoundaries gbOpen / DataMeet India ADM1`, 2011):**
  `CC BY 2.5 India` (research partitioning only; not surveyed or legal jurisdictional boundaries).
- **OpenStreetMap Receptors (`Overpass API`):**
  `© OpenStreetMap contributors` under **ODbL** ([OSM Licence FAQ](https://osmfoundation.org/wiki/Licence/Licence_and_Legal_FAQ)).
- **Copernicus Sentinel-2 L2A Imagery (`AWS Earth Search STAC`):**
  Open access under Copernicus Sentinel data terms; scene IDs and acquisition timestamps are
  preserved in GeoJSON metadata.

## 4. Prior Work & Novelty Framing

Detection combined with proximity/density compliance screening and geographic generalisation
benchmarking already appear in prior work, including:
- *Scalable Methods for Brick Kiln Detection and Compliance Monitoring from Satellite Imagery: A Deployment Case Study in India* ([arXiv:2402.13796](https://arxiv.org/abs/2402.13796))
- `SentinelKilnDB` (NeurIPS 2025 benchmark)

This repository contributes reproducible dataset auditing, leakage-guarded spatial evaluation,
explicit georeferencing boundaries, and transparent siting-screening engineering.
