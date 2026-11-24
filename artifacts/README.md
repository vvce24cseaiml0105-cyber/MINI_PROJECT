# Artifacts Directory (XAI-IDS)

This directory stores trained XGBoost models, feature scalers, explanation caches, and experiment run state metadata.

### Stored artifacts include:
- `xgboost_ids_model.json` / `.ubj` (Safe XGBoost native format)
- `preprocessing_pipeline.json` (Fitted bounds, imputers, and feature mapping)
- `experiment_metadata.json` (Run configuration, train/test split hashes, SHAP parameters)

### Security Notice:
Only safe serialization formats (JSON, UBJ, NumPy) are utilized. Untrusted arbitrary Python pickle binaries are explicitly avoided.
