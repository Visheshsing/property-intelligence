# Architecture

```mermaid
flowchart LR
    A[(data/external<br/>99acres CSVs)] --> B[ingest]
    B --> C[clean<br/>parse, validate, de-duplicate,<br/>split 70/15/15]
    C --> Q[quality report]
    C --> F[features]
    F --> T[train<br/>Optuna tuning,<br/>4 models, MLflow]
    T --> E[evaluate<br/>pick best by CV,<br/>conformal range,<br/>model card]
    E --> M[(best_model.joblib<br/>metrics.json)]
    M --> S[Streamlit app]
    M --> API[FastAPI service]
    C --> S
```

## Design decisions

- **One saved object.** Each model is a scikit-learn `Pipeline` (preprocessing + log-price target + regressor), so training,
  evaluation, the API and the app transform data the same way.
- **No leakage.** `price_cr` and `price_per_sqft` are never features. The user's budget never enters the model; it only
  filters and ranks listings.
- **Honest evaluation.** Hyper-parameters are tuned by cross-validation on the training split. The best model is chosen
  by that CV score, never by the test set. The test split is scored once.
- **Calibrated ranges.** A separate calibration split sizes the "likely range" (split conformal prediction on the
  log of actual / predicted), and the test split then checks that the range really covers ~80% of unseen listings.
- **Explanations.** SHAP values are grouped into plain-language factors ("Size of the property", "Location").
- **Near-duplicate removal** before splitting, so one listing cannot sit in both train and test.
- **Local and free.** MLflow logs to a local SQLite file; DVC runs without a remote; nothing is deployed.
