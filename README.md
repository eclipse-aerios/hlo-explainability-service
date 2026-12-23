# HLO Explainability Service

This Eclipse aeriOS service provides AI explainability for task-allocation models used by the High-Level Orchestrator (HLO). It loads a trained Maskable PPO policy and uses SHAP DeepSHAP values to explain a single allocation decision.

The service runs as an OpenFaaS-style Python function in `hlo-explainer-faas/hlo-explainer/handler.py`. It generates allocation probabilities and SHAP explanation data, and publishes a SHAP summary visualization to an embedded Grafana dashboard.

## Function behavior

- Loads the trained HLO allocation model and supporting data.
- Calculates unmasked and action-mask-filtered probabilities.
- Computes SHAP values for the supplied environment observation.
- Returns the explanation as JSON.
- Runs a self-test when invoked with an empty request.

The required model data under `hlo-explainer-faas/function/data/` are:

- `allocation_model_trained.zip`
- `ground_dataset.pkl`
- `feature_names.pkl`
- `target_names.pkl`

## Request format

```json
{
  "env_obs": [0.0, 0.1, 0.2],
  "action_mask": [1, 0, 1],
  "explainer_type": "deep"
}
```

`explainer_type` currently supports `deep`. The environment observation and action mask must match the dimensions expected by the loaded model.

## Runtime requirements

The function requires Python dependencies including PyTorch, NumPy, SHAP, stable-baselines3-contrib, dataclasses-json, dill, Matplotlib, and Requests. It also expects these Grafana environment variables:

- `GRAFANA_USER`
- `GRAFANA_PASS`

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for project contribution guidance. This project is licensed under the Apache License 2.0; see [LICENSE](LICENSE).
