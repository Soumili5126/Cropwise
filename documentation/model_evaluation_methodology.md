# Cropwise Model Evaluation Methodology

## Production model evaluation

The production evaluation workflow is implemented under `ml_engine/evaluation/`. It uses chronological partitions, keeps the final test period separate from model selection, and applies a horizon embargo so training targets do not cross into the next partition. Target construction uses exact calendar-day matches within each commodity, exact market, and exact variety. Missing target dates are omitted; prices are not forward-filled or replaced with zero.

Candidate strategies are compared with simple baselines on aligned observations. The saved evaluation reports record the data period, split and metrics used by each crop/horizon experiment. Registry selections remain provisional, and an evaluation report alone does not promote a model. The prediction service also enforces the registry's exact market/variety contract at request time.

## District research experiments

The Nadia, Hooghly, and Nadia–Hooghly research artifacts are independent of production evaluation. Their reports specify their own selection rules and evaluation schedules. The comparative Nadia–Hooghly benchmark uses common exact-series screens and shared chronological windows to make the districts comparable. Hooghly's Phase 4.10 rolling-origin experiment separately evaluates its specified three series. These experiments do not overwrite the production reports and do not feed model training or the production registry.

For each research origin, only conflict-free observations available before the origin can contribute to training. Exact calendar-day targets are required at the requested one-day or seven-day horizon. An embargo equal to the forecast horizon separates training targets from evaluation. Persistence and training-median forecasts are scored on identical target dates. Reports include MAE, RMSE, MAPE, sample counts, and per-series/window results where the source experiment provides them. MAPE can be difficult to interpret near zero; aggregate scores can hide differences between series, so pooled and equal-weighted summaries are kept distinct when available.

## Interpreting results

Historical visualization eligibility and forecasting research eligibility are data screens, not evidence that a model forecasts well. A completed out-of-sample experiment is evidence for the evaluated dates and series only. Small samples, stale inputs, irregular reporting, and a lack of prospective replication limit generalization. Research metrics do not mean a series is available to the production API or ready for production use.

## Source documents

- [Prediction engine](prediction_engine.md)
- [Production readiness and technical cleanup](production_readiness.md)
- [Nadia–Hooghly benchmark](../research/west_bengal/multi_district_benchmark/research_documentation.md)
- [Hooghly rolling-origin experiment](../research/west_bengal/pilots/hooghly_onion/experiments/rolling_origin/research_documentation.md)
- [Onion one-day compatibility investigation](onion_1day_compatibility_investigation.md)
