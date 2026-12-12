# Model card: WS -> FT reject screen (m47: Bayesian logistic (Laplace))
**Model.** Bayesian logistic (Laplace), family linear / probabilistic (m47). Pipeline: `make_preprocessor` (log leakages, median impute + missing flags,
robust clip at 5 MAD, scale) -> physics features (vth_n^2, vth_p^2, leak x rcont, AND hinge) -> scale -> Laplace logistic,
prior sd 0.3 on the slopes, probit predictive. Reject a die when p >= 0.09584.
**Data.** Synthetic capstone data (dslearn/capstone.py, seed 46): 19 WS tests (no nuisance columns, no FT measurement).
Trained on lots L01, L02, L03, L04, L05, L06, L07, L08, L09, L10 (19020 dies), threshold chosen by cost on L11, L12, L13, evaluated once on L14, L15, L16.
**Intended use.** Ink-out decision at wafer sort for this product and test program, to cut FT escapes at cost 20 x escapes + overkill.
Not for: other products, other test-program revisions, a DPPM forecast from the probabilities alone.
**Performance (test lots, frozen threshold).** cost 449 (90 % lot bootstrap 297-628; no screen 960),
AUC 0.956, AP 0.473, capture 67%, DPPM 2885 (target 4000),
worst lot DPPM 3786, reject rate 2.8%. Validation cost 570.
**Limits.** 3 test lots only (wide intervals); probabilities over-predict on low-fail lots (expected 78 vs observed 48 fails);
cannot see wafer-pattern (blob) defects, which the tree/neighbour models partly capture; trained on one excursion lot (L06) only.
**Monitoring.** Per lot: score PSI and per-test PSI vs the validation lots; Mondrian conformal coverage (alpha 0.1) pooled over 5 lots;
measured DPPM and overkill from FT. Challenger in shadow mode: m50: xgboost + anomaly scores.
**Retraining trigger.** PSI > 0.25 on 2 consecutive lots, pooled fail coverage < 80 %, DPPM above target on 2 of 5 lots, or a process/test change.
