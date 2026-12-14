# Next-day ANN, RNN and LSTM

**Inputs → networks → outputs:** the same declared per-hour feature group as tabular challengers → small feed-forward or recurrent network → hourly RT and separately fitted RT−DA spread. Models use eligible history and future-known covariates; tomorrow's actual prices/physical outcomes are not permitted inputs.

| Family | Implemented structure in the long-history comparison |
|---|---|
| ANN | Feature vector → 64 ReLU units → 32 ReLU units → one output |
| RNN | Delivery-day feature sequence → recurrent hidden size 32 → hourly output |
| LSTM | Delivery-day feature sequence → LSTM hidden size 32 → hourly output |

The recurrent sequence is the future delivery day's 23/24/25 hourly covariate curve. Earlier prices appear as engineered historical features. **This is not an encoder of the preceding 14 or 28 days of prices.** It must not be confused with the RT15 LSTM, which consumes eight preceding issue-time snapshots.

The saved experiment uses 400 optimisation steps, seed 17, Adam learning rate 0.001 and weight decay 0.0001, batches of up to 32 days, squared target error and gradient clipping at 1. Input imputation/scaling and target mean/scale are fitted using the training subset; neural input values are clipped to [-10,10] after scaling. These are fixed-budget research configurations, not extensively tuned architecture winners.

**Assumptions and limits:** useful repeated patterns must exist in the supplied covariates/sequence. Large price outliers can dominate squared loss. A fixed one-seed/400-step comparison does not establish the best achievable neural performance or prove neural methods unsuitable. Historical test-period selection and input-vintage limitations still apply.

**Explainability:** saved feature schemas, ablations, residual diagnostics and neural SHAP/gradient estimates only for the particular saved weights/background. Sequence-step and correlated-feature attribution must be stated. Older SHAP plots are not explanations of later annual fits.

**Source:** `SequenceModel`/`fit_neural` in `src/powerforecast/trading_model_expansion.py`, `cached_neural` in `src/powerforecast/trading_walkforward.py`. Annual `.npz` weights and `.joblib` preprocessing metadata are generated locally and excluded from Git; [RT15 card](rt15.md) for the different short-horizon sequence experiment.
