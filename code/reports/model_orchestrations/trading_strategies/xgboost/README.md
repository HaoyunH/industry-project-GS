# XGBoost sell candidate

**Inputs → model → output:** the same expanded physical, price-history and planning feature families as Random Forest → two sequential boosted-tree regressions → hourly RT level and RT-minus-DA spread, USD/MWh.

Each fit uses 200 depth-3 trees, learning rate 0.035, minimum child weight 50, L2 penalty 20 and seed 17. Preprocessing fits only on training data. Train on 2023; select the $2/MWh buffer on 2024; keep both frozen for the already-researched 2025 replay. Exact columns, versions and hashes are in the parent handoff.

Activate when mean peak predicted RT-minus-DA < -$3/MWh. Offer limits are predicted RT + $3, floored at -$50. A filled sell earns DA−RT−cost; independently clearing hourly offers are not an ERA full-block futures fill.

At $1/MWh assumed cost under the common account: 58/81 traded days profitable (71.6%), approximately $4,374.96 net and $1,411.96 maximum drawdown. Higher activity/profit than Random Forest comes with larger observed losses; the recent median still earns more total historical dollars. These are exploratory historical results, not an independent out-of-sample investment claim.

Artifacts: `../xgboost_rt.joblib`, `../xgboost_spread.joblib`. Use `--model xgboost` in the parent inference command. No trade is transmitted.
