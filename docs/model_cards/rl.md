# Reinforcement-learning trading selectors: DQN, A2C, PPO

**State → agent → action → settlement reward:** eligible price/grid/model state plus account variables → learned policy → hold or buy/sell with a chosen buffer → simulated DA/RT net PnL. This is a trading selector around a frozen LightGBM hourly price curve, not an independent RT-price forecaster.

## Saved historical design

- Test years: 2015–December 3, 2026; one continuous $10m account from 2015 with the original shared controls and max 1MW/hour. This start differs from the 2011-start supervised grid.
- Rolling training uses Y−4 through Y−2, validation Y−1, test Y; label boundaries are purged. Historical annual supervised forecasts used in training states were produced outside their respective supervised fitting periods.
- Algorithms: deep Q network, advantage actor-critic and proximal policy optimisation. Each has 8,192 training steps, seeds 17 and 43, network [64,64]; validation selects the seed and enables trading only after positive validation profit. This is a limited budget, not an extensive tuning exercise.
- Nine actions: hold; buy with buffer 0/5/20/40; sell with buffer 0/5/20/40. The buffer is not a direct free-form price or continuously learned position size.
- Hourly limits remain anchored to frozen LightGBM RT predictions. Buy limit is anchor − buffer − $1, clipped to [-$250,$50]; sell limit is anchor + buffer + $1 with a -$50 floor.
- Reward is scaled realised net PnL in the simulator. Market forecasts remain external inputs; an actor chooses action probabilities and a critic estimates future reward, not the physical electricity price.

**Assumptions/limits:** finite seed/budget uncertainty; correlated/shared supervised inputs; original archive/revision limitations; rare extreme rewards can dominate learning. Neither the state nor an algorithm name certifies profitable adaptation. The original action space does not independently manage a realistic desk's collateral or exploit historical executable futures quotes.

**Explainability:** show state values, action probabilities/Q values, frozen hourly anchors, resulting limits and settled reward. Policy explanations/SHAP in retained studies are specific to fitted agents and their chosen background. Do not relabel LightGBM forecast SHAP as an explanation of RL action selection.

**Source:** `src/powerforecast/trading_rl.py` and `trading_rl_history.py`. The run must generate yearly split/timing audits, agent weights, preprocessing, seed-validation records and the resolved protocol locally. These files, data and metrics are excluded from Git; a fresh clone does not contain pretrained agents.
