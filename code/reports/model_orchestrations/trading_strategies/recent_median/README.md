# Recent same-hour median sell benchmark

**Inputs → rule → output:** eligible same-hour RT and DA prices shifted 2–28 exact UTC days → separate rolling medians → expected hourly RT and RT-minus-DA difference. This is not the full-history weekday/hour median. DST implications follow the exact UTC shifts.

The rule has no fitted tree weights. Its $0 buffer is selected on 2024 from the same buffer grid as learned models. Submit sell proposals when the mean predicted peak RT-minus-DA < -$1/MWh. Each offer limit is the recent RT median + $1, floored at -$50. Filled sells earn DA−RT−cost. Realized clearing prices determine fills only after submission.

In the common-account 2025 replay at $1/MWh cost it wins 147/227 traded days (64.8%), earns $5,467.37, has $2,230.78 maximum drawdown, and fills 2,089.47MWh. It earns more total historical profit than the selective Random Forest, but with more exposure and larger observed losses. It remains an essential benchmark; a higher machine-learning hit rate alone does not beat it.

Use `--model recent_median` in the parent inference command. Supply `market_rt_hour_27d_median` and `market_da_hour_27d_median` constructed only from eligible past observations. No model binary or live order connection is required.
