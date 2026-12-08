# Dev TODO

## Research directions (highest priority first; one branch each, merged into `post-fyp` when done)

1. [ ] **Why possibilistic allocations are more stable / what lowers turnover
   vs BMA** (branch `research/sharing-prior`). Jorion and Kan-Zhou also give
   up a little Sharpe for much lower turnover; possibilistic does the same,
   with an even larger turnover reduction. Earlier inspection: the covariance
   estimate is remarkably accurate, so Markowitz doesn't swing; visually the
   means and covariance determinants look much more stable than BMA's.
   Identify exactly which step of the algebra drives this. Hypothesis: the
   perfect sharing prior in BMA forces the models to redistribute probability
   mass at every step (sum constraint); the uninformed possibilistic prior has
   no such constraint. Experiment: sweep BMA's sharing-prior parameter and plot
   Sharpe and turnover against it, with possibilistic as a reference point;
   then the other priors Anderson & Cheng use. Item 5 may help.
2. [ ] **Why possibilistic does worse on simulated than on real data**
   (branch `research/sim-overconfidence`). Is there a DGP, or a metric, where
   it does better? If so, what drives it? Mean Mahalanobis d²/n = 2.50 on every
   simulated DGP (calibrated = 1; historical / Jorion / Kan-Zhou ≈ 1.0, BMA
   1.40), but ≈ 1.0 on real data; same in the FYP results (2.51 / 2.51 / 2.02
   masked / exp / power), so not from the refactor. The pool is always exactly
   the 100 newest models on simulated data (ν from 2 to 101, `nu_mean` = 51.5
   at every step); on real data it sometimes keeps older models (`nu_mean` up
   to 365) but also falls back to the newest 100. Unverified guess: older
   models' possibilities collapse relative to the newborns (or underflow to
   ties) and pruning keeps the newest; simulated returns are ~3× more volatile
   (daily sd ≈ 0.03 vs 0.01). May also drive possibilistic's lower turnover and
   smoother means in general.
3. [ ] **Model drift: Sharpe decay** (branch `research/model-drift`, notebook
   `research/model_drift/model_drift.ipynb`). Start-date test (notebook §7,
   2026-12-04): the decline follows the calendar (from about 2000), not time
   since the run starts; on the same dates the Sharpe is the same whatever the
   start date, so plain alpha decay rather than a period-invariant problem
   with the model. Open: what changed around 2000.
   Earlier step: rolling Sharpe (and other rolling metrics) across the 20
   real and 6 simulated datasets. Sharpe showed strong decay earlier:
   bad predictives or alpha decay? Per dataset folder there are
   `rolling_sharpe.csv`, `log_likelihood.csv` and `mahalanobis.csv`; a rolling
   log-likelihood / Mahalanobis next to the rolling Sharpe separates the two.
   Cross-dataset plot (`analysis.ipynb`, real data): rolling Sharpe (252 d)
   decays from ≈ 6–9 to ≈ 0–2 by day ~6,000 for both BMA and possibilistic,
   while 21-day rolling log-likelihood / Mahalanobis stay flat apart from
   crisis spikes (1987, 2000–01, 2008, 2020) → points to alpha decay rather
   than worse density forecasts. Caveat: log-likelihood / Mahalanobis are
   dominated by Σ, so the mean forecasts aren't checked by them. On real data
   all datasets start in 1980, so period count and calendar time coincide.
   Hypothesis (A&C §8.1, from the §8 reading): A&C pick τ and the prior rule π
   each day by full-history in-sample CEQ (sample mean − θ/2 × sample variance
   of each candidate's realised returns since the start, all returns weighted
   equally). With the alpha decay above, that ranking is set mostly by the
   early high-Sharpe years (one year ≈ 1% of ~20,000 daily returns), so
   A&C-style selection would stay locked on settings that suited the early
   environment. Tested with our forecasters as candidates (notebook §1–6): it
   locks in, but costs nothing; rerun with robust BA's τ grid (item 4).
4. [ ] **Anderson & Cheng eqs. 15–21: robust Bayesian averaging under
   possibility** (branch `research/ac-integral`; core of a future paper). A&C's
   main results: understand the integrals and the method; work out what
   carrying them over to possibility theory needs, whether it is logically and
   mathematically justified, and if so how it performs (under probability and
   under possibility).
   Theory, hypotheses and tests go in the branch's notebook (A&C eqs. 15–21
   checked, possibilistic version via Hieu et al. 2025 eq. (1): drafted).
   Implementation (probabilistic side): `robust.py` = A&C eqs. (18), (20),
   (21) as a portfolio rule; BMA with its model mixture (§5.2), the other
   forecasters as one normal (§6.8). Off by default (`RunSettings(tau=…)`,
   `--tau`); `--rules` picks the portfolio rules, so only the strategies
   asked for are computed.
   To ponder before any code: does robustness carry over to possibilistic?
   The single-normal rule on possibilistic's pooled forecast would treat a
   possibility-weighted pool as a probability distribution; the sup form
   (notebook §3) is the candidate. Robust possibilistic left out until then.
5. [ ] **Jorion Bayes-Stein and Kan-Zhou in depth** (idea, no branch or
   hypothesis yet; core of a future paper with item 4). Understand both
   procedures and the prof's remark that shrinkage methods are more applicable
   in the possibility setting than in the probability setting: why? Find more
   literature. Goal: see how they could augment the possibilistic strategy.
6. [ ] **Cost-aware portfolio rules** (idea, no branch yet). Now every forecast
   goes to Markowitz, which ignores costs; costs are only charged afterwards
   (`transaction_costs.ipynb`). DeMiguel, Martín-Utrera & Nogales (2015, JFQA,
   "Parameter uncertainty in multiperiod portfolio optimization with transaction
   costs"): with costs, trade only partway to the target; partial trading acts
   as shrinkage against estimation error. Question: does possibilistic's net-of-
   cost lead over BMA survive when both use a cost-aware rule (e.g. partial
   rebalancing towards the Markowitz target)? If BMA closes the gap, the lead is
   the trading rule's, not possibility theory's. A new rule in PORTFOLIO_RULES.

## Notes for the paper

- **Data refresh (2026-11-20): headline results hold.** Kenneth French files
  re-downloaded (CRSP vintage 202609, to 2026-09-30, 11,782 days; was 202601,
  to 2026-01-30, 11,615 days; old files in `../datasets/french_202601/`). French
  rebuilds the whole history each vintage, so past values moved too (mostly
  rounding-sized; largest single change 17.9 pp, ST reversal VW), i.e. this
  tests 8 more months + a revised history. Possibilistic vs BMA, means over
  the 20 real datasets, `results_2026-11-19` → `results_2026-11-20`: turnover
  −50.7% → −50.3% (unconstrained), −69.3% → −68.8% (long-only); Sharpe cost
  7.2% → 7.0% / 2.1% → 2.5%; avg log-likelihood 39.38 vs 37.21 → 39.28 vs
  37.14, possibilistic better on 20/20 in both. Notebooks now read
  `results_2026-11-20`. The BE/ME and ME files are trimmed to their 10 decile
  columns (French's names "Dec 2", not Excel's "Dec-02" as before).
- **Merging ablation (2026-11-19) → merging off by default.** Possibilistic
  with merging at 0.15 (FYP, `results_merge0.15`) vs off (`results_2026-11-19`)
  on all 26 datasets (`merge_ablation.ipynb`; Newey-West, 22 lags, Sharpe:
  `sharpe_difference_test`, daily log-likelihood and turnover:
  `mean_difference_test`, Diebold-Mariano). Real data (20): log-likelihood
  better without merging on 20/20, significant on **19/20**; Sharpe
  significant 6/20 (unconstrained) and 2/20 (long-only), all in favour of off,
  none in favour of merging; turnover slightly lower with merging (significant
  7/20, mean −1.3 on ~80, ~1.5%). Simulated (6): no measurable difference.
  Calibration (mean d²/n) ≈ 1.0 for both on real data. A first look on 16
  datasets also had 0.224 (BC 95%) worse than 0.15 on log-likelihood 16/16.
  Likely cause: a merged model adds both models' κ and ν although merge
  candidates (similar ν) have seen mostly the same days, so it is
  over-confident. Merging was ~90% of possibilistic's run time (3 min → ~20 s
  per dataset). The 0.15 threshold has no recorded source. Kept as an option:
  `--merge-threshold H` / `RunSettings(merge_threshold=H)`. Datasets overlap
  (EW / VW of the same portfolios) and each is one sample path, so read it as
  a consistent pattern, not 20 independent results. Optional extra: 0.10 and
  0.224 runs (`--algorithms possibilistic --merge-threshold H`), picked up by
  the notebook automatically.
  **2026-11-25: merging abandoned as a method.** The FYP merge double-counts
  evidence (the older model has seen all the younger one's days). Max
  evidence + blend (κ′, ν′ = max; κ-weighted mean; ν-weighted covariance plus
  the spread of the means) removes that, but the merged model still depends
  on the day of the merge; only "keep the older" doesn't, and that is just
  pruning by similarity. `_merge_two_models` now uses max + blend; still off
  by default, runs not redone. Reasons + toy example: conclusion cell of
  `merge_ablation.ipynb`.

- **Kan-Zhou:** the incomplete-beta parameters follow Kan & Zhou's own paper
  (eq. 66): B((N−1)/2, (T−N+1)/2) and exponent −(T−2)/2. Anderson & Cheng print
  the second beta parameter as (w+1)/2, a typo (only (w−n+1)/2 gives the
  exponent a+b−1 = (w−2)/2). The forecast is (μ\*, Σ̂/h) (A&C fn. 17, K&Z eq. 75),
  so its log-likelihood / Mahalanobis scores use Σ\* = Σ̂/h (≈ 10% wider than Σ̂
  for w = 252, n = 11): state this in the paper.
- **Bayesian averaging prunes before aggregating** (the thesis' Algorithm 1
  aggregates first; possibilistic follows its Algorithm 2: aggregate, then
  prune). Measured on the full 10 Industry VW run: daily Sharpe 0.069206 (code)
  vs 0.069207 (thesis order), max weight difference 1.7e-3 on weights of
  typical size 25. The Bayesian pool holds ~20 models on average (max 41), so
  the cap of 2000 never binds; the 1e-6 threshold does all the pruning.
- **`keep_newest` pruning** (fixed 2026-11-17: the newborn replaces the
  lowest-ranked kept model, not the youngest): no effect on real data — on the
  full 10 Industry VW run, with the possibilistic pool at its cap of 100 almost
  every step, old and new rule give identical forecasts.
- **Report §4.4.2 notation (eqs. 4.19–4.27):** the shorthand sets μ₀ = μ_{m,t−1}
  but leaves κ, ∆, ν unsubscripted for the t−1 values, while unsubscripted μ, Σ
  are the true parameters. Use subscript 0 throughout (κ₀, ∆₀, ν₀) and 1 for the
  updated values (∆₁ = ∆_{m,t}, ν₁ = ν_{m,t}), as in the A&C eq. (8) note.

## Open

- [ ] **Long-only θ is 100× off A&C's scale.** Our returns are decimals, A&C's percent:
  θ = 1 here = θ = 0.01 for A&C, so our long-only investor is ~100× less risk-averse.
  Unconstrained results don't depend on it (only τ/θ matters). Matching A&C long-only:
  θ = 100, τ = 400. Affects every long-only result so far (robust or not); rerun after
  the email to the prof.
- [ ] **`research/transaction_costs/transaction_costs.ipynb` reads as a display of charts.**
  Too long, little analysis: no leads or interpretation between the figures. Each section
  should open with its question and end with what it shows; §7 should carry the argument;
  cut what feeds no finding (e.g. unconstrained CEQ, dominated by leverage). §6 (robust
  rules + costs) is empty: it needs `results_robust_tau4`, made only on `research/ac-integral`.
- [ ] **Costs: measure trades from drifted weights** (DeMiguel, Garlappi & Uppal 2009).
  Now the trade at t is |w_t − w_{t−1}| from yesterday's *target* weights
  (`portfolio_evaluation_functions.daily_turnover`). DGU trade from the drifted weights
  w⁺ = w_{t−1} ⊙ (1 + R_t) / (1 + w_{t−1}ᵀR_t) (total returns, incl. RF). Small for daily
  rebalancing. Long-only first: unconstrained at 50–300× leverage, 1 + wᵀR can reach or cross 0.
  Change `daily_turnover` itself so `average_turnover` and the costs stay consistent; changes
  scalars.csv turnover → regenerate the snapshot reference.
- [ ] **Simulated datasets: settings for the extension** (to be regenerated with
  new settings; changing them means changing tests). Includes A&C's design:
  41 datasets per DGP, results averaged (less noisy than our one path per DGP).
  Low priority: current results are already indicative.
  - A&C (2016) Appendix A, DGP 1 (iid) and DGP 2 (regime) are matched exactly by `simulate_iid` / `simulate_regime_shifts` (RF, factor, B, Σ, p_switch = 0.5, ρ = 0.95, σ_μ = 0.001, σ_g). Differences in the experiment: A&C use **41 datasets per DGP** (Monte Carlo) of **12,000 days**; we use 1 dataset (seed 42) of 10,000 days → one sample path mixes real differences with luck; use several seeds for the paper.
  - A&C's "regime" DGP is effectively a persistent AR(1) mean with jumpy innovations (persistence 0.975/day, half-life ≈ 27 days, moving mean ≈ 10% of factor variance), not discrete Markov regimes — same family as our OU `mean_reverting` DGP.
  - Our OU `mean_reverting` (half-life ≈ 13.5 days, moving mean ≈ 40% of factor variance) and `stochastic_volatility` (vol half-life ≈ 14 days) are far more extreme than the literature (predictive R² ~1–2% monthly, half-lives of months–years; daily vol persistence ≈ 0.98–0.99). Either present them as stress tests or recalibrate towards literature values.
  - `cov_break` average vol ≈ 19% and `stochastic_volatility` average vol ≈ 17.7% (σ̄² is the median of v, not the mean) are not matched to the iid 16%, unlike regime / mean-reverting. Decide whether DGPs should share the unconditional variance.
  - The comment above `_simulate_factor_regime_mean` ("this is weird - better use the ou reversion process") was a wish for an OU mean; it is kept as is (the OU version exists as `simulate_mean_reverting_factor`; the regime helper is A&C's DGP 2 as published).
- [ ] **CRSP daily data**, to match A&C. Later: there is already a lot of
  data to digest. `../datasets/crsp/` (downloaded March 2026) is out of date:
  re-download when starting.
- [~] **Necessity on GPU** (`device="cuda"`): untested (PyTorch not installed);
  GPU scoring is no longer planned.

Minor tidying (no effect on results; fix when next in those files):
- [ ] One list of French files: `config.FRENCH_PORTFOLIO_FILES` and `table1_summary_stats.PORTFOLIO_CONFIGS` (+ its own `START`/`END`, duplicating `config.START_DATE`/`END_DATE`) can drift apart.
- [ ] Demo mains in algorithm modules (`bayesian_averaging.main`, `possibilistic_bayesian.demo_run_core`) are the only reason they import data loading; `--algorithms` does the same.
- [ ] `faster_necessity.py`: GPU path (~400 lines) into its own file; masked / power / exp formulas next to `possibilistic_bayesian._scheme_weights`.
- [ ] `pipeline_wrapper.py` (~920 lines): run record (`config.json`, `run.log`, resume) into its own module; one driver for the real and simulated loops.
- [ ] Rolling-window slice `iloc[t-w+1 : t+1]` written 5 times (historical, rolling, Jorion, Kan-Zhou, min-var): one helper.
- [ ] Simulated CSVs read in two places with different column rules (pipeline: `Asset*`; Table 1: all but `Date`): one `simulated_datasets.load_sim`.
- [~] Daily turnover series: `daily_turnover(weights)` exists since 2026-12-08 (`average_turnover` is its mean), but `merge_ablation.ipynb` still re-derives the daily series by hand for the DM test. Left: add it to `evaluation_pipeline.SERIES_METRICS` so `turnover.csv` is written like `log_likelihood.csv`, and load it in the notebook with `load_series`. Existing run folders need `evaluation_pipeline` re-run.
- [ ] One result type for the difference tests: `SharpeTestResult` and `MeanDifferenceTestResult` name the same fields differently (`sharpe_strategy`/`mean_a`, `outperforms`/`a_higher`, …), so `merge_ablation.ipynb` remaps each by hand. One `DifferenceTestResult` (value_a, value_b, difference, t, p, a_higher, b_higher, n_obs), shared t → p / flags helper, update `compare_to_benchmark` + the notebook; add tests for both (none exist), and `_newey_west_cov` against statsmodels `S_hac_simple(m_centred)/T` (statsmodels as a dev dependency only; matched to 4e-16 on 2026-11-25). On `post-fyp`, after the task list and research.
