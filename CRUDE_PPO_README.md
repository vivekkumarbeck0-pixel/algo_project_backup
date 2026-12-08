# Isolated crude-options PPO experiment

The PPO strategy keeps independent policy and position state and never places
broker orders. When `trading_crude.py` runs, it starts this paper runner in a
background thread by default; both use the shared Angel One market-data feed.
Set `ENABLE_PPO_PAPER=0` to disable the PPO thread. Model files and reports are
written under `models/` by default.

Normal Crude and PPO maintain separate entry and exit decisions. Normal Crude
defaults to the legacy futures S&R target, with an ATR option target when no
S&R target is available; `CRUDE_TARGET_MODE=OPTION_RR` opts into the newer
option risk/reward target. PPO paper behavior is unchanged by that setting.

## PPO paper-runner logging

Completed PPO paper trades continue to be sent to the `PPO_Paper_Trades` Google
Sheet tab. Local event and summary files in `ppo_shadow_logs/` are disabled by
default; use `--local-logs` with `crude_ppo_paper_runner.py` when local
diagnostic files are needed. This does not remove any existing log files.
Each received tick also prints its futures price, model action and intent,
momentum gate result, ATR-normalized momentum and thresholds, ATR, current
position, daily trade count/PnL, and daily halt status. The `entry_block` field
identifies why a new entry was not eligible (`policy_hold`, `momentum_mismatch`,
`max_trades_per_day`, `daily_loss_limit`, `daily_loss_limit_inr`, or
`position_open`); `none` means the entry gates passed. When the model is not
evaluated (for example during ATR warm-up or outside market hours), the tick
instead prints the reason.
The host also logs when the PPO paper-runner background thread starts; a
`PPO tick` line confirms that the runner is receiving ticks.
In paper mode, the initial hard stop stays fixed and trailing/adaptive stop
tightening is disabled, giving an open trade room to reach its target. The
PPO can still extend a target or close on an opposite signal, and the original
hard stop can still exit first. This paper-runner setting does not change
training or historical simulation behavior.

The shared tick engine requires signed momentum of at least 0.05 ATR over
5 ticks and 0.1 ATR over 20 ticks in the policy's direction. These thresholds
apply symmetrically to LONG and SHORT and are used by both the paper runner
and tick trading environment. This relaxation changes entry behavior, not the
saved model's action probabilities; retrain and evaluate separately before
replacing a model, and compare trade counts and net results by direction.

The paper runner loads `models/futures_ema_dec7_seed42.zip` by default;
`PPO_MODEL_PATH` can select another model. The live runner samples inference
every 10 seconds, enables the EMA trend filter with a zero-ATR minimum EMA
separation, and exits a position only after two consecutive opposite policy
signals whose momentum supports the opposite direction. A LONG signal selects
a buy-only ATM CE and a SHORT signal
selects a buy-only ATM PE, using the nearest available expiry. Entries require
a fresh option quote; paper entry and exit prices and PnL are taken from the
option premium, with one configured lot and the fixed Rs 50 charge. PPO stop,
target, trailing, and opposite-signal exits are still triggered by the
underlying futures price and ATR; the sheet records those underlying levels
separately from the option premium fills. The option paper runner also halts
new entries at a Rs 5,000 net daily loss. If a fresh option quote is unavailable
at session flatten, the position is marked unpriced and excluded from PnL
statistics rather than inventing an exit fill. No broker order is placed.

The trainer (`train_crude_trading_ppo.py` or `tune_timesteps.py`) builds
episodes from recorded option-premium price paths, whereas the live runner
observes crude futures ticks. Those inputs are not interchangeable: a
profitable put premium path is not a short futures path, and the sampling
cadence and ATR can differ. This is a paper execution change, not a retrained
or validated option-specific policy. Balanced, timestamped futures training
data, an options-aware risk model, and chronological holdout evaluation are
needed before interpreting its results; paper profits do not guarantee future
profitability.
`CrudePPOEnv` is a separate discrete CE/PE replay experiment and is not the
environment used by the paper runner. Its trade-level training pipeline uses
saved observation normalization, which must accompany its own models.

The background paper runner samples received futures ticks at most once every
10 seconds and batches them to the separate `PPO_Futures_Samples` worksheet
in `Crude_Algo_Trade_Logs`. Each row includes the IST timestamp, futures
price, current bar ATR (blank before ATR is ready), instrument token and
runner-session ID. Only new observations are collected, not historical data.
On the first batch each day, rows older than the current day and previous 59
calendar days are deleted from this tab only. Cleanup does not run without
new batches. Set `ENABLE_PPO_FUTURES_RECORDING=0` to disable collection.
Failures are logged and batches are retried; the in-memory queue is not durable
across Render restarts, so buffered samples can be lost. Ambiguous failed
appends may be duplicated. A full queue is logged and additional samples are
not recorded. Monitor the logs and Google Sheets cell and API limits.

### Experimental futures-sample training

After collecting at least 10 usable trading days, run on a machine with the
PPO dependencies installed (not in the running Render web process):

```powershell
python train_futures_ppo.py --sheet --model-path .\models\futures_candidate_01
```

Alternatively export the `PPO_Futures_Samples` worksheet as CSV and use
`--csv <path>` instead of `--sheet`. The script requires a new output path and
never overwrites the active model. It splits by whole chronological trading
days (oldest 80% training, newest 20% holdout), rejects conflicting timestamps,
and splits at recording gaps, instrument changes, session restarts and
day boundaries. It skips samples without a usable ATR and short segments.
It saves a candidate ZIP and a holdout JSON report with action counts, trade
count, wins, net points/R by direction, and max drawdown in points. The
simulation uses each sample's ATR, a 0.5-point round-trip cost, and no
trailing stop. For a policy exit, two consecutive opposite signals must each
also pass the existing momentum thresholds in the opposite direction. A
non-confirming sample resets the count; stop-loss, take-profit and episode-end
exits remain active. The optional `--ema-trend-filter` additionally requires
price and 90/300-tick EMAs to align with a new entry, the 90-tick EMA to move
in the entry direction, and EMA separation to be at least `--ema-min-sep-atr`
times the current ATR (default 0.5; non-negative). EMAs start at the first
price and update causally within each episode (including the 360-sample
boundary); existing positions and reversal signals are unaffected. The flag is
off by default; both settings are recorded in the holdout report. The futures-only
observation includes the pending reversal count, so older futures models
must be retrained for this environment; this does not change the option paper
runner or its policy. At least 10 days is only an operational minimum, not proof
that a model is reliable. The default 80/20 split means 10 days yields only 8
training days and 2 holdout days. Treat the candidate as experimental and test
it on a separate, later 20-day period before considering live use; 30-45
training days provide more varied regimes.

The experimental futures policy maps stop-loss distance to 0.8-1.8 ATR and
target distance to 1.0-2.0 R. Its reward gives 0.01 R per flat tick, charges
0.05 R once when opening a position, and no longer penalizes idling by default.
The holdout report records these ranges and reward settings.

To compare this setup against the most recent candidate, keep the same seed,
timesteps, and chronological holdout split while using a fresh model path:

```powershell
python train_futures_ppo.py --sheet --model-path .\models\futures_candidate_rr2_01 --total-timesteps 300000 --seed 42 --idle-reward 0.01 --loss-multiplier 1.5 --premature-exit-penalty 0.2 --take-profit-bonus 0.5 --baseline-model-path .\models\futures_candidate_20261127.zip
```

An opt-in locked and asymmetrically shaped experiment can be run with:

```powershell
python train_futures_ppo.py --sheet --model-path .\models\futures_locked_experiment --lock-until-sl-tp --loss-multiplier 1.5 --premature-exit-penalty 0.25 --take-profit-bonus 0.5
```

The lock ignores direction signals while a position is open and disables
trailing stops; only stop-loss, take-profit or the episode boundary closes the
position. The policy can still extend its target. The multiplier applies to
negative net R, the fixed premature penalty applies to policy exits (therefore
not to locked trades), and the fixed bonus applies only to take-profit exits.
These settings are added to the flat/entry incentives above and apply only
during training; neutral defaults for these three flags preserve their prior
reward shaping. The report records the settings and exit reasons. Net
points/R and drawdown remain unshaped execution metrics.

This is an experimental replay, not an automatic model replacement. Episodes
reset after up to 360 samples, do not apply the runner's daily trade/loss
limits, and cannot see stops crossed between 10-second samples. Validate
realistic execution, costs, daily limits and an untouched later period before
considering use. Do not use the report as a profitability or live-trading
guarantee.

## Data contract and limits

Use one completed trade per row in a CSV or JSONL file. Rows need an option side
(`Option Side`, `Option Type`, or `side`, with CE/PE values) and realized PnL
(`PnL` or `pnl`). The state recognizes entry OHLC, ATR, volume, OI change, NYMEX
trend, and support/resistance levels or distances. Feature columns that are
absent are zero-filled with a warning; that can make a model less informative.

Only the recorded CE/PE side has an observed outcome. The existing
`CrudePPOEnv` does not invent the PnL for the opposite side. It remains a
trade-level entry/exit experiment and cannot test stop/target timing.
`crude_tick_env.py` is a separate risk-management environment: it can replay
rows with `Intratrade Option Prices`, adjusting ATR-based SL, TP, and SL-buffer
parameters on every recorded price sample. Missing price paths and missing or
invalid entry ATR are excluded with a warning. The saved price arrays are
ordered, de-duplicated option-price changes (up to 5,000 samples) without
per-sample timestamps; replay therefore tests observed price order, not
timestamped exchange ticks or exact intratick execution. Costs, spread,
slippage beyond the observed exit quote, and counterfactual changes to future
trade entries are not modeled. Explicit outcome labels map as
follows after 0.25 scaling: optimal profit `+2.5`, target `+2.25`, other
positive trade `+2`, panic exit `-0.5`, valid stop-loss `-2`, and invalid
stop-loss `-2.5`. When no recognized exit label exists, reward falls back to
realized PnL sign (`+2`, `-2`, or `0`). Skipping a trade or selecting an
unsupported counterfactual side receives `-0.05`; invalid re-entry receives
`-2.5`.
The original trade-level backtest PnL and win rate use realized PnL only for
trades where the agent selected the side actually recorded.

### Dynamic observed-path environment

The current `data/crude_closed_trades.csv` contains 647 trades. Of these,
411 have a non-empty `Intratrade Option Prices` path and positive `Entry ATR`;
all 411 paths begin at the recorded entry price and 410 end at the recorded
exit price. These rows are sufficient for ordered sample-path replay with the
new environment, but not exact timestamp-by-timestamp replay because
intermediate samples have no timestamps. The other 236 rows cannot be replayed
through dynamic stops and targets.

`CrudeTickEnv` treats each trade as a long option-premium position. Each
continuous action has three values in `[0, 1]`: desired SL ATR multiplier,
trailing-stop gap (0.5R to 1R), and SL buffer in ATR units. The initial 1R is
the entry-to-initial-stop distance. Reaching +1R activates the trailing stop;
it does not book a fixed take-profit. The stop follows the best observed price
by the policy-selected gap and can only tighten, allowing winners to run while
locking at least breakeven once 1R is reached. The simulator advances one
stored price sample per action and exits when the stop is hit or at the
recorded exit price. Price gaps between stored samples can still make
realized losses exceed the intended stop level.

Non-terminal samples receive zero reward; when the trade closes, the terminal
reward is realized PnL divided by initial risk. The episode reward is therefore
the simulated realized R multiple (before unmodeled costs and gap effects),
not a bonus for a temporary unrealized move. Previous tick-PPO models used a different
observation/action meaning and reward scale; retrain from scratch before using
the new trailing policy. The default model path is
`models/crude_tick_ppo_run_trailing_1r`, separate from the prior models.
Example:

```python
from stable_baselines3 import PPO

from crude_tick_env import CrudeTickEnv

env = CrudeTickEnv("data/crude_closed_trades.csv")
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100_000)
```

The simulation reports option-premium PnL points as well as R multiples; it
does not reuse the historical PnL as the simulated result. Run its focused tests with
`python -m pytest test_crude_tick_env.py`.

### Train on the first 80% and test on the newest 20%

To train the tick-risk policy on older valid price paths and evaluate it once on
the newest chronological 20%, run this from the `algo_project` directory:

```powershell
python train_and_evaluate_tick_ppo.py --data .\data\crude_closed_trades.csv --model-path .\models\crude_tick_ppo_run_trailing_1r --total-timesteps 100000
```

The command saves the model as
`models/crude_tick_ppo_run_trailing_1r.zip`, prints the holdout
trade count, win/loss count, simulated PnL in option premium points and R
multiples, and exit reasons, and writes per-trade results to
`models/crude_tick_ppo_run_trailing_1r_holdout_trades.csv` and the summary to
`models/crude_tick_ppo_run_trailing_1r_holdout_report.json`. The holdout comprises the newest
20% of valid trade paths sorted by entry timestamp. It is evaluated
deterministically once per trade path. Use `--mode evaluate` with the same data
and model path to evaluate the saved model again without retraining.

To automatically compare PnL/R reward settings, run the reward grid from the
`algo_project` directory:

```powershell
python grid_search_tick_rewards.py --sheet1 --model-path .\models\crude_tick_ppo_reward_grid_best --timesteps-per-trial 30000
```

The grid trains nine combinations. PnL points are normalized by median initial
risk in the training period, and the R reward is simulated PnL divided by each
trade's initial risk. It selects on a chronological validation period,
preferring positive option-point PnL, then higher total PnL, net R, R profit
factor, and win rate.
The newest 20% stays an untouched final holdout and is evaluated only after
selection. The chosen model, ranked trials, final report, and holdout trades
are saved under `models/`. All candidates replay the same already-executed
trades; this tunes exits, not whether to enter or skip a signal. The
read-only shadow observer loads `models/crude_tick_ppo_reward_grid_best.zip`
after that selected model has been trained.

Reported PnL is option premium points, not rupees; the report does not apply
lot quantity, brokerage, spread, or slippage. The holdout results are
historical simulation only and are not a guarantee of future performance or
authorization for live trading.

The repository's current paper-trade JSONL may not yet contain realized PnL and
entry OHLC/OI-change for completed trades. Export a complete closed-trade
dataset first; the loader will reject a dataset without realized PnL and CE/PE
labels rather than pretending open positions are outcomes.

### Collect entry/avoidance shadow data

The live Crude process writes eligible rule-generated entry candidates to
`data/crude_entry_opportunities.jsonl`, separate from the trade sheet and
without placing or changing orders. It records signal-time features, whether
the signal was taken or skipped (including outcome-filter vetoes and entry
attempts that did not open a position), and timestamped futures prices for
five minutes after the candidate. It adds side-adjusted futures returns at
1/3/5 minutes plus favorable/adverse excursions. Executed trades are linked
using `Entry Signal ID` in Sheet1 and a separate outcome event containing
actual option entry/exit, PnL points, PnL amount, and captured option-price path.

The skipped-signal outcome is explicitly a futures-direction proxy, not
counterfactual option PnL. This is useful to build an entry-filter dataset, but
it is not enough to claim a profitable learned entry policy. PPO tick rewards
still manage exits for already-open trades; entry avoidance needs a separate
trained model and a later unseen-period evaluation. Only candidates emitted by
the strategy setup are collected; rule failures before a signal is created are
not included.

### Collect paired CE/PE prices for PPO training

The live Crude process also writes paired option observations to the separate
`PPO_Training_Paired_Options` tab in `Crude_Algo_Trade_Logs`. Sheet1 and
`PPO_Paper_Trades` are not modified. For each normal strategy candidate, it
subscribes to the same-strike, same-expiry CE and PE and records both LTPs
approximately every 15 seconds for up to five minutes, together with the
candidate's futures price and entry features. A row is written only when both
option quotes are fresh (at most 20 seconds old). The local copy is also
appended to `data/crude_entry_opportunities.jsonl` as `paired_option_sample`.

This is shadow-only collection: it does not place orders or change normal-bot
SL/target behavior. Google Sheets credentials and write access are required;
the training tab is created when the first paired sample is logged. Rows are
grouped by `Signal ID`, allowing future CE and PE premium returns to be derived
from their observed price sequences. Gather sufficient new samples and evaluate
on a later unseen period before training or using an independent PPO CE/PE
selector; the existing exit-management model is not automatically retrained.
The application logs when both contract subscriptions are active and when a
sample is written to the sheet. Failed subscriptions, queue drops, and failed
sheet writes are logged explicitly; existing training-sheet headers are extended
with newly required columns before appending.

## Install the isolated dependencies

From the `algo_project` directory:

```powershell
python -m pip install -r requirements-crude-ppo.txt
```

The root `Procfile` currently starts `algo_project/main.py`, the combined
Crude, NIFTY, and PPO orchestrator. To run only Crude on Render, set the service
start command to `python algo_project/trading_crude.py`; that starts the normal
Crude trader and its PPO paper runner, without starting NIFTY. Confirm the
Render service's configured start command because it can override the Procfile.

## Train and evaluate

The newest 20% of records, ordered by timestamp (or input order if no timestamp
exists), is held out from PPO training and evaluated once after training:

```powershell
python train_and_evaluate_ppo.py --data .\data\crude_closed_trades.csv
```

To fetch all populated rows from `Crude_Algo_Trade_Logs` Sheet 1 directly
(without first exporting a CSV), run:

```powershell
python train_and_evaluate_ppo.py --sheet1 --model-path .\models\crude_ppo_sheet1_150k --total-timesteps 150000
```

Tick-risk PPO can also read Sheet 1 directly. It filters to Crude rows and uses
only rows with a valid intratrade option-price path and Entry ATR; no CSV export
is needed:

```powershell
python train_and_evaluate_tick_ppo.py --sheet1 --model-path .\models\crude_tick_ppo_run_trailing_1r --total-timesteps 100000
```

The newest 20% of valid paths remains a holdout for evaluation, not training.
Rows without the logged `Intratrade Option Prices` path or a positive `Entry
ATR` are excluded. The sheet is read-only.

This uses the same `service_account.json` / `SERVICE_ACCOUNT_JSON` credentials
as the existing Google Sheets logger. The service-account email must have
permission to read the spreadsheet. The report identifies the source and
includes only rows whose `Symbol` contains `CRUDE`; valid rows must include
`Action`, `PnL`, and `Entry Timestamp`. The sheet is read-only: training does
not write model results or changes back to Google Sheets.
The example uses a separate model path so it does not overwrite an existing PPO
model.

### Search reward parameters

Run the Sheet1 reward grid search with:

```powershell
python grid_search_rewards.py
```

The script trains 27 PPO configurations for 30,000 steps each, using the same
chronological 80/20 split and holdout evaluation as the training pipeline. It
prints configurations ranked by holdout total PnL, along with win rate,
executed trades, and profit factor. The highest-PnL configuration is marked
with `*`. Intermediate normalization files are temporary; the script does not
save or overwrite trained models.

For JSONL:

```powershell
python train_and_evaluate_ppo.py --data .\logs\crude_closed_trades.jsonl
```

Train/evaluate output can be changed without touching live-bot files:

```powershell
python train_and_evaluate_ppo.py --data .\data\crude_closed_trades.csv --model-path .\models\crude_ppo_trial --total-timesteps 50000
```

Re-evaluate the saved model on the same newest 20% split:

```powershell
python train_and_evaluate_ppo.py --data .\data\crude_closed_trades.csv --model-path .\models\crude_ppo_trial --mode evaluate
```

The script saves a PPO ZIP, observation-normalization statistics, and a
`*_holdout_report.json` containing realized PnL, win rate, profit factor, and
drawdown. A positive historical holdout result is not a guarantee of future
profitability and should not be treated as authorization for live trading.

## Focused tests

```powershell
python -m pytest test_crude_ppo_env.py
```
