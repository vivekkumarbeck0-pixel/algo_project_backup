# Isolated crude-futures PPO paper trader

The PPO strategy keeps independent policy and position state and never places
broker orders. When `trading_crude.py` runs, it starts this futures-only paper
runner in a background thread by default; both use the shared Angel One
market-data feed.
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
The background runner logs a `PPO heartbeat` every 60 seconds, even when no
new ticks arrive. It shows the last futures price and its age, completed ATR
bars versus the required period, position, unrealized gross PnL in INR, daily
realized net PnL in INR, and the last raw policy intent before entry filters.
The price is marked unavailable until a tick arrives; an increasing age
indicates that the feed may be stale.

At startup the runner waits two seconds before requesting ATR history. An
Angel One `exceeding access rate` error is retried up to three total attempts,
with waits of three and six seconds. If history still cannot be loaded, live
warm-up and the existing periodic history retries continue.
The default v2 paper candidate retains its initial hard stop with trailing
disabled. Other v2 models can enable the learned trailing gap and hard
ratchet; both modes remain paper-only and place no broker orders.

The shared tick engine requires signed momentum of at least 0.05 ATR over
5 ticks and 0.1 ATR over 20 ticks in the policy's direction. These thresholds
apply symmetrically to LONG and SHORT and are used by both the paper runner
and tick trading environment. This relaxation changes entry behavior, not the
saved model's action probabilities; retrain and evaluate separately before
replacing a model, and compare trade counts and net results by direction.

The paper runner loads `models/ppo_futures_v2/futures_exit3_ema_notrail_seed123_v1.zip`
by default; `PPO_MODEL_PATH` can select another model, including the previous
`models/futures_ema_dec7_seed42.zip`. Legacy inference samples every 10
seconds; v2 uses its minimum/maximum move-sampling settings. Both enable the
EMA trend filter with zero minimum EMA separation in ATR units. The default v2
candidate exits after three consecutive opposite policy signals with momentum
supporting the opposite direction; legacy models retain two. LONG and SHORT positions are simulated
directly in the crude futures contract: entry, exit, stop, target, and PnL all
use futures prices. The paper calculation uses Rs 100 per futures point and a
fixed Rs 50 charge per completed legacy trade. V2 uses configured per-fill
slippage and a Rs 50 cost in the engine, without subtracting that cost twice.
It does not resolve option contracts,
read option quotes, or place broker orders. Daily trade and loss limits remain
active.

V2 updates the EMA filter from the first valid sampled price, including during
warm-up. Paper and replay still differ in sampling, feed-gap resets, episode
boundaries, raw-tick protective checks and daily limits; matching the filter
does not make their results identical.

The selected futures model and holdout report use sampled crude futures prices,
not option-premium paths. The replay is experimental and does not guarantee
profitability or validate live execution. Review the report's limitations and
validate costs, daily limits, and an untouched later period before considering
any deployment.
`CrudePPOEnv` is a separate discrete CE/PE replay experiment and is not the
environment used by the paper runner. Its trade-level training pipeline uses
saved observation normalization, which must accompany its own models.

The legacy recorder continues to use `PPO_Futures_Samples` with its original
timestamp/price/ATR/token/session columns. V2 writes to the separate
`PPO_Futures_Samples_v2` tab and records sampled OHLC, ATR, volume, OI,
OI-change, sample duration and gap/jump quality flags. V2 samples trigger after
the configured minimum interval on ATR movement, or at the maximum interval;
the fixed-time ATR bars remain independent. Both tabs retain their own schema
and cleanup. Set `ENABLE_PPO_FUTURES_RECORDING=0` to disable collection.
Failures are logged and batches are retried; the in-memory queue is not durable
across Render restarts, so buffered samples can be lost. Ambiguous failed
appends may be duplicated. A full queue is logged and additional samples are
not recorded. Monitor the logs and Google Sheets cell and API limits.

### Experimental futures-sample training

After collecting at least 10 usable trading days, run on a machine with the
PPO dependencies installed (not in the running Render web process):

```powershell
python train_futures_ppo.py --sheet
```

Alternatively export either worksheet as CSV and use `--csv <path>` instead
of `--sheet`. `--sheet` prefers v2 data once it has at least 10 usable trading
days and automatically falls back to the legacy tab while v2 data accumulates;
use `--schema-version legacy` or
`--schema-version v2` to force a sheet version. The v2 configuration is stored in
`ppo_futures_v2.json`; its default output is `models/ppo_futures_v2/`. Supply a
new `--model-path` to choose another candidate path; existing model/report
files are never overwritten. Training writes the versioned model, matching
past-only rolling-scaler state, observation metadata and holdout report beside
the checkpoint. The script splits by whole chronological trading
days within the latest 30 calendar days relative to the newest sample (oldest
80% training, newest 20% holdout); `--lookback-days` overrides that window.
Use `--config <path>` for an isolated v2 experiment configuration. The effective
settings are saved beside that checkpoint and the paper runner loads the
checkpoint-specific config; the shared `ppo_futures_v2.json` remains unchanged.
It rejects conflicting timestamps,
and splits at recording gaps, instrument changes, session restarts and
day boundaries. It skips samples without a usable ATR and short segments.
It saves a candidate ZIP and a holdout JSON report with action counts, trade
count, wins, net points/R by direction, and max drawdown in points.

The v2 futures training environment uses 0.8-1.8 ATR initial risk and a
1.1-1.3 risk/reward target. PPO observes ATR-relative 10-second/sample OHLC,
volume, OI and OI-change features, plus the active trailing gap and whether the
trail is armed. By default the trail arms after 0.75R, then ratchets only in the
protective direction; raw valid ticks continue to check open-position stops
even when inference is blocked. Setting `engine.trailing_enabled` to false
also disables policy-based stop tightening; the initial stop and target remain
active. Stale gaps reset feature warm-up and pause new
entries. Price jumps above the configured 3.5 ATR guard are logged, flagged and
excluded from training; they do not bypass open-position stop checks. Features
are normalized using only the preceding rolling window, and the saved scaler is
required by the v2 runner. Rewards use net R after configured costs and
per-fill slippage. Exact settings are in the versioned JSON and holdout report.

For a policy exit, `engine.reversal_confirmation_count` consecutive opposite
signals must each also pass the existing momentum thresholds in the opposite
direction. It defaults to 2, including for older configs without the field.
Set it in an isolated config for new experiments; checkpoint metadata and its
saved config bind the count to the model. The paper runner uses that saved
config and scales the pending-reversal observation by the same count. A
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

The old sample tab and old model checkpoints remain unchanged. The v2 runner
selects the schema from the model metadata and refuses to start if the matching
v2 scaler/observation contract is missing or incompatible. To select a different
candidate, point `PPO_MODEL_PATH` or `--model` at its versioned checkpoint.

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
during training; the v2 config provides the defaults unless a CLI override is
given. The report records the settings and exit reasons. Net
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

### Paired CE/PE shadow collection

The live Crude process continues to collect same-strike, same-expiry CE and PE
quotes for each normal strategy candidate, approximately every 15 seconds for
up to five minutes. Fresh paired samples are appended locally to
`data/crude_entry_opportunities.jsonl` as `paired_option_sample`; the active
runner does not append them to the `PPO_Training_Paired_Options` Google Sheet
tab. This does not affect `PPO_Paper_Trades` or `PPO_Futures_Samples`.

This is shadow-only collection: it does not place orders or change normal-bot
SL/target behavior. The local samples include the candidate's futures price and
entry features, and are grouped by `Signal ID` so CE and PE premium returns can
be derived later. The existing exit-management model is not automatically
retrained.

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
