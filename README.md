# ABS challenge judgment

**In short:** I rebuilt every challenge from MLB's first season of the Automated Ball-Strike (ABS) challenge system (10,557 in the regular season, matching Baseball Savant) from public game feeds. Then I asked two questions. When is a challenge token worth spending? Can a hitter's eye for the zone be measured from the pitches he takes and challenges? The short answers: wrong strikes that hitters let go add up to about 40 runs per team-season, a ceiling no one could reach, and the high strike is the one they skip most. A token is worth less than Savant's flat 0.20 runs for a hitter with league-average eyes, so it should be spent more freely; in simulation, pricing it by inning gains 17 runs per team-season over Savant's rule, most of it from the cheaper price alone. In the postseason hitters won more of their challenges, probably by being more selective. Willingness to challenge is a stable per-hitter trait, but accuracy is not yet measurable for one hitter in one season, and the work says so.

- **Club brief** (one page for coaches and front offices): [report/club_brief_2026_standalone.html](https://samuelosullivan6-rgb.github.io/ABS-Usage/report/club_brief_2026_standalone.html)
- **Regular season vs. postseason:** [below](#postseason-hitters-won-more-of-their-challenges)
- **The ACC and the 2027 college rule:** [docs/acc_2026.md](docs/acc_2026.md)
- **DRAFT challenge guide**, how sure to be by situation: [docs/draft_challenge_guide.md](docs/draft_challenge_guide.md)
- **Full results, method and modeling choices:** links in the next paragraph

![Token value by half-inning](docs/figures/token_value.png)

Public data from the 2026 MLB Automated Ball-Strike challenge system, used two ways: to price a challenge token by game state, and to measure a hitter's eyes from his challenge decisions on takes, where no swing is involved. Full tables: [docs/results_2026.md](docs/results_2026.md). Method: [docs/research_design.md](docs/research_design.md). Modeling choices: [docs/decisions.md](docs/decisions.md). The review that corrected the first version: [docs/review_2026-10-23.md](docs/review_2026-10-23.md).

## Data

Every ABS challenge is public at the pitch level in the MLB StatsAPI live feed (`reviewDetails`, review type `MJ`), with initiator and outcome. The 2026 regular season gives 10,557 challenges in 2,429 games, matching Savant's total, and per-team counts reconcile with the in-game token ledger in all but one game. The feed's zone bounds are the fixed ABS zone (53.5% and 27% of measured height). The mid-plate geometry reproduces Savant's to five decimals and agrees with the ABS ruling on 99.99% of challenged pitches. Statcast results and bat tracking are joined on every pitch.

## What a club can act on now

Counted from the feeds with every pitch's true location, no model (`first_actions` in `scripts/11_club_brief.py`):

- Hitters challenged 19% of the 11,988 true balls called strikes while holding a token, leaving about 40 runs per team-season if every miss were caught. Catchers challenged 32% of true strikes called balls, leaving 32. Nobody can see every miss. For scale, the simulated rule below earns 7.9 ± 0.8 runs more than teams did, hitters and catchers combined; it plays with simulated league-average eyes, so that is not a like-for-like comparison.
- The high strike is the one to challenge. Umpires call strikes on 49% of takes in the first inch above the box against 40% off the side and below, and hitters challenge only 15% of high misses against 26% of low ones.
- Strike three on a true ball went unchallenged 0.14 times per team-game, worth 7.0 runs per team-season.
- Of the 2,438 losing batter challenges, the median was 1.2 inches inside the zone and 36% were low pitches. Hitters over-challenge low and under-challenge high.

## The judgment model

Every umpire-called strike a hitter takes with a token in hand is a decision with a known true location. A logit of challenge on true edge distance (4 inches inside to 6 outside), with a per-hitter random intercept and slope under a full-covariance empirical-Bayes prior, separates how sharply the challenge rate rises as the pitch leaves the zone (eyes) from how far off a pitch must look before a token is spent (criterion). Count, token state, leverage and the side of the box the pitch missed on are fixed effects; at the same distance hitters challenge a low strike about twice as often as a high one.

| Measurement, 2026 | Value |
|---|---|
| Hitters scored (60+ decisions) | 390 |
| Criterion split-half reliability | 0.78 [0.72, 0.82] |
| Eyes (slope) reliability, all hitters | 0.27 [0.08, 0.42] |
| Eyes reliability, 10+ challenges per half-season (29 hitters) | 0.63 [0.21, 0.83] |

Willingness to challenge is a stable trait within a season. Accuracy is not reliably measured for any individual hitter in one season, so the brief shows the eyes score as a range and gives no hitter an "eyes case" or "approach case" label.

## Token value and policy

A simulated challenger perceives the true edge plus Gaussian noise (2.7 inches, an upper bound from the league slope) and holds the calibrated belief P(flip | perceived edge), which knows the umpire is right on four near-edge calls in five. A call is priced by count, outs and runners from the season's own results. Backward induction prices the first token at 0.17 runs at first pitch, 0.12 at the fifth inning and 0.05 in the ninth, with the second token at about 60% of that early and 40% late.

Played forward over 2,429 games with the same simulated eyes, runs per team-season:

| Rule | Runs | Against Savant's price |
|---|---|---|
| One price all game, Savant's 0.20 | 25.4 | |
| One price all game, 0.07 | 39.8 | +14.4 ± 0.7 |
| Dynamic, priced by inning and tokens held | 42.4 | +17.0 ± 0.6 |
| Real teams, with their own eyes | 34.5 | +9.1 ± 0.7 |

Most of the gain is a cheaper token, not timing: one price of about 0.07, chosen on half the games and scored on the other half, gets 14.4 of the 17.0 runs. Savant's 0.20 is above the token's value all game for these eyes, so its breakeven rule is too stingy. How much depends on eyesight. At 2.35 inches of noise, which matches real players' 54% win rate, the first token is worth 0.18; below about 2 inches it is worth more than 0.20 at first pitch and Savant's price is about right early. In the ninth a token is worth well under 0.20 at any noise level tried.

The run values were rebuilt in December 2026. The first version used Statcast's `delta_run_exp`, which barely changes with runners or outs: it priced a 3-2 call with the bases loaded and two out at 0.51 runs, and the rebuilt value is 1.74. Hitters' runs left barely moved (38.2 to 39.5 on the same data). The gain over Savant's rule fell from 20.1 to 17.0, and the gap to real teams rose from 5.8 to 7.9 (decision 24).

The first version's flat-prior belief ignored the umpire's accuracy, priced the token at 0.49 and gave the opposite advice; `scripts/06_policy.py --flat-prior` reproduces it.

## The eyes-versus-approach test

Among hitters with similar chase rates, does poor challenge judgment predict costlier chases, worse two-strike contact, or weaker year-over-year improvement? With judgment as a pooled covariate and chase-rate quintile, criterion, bat speed and side controlled, on 221 regulars with 8+ challenges: judgment predicts the chase rate itself (correlation −0.18; −0.30 among 104 hitters with 15+ challenges) and the 2025-to-2026 change holding the 2025 rate (about one percentage point less chasing per SD, p = 0.007; not significant at 15+ and 20+). It predicts nothing else: run value per chase, whiff rate, xwOBA on chase contact, two-strike contact and strikeout rate are null at every threshold. The positive result is one of 27 tests and shares a season with the judgment measurement; the pre-registered version is 2026 judgment against 2027 chase change.

## Postseason: hitters won more of their challenges

The full postseason (40 games, 191 challenges), compared with the same clubs' regular seasons (`scripts/12_postseason_comparison.py` to `14_postseason_figures.py`). Weighted by their postseason challenges, the postseason clubs' hitters won 47% of their challenges in the regular season and 63% in the postseason, a 16-point gain within the same teams on 65 challenges, 2.65 standard errors. Hitters were also improving during the season; running that trend forward leaves a gain of 9 to 12 points, 1.3 to 1.8 standard errors. So the rise is probably real, not certain. It looks like selection: the median challenged pitch moved from 0.06 inches inside the box to 0.97 inches outside it. These clubs' hitters challenged about as often as before (0.81 per team-game against 0.92, one standard error). Their catchers challenged more, 1.56 against 1.24 (about two standard errors), and won about as often. With 50 high misses and 39 low ones, the postseason cannot say whether the high-strike gap changed.

Set against each player's own regular season instead of his club's, weighted by his postseason challenges:

| | Players | Regular season, won / challenged | Weighted | Postseason | Gain |
|---|---|---|---|---|---|
| Hitters | 41 | 260 / 567 | 49% | 40 / 64 (63%) | +14 points ± 7 |
| Catchers | 17 | 891 / 1,491 | 59% | 76 / 125 (61%) | +2 points ± 5 |

The hitters' gain is smaller this way, about two standard errors. The catchers show no clear change. The two groups' gains are 11 ± 8 points apart, so this does not show that hitters changed and catchers did not. (One hitter with no regular-season challenge is left out. Pitchers challenged once, and won.)

In the World Series the catchers did nearly all of it: 27 of 29 challenges, 19 overturned. Hitters challenged twice in five games. Overturned / challenged:

| Game | Milwaukee hitters | Milwaukee battery | Tampa Bay hitters | Tampa Bay battery |
|---|---|---|---|---|
| 1, Oct 23 | 0 / 0 | 2 / 2 | 0 / 0 | 0 / 1 |
| 2, Oct 24 | 0 / 0 | 1 / 3 | 0 / 1 | 1 / 1 |
| 3, Oct 26 | 0 / 0 | 4 / 4 | 0 / 0 | 3 / 4 |
| 4, Oct 27 | 0 / 0 | 2 / 3 | 1 / 1 | 4 / 7 |
| 5, Oct 28 | 0 / 0 | 1 / 1 | 0 / 0 | 1 / 1 |

![Regular season against postseason](docs/figures/post_regular_vs_postseason_table.png)

## The ACC: what a challenge system would change

No public source found shows the ACC using ball-strike challenges yet; the NCAA approved them as an optional rule for 2027. MLB's feed has pitch tracking for 72 ACC games since 2022, mostly the conference tournament. By the ABS box, 254 calls in the 2026 tournament would have been reversed: 9.3% of ball-strike calls against 6.5% in MLB. Per team-game that is 8.5 against 5.0; about a third of that gap is simply more called pitches, and the rest is mostly a wider plate and a lower bottom edge. With three challenges per team, used the way MLB teams used theirs, a simulation fixes about a quarter of them. That is an upper range: it wins 67% of its challenges, and real Division II teams won 37%. Full write-up, with real Division II ABS challenges and the ACC's replay challenges: [docs/acc_2026.md](docs/acc_2026.md).

![Called-strike share just off the box](docs/figures/acc_called_zone.png)

## Club brief

`scripts/11_club_brief.py` writes `report/club_brief_2026.html`, one page for coaches and front offices: the facts above, when to spend a token, per-hitter challenge cards, and the evidence with its uncertainty. Every chart is drawn from the processed tables and has a table view.

## Pipeline

```
scripts/01_pull_statsapi.py --season 2026 --sport 1
scripts/02_pull_statcast.py --season 2026   # and 2025, for year-over-year
scripts/03_pull_savant_leaderboards.py
scripts/run_pipeline.sh 2026                # build, judgment, policy, test, reliability
scripts/11_club_brief.py
```

Setup: `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]" && .venv/bin/python -m pytest -q`. Raw data is gitignored; processed tables land in `data/processed/`.

Postseason: add `--postseason` (and `--end YYYY-MM-DD` to stop at a date) to `01_pull_statsapi.py`, `02_pull_statcast.py` and `04_build_pitch_table.py`; outputs carry `_post`. Then run `12_postseason_comparison.py` through `14_postseason_figures.py`.

Challenge guide: `18_challenge_guide.py`. ACC: `15_acc_pull.py`, `16_acc_analysis.py`, `17_acc_figures.py`, after the MLB pipeline.

## Reusing it

- **A new season.** Every step takes the season as an argument, so 2027 is the same five commands with `--season 2027` and `scripts/run_pipeline.sh 2027`. `07_eyes_vs_approach.py` uses the prior season automatically, which turns the 2026 judgment score into the pre-registered test against 2027 chase change.
- **A partial season.** The pipeline runs on whatever games the feeds hold, so the brief can be rebuilt mid-season. A hitter is scored once he has 60 decisions (takes with a token in hand).
- **One club.** The brief's challenge cards already have a team selector. The league facts in "What a club can act on now" come from `first_actions` in `scripts/11_club_brief.py`; restricting its input to one team's games gives that club's version.

## Limits

- One season. Year-over-year stability of the judgment score waits for 2027.
- The token's value depends on the noise level, which is an upper bound, and is in run units rather than win probability.
- Hitters let a third of obvious misses go for reasons other than perception, and the invisible box sits inside the umpire's zone at the top, so a high-strike decision is partly a decision about where the box is. The slope absorbs some of both.
