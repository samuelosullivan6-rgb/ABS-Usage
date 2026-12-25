# DRAFT: When to challenge

*Draft for review, not a finished recommendation. Built from every 2026 MLB regular-season game. Numbers come from `scripts/18_challenge_guide.py`.*

## The one-page guide

Before the pitch, know two things: how big the spot is, and how many challenges you have. After the call, ask one question: **how sure am I that it was wrong?** Challenge if you are at least this sure.

| Spot | Challenges left | Innings 1-3 | 4-6 | 7-8 | 9th on |
|---|---|---|---|---|---|
| **Big** | 2 | 20% | 15% | 10% | 5% |
| | last one | 25% | 25% | 20% | 5% |
| **Medium** | 2 | 40% | 30% | 20% | 5% |
| | last one | 50% | 45% | 40% | 15% |
| **Small** | 2 | 55% | 50% | 35% | 10% |
| | last one | 70% | 65% | 55% | 25% |

- **Big:** any 3-2 count; two strikes with a runner on second or third; bases loaded.
- **Small:** 0-0, 0-1, 1-0 or 1-1 with nobody on second or third.
- **Medium:** everything else.
- **Two outs, nobody on: be surer than the table says.** Early, with your last challenge, that means about 40% on 3-2 and 60 to 80% on most other counts.

Four rules to remember:

1. **Big spot: one chance in four is enough,** even with your last one.
2. **Small spot, early, last challenge: be sure.** You want to be right about two times in three.
3. **From the ninth on, use them.** An unused challenge is worth nothing after the last out.
4. **Mostly ignore the score until the seventh.** A lead makes the call matter less, but it makes the saved challenge matter less too.

The bar is the same for hitters and catchers.

## Worked situations

"Worth" is the gap between the two calls, in runs and in points of win probability.

| Situation | Worth | Sure enough, 2 left | Sure enough, last one | Read |
|---|---|---|---|---|
| Top 1, tied, nobody on, 0-0, called strike | 0.08 runs, 0.7 points | 56% | 68% | Let it go unless it was clearly wrong |
| Top 3, home team up 1, bases loaded, two out, 3-2, called ball | 1.74 runs, 19 points | 4% | 7% | Catcher challenges on any real chance |
| Top 4, tied, leadoff hitter, 3-0, called strike | 0.28 runs, 3.1 points | 22% | 33% | Worth a challenge; hitters almost never do |
| Same, but two out | 0.06 runs, 0.7 points | 54% | 67% | Two outs, nobody on: be as sure as in a small spot |
| Top 9, down 1, leadoff hitter, 0-0, called strike | 0.08 runs, 2.4 points | 7% | 20% | Challenge: little time left to use it |
| Bottom 9, tied, runner on third, one out, 2-2, called strike three | 0.55 runs, 16 points | 2% | 2% | Always challenge |

## Score difference

Everything here is in win probability: what the call is worth, what the saved challenge is worth, and so how sure to be. In runs an average close call is worth about the same at every score, 0.14 to 0.15. In wins it is not.

**What an average close call is worth, in points of win probability**

| Score | Innings 1-3 | 4-6 | 7-8 | 9th |
|---|---|---|---|---|
| **Tied** | **1.4** | **1.8** | **2.4** | **3.2** |
| Up 1 | 1.4 | 1.7 | 2.2 | 3.6 |
| Down 1 | 1.3 | 1.6 | 2.0 | 3.2 |
| Up 2 | 1.2 | 1.4 | 1.6 | 2.2 |
| Down 2 | 1.2 | 1.3 | 1.5 | 1.9 |
| Up or down 3 | 1.0 | 1.0-1.1 | 0.9-1.0 | 1.0-1.1 |
| Up or down 4 | 0.8 | 0.7-0.8 | 0.6 | 0.5 |
| Up or down 5 | 0.6-0.7 | 0.5 | 0.3-0.4 | 0.2 |

**How sure to be barely moves with the score early.** Through six innings it shifts only a few points in most spots, because the saved challenge loses win value along with the call. **It starts to matter in the seventh.** The percentages below are how sure to be.

### Tied

**About 35% of the win value MLB teams left unchallenged was in tied games**, more than at any other score.

| Spot | Challenges left | Innings 1-3 | 4-6 | 7-8 | 9th |
|---|---|---|---|---|---|
| Big | 2 | 18% | 14% | 8% | 3% |
| | last one | 27% | 22% | 15% | 5% |
| Medium | 2 | 38% | 30% | 19% | 9% |
| | last one | 51% | 44% | 33% | 14% |
| Small | 2 | 55% | 46% | 32% | 16% |
| | last one | 67% | 61% | 49% | 23% |
| *Big spot is worth, points* | | *4.7* | *5.9* | *8.1* | *10.7* |
| *Medium* | | *1.7* | *2.1* | *2.9* | *3.7* |
| *Small* | | *0.8* | *1.0* | *1.4* | *1.9* |

- **Seventh and eighth: the most aggressive you should be at any score.** Even a small spot with your last challenge is a coin flip.
- **Big spots late are the ones to save for.** One is worth more than five times an average call from the first three innings.
- **Ninth with two left: slightly more patient than when a run up or down.** The game may go to extras, so a second challenge still has some use.
- **MLB teams did not treat a tie as special until the ninth.** Through the eighth they challenged about as many wrong calls tied as in other games. From the ninth on, tied games had their highest rate, 44%.

### One run

About 31% of the value left unchallenged. Last challenge:

| Spot | | Innings 1-3 | 4-6 | 7-8 | 9th |
|---|---|---|---|---|---|
| Big | Up 1 | 27% | 22% | 16% | 5% |
| | Down 1 | 28% | 24% | 18% | 7% |
| Medium | Up 1 | 51% | 44% | 36% | 14% |
| | Down 1 | 51% | 44% | 37% | 16% |
| Small | Up 1 | 68% | 64% | 56% | 25% |
| | Down 1 | 67% | 62% | 53% | 22% |

- Play it like a tied game, with a slightly higher bar in the seventh and eighth.
- **Protecting a one-run lead in the ninth is as big as being tied:** 3.6 points for an average call, 12 in a big spot.

### Two runs

About 18% of the value left. Last challenge, seventh and eighth:

| | Big | Medium | Small |
|---|---|---|---|
| Up 2 | 18% | 38% | 60% |
| Down 2 | 21% | 40% | 58% |

Same as a one-run game early. Late, be a little surer in small spots.

### Three runs

About 9% of the value left. In the seventh and eighth, with your last challenge: about 20% in a big spot, 40-45% in a medium one, just over 60% in a small one. In the ninth: under 10%, about 15% and about 35%.

### Four runs

About 4%. In the seventh and eighth, small spots need about 65%. In the ninth, about 40%.

### Five runs

About 2%. A late call moves the game by less than half a point. Challenge if you're sure.

*Does the data agree with this order?* Yes for tied, then one, two, three, four and five overall. The one exception is the ninth, where a one-run lead matters as much as a tie.

## How MLB teams did in 2026

**They wasted very few.** In the spots that called for the most certainty (65% or more), teams made 782 challenges and won 62%, against 72% needed. The cost was small, about 0.02 wins per team over a season, because those calls were worth little. Running out did cost something: 7% of wrong calls came when the team had none left, worth about 8 runs per team-season.

**Overall they challenged about as often as this guide would.** With a challenge in hand they challenged 25% of wrong calls. The guide's policy, played by model eyes, challenges 25% with league-average eyes and 29% with eyes sharp enough to match real players' success rate. The difference is where.

**Where they were too cautious (simulated).**

| Wrong calls challenged, challenge in hand | Real teams | Policy, by how sharp the eyes are |
|---|---|---|
| Big spots | 50% | 67 to 73% |
| Ninth inning on | 36% | 52 to 60% |

- From the ninth on, clubs that challenged more than others won about 42% of the extra ones. The bar there averaged 19%. Clubs with better eyes may also challenge more, so this supports the point without proving it.
- On 3-0, hitters challenged 9% of wrong strikes. On 3-2 they challenged 60%.
- Small spots early show no clear gap either way: the answer changes with how sharp the model's eyes are.
- 28% of team-games ended with both challenges left, but most of those teams had challenged and won. Only 8% never challenged.

| | Wrong calls, challenge in hand | Challenged | Won when challenged | Runs left per team-season |
|---|---|---|---|---|
| Hitters, big spots | 723 | 46% | 40% | 5.6 |
| Hitters, medium | 4,121 | 24% | 49% | 17.7 |
| Hitters, small | 6,686 | 13% | 55% | 14.9 |
| Battery, big spots | 868 | 53% | 48% | 6.1 |
| Battery, medium | 3,861 | 36% | 57% | 14.5 |
| Battery, small | 5,463 | 25% | 64% | 10.8 |

"Runs left" counts every wrong call within three inches of the edge. Nobody can see them all, so it is a ceiling.

## With three challenges (the reported college rule)

With two left or one left, the table above does not change. The third challenge only adds a looser first step:

| Spot, three left | Innings 1-3 | 4-6 | 7-8 | 9th on |
|---|---|---|---|---|
| Big | 15% | 10% | 5% | 5% |
| Medium | 30% | 25% | 15% | 5% |
| Small | 45% | 40% | 25% | 5% |

In plain terms: **the first one can go on a coin flip, even in a small spot early.** In simulation, full-policy use rises from 2.6 to 3.9 challenges per team-game, and the gain from challenges rises by about a quarter. This uses MLB calls. ACC games had more wrong calls, which makes a saved challenge worth more and would push these numbers up somewhat ([acc_2026.md](acc_2026.md)).

## Method

- **What a call is worth.** For every count, runners and outs: the runs expected after a ball minus after a strike, from 2026 results. Win probability adds inning, half and score.
- **What a saved challenge is worth.** Worked backward from the end of the game: a win keeps the challenge, a loss spends it, extra innings top up a team at zero.
- **The bar.** Saved value divided by (saved value + call value). Pitch location is never an input to the guide.
- **The win model.** It matches Statcast's own number almost exactly (correlation 0.9999). Deciding by wins instead of runs is worth almost nothing over a season (0.03 ± 0.03 wins per team). It matters in blowouts: up six in the seventh, a 3-0 strike with one out and nobody on needs 61% by wins and 34% by runs with the last challenge.

## Limits

- **"How sure" has to be honest.** In 2026, hitters won 49% of their challenges and catchers 59%. A player who feels 80% sure and wins half the time should be coached to that.
- **The card is not proven on the field.** Real teams earned 3.3 wins per team-season from challenges on these pitches. In simulation the card earns 3.4 to 3.8 and the full situation-by-situation policy 3.9 to 4.3. At the low end the card's edge over real teams is 0.1 ± 0.1 wins, no clear gain. The higher figures use eyes sharp enough to match real players' success rate (2.35 inches of noise instead of 2.71). These are gross gains: the opponent has challenges too. The simulation runs on the same games the card was built from.
- **The bar depends on eyesight.** Sharper eyes raise the last-challenge bar by up to about 7 points.
- **Each cell is a middle value.** In close games, 23% of calls have an exact bar more than 15 points from the card, and outs are the biggest single reason.
- **Far misses are left out.** The guide covers calls within three inches of the edge. Teams also made 652 challenges beyond that and won 333.
- **Average teams, average hitters.** No adjustment for who is batting, pitching or on deck.
- **The three-challenge rule comes from press reports**, not the NCAA's text.
