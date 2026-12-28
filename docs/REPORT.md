# TallyHearts: how far exact counting and simple search go in Hearts

*Technical report, December 2026.*

## Summary

TallyHearts is a Hearts player with no trained component. It keeps an exact table of where every hidden card can be, deals out hidden hands that fit the table, plays each one forward with a three-rule rulebook, and picks the card with the lowest average points. It decides in about 0.03 seconds.

This report asks how far that recipe goes against opponents that do not learn. All results are on a simplified variant with no passing round and no shooting the moon, with both sides always playing identical rules.

**What it beats.** Every search-based and rule-based opponent tested:

- **xinxin**, the long-standing reference Hearts program, by 0.78 points per hand (95% CI 0.64 to 0.91) over 14,000 games, while deciding about nine times faster.
- **OpenSpiel's ISMCTS**, a stock general-purpose search, by more than 2 points per hand. Ten times more search for the opponent did not close the gap.
- **The same ISMCTS given this project's own card sense**, by 1.10 points per hand (0.81 to 1.40) over 500 deals when it had about four times the compute. A 200-deal follow-up at a different exploration setting gave smaller margins of 0.65 and 0.77.
- **Fifty rule-based experts** that were sealed before any testing and never trained against.

**What did not help.** Four attempts to improve on the recipe failed against every opponent that was not already known exactly: reading opponents' habits, a learned position evaluator, more realistic imagined opponents, and a search four times larger. Each is reported with its numbers.

**What this report does not cover.** Three things bound every claim here:

- **Learned players.** This report covers search-based and rule-based opponents only. Neural-network Hearts players exist, and nothing here shows how TallyHearts compares with them.
- **Full rules.** Passing and shooting the moon are left out.
- **People.** No results against human players have been collected.

![TallyHearts's margin over each external opponent, with 95% intervals](figures/report_margins.png)

*TallyHearts's margin over each external opponent, in points per hand. Right of zero means TallyHearts is ahead.*

## 1. The game and the variant

Hearts is a four-player trick-taking game with hidden hands. Each heart taken costs one point and the queen of spades costs 13, so every hand hands out 26 points. **A player who is exactly average scores 6.5 points per hand, and lower is better.**

Two rules of the full game are left out here:

- **Passing.** In full Hearts each player passes three cards before play.
- **Shooting the moon.** In full Hearts a player who takes all 26 points scores zero and the others take 26 each.

Every number in this report is on this no-pass, no-moon variant. It was chosen to isolate one question, hidden-card inference during play, and it limits what can be claimed. Results published by others on full Hearts cannot be compared with these numbers, and nothing here shows how TallyHearts would do under full rules.

## 2. How TallyHearts decides

**Step 1: an exact belief table.** For every unseen card, the table holds the probability that each opponent has it. The table changes whenever a player fails to follow suit.

*Example.* A trick has just finished in which West could not follow a club lead. Each opponent now holds 10 cards, so 30 cards are unseen, and 6 of them are clubs. Without that clue, every unseen card would be equally likely to be in each opponent's hand: one in three. With it, three things follow:

- West has no clubs, so each unseen club is North's or East's, at 50% each.
- West's 10 cards must all come from the 24 unseen cards that are not clubs. Each of those is in West's hand with probability 10 in 24, about 42%, up from 33%.
- That includes the queen of spades. Nobody played a spade, yet the queen became more likely to be West's.

TallyHearts makes this adjustment for every constraint at once after every card. With constraint information alone, the table picks the right holder of a card 60% of the time by the last trick, against 48% using voids without the rebalancing and 33% using nothing. Exhaustive enumeration confirmed that this is the ceiling for this kind of evidence: late in a hand the remaining cards are often genuinely interchangeable.

**Step 2: sample possible worlds.** It deals 50 complete sets of hidden hands that agree with the table.

**Step 3: play each world forward.** For each card it could play, it plays the rest of the hand in each world. The seats in these imagined hands follow one fixed rulebook, with the single exception described in step 4:

- *Leading:* the lowest card of the shortest suit. It avoids leading spades while holding the queen with the king or ace still out.
- *Following suit:* play the highest card that still loses the trick, and the queen of spades in preference when nothing in hand can win. If every card would win, play the lowest.
- *Unable to follow:* discard the queen of spades, else the highest heart, else the highest card of the longest suit.

**Step 4: do not plan as if the cards were face up.** At its own next decision inside each imagined hand, TallyHearts throws away the imagined deal, re-deals the hidden cards 20 times from what would be visible at that point, and chooses its card from those. After that its own seat follows the rulebook as well. A play that reveals information gets credit for revealing it.

It then plays the card with the lowest average points. The shipped configuration, 50 worlds with 20 re-deals each, costs 0.026 to 0.027 seconds per decision. Nothing in it is trained.

## 3. How the results were measured

- **Identical deals.** Both sides of every comparison play the same deals, and each deal is replayed with the seats rotated, which removes most of the card luck.
- **Confidence intervals over deals.** All intervals are 95% bootstrap intervals that resample deals, not games.
- **Predictions written down first.** Expected outcomes were recorded before each run and results are reported against them. Section 7 lists the main predictions that failed.
- **A break-even alarm.** Four identical players must average 6.5. That check runs in the test suite and as a row in the internal experiments.
- **A registry of opponents.** Every opponent has an entry in the [benchmark registry](BENCHMARK_REGISTRY.md) giving its source, license, settings, seeds and caveats.
- **Replayable seeds.** Since September 2026 every game against ISMCTS replays exactly. xinxin's own random generator cannot be seeded, so those games replay on TallyHearts's seats only.
- **One machine.** Everything ran on one Apple M5 Max.

Throughout, **margin** means the opponents' average points per seat minus TallyHearts's. A positive margin means TallyHearts is ahead.

## 4. Results

One TallyHearts seat against three copies of the opponent, unless stated.

| Opponent | Deals | TallyHearts | Opponent seat | Margin (95% CI) |
|---|---|---|---|---|
| **xinxin**, published configuration, all 14 mixed seatings | 1,000 | 6.11 | 6.89 | **0.78 (0.64 to 0.91)** |
| **OpenSpiel ISMCTS**, stock, 1,000 simulations | 500 | 4.90 | 7.03 | 2.13 (1.85 to 2.42) |
| ISMCTS with this project's rulebook as its rollout, tuned exploration, about 5× compute | 500 | 5.70 | 6.77 | 1.07 (0.77 to 1.38) |
| **ISMCTS with the rulebook as rollout and move prior**, tuned exploration, about 4× compute | 500 | 5.67 | 6.78 | **1.10 (0.81 to 1.40)** |
| Same, at equal compute | 500 | 5.32 | 6.89 | 1.57 (1.29 to 1.86) |
| ISMCTS with the rulebook as its rollout, stock exploration, about 5× compute | 200 | 5.92 | 6.69 | 0.77 (0.27 to 1.26) |
| ISMCTS with the rulebook as rollout and move prior, stock exploration, about 4× compute | 200 | 6.02 | 6.66 | 0.65 (0.17 to 1.12) |
| **Held-out rule-based experts** | 500 | 4.76 (4.55 to 4.97) | 7.08 (the remainder of the 26 points) | |
| Three rulebook players | 500 | 3.25 (3.07 to 3.45) | 7.58 (the remainder) | |

**xinxin.** xinxin was built from source and run at its published settings: 2,000 search runs, 50 sampled worlds, exploration constant 0.4. No-moon scoring uses xinxin's own native rule option, enabled by a small disclosed patch, so it optimises the same objective the games are scored by. The seating design is the one used in the literature: every mixed arrangement of the two programs around the table. On the same machine TallyHearts took 0.027 seconds per decision against xinxin's roughly 0.25.

**Stock ISMCTS.** This is OpenSpiel's generic search with random playouts and no Hearts knowledge. The row shown is the replayable 500-deal run. The original 1,000-deal run read 4.70 against 7.10. Raising the opponent's budget from 1,000 to 10,000 simulations per move changed TallyHearts's score by 0.17, which is not significant.

**ISMCTS with card sense.** The fair objection to the stock result is that any search does better with domain knowledge. So the project built that opponent: OpenSpiel's tree search, unchanged, with TallyHearts's own rulebook as its playout policy and move prior. Card knowledge accounted for about half of the original margin.

Three details matter for reading these rows:

- *Compute ratios.* "About 4×" compares the opponent's time per decision with the shipped TallyHearts kernel at 0.027 seconds. In this harness TallyHearts ran through its slower reference path, at about 0.14 seconds, which makes identical decisions.
- *Tuning backfired.* An exploration setting chosen on separate tuning deals made ISMCTS 0.14 points worse on the evaluation deals. The 500-deal rows used that setting.
- *The follow-up at the stock setting.* In December the two strongest versions were re-run at OpenSpiel's stock exploration constant on 200 deals. Before those runs, 36 deals of the September stock match were replayed twice on a rebuilt OpenSpiel environment, and both replays matched the September record exactly. TallyHearts stayed ahead in both follow-up rows. On those same 200 deals the margins moved from 1.25 to 0.77 (change −0.48, CI −1.12 to +0.17) and from 1.27 to 0.65 (change −0.62, CI −1.24 to +0.003). The opponent's own score improved by 0.12 (CI from 0.28 better to 0.04 worse) and 0.16 (0.31 better to 0.00). None of those changes is significant, and the second is on the boundary. The 500-deal rows remain the reference. The honest range for the margin over the strongest fair version is about 0.65 to 1.10.

**A planned check that was dropped.** For the two follow-up rows, the plan was also to count games in which an ISMCTS seat finished a hand on 20 or more points, as a possible sign of play shaped by the moon rule, and to report each margin again with those deals removed. The count was predicted to touch under 3% of games. It touched 26%. That is the rate ordinary bad hands produce: in a separate 300-deal match, rulebook players, who have no notion of the moon, finished on 20 or more in about 10% of their hands, which across three seats is roughly a quarter of games. This opponent's search also already uses no-moon values. So the count does not measure what it was meant to, and removing those deals removes the opponent's worst hands. The margins with those deals removed were −0.09 (−0.84 to +0.62) and −0.13 (−0.82 to +0.53), on 80 and 75 of the 200 deals. They are given for the record and are not used.

**Held-out experts.** 250 rule-based players were generated from one written catalogue of Hearts principles. Fifty were sealed: their parameters are never printed or inspected. TallyHearts scored 4.76 against them, statistically the same as against stock ISMCTS on the same deals, and 2.4 points worse than against the project's earlier, softer opponents.

**Exploitability.** An attacker was built specifically to exploit TallyHearts: it imagines TallyHearts's seat using a reduced copy of TallyHearts's own search. It cost each TallyHearts seat an extra 0.20 points per hand (0.07 to 0.33). This is a lower bound, because each stronger attacker tried found more.

## 5. What did not help

Each row tried to improve the bot. Differences are in TallyHearts's points per hand, so negative would be an improvement. "Plain counting" is the shipped recipe of section 2.

| Attempt | Tested against | Result |
|---|---|---|
| Read opponents' choices, with the opponent's exact rules known | Rulebook players, who are fully deterministic | **Helps:** 2.87 against 3.25 for plain counting, better by 0.39 (0.21 to 0.56) |
| Read choices with a learned model of the opponent | Unseen randomised personalities | No gain. Reading alone scored 2.69, and 2.40 with learned playouts and adaptation added, against 2.35 for plain counting. Perfect knowledge of each opponent's parameters scored 2.39 |
| Read choices with perfect knowledge, at four settings from near-deterministic habits to noisy ones | Personalities | No gain. A penalty of 0.20 to 0.40 appeared at every setting and was traced to a faulty estimator. The repaired estimator, tested at two settings, reaches parity |
| Read choices given the opponents' exact rules | Held-out experts, who are near-deterministic | No gain: +0.11 (−0.10 to +0.33) |
| Replace the playout with a learned position evaluator | Rulebook players | **Worse** by 0.61 (0.41 to 0.80) than the choice-reading bot of the first row, which was the strongest on that field. Tripling the number of worlds at equal time changed nothing |
| Imagine expert opponents instead of rulebook ones | Experts, personalities, ISMCTS, xinxin | No significant change on any of the four. Against the experts it lost to simply using more worlds at equal time, by 0.28 (0.06 to 0.49) |
| Search four times larger | ISMCTS (the deciding test) | −0.15 (−0.42 to +0.12). A consistent tendency of 0.10 to 0.20 across fields, significant on one of eight comparisons. Not adopted |

Three points come out of this table.

- **Reading helped in exactly one setting.** Against the fully deterministic rulebook player, with its rules known, reading choices lifts last-trick accuracy from 60% to 90% and is worth 0.39 points. Against every other opponent family it was worth nothing measurable, including near-deterministic experts whose exact rules were supplied.
- **The learned evaluator had an unwinnable job.** Once the hidden cards are fixed, playing a hand out is exact and cheap. A small network estimating the same number adds error. This result is narrow: it does not test a network that chooses the card.
- **Realism of the imagined opponents was not the bottleneck** against any opponent tested in that experiment.

## 6. Interpretation

**Counting is at its ceiling.** The belief table extracts everything that voids and hand sizes can give. Going beyond it by reading behaviour bought no points against any opponent except the fully deterministic one.

**More of the same recipe adds little.** A search four times larger showed a small, consistent tendency that did not reach significance on the deciding test. Hand-written realism in the imagined opponents added nothing. A learned position evaluator made play worse.

**The fixed rulebook is the named limitation.** TallyHearts imagines the other seats following one three-rule rulebook. It never models the players actually at the table. Replacing the rulebook with rule-based experts did not help, so better hand-written rules do not look like the missing piece. What has not been tried is learning the choice of card itself, which is the first item in section 9.

**What the results support.** On this variant, against search-based and rule-based opponents, exact constraint counting with a cheap search is strong and inexpensive: it is ahead of the reference program at about a ninth of the thinking time, and every number it produces can be traced to a count or a simulation. The results do not support any claim about learned players, full rules or human opponents.

## 7. Predictions that failed

Outcomes were predicted before each run. These are the main ones that were wrong.

| Prediction | What happened |
|---|---|
| The belief table's accuracy would approach 100% by the last trick | It stops at 60%, which exhaustive enumeration confirmed as the ceiling |
| A learned evaluator would match the playout at lower cost | Worse by 0.61 points per hand |
| Reading would become clearly valuable against habitual opponents | No gain at any setting |
| Tuning would strengthen ISMCTS by up to 0.3 | It made ISMCTS 0.14 worse |
| Expert playouts would gain up to 0.4 against experts | +0.02, nothing |
| A larger search would clear significance on the deciding test | It did not |
| The 20-point check would touch under 3% of games against ISMCTS | 26% |

## 8. Limitations

1. **The variant.** No passing and no moon. This is the largest limitation and it bounds every claim.
2. **No learned opponents in this report.** Every opponent here is a search program or a rule-based player. Neural-network Hearts players exist, including a published full-rules agent that reports a larger margin over xinxin than the one measured here, on different rules. Nothing in this report shows that TallyHearts would match a learned player.
3. **One machine.** Bitwise reproducibility was verified on one Apple Silicon Mac and is known to fail on at least one x86 machine.
4. **Opponents built in-house.** The ISMCTS-with-card-sense opponent and the expert population were built by this project. The first inherits a flaw from OpenSpiel that is disclosed in the registry: its world resampler ignores voids revealed by discards, so about 38% of the worlds it evaluated were impossible. The stock ISMCTS baseline has that flaw and also searches with moon-rule values.
5. **Sample size on the newest rows.** The ISMCTS follow-up used 200 deals and its intervals are wide.
6. **xinxin cannot be seeded.** Three runs of the same match on the same deals spread over about 0.13 points.
7. **The belief table is exact for constraints, not for everything.** It is computed by iterative proportional fitting and agreed with exhaustive enumeration to within about 0.003 on the cases checked. The sampler that deals worlds from it is close to, but not exactly, uniform over consistent deals.
8. **No human results.** A browser table exists for play against people. No data has been collected with it.
9. **Exploitability is a lower bound** from a search-based attacker, not a learned one.

## 9. What comes next

- **A learned card choice.** The untested pathway is to keep the exact belief table, where counting is already at its ceiling, and learn which card to play instead of taking it from a fixed rulebook and a small search.
- **Testing against learned network players.** Seat neural-network Hearts players in the same harness, on the same deals and with the same statistics as the opponents above.
- **Shooting the moon.** Add the rule to the engine, teach the search to attempt a moon and to block one, give the rule-based opponents basic moon play, and repeat the external matches under moon scoring.
- **Passing three cards.** Add the passing round at the start of each hand, which brings TallyHearts to full Hearts and makes its results comparable with those published on full rules.
- **Play against people,** using the browser table.

## 10. Reproducing these results

Setup, tests and the browser table are covered in the [README](../README.md). The [research log](RESEARCH_LOG.md) holds the full record behind sections 4 and 5, and the [experiments index](../experiments/README.md) maps scripts to results.

OpenSpiel and xinxin are built from source by one script:

```bash
scripts/build_xinxin.sh external/xinxin
```

The December follow-up rows, run with the OpenSpiel environment's Python:

```bash
# --partial-tag names the result file and is required for any non-stock ISMCTS setting.
python experiments/run_cbench.py --deals 200 --workers 12 --rung heur-rollout --uct-c 2.0 --max-simulations 2000 --partial-tag _stock_c_rollout
python experiments/run_cbench.py --deals 200 --workers 12 --rung heur-prior --prior-eps 0.25 --uct-c 2.0 --max-simulations 1200 --partial-tag _stock_c_prior
```

## References

- **xinxin.** N. Sturtevant's Hearts program, [nathansttt/hearts](https://github.com/nathansttt/hearts) at commit `6ba1154`, run through OpenSpiel's wrapper.
- **OpenSpiel.** [google-deepmind/open_spiel](https://github.com/google-deepmind/open_spiel), the source of the ISMCTS implementation and the xinxin wrapper.
- **GO-MCTS.** arXiv:2404.13150. A full-rules Hearts agent that reports beating xinxin by 1.74 points per hand at 25.6 seconds per move. No code is available, and its numbers are on full rules, so it is comparable in method only.
