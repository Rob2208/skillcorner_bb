# Shot quality is fast, shot making is slow: Uncertainty quantification for ‘made-minus-expected’ metrics


## Motivation

“Actual minus expected” is one of the most widely used ideas in sports
analytics: goals minus xG, completion percentage over expected, or, in
basketball, field-goal percentage minus *shot quality* (SQ), the
probability that an average player makes a given shot. SkillCorner’s
recent [Shot Quality
series](https://skillcorner.com/articles/shot-quality-series-a-player-season-in-numbers)
is a great example. It separates two ways of improving: Jean Montero
raised his shot quality (34.7 → 40.2) by changing his “shot diet”, while
Tarik Biberovic kept the same “diet” but went from shooting “at” his
shot quality to 11 points “above” it.

But did Montero’s shot diet really change? Were Biberovic’s months “at”
his shot quality a genuine slump, or just noise? Point estimates of SQ,
or of FG% minus SQ, cannot answer these questions. Answering them
requires uncertainty quantification. In this project, we add uncertainty
estimates for several scenarios and analyze whether changes in shot
quality and shot making exceed what we would expect from noise alone.

## Two quantities, two levels of certainty

For each player we split field-goal percentage into

- **shot quality**: the mean SQ of his shots, i.e. what shots he gets,
  and
- **shot making**: FG% minus mean SQ, i.e. what he does with them
  (sometimes termed quantified Shooter Impact, qSI).

![Shot quality vs shot
making](outputs/figures/readme/fig1_quality_vs_making.png)

*Figure 1: all players with 15+ shots in the available data (14 players
in total); 95% intervals of shot quality (horizontal) and shot making
(vertical).*

The two quantities come with very different amounts of uncertainty.
Figure 1 makes that clear: take Robertson as example. His shot quality
is 33.6%, the lowest in the sample, with a 95% interval from 29.5% to
37.7%: we know quite precisely that he takes difficult shots. He made
60% of them, a shot making of +26 percentage points (pp), but its 95%
interval runs from +3 to +50 pp: how well he actually shoots remains
largely open. His teammate Pierre Pelos shows the reverse picture: the
easiest shots in the sample (SQ 51.3%, 95% interval 41.7% to 60.8%) and
a shot making of −11 pp (95% interval −35 to +13 pp). Their shot quality
clearly differs: the intervals do not even overlap. Their shot-making
intervals overlap widely, so whether their shot making differs is far
less clear.

The same pattern holds for every player in Figure 1: the interval for
shot making is typically about three times as long as the interval for
shot quality (between 1.5 and 6 times, depending on the player). Only
Robertson’s shot making is nominally different from zero (but not
anymore once accounting for multiple testing).

## References
