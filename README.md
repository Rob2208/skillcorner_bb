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
a shot making of -11 pp (95% interval -35 to +13 pp). Their shot quality
clearly differs: the intervals do not even overlap. Their shot-making
intervals overlap widely, so whether their shot making differs is far
less clear.

The same pattern holds for every player in Figure 1: the interval for
shot making is typically about three times as long as the interval for
shot quality (between 1.5 and 6 times, depending on the player). Only
Robertson’s shot making is nominally different from zero (but not
anymore once accounting for multiple testing).

## Method

Everything works with **any** expected-value model. We fitted our own SQ
model (cross-fitted GAMs and gradient boosting with event and tracking
features), but with ~1,300 shots it cannot match SkillCorner’s model, so
the analysis uses SkillCorner’s SQ.
<!-- A calibration check shows it is well calibrated for this league (offset +1.2 points, CI −1.3 to +3.7). -->

We provide intervals and p-values[^1] for four quantities: shot quality
and shot making per player (or any other group, e.g., team), and the
change of either in each between two periods (e.g. two games, or two
halves of a season).

**Shot quality** and its change are averages of SQ values, so standard
t-intervals apply directly. They are conditional on the games observed,
since shots in the same game share opponent and context.

**Shot making** and its change involve the random outcome of every shot,
so we offer three options:

- **Naive**: normal approximation with the Bernoulli variance implied by
  SQ. Fast and transparent; ignores the SQ model’s own estimation error,
  which only matters for large samples.
- **Parametric bootstrap**: outcomes re-simulated from SQ. No normal
  approximation, so better for few shots, and intervals can be
  asymmetric; it breaks down for a player at 0% or 100%.
- **Residualized**: the statistic
  $\sum_i (Y_i - \hat h_i)(X_i - \hat f_i)$ with a cross-fitted
  propensity $\hat f = P(X = 1 \mid Z)$, building on my earlier work on
  residualized shooting skill ([Bajons and Kook
  2025](#ref-bajons2025rGAX), see
  [link](https://arxiv.org/abs/2509.20083)). It stays valid with
  machine-learning SQ models, but its advantage only shows with large
  samples.

## Use case: October vs May

SkillCorner’s data include the same matchup twice: **Zaragoza vs Breogán
on 18 October 2025 and again on 29 May 2026**. Five players took at
least 7 shots in both games. Their changes in shot making range from −17
to +42 pp, but what about the uncertainty?

We deliberately pick the largest swing. **Trae Bell-Haynes** shot 3/9 in
October (17 pp below his shot quality) and 5/7 in May (24 pp above).
That is the story of “a player who found his shot”.

![October vs May](outputs/figures/readme/fig2_rematch.png)

*Figure 2: Per-game shot making (left), change with three methods
(middle), change in shot quality (right). Bell-Haynes highlighted.*

The change is **+42 pp, but the 95% interval runs from about 0 to +84**.
All three methods agree on this picture: p = 0.05 (naive), 0.07
(bootstrap), 0.04 (residualized). After correcting for the five players,
and keeping in mind that he was chosen *because* his swing was the
largest, the evidence is weak: maybe something changed, but 16 shots
cannot reliably tell. His shot quality barely moved (-3.5 pp), yet even
that interval is wide, because his shots mix rim attempts and threes;
for the other four players, shot-quality changes are 2.5-4 times more
precise than shot-making changes.

The takeaway: a narrative built on a few games needs an interval next to
it. At team level, with 60-130 shots (max two games per team), the first
effects appear (San Pablo Burgos with p = 0.005-0.016 depending on the
method, although not surving multiple correction for the 17 teams with p
= 0.08-0.27).

## Open-source potential

The inference layer is sport-agnostic: The inference layer is
sport-agnostic: it takes any table with an outcome (e.g. `made`), an
out-of-sample expected value (e.g. `sq`) and a grouping column
(e.g. `player`).

``` python
from skillcorner_bb import inference as inf

inf.over_expected(shots, "made", "sq", group="player", method="bootstrap", adjust="holm")
inf.over_expected_change(shots, "made", "sq", group="player", period="game", levels=(g1, g2))
inf.expected_rate(shots, "sq", group="player")
```

Nothing in these functions is basketball-specific: the same calls work
for finishing (goals minus xG) and goalkeeping (goals prevented) in
football or ice hockey, or for quarterback completion percentage over
expected in American football. Next steps:

- **more inferential procedures**, e.g. method=“exact”, using the fact
  that the number of makes follows a Poisson-binomial distribution given
  the SQ values;

- **worked examples for other sports**, e.g. finishing in football with
  tracking and event data and xG;

- **a standalone package**, or a contribution to an existing sports
  analytics library.

## Reproduce

``` bash
git clone --recurse-submodules https://github.com/Rob2208/skillcorner_bb.git && cd skillcorner_bb
cd competition && git lfs pull && cd ..        # tracking data (~400 MB), requires Git LFS to be installed
pip install -e .
python scripts/shot_making_analysis.py          # all figures, tables and numbers above
python scripts/fit_sq_models.py                 # optional: our own SQ models
```

Every number in this README is written to
`outputs/tables/key_numbers.json`. Code: MIT licence (`LICENSE.md`).
Data: SkillCorner open data, not included.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bajons2025rGAX" class="csl-entry">

Bajons, Robert, and Lucas Kook. 2025. *Rethinking Player Evaluation in
Sports: Goals Above Expectation and Beyond*.
<https://arxiv.org/abs/2509.20083>.

</div>

</div>

[^1]: Multiple-testing corrections (Holm, Bonferroni,
    Benjamini–Hochberg) are built in.
