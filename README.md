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

## References
