# Strategic reflections

Five questions I think this model would actually run into if someone deployed
it, and what I'd say to each. The numbers come from the other reports:
[EDA_report.md](EDA_report.md), [model_notes.md](model_notes.md),
[explainability.md](explainability.md) and
[error_insights.md](error_insights.md).

## 1. "The model underestimates delivery time when it rains"

My first move would be to check whether that's true, because usually it isn't.
Here it isn't: on the held-out rows, rainy deliveries have a mean signed error
of +0.59 minutes across 46 rows, so if anything the model quotes slightly *late*
in the rain. It's worth saying this out loud because a confident complaint about
a bias that isn't in the data is a very common way to waste a week.

If it were real, I'd want to know which of three things is broken before
touching anything. It could be the data. Maybe rain is labelled at order time
and the weather turned halfway through the trip, which no model can fix. It
could be the model, if the rain penalty should grow with distance instead of
being a flat number. I tested that one, and it doesn't (the joint interaction
F is 1.10, p = 0.36), so the flat penalty is the right shape. Or it could be the
promise, which is the answer nobody likes: a single-number ETA claims a
precision this process doesn't have. In my experience with this dataset, the
third option is the honest one more often than people expect.

## 2. Moving it to another city

The coefficients won't transfer and the structure will. The shape is a
reasonable description of urban delivery anywhere: kitchen time, plus a pace
times distance, plus flat penalties for weather and traffic, minus a bit for
experience. But 3.02 minutes per kilometre is a fact about one city's roads. If
you dropped this model into Panama City, where traffic is its own personality,
I'd expect the pace and the traffic penalties to be completely different
numbers.

So I wouldn't port the winning model. I'd re-run the bake-off on the new city's
data, because the reason a weighted linear model won here was the noise
structure, and there's no guarantee the next city has the same one. If it
doesn't, boosted trees might genuinely win. I'd also re-fit the interval
separately from the model, since the band is what customers actually feel, and
it's cheap to recalibrate. One thing that makes me a little suspicious of my own
results: the coefficients here land on clean integers (weather at 3/5/7/10,
traffic at 5/10). Real data is rarely that tidy, so I'd expect the next dataset
to be messier than this one.

## 3. Tooling and process

I used Claude (through Claude Code) for most of the code here: the analysis
scripts, the modelling package, the API. The SQL is mine, and so is this
document. I decided what to test and what counted as proof, and I made every
headline number reconcile against something computed a second way. That wasn't
ceremony. It caught five cases where generated code was wrong in a way that
still ran fine, and three of those had already made it into a draft of a report.
The lesson I took is that the review step is the whole job when you work this
way.

## 4. The finding that mattered most

That the noise is a random *pace*, not an ordinary error. Once I saw that the
spread grows with distance because each delivery draws its own speed, and that
the speed sits on a bounded band, most of the other decisions stopped being
opinions. It told me to weight rows by inverse variance, to rank on MAE instead
of RMSE, and to quote a bounded range instead of a 95% interval. That last one
genuinely surprised me. A 95% interval assumes a tail, and this error doesn't
have one. Quoting a confidence interval here would have looked more
sophisticated and been more wrong.

I also think it's worth proving a feature is useless instead of reading it off
an importance chart. Time of day and vehicle type fail an actual F-test here.
And the reverse trap is real too: snow has the biggest coefficient in the model
and almost the lowest importance, only because it's rare.

## 5. Getting it to production

What exists is the artifact and a working API prototype ([api/README.md](api/README.md)).
The model saves as one self-describing file and serving re-derives nothing, so
the served prediction can't drift away from the trained one. What's missing is
containerisation, auth, real logging, and load testing.

Beyond that, the thing I'd build first is a feature store for live weather and
traffic, since an unknown weather field costs about seven minutes of over-quote
under the current policy. Then a way to *detect* incidents while a delivery is
running, because the analysis says pretty clearly that you can't predict them
beforehand. And honestly, the most valuable thing left isn't accuracy at all.
The model is already at about 99% of the ceiling the noise allows, so there's
nothing left to squeeze there. What's left is what you promise the customer and
what you do when a delivery goes wrong.
