# Carey et al. (2019): rat CA1 replay on a food-or-water T-maze

**The question.** When a rat's motivation changes from food to water, does
hippocampal replay move toward the outcome it now wants? These are tetrode
recordings from dorsal CA1 of four rats over six days each, on a T-maze with
food on the left and water on the right, with long rests before, during and
after the task. The rat was restricted of food or of water overnight, so the
same maze had a different value each day. The session suits replay on two
trajectories that share a stem, and detection tested against the authors' own
events.

| | |
| --- | --- |
| Dataset id | `carey_2019` |
| Animal and region | Male Long-Evans rats R042, R044, R050, R064; dorsal CA1 |
| Apparatus | Elevated T-maze, a stem and two arms of about 334 cm from start to reward (257 cm for R042, which had no start platform yet), with rest pedestals beside the arms |
| Archive | DataLad `labs/mvdm/MotivationalT` (ODC-PDDL-1.0): one folder of loose files per session, about 240 to 300 MB each to load, 20 MB per LFP channel on request |
| Sessions | 24, the paper's 19 and five it left out. One is checked by hand: the default `R050-2014-03-29` (72 units, 30 rated good, 42 questionable) |

<!-- docs-test: run -->
```python
from neurospatial.datasets import catalog

sessions = catalog().query("dataset == 'carey_2019'")
sessions[["session", "n_units", "size_bytes", "verified", "default"]].head()
```

<!-- docs-test: skip needs a download -->
```python
from neurospatial import compute_spatial_rates
from neurospatial.datasets import load

rec = load("carey_2019")
rates = compute_spatial_rates(
    rec.env,
    rec.spike_times,
    rec.times,
    rec.positions,
    epochs=rec.epochs["matched_left"],
    min_speed=rec.params["min_speed"],
    method="binned",
    bandwidth=rec.params["bin_size"],
)

samples, times = rec.lfp.fetch(rec.lfp.ripple_channels[:1])  # the paper's channel
```

## What was recorded

Each day had three parts. The rat rested on a terracotta flower pot for 20 to 30
minutes (`rec.epochs["prerecord"]`), ran 40 minutes of the task (`"task"`), and
rested 5 to 15 minutes more (`"postrecord"`). In the task it ran from the stem
to the choice point and turned left for food pellets or right for sucrose water,
then was moved to a pedestal beside that arm until the next trial
(`"rest_left_pedestal"`, `"rest_right_pedestal"`). A barrier at the choice point
forced some trials down the unfavoured arm, so that place fields could be
estimated on both.

`rec.trials` has `arm` (`L` or `R`) and `bad`. `rec.events` holds the photobeam
and dispenser events, named as the lab's `getEvents_Tmaze.m` names them, and
`hand_labelled_swr`, the 50 ripples (150 in one session) someone marked by hand,
80 ms each. `rec.params["restriction"]` says what was withheld that day,
`"layout"` where the food was, and `"in_paper"` whether the paper used the session.
`rec.epochs["matched_left"]` and `["matched_right"]` are equal numbers of each
side without the bad trials, by the paper's code (`GetMatchedTrials.m`). When
both sides have the same number of good trials, the code keeps every trial of
each side, bad ones included, and so does the loader. In the 24 sessions this
happens only on R042-2013-08-18, which has no bad trials.

Sources read: the paper and its supplement (Nature Neuroscience 22, 1450-1459);
the archive's `README.txt` and `datapackage.json`; the files; the paper's code
(github.com/vandermeerlab/papers at 3aebc8e) and the lab's code it pins
(github.com/vandermeerlab/vandermeerlab at ad0bbd4), read and not run.

## Units and conversions

| What the loader did | Basis | Evidence |
| --- | --- | --- |
| spike times: `.t` and `._t` big-endian `uint32` / 10,000, in s | stated | Each file's header: tenths of a millisecond. The two extensions are `units["quality"]`, `good` and `questionable` |
| positions: pixels / `keys.m` `convFact`, in cm | stated | `keys.m`, and the authors' trajectories in pixels and cm differ by exactly these factors |
| frames with x or y 0 are NaN | stated | 0 is the file's own mark for no detection, which the lab's `LoadPos.m` drops by default |
| LFP: stored values x `ADBitVolts` x 1e6, in microvolts, 2 kHz | stated | Each `.ncs` header. On the default session the times equal the paper's candidate file |
| environment: the T-maze from the authors' drawn left and right trajectories, 3 cm bins | stated | `metadata.coord`, against `keys.m`'s lengths |
| `track_width`: twice the 99% quantile of trial samples' distance from the track | inferred | A placement tolerance, 54.7 cm on the default session, 38 to 118 cm over the sessions. No source states the track's width, and trials include moments off it |
| 48 spike files of `R064-2015-04-23` read as 64-bit | inferred | Their headers do not say so, but every other 32-bit word is 0 |

The sampling rate is the header's 29.97 Hz; frames are a median 33.1 ms apart, or
30.2 Hz, on the default session. The stated span is `keys.m`'s `realTrackDims`, 185
cm, within 30%, since the head and the pedestals reach past the maze.

## Watch out

- **Zeros become NaN here.** Other datasets keep samples at (0, 0) as stored. In
  this format 0 means no detection, so frames with a 0 are NaN: 3.7% of the
  default session.
- **Most of a session is off the track.** The rat rests on a pot or pedestal 30 to
  50 cm from the track, so 62.8% of the default session's tracked samples fall in
  no bin. `rec.env` is the track only; the summary's generic words about head
  spread do not apply to these samples.
- **Questionable units.** `._t` clusters are the lab's rating of 5, "questionable".
  The paper's code loads them for detection and decoding, and its "at least 40
  cells" needs them. Filter on `units["quality"]` if you want the others.
- **Which ripple channel.** `keys.m` lists `goodSWR`, best first, but in 3 of the 24
  sessions, this one among them, the paper's candidate file names another of
  them. `rec.lfp.ripple_channels` starts with the candidate file's channel.
- **Mirrored plots.** Positions are on the camera's axes, whose y runs down the
  image. With y up, a plot puts the left (food) arm on the rat's right.
- **No headings.** The tracker's angle field does not follow movement: minus the
  direction of movement it has a median spread of 74 degrees.
- **The LFP lags the spikes by about 2 ms.** The headers state a 1984 us filter
  delay with compensation disabled. Neither the lab's code nor the loader
  removes it.
- **R042's spikes are cut.** The spike files leave out the times the rat ate;
  `rec.epochs["spikes_kept"]` holds what is left, so a silence outside it is not
  silence. R042 was also recorded referenced to ground, and its stem is shorter.
- **R044's headstage came off.** `rec.epochs["headstage_attached"]` holds the
  attached time, and in three sessions `"headstage_attached_by_hand"` the file
  the paper's detection also used. The paper kept only two of its six sessions.
- **A session is about a hundred files.** They are fetched one at a time. The
  archive is one server, so do not fetch from it in parallel.

## Analysis choices

| `rec.params` | Value | Source |
| --- | --- | --- |
| `bin_size` | 3 cm | the paper: "approximately 3 cm per bin", for `rec.env`. `trajectory_environment` cuts a trajectory into 111 bins of equal length along the drawn path: about 3 cm, 2.3 cm on R042's shorter paths. The paper's code bins the index of the nearest drawn point, scaled to `pathlength`, which gives equal bins only when the drawn points are evenly spaced. They nearly are for R044, R050 and R064 (0.37 to 0.42 cm apart; the two binnings stay within half a bin). R042's are 0.34 to 0.54 cm apart, so the code's bins there are 2.1 to 2.8 cm and ours lie up to 4.0 bins from them (`test_r042s_drawn_points_are_unevenly_spaced`). This binning is not changed |
| `min_speed` | 5 cm/s | the run gate of the paper's code; its text says about 4 cm/s. Its code's detection gate is 10 pixels/s, 3.4 to 4.2 cm/s by axis and rat |
| `pathlength` | from `keys.m` | the length the paper's code scales each trajectory to, cm |
| `dt` | 0.25 s | our choice, for held-out decoding of running |
| `analysis_epochs` | the trials | |
| `train_epochs`, `test_epochs` | even and odd trials | held-out decoding |

## Validation against the paper's events

The paper's code ships its candidate events, one file per session, and each
stores the paper's joint score sample by sample. Its repository's license speaks
of software and not of data, so the files are not redistributed; a test downloads
one. So detection can be checked before any event logic.

Run on the default session, `CSC03a`, with the 50 hand-labelled SWRs:

| Step | Result |
| --- | --- |
| Our joint score against the stored one | r = 0.9999997; 99.99% of samples above 4 agree |
| `literature_methods.carey_2019` as packaged | 1,328 events against the paper's 1,654; 73.5% of the paper's overlap ours, 91.6% of ours overlap the paper's |
| With the paper's theta channel only | 1,363; 78.3% and 95.0% |
| With the paper's speed only | 1,632; 92.9% and 94.1% |
| With both | 1,678; 98.6% and 97.2% |

The score matching says the data are read right and that these 50 examples build
the published template. The gap is in two inputs, not in the score:

- **Speed, the larger part.** The paper's `dxdt.m` picks an adaptive window up to
  1 s, then smooths by 0.5 s, and thresholds 10 pixels/s. The session speed given
  to the detector is smoothed by 0.1 s, against 4 cm/s, so it crosses the
  threshold more often: of 4,628 events above the score threshold, 1,974 survive
  it against 2,516.
- **Theta channel.** `ripple_detection`'s `carey_2019` filters theta from the
  ripple channel; the paper's code uses `goodTheta`, here the reference channel
  `HS1R2`.

Nothing was tuned. Use the packaged method as it is and expect fewer events, or
pass the paper's two inputs to `Carey_candidate_detector` as
`tests/datasets/test_carey_2019.py` does.

## Worked result

**Status: tested against chance (level B). Not met: 40 sequences against a null 95th
percentile of 60.2.** This check finds 6.2% of planted replay in this session, so it
cannot show whether these events hold replay. It tests the detection and decoder, and
it is not a number of the paper, which states no count for one session.

The analysis follows the paper's code where the code and the text differ, since the
code made the published numbers.

| Step | The paper's text | Here, from its code |
| --- | --- | --- |
| Run gate for rate maps | about 4 cm/s | 5 cm/s |
| Rate maps | raw rates smoothed by a 1-bin kernel | spike counts and occupancy each smoothed by a Gaussian of 1 bin SD, then divided, as `TuningCurves.m`: `compute_spatial_rates(method="gaussian_kde")` |
| Poisson exposure | not stated | 5 ms for the 25 ms counts, as `DecodeZ.m` |
| Position bins | about 3 cm | 111 over each drawn path: 2.76 and 2.86 cm on this session, 2.3 cm on R042 |
| Largest step of a sequence | 40 cm | 13 bins, 17 for R042 |

`gaussian_kde` weighs two bins by the straight-line distance between their centres;
the code weighs them by the number of bins between them along the path. The two
differ only where the drawn path bends. On this session's own counts and occupancy,
of the cell-bin rates above a thousandth of the cell's peak, 253 of 1,751 (left) and
304 of 2,194 (right) differ from `TuningCurves.m`'s by more than 1%. The package's
default, `diffusion_kde`, spreads along the track by a heat kernel, whose shape at a
one-bin bandwidth is not the code's Gaussian: 1,555 and 1,930 of them differ. The track's
ends do not matter: no occupancy lies within 7 bins of them. Before this change the
route smoothed the raw rates (`method="binned"`), as the paper's text says, and not
counts and occupancy apart, as its code does.

The whole session is counted in 25 ms windows stepped by 5 ms, on each trajectory's
own units. As in `MakeQfromS.m`, each unit's 5 ms counts are first smoothed by a
Gaussian of 2 ms SD, and the summed values are decoded with `fractional_counts=True`.
Windows with at least 4 active cells, counted from the raw spikes, are decoded, and
`replay_segments` finds sequences of at least 10 of them within each contiguous run, with the
preset `CAREY_2019`'s rules in the code's bins. Then, in the
code's order, each side keeps sequences that overlap a candidate and last at least
50 ms, and loses any that overlap the other side's. One step is not applied: the
paper's identity-shuffle filter, because in `Generate_DecSeqShuf.m`
`shuf_Q(shuf_mask)` uses row numbers as linear indices, so every shuffled time bin is
read from the session's first bin.

The criterion and both nulls were fixed in writing for events, before any decode.
The count moved to sequences before this count was seen, with the same draws and
seeds. Event counts of an earlier route at 4 cm/s had been seen by then. The spike
density was added later, once `decode_position` could take it, and written down before
it ran. By then the count without it had been seen: 43 against 45.6, also not met. The
criterion, nulls and draws did not change. Every count on this page was measured again
when `decode_position` stopped raising rates below 1e-10 Hz (see
[Against the authors' code](#against-the-authors-code)): 41 against 55.45 and 8.1, not
met. They were measured once more when the rate maps changed from smoothing the raw
rates to smoothing counts and occupancy apart, as `TuningCurves.m` does. That change
follows the paper's code; it came after both earlier results had been seen, and the
criterion, nulls and draws stayed the same.

| | Sequences | 95th percentile, 20 draws |
| --- | --- | --- |
| Our 1,328 candidates | 40 (11 left, 29 right) | |
| Maps fitted with each unit's spikes shifted | 25 to 64, median 41 | 60.2 |
| Decoded spikes all shifted by one offset | 2 to 10, median 6 | 10.0 |
| The paper's 1,654 candidates | 47 (14 left, 33 right) | 78.0 and 10.0 |

The criterion is not met. The count exceeds the second null and not the first, on
our candidates and on the paper's. The first null keeps each event's burst and
breaks only which place each cell codes, so a count of this size is what these fixed
rules give without that code: a 50 ms sequence is about two independent 25 ms
windows. The criterion asks about sequences, the count the paper makes.

Against the paper: Supplementary Fig. 6 gives 429 sequences for R050's six sessions,
with no figure per session. Here the 40 are 11 left and 29 right, a left share of
0.28 on a food-restricted day, where the paper's mean over food-restricted sessions
is 0.35. The first null gives a median of 0.38, so this one session says nothing
about that finding.

**What the number can say.** `scripts/reproductions/carey_2019/planted_recall.py`
planted replay into each of the 1,328 candidates,
once on each trajectory. Every spike kept its time. Within the candidate, the cell
of each kept unit's spike was drawn from that side's rate maps along a real running
path played 15 times faster. Each was then judged by the route above.

| Planted into the 1,328 candidates, each side | Judged replay |
| --- | --- |
| Sweep along a path | 166 of 2,656, 6.2% |
| Stays in one place | 174 of 2,656, 6.6% |
| No position content | 149 of 2,656, 5.6% |

Before the two sides are compared the sweep is 10.4%: a planted sequence that also
decodes on the other side is removed. Recall depends on length: 0.3% of sweeps under
60 ms are judged (4 of 1,440), 7.6% from 60 to 90 ms, and 25.5% at 90 ms or more (99
of 388). The path stays inside the candidate, the median candidate is under 60 ms,
and the rule needs 50 ms of it, so a real sequence that runs past its candidate's
ends is not what this measures. This judge passes about one known replay in sixteen
at these spike counts, and it passes a stationary event as often. The real
candidates' 3.0% is no more than events with no content pass. It is not a rate of
replay, and a low share is not evidence that replay is absent. This is a limit of
the number, not a measurement of these rats: planted events come from the model the
decoder assumes, and compression 15 is a choice.

### Across the paper's 19 sessions

An exploratory run, with no criterion: the same analysis on the paper's own
candidates in each of its sessions. It was written down before those sessions ran,
and moved to this route before these counts were seen. `carey_2019.ACROSS_SESSIONS`
holds the numbers; `scripts/reproductions/carey_2019/across_sessions.py` computes them,
and a test pins the observed ones. They were measured again when the rate maps changed
to smooth counts and occupancy apart and R044's attached time to follow `TSDtoIV.m`.
Before that they were 3,661 in all, z = -2.76, and 17 of 20 null draws reached the
observed difference; the reading below did not change. R042's bins lie up to 4.0 bins
from the code's (see the analysis choices). On R064-2015-04-23 the 5 ms grid starts at
each side's first spike. The code's starts at 0 s, because `LoadSpikes.m` reads that
session's 48 64-bit spike files as 32-bit and adds a spike at 0 s before each; that
misread is not copied here. With the code's phase the session gives 133 left and 192
right sequences instead of 132 and 186.

| | R042 | R044 | R050 | R064 |
| --- | --- | --- | --- | --- |
| Sequences here | 1,271 | 105 | 441 | 2,040 |
| The paper's sequences (Supplementary Fig. 6) | 1,257 | 95 | 429 | 1,999 |
| Events with a sequence on one side, the old count | 1,206 | 105 | 430 | 1,927 |

In all 3,857 against the paper's 3,780, without the step named above. With each
unit's spikes shifted before fitting the maps, the same total is 2,984 to 3,937 over
20 draws, median 3,393.5, and one draw reaches the observed total. So most of it is
what the rules find anyway. Four of the 19 sessions pass the 95th percentile of
their own null.

The left share looks like the paper's main finding and is not a reproduction of it.
It is 0.39 on food-restricted days and 0.59 on water-restricted days (the paper: 0.35
and 0.57), z = -2.30 with the labels permuted (two-sided p = 0.016), and it correlates
-0.62 with the share of left trials (the paper: -0.54). But the shifted maps give as
large a difference: a median of -0.29 against the observed -0.20, and 18 of 20 draws
reach it. The left share follows the share of kept units on the left (r = 0.87; 44% on
food days, 54% on
water days), and this analysis keeps units per side as the paper's code does. Why the
kept units follow the restriction was not established. So this analysis cannot tell
that shift from a bias of the decoder.

All of this is measured on our analysis. This page does not assess the paper's own
finding.

## Against the authors' code

The authors' MATLAB code runs in Octave (`scripts/reproductions/carey_2019`, with a
README). `against_authors.py` there computes every number of this section, and
`tests/datasets/test_carey_2019_authors.py` checks those of the default session. Without the identity-shuffle filter it finds 3,657 sequences on the paper's
candidates in the 19 sessions, against the paper's 3,780. A line-by-line Python port,
`tests/datasets/carey_authors_route.py`, reproduces every one of them, and a realdata
test checks this. The port lets each step be swapped for neurospatial's on the same
preprocessing: the same units, tuning curves, smoothed counts and decoded rows.

| Route, on the paper's candidates in 19 sessions | Sequences | Identical to the code without the tie | The tie-free code's sequences overlapped |
| --- | --- | --- | --- |
| The authors' code | 3,657 | 2,693 | 2,889 of 3,758 (77%) |
| The authors' code, bin-1 tie removed | 3,758 | all | all |
| `decode_position` and `replay_segments` | 3,628 | 2,941 | 3,218 of 3,758 (86%) |

The first two rows differ by a bug in the code. A position bin the rat never occupied
has a NaN tuning curve, and `DecodeZ.m`'s `nansum` gives it a likelihood of exactly 1.
So a time bin whose occupied bins all score below 1 decodes to the first unoccupied
bin, bin 1. Neurospatial leaves unoccupied bins out of the prior instead.

Between the last two rows the decoders agree in 97.5% and 98.0% of rows (left and
right, R050-2014-03-29). Every row where they differ, 769 left and 897 right, has the
same cause. An active cell has exactly zero rate at neurospatial's MAP bin, and its
count there is only the tail of the 2 ms spike density, a median of 1e-87 (left) and
3e-67 (right). `DecodeZ.m` raises the rate to the count, and `0 ^ 1e-87` is 0, so
that bin is ruled out. In the Poisson likelihood a
count that small adds almost nothing, and neurospatial decodes it that way. On this
session the sequence step agrees too. On neurospatial's MAP, `replay_segments` finds
171 left and 295 right sequences and `DecSeqDetectZ.m` 109 and 194, but every one
that differs is under 50 ms: both find the same 100 left and 182 right sequences of
50 ms or more.

`decode_position` used to raise every rate below 1e-10 Hz to 1e-10 Hz. That changed
39% of the left tuning curves' cell-bin rates on this session and 35% of the right,
since a Gaussian-smoothed field falls far below 1e-10 Hz away from its peak, and it
moved the MAP bin in 1,736 of 31,439 decoded rows (5.5%) left and 2,314 of 45,495
(5.1%) right. With that floor, the last row was 3,307 sequences,
1,699 identical and 63% overlapped. Now the floor only replaces exact zeros, so the
decoder uses the rates it is given.

## Cite

Carey AA, Tanaka Y, van der Meer MAA (2019). Reward revaluation biases hippocampal
replay content away from the preferred outcome. Nature Neuroscience 22, 1450-1459.
<https://doi.org/10.1038/s41593-019-0464-6>

Data: van der Meer, M. (2017) MotivationalT: extracellular tetrode recordings from
the dorsal CA1 area of the hippocampus in behaving rats [Data set]. DataLad.
<http://datasets.datalad.org/?dir=/labs/mvdm/MotivationalT>
