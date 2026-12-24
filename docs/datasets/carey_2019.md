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
| LFP: stored values x `ADBitVolts` x 1e6, in microvolts, 2 kHz, negated where the header says `InputInverted True` | stated | Each `.ncs` header, and Neuralynx's [Cheetah Reference Guide](https://neuralynx.com/documents/CheetahReferenceGuide.pdf) on `-SetInputInverted`: "Cheetah will automatically invert incoming AD data before it is processed". On the default session the times equal the paper's candidate file |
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
- **LFP polarity differs from the lab's code.** In the default session all 16
  tetrode channels (`CSC*`) were stored inverted and the 4 reference channels
  (`HS*R*`, one of them `rec.params["theta_channel"]`) were not. The loader undoes
  this for each file, so every channel is the voltage at its input and phases can
  be compared between channels. The lab's `LoadCSC.m` ignores the field: its
  tetrode LFP has the opposite sign, and its theta phase is half a cycle away.
  Ripple detection uses power, which has no sign.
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

## Results from the paper

What neurospatial reproduces of the paper on these recordings, and what it
does not, is in
[neurospatial-reproductions](https://github.com/edeno/neurospatial-reproductions/blob/main/docs/carey_2019.md).

## Cite

Carey AA, Tanaka Y, van der Meer MAA (2019). Reward revaluation biases hippocampal
replay content away from the preferred outcome. Nature Neuroscience 22, 1450-1459.
<https://doi.org/10.1038/s41593-019-0464-6>

Data: van der Meer, M. (2017) MotivationalT: extracellular tetrode recordings from
the dorsal CA1 area of the hippocampus in behaving rats [Data set]. DataLad.
<http://datasets.datalad.org/?dir=/labs/mvdm/MotivationalT>
