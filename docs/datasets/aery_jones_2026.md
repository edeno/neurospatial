# Aery Jones et al. (2026): mouse entorhinal cortex and CA1 on an X-maze

**The question.** When a mouse pauses at one reward port, does its medial
entorhinal cortex represent the other places that matter for the task? Each day
the mice ran 100 trials on an X-shaped maze: take a small reward in one of the
two west arms (the sample), then choose the east arm that matches it (days 1
to 10) or the opposite one (days 11 to 20). This dataset has hundreds of
Neuropixels units per session, position, head direction and one LFP channel per
probe over twenty days of learning, so it suits place and grid-like coding on a
branching track, decoding of position during pauses, and changes over days.

| | |
| --- | --- |
| Dataset id | `aery_jones_2026` |
| Animal and region | mouse (12 animals), medial entorhinal cortex; dorsal hippocampus too in six of them |
| Apparatus | X-maze: four 50 cm arms with a reward port at each end, joined by a centre arm, 130 cm from port to port |
| Archive | DANDI 001701, version 0.260120.0303 (CC-BY-4.0); NWB files of 13 to 104 MB, 6.2 GB in all |
| Sessions | 218, one per mouse and day, 117 to 851 units each. One is checked by hand: the default `sub-BaggySweatpants_ses-BaggySweatpants-DY07-g1` (402 units, 276 in medial entorhinal cortex) |

<!-- docs-test: run -->
```python
from neurospatial.datasets import catalog

sessions = catalog().query("dataset == 'aery_jones_2026'")
sessions[["session", "n_units", "size_bytes", "verified", "default"]].head()
```

<!-- docs-test: skip needs a download -->
```python
from neurospatial import compute_spatial_rates
from neurospatial.datasets import load

rec = load("aery_jones_2026")
mec = rec.units["brain_region"] == "Entorhinal area medial part dorsal zone"
rates = compute_spatial_rates(
    rec.env,                                     # the maze, linearized, 2 cm bins
    [train for train, keep in zip(rec.spike_times, mec) if keep],
    rec.times,
    rec.positions,
    epochs=rec.params["analysis_epochs"],
    min_speed=rec.params["min_speed"],
)
ports = rec.env.regions                          # northwest_port, southwest_port, ...
theta, lfp_times = rec.lfp.fetch()               # one channel in MEC, µV, 625 Hz
```

A session id is the file's name up to `_behavior+ecephys`; its `DY<nn>` is the
day on the maze. Sixty-one sessions are refused by the units check because
their position clock is wrong (see "Watch out"). To load one anyway:

<!-- docs-test: skip needs a download -->
```python
rec = load(
    "aery_jones_2026",
    session="sub-Payne_ses-Payne-DY01-g0",
    accept_failed_checks=("units",),
)
```

## What was recorded

The paper (Aery Jones, Low, Cho & Giocomo 2026, Nature Neuroscience) records
from superficial medial entorhinal cortex with one Neuropixels 1.0 probe (six
mice) or from medial entorhinal cortex and dorsal hippocampus with two 4-shank
Neuropixels 2.0 probes (six mice). Its Results and Methods describe:

- the maze: a "130-cm X-maze with 20-cm walls and local cues above the ends of
  each arm". Each arm is a 40 cm segment and a 10 cm reward segment; the
  centre arm is 30 cm in the paper's figure;
- a trial: a door opens "to allow access to either the northwest or southwest
  arm"; after the mouse takes a small reward there, both east doors open, and
  the correct east port gives a larger reward;
- a day: "100 trials at 4–5 trials per minute ... with the sample arm switching
  every ten trials", "starting with ten trials with the southwest door open";
- the schedule: match-to-sample on days 1 to 10 and nonmatch-to-sample on days
  11 to 20;
- tracking: green and red LEDs on the headstage holder, filmed from above at
  "60 frames per second" and labelled with DeepLabCut. "Position, head direction
  and speed were separately smoothed with a Hanning filter of length 15 frames".

Each file holds the units with the electrode each is assigned to, the electrode
table with a brain area per electrode, position, head direction, and one LFP
channel per probe. The files hold no trials, rewards or door times.

## Units and conversions

| What the loader did | Basis | Evidence |
| --- | --- | --- |
| positions: the `position` series as stored, cm; sample times are the series' starting time plus the sample number over its rate | stated | The series' unit is "centimeters" and its frame "(0,0) is bottom left corner". The files hold no time per frame. |
| headings: the `head direction` series as stored, read as radians | inferred | The series' unit says "degrees", but the values lie within ±π in all 218 files. Read as radians, the headings of the six mice with a Neuropixels 1.0 probe lie within 0.3 rad of the direction of movement in all 102 of their sessions. |
| `units`: `peak_channel` is the electrodes-table row the file gives each unit and `electrode_group` the group it names; `brain_region` is that row's `location` in a file with one probe, and missing in a file with two | stated | The file's units and electrodes tables. |
| epochs: `tracking` (first to last position sample) and `before_tracking` (0 s to the first position sample) | inferred | Each LFP series starts at 0 s and the first spike falls in the first 0.02 s of every file; the position series starts 2.5 to 44 s later. |
| environment: the four arms and the centre arm fitted to the tracked samples, each arm 50 cm from its junction, 2 cm bins, linearized with 15 cm between arms that do not touch; the ports as point regions | inferred | The files hold no maze geometry. Each arm's axis is the principal axis of its samples, and a junction is where the two arms of a side cross. On the default session the samples' 99.5th percentile reaches 48.4 to 50.5 cm along the arms, against the paper's 50 cm. The fitted junctions are 19.0 to 24.6 cm apart over the 218 sessions (21.9 cm on the default), not the paper's 30 cm: the tracked head cuts the corners. |
| environment: `track_width`, the 99% quantile of the samples' distance from the fitted maze (6.5 cm on the default session) | inferred placement | No source read states the corridor's width. About 1% of the tracked samples lie outside the environment by construction. |
| `rec.lfp`: one channel per probe at 625 Hz, as stored, in µV | inferred | Each LFP series says unit "volts" with conversion 1e6, which would make the stored values (standard deviation 30 to 400) tens of megavolts. The authors' code writes the conversion with the comment "microvolts". |

The sampling rate (60 Hz) is **stated** by the paper. The position span (80 to
105 cm along the longer axis) is **inferred** from the 218 files, because the
paper does not give the angle between the arms.

The compass names are taken from the file's frame: east is +x and north is +y.
On the default session the mouse comes within 10 cm of a west port 102 times,
in runs of 9, 10, 10, 10, 10, 11, 10, 10, 11, 10 and 1 at one port, starting
with the southwest port. The east ports are visited in short irregular runs.
This is the paper's task: the sample arms are in the west and switch every ten
trials.

## Watch out

- **No trial table.** The dandiset's description lists "trial information", but
  none of the 218 files has one: `rec.trials` is `None`, and there are no
  reward, nose-poke or door times. Which arm was the sample, and whether the
  choice was correct, can only be worked out from the path.
- **The position clock is wrong in 61 sessions.** The files store one rate for
  the camera and no time per frame, and the authors' code truncates that rate
  to a whole number of Hz. Every session of three mice (Franklin, Lamarr and
  Payne, filmed with a different camera) is stored at 51 Hz, and three other
  sessions (AppleBottom DY16 and DY19, StickPin DY03) at 59 Hz. In all 61 the
  position samples run on for 6 to 58 s after the last spike, which a camera
  timed on the neural recording's clock cannot do. In two 51 Hz sessions the
  units' spatial information is highest when the frames are spaced at 51.7
  per second (0.70 against 0.24 bits/spike, and 0.54 against 0.18). The checks
  refuse these sessions; the loader does not correct the clock, because the
  true frame times are not in the files. With `accept_failed_checks=("units",)`
  the positions fall behind the spikes by a lag that grows through the session,
  so rate maps and decoding are smeared along the path.
- **The 60 Hz sessions are close, not exact.** On the default session the mean
  spatial information is highest between 60.010 and 60.025 frames per second
  (0.300 to 0.305 bits/spike, against 0.285 at the stored 60.000): a lag of 0.2
  to 0.5 s by the end of the 21-minute session.
- **Units cannot be assigned to a probe in the 104 two-probe files.** Each of
  these files has two probes of 384 electrodes, but gives every unit to
  `probe_0` with electrodes-table rows 0 to 383. The paper analyses both
  entorhinal and CA1 units from these mice. The authors' code uses a unit's
  peak channel on its own probe as the electrodes-table row, so a unit of the
  second probe takes the first probe's row, group and brain area. In these
  files `units["brain_region"]` is missing and `units["peak_channel"]` is a
  channel of an unknown probe. Use a one-probe session where the region
  matters: all sessions of AppleBottom, BaggySweatpants, StickPin,
  StrappyReeboks, TopCoat and TopHat. Lamarr's files from day 8 on have one
  probe too, but their position clock is wrong (above).
- **Head direction does not follow movement in 116 sessions.** While the mouse
  runs, heading minus the direction of movement has a spread of 7 to 14
  degrees in the 102 sessions of the six mice with a Neuropixels 1.0 probe,
  and 48 to 91 degrees in the 116 sessions of the six mice with Neuropixels
  2.0 probes, whose LEDs sit on a different implant. No source read says how
  their head direction relates to the head. In eight of TopCoat's sessions the
  heading follows movement with an offset of 0.20 to 0.28 rad. The summary of
  each session says which case it is; the values are kept as stored.
- **One session's LFP is another day's.** The LFP in
  `sub-AppleBottom_ses-AppleBottom-DY09-g1` equals day 8's sample for sample
  over the first 60 s, and runs 2,450 s in a session whose spikes stop at
  1,769 s. `rec.lfp` is `None` for that session.
- **The LFP is one channel per probe**, the one the paper analysed: "the
  channel that consistently over days contained active cells and had the
  highest theta power (MEC) or most SWRs (CA1)". The channel's name gives the
  probe and channel (`probe_0_channel_163`); `rec.lfp.ripple_channels` names
  the hippocampal channel in a two-probe file and is empty in a one-probe
  file. The filter is stated three ways: the files say "2nd-order Butterworth
  0.5-300Hz", the paper's Methods a 3rd-order Butterworth at 0.1 to 500 Hz, and
  its Data availability "0.1-300-Hz filtered LFP".
- **Which arms are the sample arms is stated two ways.** The paper's Results
  put the sample arms in the west. Its Methods first say "one of the east doors
  was opened ... Then, both west doors would open", then "starting with ten
  trials with the southwest door open". The default session's path agrees with
  the Results (see above).
- **Units outside the brain.** In 50 sessions some units sit on electrodes the
  file locates in "Above brain" or "root". The paper says its site assignments
  "were coarsely adjusted over days". The default session has one such unit.
- **Missing days.** Eight mice have 19 sessions, with one day absent, and
  TopHat has six (days 1 to 6). The paper excluded sessions with acquisition
  errors, and one mouse after day 6 for probe failure.

## Analysis choices

`rec.params`: `bin_size` 2 cm, the paper's linearized position bin; `min_speed`
2 cm/s, the paper's threshold for movement; `analysis_epochs` the tracked span;
`dt` 0.25 s, the loader's choice (the paper's decoder uses 2 ms bins);
`train_epochs` / `test_epochs` the alternating 60 s blocks of the tracked span.

## Results from the paper

No result of the paper has been reproduced from these files.
The paper's numbers are means over mice of per-session values, shown as plotted
points, and its central results rest on a state-space decoder of linearized
position in 2 ms bins and on trial outcomes. The files hold no trial table, and
one session's number cannot be checked against a mean over twelve mice.

## Cite

Aery Jones EA, Low IIC, Cho FS, Giocomo LM (2026). Entorhinal cortex represents
task-relevant remote locations independently of CA1. Nature Neuroscience.
<https://doi.org/10.1038/s41593-026-02232-0>

Data: Aery Jones, Emily; Low, Isabel; Cho, Frances; Giocomo, Lisa (2026) Aery
Jones et al (2026) Entorhinal cortex represents task-relevant remote locations
independent of CA1 (Version 0.260120.0303) [Data set]. DANDI Archive.
<https://doi.org/10.48324/dandi.001701/0.260120.0303>
