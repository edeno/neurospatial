# Huszár et al. (2022): mouse CA1 on a figure-eight maze, with sleep and ripples

**The question.** Which hippocampal sequences do sharp-wave ripples carry while a
mouse pauses on a maze, and in the sleep around it? These mice ran spatial
alternation on a figure-eight maze for water, between hours of rest in the home
cage, with up to 376 CA1 units recorded at once. Each file holds the units, the
position, the trials, the sleep states and the ripples, so it suits place fields
on a maze with two loops, ripple-triggered analyses, awake replay and sleep
reactivation. Yang et al. (2024) reused these data for "Selection of experience
for memory by hippocampal sharp wave ripples".

| | |
| --- | --- |
| Dataset id | `huszar_2022` |
| Animal and region | mouse (11 animals with units here), hippocampus CA1 |
| Apparatus | 79 x 79 cm figure-eight maze raised 61 cm above the ground, between rest in the home cage; some sessions add a second maze |
| Archive | DANDI 000552, version 0.230630.2304 (CC-BY-4.0); NWB files of 41 MB to 2.5 GB |
| Sessions | 65, those with units and position. One is checked by hand: the default `sub-e14-2m2_ses-e14-2m2-201019` (113 units). The other 39 `behavior+ecephys` files hold ripples and sleep states only, and are not offered |
| LFP | 12 sessions, in a sibling `-raw_ecephys` file of 5.6 to 184 GB: read one channel by byte range |

<!-- docs-test: run -->
```python
from neurospatial.datasets import catalog

sessions = catalog().query("dataset == 'huszar_2022'")
sessions[["session", "n_units", "size_bytes", "verified", "default"]].head()
```

<!-- docs-test: skip needs a download -->
```python
from neurospatial import compute_spatial_rates
from neurospatial.datasets import load

rec = load("huszar_2022")
rates = compute_spatial_rates(
    rec.env,                    # the figure eight, both loops closed
    rec.spike_times,
    rec.times,
    rec.positions,              # camera (x, y), cm
    epochs=rec.params["analysis_epochs"],
    min_speed=rec.params["min_speed"],
)
ripples = rec.events["ripples"]      # (n, 2) [start, stop) in s, the file's table
peaks = rec.events["ripple_peaks"]
nrem = rec.epochs["nrem"]            # the file's sleep scoring
linear = rec.linearized              # the file's 0 to 222 cm loop; see Watch out
```

## What was recorded

Huszár et al. (2022, Nature Neuroscience; read on PubMed Central, PMC10807234)
birthdated CA1 pyramidal cells in utero and recorded them with silicon probes in
freely moving adult mice. Nine mice ran "a spatial alternation task in a
figure-eight maze", "a customized 79 x 79 cm2 figure-eight maze ... raised 61 cm
above the ground". They were "shaped to visit alternate arms between trials to
receive a water reward in the first corner reached after making a correct
left/right turn", with "a 5-s delay in the start area" between trials.

Yang et al. (2024, Science; Supplementary Materials read) add: "animals spent
~120-min in the homecage before running on the maze and another ~120-min in the
homecage afterward", and "head-mounted red LEDs" were tracked "at a frame rate of
30-Hz". Yang et al. kept "sessions with more than 150 cells and >20 trials".

Some files hold a second recording, on another maze: the `behavior` module's
description names them (`alternation, linearMaze`, `alternation, alternation`).

## Units and conversions

| What the loader did | Basis | Evidence |
| --- | --- | --- |
| positions: `SubjectPosition` as stored, cm | stated | The series' unit is `cm`, conversion 1, reference frame "Arbitrary, camera", so the axes' handedness is not stated. |
| `rec.linearized`: `LinearizedPosition` as stored, cm; 0 and 222 cm are one place | inferred | The file says only "Linearization of the (x,y) coordinates". On the default session the samples within 5 cm of either end lie a median 3.0 cm apart on the camera. |
| environment: the figure eight's six nodes fitted to the samples of the first alternation recording, seven edges, both loops closed, 2 cm bins, `track_width` a placement tolerance | inferred | No source gives the nodes. On the default session the sides fit at about 72 cm against the stated 79 x 79 cm, and the samples span 83 x 83 cm; over the 65 sessions the long edges are 67 to 78 cm. |
| epochs: `maze`, the rows of the file's `epochs` table holding samples, or the tracked span; `alternation` and `linear_maze` by the recordings the file names; `trials`; `awake`, `nrem`, `rem` from `SleepStates` | stated | The file's tables and descriptions. |
| epochs: `off_maze`, the rest of the recording | inferred | Position was tracked only on a maze, and the paper says the animal was in the home cage before and after. |
| trials: the file's table; rows without a time left out and counted | stated | The file's table. Eight sessions have rows with NaN times. |
| events: `ripples`, `ripple_peaks`, `rewards`, `left_rewards`, `right_rewards` | stated | The file's `Ripples` and `RewardEventsEightMazeTrack` tables. Huszár et al. state the detection: `bz_FindRipples` on manually selected channels, 130 to 200 Hz, 5 SD peak, 2 SD edges, 20 to 200 ms. On the default session the table's peak power starts at 5.00 and its durations run 20 to 150 ms, as stated. |
| `units`: `brain_region` CA1; `label` missing; `unit_name`, `clu_id`, `group_id` kept | stated | Both papers record CA1; the file's electrodes say "unknown", and its units table has no cell-type column. |
| `rec.lfp`: samples times the series' conversion, in µV; times from its start and 1,250 Hz | stated | The raw file's `ElectricalSeriesLFP`: conversion 1.95e-07 V, 1,250 Hz. |

The sampling rate (30 Hz) is **stated**. The position span is **inferred**: the
maze is stated, and the 116 cm of the longest second maze comes from the samples,
so a session outside 63 to 139 cm loads with a watch-out.

## Watch out

- **The linear position is a loop.** `rec.linearized` runs along the centre bar,
  around a loop and back, and both loops share its values, so the top and bottom
  arms read the same. Its 0 and 222 cm are one place, and it jumps by 216 cm 62
  times on the default session while the camera moves under a centimetre. A line
  would put neighbours 222 cm apart, so `rec.env` is the 2-D figure eight. Its
  distances run through the junctions.
- **No cell-type labels.** The file does not say which units are pyramidal cells.
  Huszár et al. classified 7,411 putative pyramidal cells and 2,060 putative
  interneurons from waveforms and autocorrelograms, and the waveforms are not in
  these files. In one session 33 units firing above 5 Hz carry 65% of the spikes.
- **Yang et al.'s sessions.** The default session has 113 units, so Yang et al.'s
  analyses did not use it. The summary says so for every session outside their
  rule.
- **Second recordings.** `rec.env` is the figure eight of the first alternation
  recording. A later maze can stand elsewhere or be another shape, and 12% to 54%
  of all samples then lie outside `rec.env`. `params["analysis_epochs"]` holds the
  first recording only.
- **LFP.** Twelve sessions have one, in a raw file of up to 184 GB, so read a
  channel with `rec.lfp.fetch(["ch1"], stream=True)`. No source names the ripple
  channels ("manually selected channels"), so `rec.lfp.ripple_channels` is empty and
  `rec.lfp.fetch()` with no channels raises: name the channels.
  `sub-e16-3m1_ses-e16-3m1-210201` also holds a copy in its own file, whose
  metadata state 30 kHz for a 1,250 Hz series, so the loader reads the raw file's.
  `sub-e16-3m1_ses-e16-3m1-210203`'s raw file holds only the raw voltage.
- **Tracking.** On the default session 13 runs of 11 or more samples repeat, 25 s
  in all, and 1% of samples lie outside the track by construction: its width is
  set from those samples, and a head-mounted LED swings past an elevated track.
- **`is_familiar_maze`.** It changes within one recording on one maze (True for
  the first 2 of the default session's 21 trials), so the loader does not use it.

## Analysis choices

`rec.params`: `bin_size` 2 cm, the loader's choice (Huszár et al. use 1 cm bins
and a 9 cm FWHM Gaussian); `min_speed` 4 cm/s, the loader's choice, which leaves
out stops at the reward corners (Huszár et al. use 1.5 cm/s after a Kalman filter,
Yang et al. "2-5-cm/s"); `analysis_epochs`, the first alternation recording;
`train_epochs` and `test_epochs`, its trials alternating within each visited arm,
since consecutive trials alternate between the arms; `dt` 0.25 s and `replay_dt`
0.02 s.

## Results from the paper

What neurospatial reproduces of the paper on these recordings, and what it
does not, is in
[neurospatial-reproductions](https://github.com/edeno/neurospatial-reproductions/blob/main/docs/huszar_2022.md).

## Cite

Huszár R, Zhang Y, Blockus H, Buzsáki G (2022). Preconfigured dynamics in the
hippocampus are guided by embryonic birthdate and rate of neurogenesis. Nature
Neuroscience 25, 1201-1212. <https://doi.org/10.1038/s41593-022-01138-x>

Data: Huszár, Roman; Zhang, Yunchang; Blockus, Heike; Buzsáki, György (2023)
Preconfigured dynamics in the hippocampus are guided by embryonic birthdate and
rate of neurogenesis (Version 0.230630.2304) [Data set]. DANDI archive.
<https://doi.org/10.48324/dandi.000552/0.230630.2304>

Yang W, Sun C, Huszár R, Hainmueller T, Kiselev K, Buzsáki G (2024). Selection of
experience for memory by hippocampal sharp wave ripples. Science 383, 1478-1483.
<https://doi.org/10.1126/science.adk8261>
