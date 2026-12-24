# Ólafsdóttir et al. (2016): CA1 and deep MEC on a Z-track, then rest

**The question.** When a rat rests after running a track, do grid cells in the
deep layers of the medial entorhinal cortex replay the track together with
hippocampal place cells? These are tetrode recordings from dorsal CA1 and MEC
layers V/VI of six rats on the Axona system: each day, 20 or more laps of an
elevated Z-shaped track, then about an hour and a half in a small rest
enclosure, then a foraging session in a 1 m open field. The paper's replay
events all come from the rest. Every detected spike keeps its waveform, so the
data also suit clusterless decoding.

| | |
| --- | --- |
| Dataset id | `olafsdottir_2016` |
| Animal and region | Male Lister Hooded rats R2142, R2192, R2217, R2335, R2336, R2337; dorsal CA1 (tetrodes 9 to 16) and MEC layers V/VI (tetrodes 1 to 8), the other way round for R2142 |
| Apparatus | Elevated Z-track, two parallel 190 cm runways joined by a 220 cm diagonal, 10 cm wide; a cylindrical rest enclosure, 18 cm across and 61 cm high, outside the track's curtains; a 1 m open field |
| Archive | Zenodo 5566548 (CC-BY-4.0): one stored zip of 9.91 GB. A load reads its members by byte range, 0.3 to 1.2 GB a day; the 4.8 kHz LFP is on request |
| Sessions | 10 recording days, one session each. One is checked by hand: the default `R2336-2015-11-01` (60 units: 57 in CA1, 3 in MEC; 56 of the CA1 units are the track's, 1 is a rest cluster kept apart) |

<!-- docs-test: run -->
```python
from neurospatial.datasets import catalog

sessions = catalog().query("dataset == 'olafsdottir_2016'")
sessions[["session", "n_units", "size_bytes", "verified", "default"]]
```

<!-- docs-test: skip needs a download -->
```python
from neurospatial import compute_spatial_rates
from neurospatial.datasets import load

rec = load("olafsdottir_2016")
outbound = compute_spatial_rates(
    rec.env,
    rec.spike_times,
    rec.times,
    rec.positions,
    epochs=rec.epochs["outbound"],
    min_speed=rec.params["min_speed"],
    method="binned",
    bandwidth=rec.params["bandwidth"],
)

# Every detected spike on tetrode 10 during the rest, with its peak on each wire.
times, amplitudes = rec.marks.select("T10", epochs=rec.epochs["rest"])

samples, lfp_times = rec.lfp.fetch(("T10.1",))  # a CA1 wire, 4.8 kHz, microvolts
```

## What was recorded

A recording day has two or three trials, each its own set of Axona files: the
track (`track1`), the rest (`sleepPOST`) and, on some days, the open field
(`screening`). The loader puts them on one clock, the track's, so
`rec.epochs` holds `"track"`, `"rest"` and, where present, `"open_field"`. The
rat started each track session at the same end; `rec.trials` holds its runs
from one end to the other, `direction` `"outbound"` from the start end, and
`rec.epochs["outbound"]` and `["inbound"]` the same rows. The paper built
separate rate maps for the two directions. `rec.epochs["corner_stops"]`,
`["engaged"]` and `["disengaged"]` are the rat's stops at the Z's two corners and
the 2017 paper's sections of them (see
[Awake replay at the corners](https://github.com/edeno/neurospatial-reproductions/blob/main/docs/olafsdottir_2016.md#awake-replay-at-the-corners-2017-paper)).

`rec.positions` and `rec.env` are the track only. The rest and the open field
were tracked in other windows of the camera's image, so their positions are in
`rec.params["rest_times"]`, `["rest_positions"]` and `["open_field_..."]`, cm in
their own window. The open field is where the paper classified MEC cells as
grid cells; its cuts cover only some tetrodes (see Watch out).

`rec.marks` holds every spike that crossed the detection threshold on every
tetrode, in every trial, whether or not it was sorted into a cluster: its time,
its largest sample on each of the four wires in microvolts, and its cluster.
`rec.marks.waveforms("T10")` reads the full waveforms (50 samples per wire at
48 kHz) from the cached files. These are the inputs of a clusterless decoder.

Sources read: the paper, its Online Methods, Supplementary Information and
Supplementary Software (Nature Neuroscience 19, 792-794); Ólafsdóttir, Carpenter
& Barry 2017 (Neuron 96, 925-935), on the same rats and track; the deposit's
`README.txt` and record description; Axona's "dacqUSB Data File Formats"
document; and, for what that leaves out, open readers, read and not run:
ephysiopy's `axonaIO.py` (MIT), the Barry lab's `barrylab.io.axona` (MIT) and
Neo's `axonarawio.py` (BSD-3); and, for the inputs of the LFP channels, CMBHOME's
`dacq_set.m` and scaNpix's `loadSet.m`.

## Units across trials

Each trial was cut on its own, so cluster 5 of tetrode 9 in the rest need not be
cluster 5 on the track. The loader decides from the mean waveforms, in two steps,
and warns wherever a trial's cluster is not joined to the track's unit of the same
id. A cluster kept apart is a unit of its own, named for the trial: `T9_c5_rest`.

**First, each trial and region as a whole.** The loader compares each cluster with
its tetrode's clusters on the track, and counts how many are nearest their own id.
Where most are, the trial's spikes join the track's units, named `T9_c5`. Where no
more are than unrelated ids would give, joining them would make one unit of two
cells, so all of the region's clusters are kept apart. The rest's ids hold as a
whole (84% to 100% of what was possible beyond chance) in every region but one, and
the open field's do not on four days:

| Day | Trial, region | Nearest their own id | Expected by chance | Units |
| --- | --- | --- | --- | --- |
| `R2217-2014-12-13` | rest, CA1 | 1 of 29 | 1.5 | 30 `_rest` |
| `R2142-2014-08-06` | open field, MEC | 3 of 11 | 4.2 | 19 `_open_field` |
| `R2217-2014-12-18` | open field, MEC | 7 of 34 | 6.6 | 95 `_open_field` |
| `R2335-2015-10-26` | open field, MEC | 4 of 8 | 3.1 | 44 `_open_field` |
| `R2337-2015-11-27` | open field, CA1 | 5 of 42 | 4.8 | 44 `_open_field` |

**Then, each cluster of a joined region.** Single tetrodes were renumbered too. In
the rest of `R2192-2014-10-01`, tetrode 2's clusters 2, 3 and 6 look like the track's
6, 2 and, less closely, 3. So a cluster is kept apart where another track cluster of its
tetrode is less than two thirds as far from it as its own id's (root mean square
difference of the mean waveforms). That is 18 clusters on seven days:

| Day | Kept apart: µV from its own id on the track, from the nearest other |
| --- | --- |
| `R2192-2014-09-17` | `T3_c1_rest` 12.4, 1.6 (c4); `T3_c4_rest` 11.9, 6.9 (c1); `T9_c5_rest` 20.1, 9.7 (c6); `T15_c4_rest` 11.6, 7.0 (c5) |
| `R2192-2014-10-01` | `T2_c2_rest` 20.2, 3.2 (c6); `T2_c3_rest` 19.1, 2.5 (c2); `T2_c6_rest` 16.9, 8.8 (c3); `T6_c1_rest` 28.2, 15.9 (c2); `T10_c6_rest` 6.9, 4.0 (c8); `T11_c14_rest` 12.2, 5.8 (c13); `T15_c5_rest` 17.3, 11.3 (c11) |
| `R2217-2014-12-13` | `T6_c1_rest` 15.1, 8.1 (c7); `T4_c1_open_field` 22.9, 9.4 (c5) |
| `R2217-2014-12-18` | `T5_c7_rest` 17.4, 8.7 (c2) |
| `R2335-2015-10-26` | `T11_c1_rest` 11.5, 7.1 (c2); `T12_c3_rest` 15.6, 8.8 (c6) |
| `R2336-2015-11-01` | `T15_c15_rest` 15.0, 8.9 (c16) |
| `R2337-2015-11-27` | `T12_c7_rest` 13.3, 6.2 (c9) |

The two thirds is our choice, set from the deposit. One cell does not come near it:
between the first and the last third of one trial, which is one cut, the lowest ratio
of the two distances is 0.83 among 1,832 clusters. A wrong id mostly falls below it:
with the ids of the joined tetrodes shuffled, 96% do. The mark is under 0.83 because
two trials, each cut on its own, differ by more than the thirds of one trial (a
median 4.8 against 2.8 µV).

What this means for an analysis:

- The track unit of an id kept apart has no spikes in that trial, and the trial's
  own unit has none on the track. That is not silence: the track's cell may be there
  under another name. To use cells recorded in both, take units with
  `rec.units["n_spikes_track"] > 0` and `rec.units["n_spikes_rest"] > 0`.
- Grid cells found in the open field of `R2142-2014-08-06`, `R2217-2014-12-18` or
  `R2335-2015-10-26` cannot be looked up on the track by id.
- `rec.units["cluster"]` and `rec.marks.clusters` agree, so a tetrode and a cluster
  number are one unit. A cluster kept apart has its Tint id plus 1000 for the
  day's first trial after the track, or plus 2000 for the second.
- A cluster kept apart is not given the name of the track cell it resembles, since
  more than one cluster of a trial can be nearest the same one on the track. It may
  still be that cell, or even the cell of its own id: the watch-outs give both
  distances.
- A joined unit is a likely match, not a proven one. The watch-outs name the
  clusters that are joined though somewhat nearer another id (6 of the default
  session's 53 CA1 clusters compared, such as `T10_c1`, 9.0 µV from its own and 8.8
  from c9), which you may want to leave out.
- On the two R2336 days only two MEC clusters could be compared, both on tetrode 2,
  which has two on the track. Both match, but a renumbering of two clusters either
  swaps them or not, so chance would do so one time in two.

## Which wire an LFP channel is

An Axona system can store on one channel the signal of another wire, its reference
input, and can store it negated. The `.set` files say that 103 of the deposit's 121
LFP files hold the reference wire of the channel they are stored on, and that 118
are negated. The loader names each channel for the wire it recorded, takes its
region from that wire, and undoes the sign, so positive is a positive voltage at
the wire. On the default day `T1.1` (MEC), `T10.1` and `T16.1` (CA1) are stored on
channels T7.2, T9.1 and T14.1. `rec.lfp.channels` gives both for each.

Several channels of a day can hold one wire. They are then named for the wire and
the channel they are stored on, and the watch-outs list them:

| Day | One wire | Stored on |
| --- | --- | --- |
| `R2142-2014-08-06` | T5.2 (CA1) | T1.2, T8.3 and T10.1, an MEC tetrode |
| `R2217-2014-12-13` | T8.1 (MEC); T11.1 (CA1); T16.1 (CA1) | T1.1 and T7.1; T9.1 and T10.4; T14.1 and T16.1 |
| `R2217-2014-12-18` | T15.1 (CA1); T16.1 (CA1) | T16.3 and T16.4; T14.1 and T16.1 |
| `R2335-2015-10-26` | T10.1 (CA1) | T13.1 and T14.1 |

So `rec.lfp.fetch(("T5.2_via_T10.1",))` on `R2142-2014-08-06` is CA1, and the day's
only MEC channel is `T16.2`. Coherence between two channels of one wire compares a
signal with itself. The copies can differ in gain and filter.

The rule comes from open readers of the format, not from an Axona manual, and the
recordings bear it out. On the track of `R2217-2014-12-13`, leaving out stretches
where either saturates, T16.1 stored on its own channel as minus signal and on
T14.1's as minus reference correlate at 1.00 with a slope of 1.00; the pairs of
T11.1 and T8.1 at 1.00 and 0.98. Whether the sign itself is right rests on the
readers alone.

## Units and conversions

| What the loader did | Basis | Evidence |
| --- | --- | --- |
| spike times: each tetrode file's big-endian 4-byte timestamps / 96,000, plus the trial's start | stated | Axona's format document; each file's `timebase 96000 hz` |
| trial starts: the rest's and open field's `.set` `trial_time` minus the track's | inferred | each file's clock starts at 0; `trial_time` is to the second, and the trials do not overlap |
| units: clusters 1 and up of each trial's Tint `.cut`. For each trial and region, clusters join the track's units of the same id where the region's waveforms agree, but for a cluster much nearer another id's; elsewhere they are units of their own | inferred | cluster 0 is Tint's unassigned spikes. Each trial was cut on its own, and neither the `README.txt` nor any other file says which ids carry over. A trial's ids are taken as the track's when the clusters with a mean waveform nearest their own id's on the track number at least halfway from what unrelated ids would give to all of them. The halfway mark is our choice; the deposit's days lie at 84% or more, or at 18% or less. In a joined region a cluster is kept apart where its distance from another id's is below two thirds of that from its own. See [Units across trials](#units-across-trials) |
| marks: each wire's largest stored sample x `1000 ADC_fullscale_mv / (gain 128)`, microvolts | stated | the format's 8-bit samples; the gain of each wire in the trial's `.set`, as ephysiopy scales tetrode waveforms. The `.set` files store tetrode wires as reference minus wire (`mode_ch` 5), so a spike's negative trough is a positive peak here |
| positions: the big LED's pixels x 100 / `pixels_per_metre`, cm; 1023 is NaN | stated | the `.pos` header (300); 1023 is the format's mark for a spot not found |
| times: frame k (from 1) at k / 50 s | stated | the Barry lab's reader (PythonSpkAnalysis at d51c15a, `postprocess_pos_data`: `times = np.arange(1, n_pos + 1) / sample_rate`). Axona's document says the frame counter "should be ignored" and "the Xth sample in the file was taken at time X/50 seconds", which does not say whether X counts from 0 or 1. ephysiopy divides the frame counter, which starts at 0, by 50 Hz: its frames are 20 ms earlier |
| environment: a Z of three straight pieces fitted to the track's running samples, 2 cm bins | inferred | no file places the track in the camera's frame. The runways are total-least-squares lines through samples moving along them, the corners their tips nearer the diagonal |
| LFP: stored little-endian int16 x `1000 ADC_fullscale_mv / (gain 32768)`, microvolts, 4.8 kHz | stated | the gain of the EEG slot's recording channel in the trial's `.set`, as the Barry lab's reader converts |
| LFP: each channel's wire, region and sign, from its recording channel's `mode_ch` and `b_in_ch` in the trial's `.set` | inferred | no Axona document found gives these fields. CMBHOME's `dacq_set.m` and ephysiopy's `axonaIO.py` list the modes alike (0 to 6: signal, reference, minus signal, minus reference, signal minus reference, reference minus signal, grounded), and scaNpix's `loadSet.m` takes the wire of modes 1 and 3 from `b_in_ch`. The files agree: see [Which wire an LFP channel is](#which-wire-an-lfp-channel-is) |
| LFP times: sample k (from 1) of a trial at its start + k / 4800 s | inferred | the format document's rule for positions; it gives none for `.egf` |

## Watch out

- **Lengths differ from the stated apparatus, most on `R2142-2014-08-06`.** At
  the `.pos` header's 300 pixels per metre the fitted Z is 637 to 683 cm long
  against the stated 600 cm (674 cm on the default day, 1.12 times), and the 1 m
  open field spans 118 to 130 cm. `R2142-2014-08-06`'s header gives 390 pixels
  per metre for a Z of about as many pixels (1,891, against 1,912 to 2,049), so
  its Z is 485 cm, 0.81 times the stated length. Every threshold in cm (the 2 cm
  bins, the 30 cm band, 3 and 10 cm/s, the 20 cm corner zone) therefore spans
  1.3 to 1.4 times as much of the apparatus on that day as on the others. The
  loader converts with each header's value and does not rescale; the lab's code
  converts the same way, so the paper's 2 cm bins were most likely in these
  units. Each day's watch-outs give its length.
- **No headings.** The second, little LED is found in 11% of track frames, and
  where both are found their direction minus the direction of movement has a mean
  of +111 degrees. `rec.params["little_led_positions"]` keeps it.
- **Track only in `rec.positions`.** See What was recorded.
- **On eight days some units cannot be followed from the track.** One trial's
  cluster ids are not the track's in a whole region on five days: the rest's in CA1
  on `R2217-2014-12-13`, so its rest replay cannot be decoded with track rate maps,
  and the open field's on four others. On seven days, the default among them, 1 to 7
  single clusters are not the track's of their id. The load warns and names them. See
  [Units across trials](#units-across-trials).
- **LFP channels are named by the wire they recorded**, not by the channel they are
  stored on, and on four days some are the same wire. See
  [Which wire an LFP channel is](#which-wire-an-lfp-channel-is).
- **Unsorted tetrodes.** Some tetrodes have no `.cut` in a trial; their spikes are
  in `rec.marks` with cluster -1 and in no unit. On the default session tetrodes
  1, 3, 4, 5, 7 and 8 (MEC) are unsorted, so only 3 MEC units are sorted.
- **Which paper session.** The paper's Supplementary Table 1 numbers each rat's
  sessions without dates. The deposit has 10 days for the paper's 11 sessions;
  R2192 has 2 of its 3, and which is unknown. See [Sessions](#sessions-and-the-papers-table).
- **`R2192-2014-10-01` lost spikes of tetrode 4 in the rest.** Its rest file
  `20141001_R2192_sleepPOST.4` is zeros from inside spike 18,052 of the 63,801
  its header counts to the end, its end marker included, in the deposit itself
  (its SHA-256 is the registry's). The zeros begin on a 4,096-byte boundary and
  cut a spike in half, so the bytes were lost in storage. The load keeps the
  18,051 whole spikes before them and warns. Tetrode 4 is sorted in no trial of
  the day, so no unit loses spikes, but `rec.marks` has no T4 spikes from
  3,410 s to the rest's end at 7,152 s: leave T4 out of that span in a
  clusterless decode, or it reads the lost spikes as no firing.
- **`R2335-2015-10-26`'s second open field has no sorted units.** It
  (`screening2`) starts at 17:26, five hours after the first, and no tetrode has
  a `.cut` for it, so its spikes are in `rec.marks` only.
- **Files the loader leaves out.** `.clu` files (the README: superseded by the
  `.cut` files), `.eeg` (the 250 Hz copy of `.egf`), `.inp`, the `*_info.mat`
  files, and three cut files named for no tetrode: `20140806_R2142_sleepPOST.cut`,
  `20140110_R2192_track1.cut` and `20151127_R2337_screening_6.ut`.
- **Names in the files are not always right.** The R2192 track of 2014-10-01 is
  named `20140110` (the README); the R2217 open fields are named `R2117`; the
  R2217 `.set` comments say "Screening R2168". Trials are paired by folder and by
  their `.set` dates and times, which put the track, rest and open field in that
  order on one morning.

## Analysis choices

| `rec.params` | Value | Source |
| --- | --- | --- |
| `bin_size` | 2 cm | the paper's rate maps |
| `bandwidth` | 10 cm | the paper's Gaussian of sigma 5 bins |
| `min_speed` | 3 cm/s | the paper's rate maps leave out slower periods |
| `end_exclusion`, `corner_exclusion` | 10 cm, 5 cm | the paper leaves out the last 10 cm at either end and 5 cm around each corner |
| `replay_dt` | 0.01 s | the paper's replay decoding bins |
| `dt` | 0.5 s | the paper's check of decoding on the track |
| `analysis_epochs` | the runs | |
| `min_speed_2017` | 10 cm/s | the 2017 paper's rate maps leave out slower periods |
| `immobile_speed` | 3 cm/s | the 2017 paper's replay events stay below it |
| `lab_speed` | cm/s at each track frame | the Barry lab's `postprocess_pos_data` (PythonSpkAnalysis at d51c15a): in each LED, frames reached faster than 2 m/s dropped and the gaps filled linearly, a 0.4 s boxcar, the two LEDs weighted by how often each was found (an LED never found left out). Defined at every frame; the 2017 analysis below takes it for every speed rule. The little LED is found in 4% to 25% of track frames and its gaps are filled linearly, so its weight can pull the head position towards a straight line between distant frames |
| `corner_stop_direction`, `corner_stop_corner` | per corner stop | the run it arrived on, and which corner (1 nearer the start) |
| `train_epochs`, `test_epochs` | the runs, alternating within each direction | held-out decoding. Both sets hold runs in both directions, so one decoder over both, or one for each direction, is tested on held-out runs of the kind it was fitted on. Consecutive runs alternate in direction, so even and odd runs would have split them by direction |

## Sessions and the paper's table

The paper analysed 11 sessions of 6 rats (its Supplementary Table 1 gives each
one's place cells, grid cells and "Number of events") and numbers them without
dates. The deposit has 10 recording days. A session's place cells are among the
CA1 units sorted on the track, so a day with fewer of those than a session's
place cells is not that session; that settles four days. Date order does not: it would make
`R2336-2015-11-01` the session with 71 place cells, but that day holds 56 CA1 units on the track.
`rec.params["paper_session"]` holds the match, or `(None, None)`.

| Day | Units (CA1 on the track) | The paper's session | Supplementary Table 1 |
| --- | --- | --- | --- |
| `R2142-2014-08-06` | 77 (39) | 1, the only one | 39 place cells, 3 grid cells |
| `R2192-2014-09-17` | 101 (70) | 2 or 3, not 1 | 72, 70 and 68 place cells |
| `R2192-2014-10-01` | 148 (81) | not told | |
| `R2217-2014-12-13` | 140 (64) | not told | 40 and 34 place cells |
| `R2217-2014-12-18` | 181 (40) | not told | |
| `R2335-2015-10-26` | 99 (34) | 1, the only one | 34 place cells, 6 grid cells |
| `R2336-2015-11-01` | 60 (56) | 2: fewer CA1 units than session 1's 71 | 48 place cells, 3 grid cells |
| `R2336-2015-11-04` | 75 (71) | 1 | 71 place cells, 3 grid cells |
| `R2337-2015-11-27` | 153 (70) | 1 | 70 place cells, 3 grid cells |
| `R2337-2015-12-01` | 85 (46) | 2: fewer CA1 units than session 1's 70 | 46 place cells, 3 grid cells |

Units here are every cluster from 1 up in the day's cut files, counted again for a
trial where its id is not the track's. By the paper's
place-cell rule (with our 5 Hz interneuron cut) the R2336 days have 52 and 59
place cells, and the R2337 days 49 and 43: within each rat the day with more is
the session the table lists with more, though the counts themselves are lower.
On five of the six days matched to a session the CA1 units sorted on the track
equal the table's place cells exactly (39, 34, 71, 70 and 46; not
`R2336-2015-11-01`, 56 against 48), so the table's "place cells" may count the
sorted CA1 units. `R2192-2014-09-17`'s 70 and `R2217-2014-12-18`'s 40 would then be
those rats' sessions 2 and 1. Nothing here relies on that.

## Awake or asleep, track or rest

All of the paper's replay is from the rest, none from the track. Its Methods
detect candidate events "from the rest session", an hour and a half in the rest
enclosure outside the track's curtains, recorded in the light period "to
facilitate rest", and they state no speed, immobility or sleep criterion. The
paper calls the whole period rest and does not separate sleep from quiet waking,
so none of its 1,826 replay events is known to be awake, and none is on the
track. `ripple_detection`'s `olafsdottir_2016` likewise has no speed rule: pass it
the rest alone.

The rest's positions cannot separate sleep from waking either. In the 18 cm
enclosure the head LED's frame-to-frame jitter dominates: on the default session
the apparent speed has a median of 3.6 cm/s and a 95th percentile of 23 cm/s, and
only 1.8% of the rest lies in still stretches of a minute or more by that
measure. Sleep would need the LFP (a theta/delta ratio, say), which the paper did
not use.

So an awake-replay result cannot come from this paper. It is tried with
Ólafsdóttir, Carpenter & Barry 2017, on the same track and these rats: see
[Awake replay at the corners](https://github.com/edeno/neurospatial-reproductions/blob/main/docs/olafsdottir_2016.md#awake-replay-at-the-corners-2017-paper).

## Results from the paper

What neurospatial reproduces of the paper on these recordings, and what it
does not, is in
[neurospatial-reproductions](https://github.com/edeno/neurospatial-reproductions/blob/main/docs/olafsdottir_2016.md).

## Cite

Ólafsdóttir HF, Carpenter F, Barry C (2016). Coordinated grid and place cell
replay during rest. Nature Neuroscience 19, 792-794.
<https://doi.org/10.1038/nn.4291>

Data: Ólafsdóttir HF, Carpenter F, Barry C (2021). LFP and single-unit data
published in Olafsdottir, Carpenter and Barry (2016) Nature Neuroscience 19:
792-794 [Data set]. Zenodo. <https://doi.org/10.5281/zenodo.5566548>
