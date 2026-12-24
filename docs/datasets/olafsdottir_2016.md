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
| Sessions | 10 recording days, one session each. One is checked by hand: the default `R2336-2015-11-01` (59 units: 56 in CA1, 3 in MEC) |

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

samples, lfp_times = rec.lfp.fetch(("T9.1",))  # a CA1 wire, 4.8 kHz, microvolts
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
document; and, for what that leaves out, three open readers, read and not run:
ephysiopy's `axonaIO.py` (MIT), the Barry lab's `barrylab.io.axona` (MIT) and
Neo's `axonarawio.py` (BSD-3).

## Units and conversions

| What the loader did | Basis | Evidence |
| --- | --- | --- |
| spike times: each tetrode file's big-endian 4-byte timestamps / 96,000, plus the trial's start | stated | Axona's format document; each file's `timebase 96000 hz` |
| trial starts: the rest's and open field's `.set` `trial_time` minus the track's | inferred | each file's clock starts at 0; `trial_time` is to the second, and the trials do not overlap |
| units: clusters 1 and up of each trial's Tint `.cut`, joined by id across the day's trials | inferred | cluster 0 is Tint's unassigned spikes; each trial was cut on its own, and the paper decoded rest spikes with track rate maps. 48 of 56 clusters sorted in both trials have a rest waveform nearest the same id on the track |
| marks: each wire's largest stored sample x `1000 ADC_fullscale_mv / (gain 128)`, microvolts | stated | the format's 8-bit samples; the gain of each wire in the trial's `.set`, as ephysiopy scales tetrode waveforms |
| positions: the big LED's pixels x 100 / `pixels_per_metre`, cm; 1023 is NaN | stated | the `.pos` header (300); 1023 is the format's mark for a spot not found |
| times: frame k (from 1) at k / 50 s | stated | the Barry lab's reader (PythonSpkAnalysis at d51c15a, `postprocess_pos_data`: `times = np.arange(1, n_pos + 1) / sample_rate`). Axona's document says the frame counter "should be ignored" and "the Xth sample in the file was taken at time X/50 seconds", which does not say whether X counts from 0 or 1. ephysiopy divides the frame counter, which starts at 0, by 50 Hz: its frames are 20 ms earlier |
| environment: a Z of three straight pieces fitted to the track's running samples, 2 cm bins | inferred | no file places the track in the camera's frame. The runways are total-least-squares lines through samples moving along them, the corners their tips nearer the diagonal |
| LFP: stored little-endian int16 x `1000 ADC_fullscale_mv / (gain 32768)`, microvolts, 4.8 kHz | stated | the gain of the EEG slot's recording channel in the trial's `.set`, as the Barry lab's reader converts |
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
- **A unit joins one cluster id across trials.** Each trial was cut on its own.
  On the default session 8 of 56 clusters sorted in both the track and the rest
  have a rest mean waveform nearer another cluster's on the track.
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
dates. The deposit has 10 recording days. A session's place cells are among its
CA1 units, so a day with fewer CA1 units than a session's place cells is not that
session; that settles four days. Date order does not: it would make
`R2336-2015-11-01` the session with 71 place cells, but that day holds 56 CA1 units.
`rec.params["paper_session"]` holds the match, or `(None, None)`.

| Day | Units (CA1) | The paper's session | Supplementary Table 1 |
| --- | --- | --- | --- |
| `R2142-2014-08-06` | 65 (40) | 1, the only one | 39 place cells, 3 grid cells |
| `R2192-2014-09-17` | 97 (71) | 2 or 3, not 1 | 72, 70 and 68 place cells |
| `R2192-2014-10-01` | 141 (93) | not told | |
| `R2217-2014-12-13` | 108 (64) | not told | 40 and 34 place cells |
| `R2217-2014-12-18` | 139 (40) | not told | |
| `R2335-2015-10-26` | 84 (34) | 1, the only one | 34 place cells, 6 grid cells |
| `R2336-2015-11-01` | 59 (56) | 2: fewer CA1 units than session 1's 71 | 48 place cells, 3 grid cells |
| `R2336-2015-11-04` | 75 (71) | 1 | 71 place cells, 3 grid cells |
| `R2337-2015-11-27` | 109 (72) | 1 | 70 place cells, 3 grid cells |
| `R2337-2015-12-01` | 85 (46) | 2: fewer CA1 units than session 1's 70 | 46 place cells, 3 grid cells |

Units here are every cluster from 1 up in the day's cut files. By the paper's
place-cell rule (with our 5 Hz interneuron cut) the R2336 days have 52 and 59
place cells, and the R2337 days 49 and 43: within each rat the day with more is
the session the table lists with more, though the counts themselves are lower.
On `R2335-2015-10-26`, `R2336-2015-11-04` and `R2337-2015-12-01` the CA1 units
equal the table's place cells exactly (34, 71, 46), and `R2217-2014-12-18`'s 40
equals R2217's session 1, so the table's "place cells" may count the sorted CA1
units. Nothing here relies on that.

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
