# Changelog

## [Unreleased]

### Datasets: corrected recordings

These change what the loaders return, so results computed from the sessions named
here should be run again.

- `olafsdottir_2016`: `train_epochs` and `test_epochs` each hold runs in both
  directions. Before, one held every outbound run and the other every inbound run.
- `olafsdottir_2016`: a trial's clusters join the track's units of the same id
  only where their mean waveforms agree. Where a whole region's ids do not match
  (five days), or a single cluster is much nearer another track id than its own
  (18 clusters on seven days, one on the default day), they are units of their
  own, such as `T9_c5_rest`, and the load warns and names them. Unit counts change
  on eight days; the default session has 60 units.
- `olafsdottir_2016`: LFP channels are named by the wire they recorded, with the
  right region, and stored inversions are undone. The default session's channels
  are now `T1.1`, `T10.1` and `T16.1`. Channels that hold the same wire say so.
- `carey_2019`: LFP undoes the input inversion that each file's header states, so
  tetrode and reference channels share one polarity. The sign of the default
  session's tetrode channels changes.
- `diba_2007`: laps start and stop where the rat runs, without the waits at the
  platforms.
- `grosmark_2016`: time off the circular track no longer widens it (Gatsby
  08282013: 148 cm to 37 cm). The recording says when the rat was off the track,
  and what share of the samples outside the track comes from that.
- `shipley_2026`: the maze is placed correctly when the mouse skipped neighboring
  arms (`m4609_2022-05-23` had three arms in the wrong place and a 91 cm wide
  track). Uneven arms, or a placement that does not settle, give a watch-out.
- `igata_2021`: LFP times are right in files whose LFP stops early (they were up
  to 13.9 s late), and the missing time is reported. The reference LFP is offered
  only where the files hold one. `events["checkpoint"]` holds only arrivals in the
  checkpoint lattice; eight sessions had one to five false ones.
- `valero_2022`: `sub-fCamk2_ses-fCamk2-201015-sess4` is refused by the clock
  check, because its spikes and sleep states run 3,955.5 s past the file's own
  epochs table. `accept_failed_checks=("clock",)` still loads it.
- `vollan_2025`: `of_28063_4` and `of_28063_5` say that they are one recording
  sorted twice.
- `igata_2021` and `tirole_2022`: a watch-out says that positions are mirrored, so
  left and right are swapped.
- The units check ignores the farthest 0.1% of position samples at either end of
  each axis, so a few stray samples no longer refuse a good session or hide a
  wrong unit. A watch-out gives both spans when only those samples leave the
  stated range. `igata_2021` `190910_detourG01` and `190920_detourG01` and
  `grieves_2020` `951_13092018` now load without `accept_failed_checks`.
- `Recording.recorded_span` (optional) is the span of the file's own table of
  recording epochs. The clock check uses it.
- `Recording.track_width_left_out` (optional) is the share of tracked samples that
  did not set a track's width because the animal was off the track. The finding on
  samples outside the track reports it apart from the share the width leaves out by
  construction.
- `rec.plot_overview()` breaks the position line where tracking is missing for
  longer than `max_gap`, and draws spikes per unit below units per region.
- Downloaded files get the permissions that your umask allows, so a lab can share
  one cache. Files downloaded earlier stay readable only by their owner until you
  `chmod` them.
- `~` in `cache=` and `NEUROSPATIAL_DATA_DIR` is your home directory. Before, a
  folder named `~` was created in the current directory.

### Animation: what is on screen matches the data

- `Animation.from_decoding` shows each posterior over its whole time bin; before,
  it lagged by half a bin on average. `AnimationField` takes `time_bins=`, which
  `dataclasses.replace` keeps.
- Matplotlib exports color the right bins of hexagonal environments when a video
  is drawn below the field and some bins are missing. Before, every rate after the
  first missing bin was drawn on another bin.
- `animate_fields` no longer lowers the frame rate because of gaps in
  `frame_times`, and clocks rounded to milliseconds or with small camera jitter show
  every row. It warns when gaps fill much of a file and when a file skips rows.
- `Animation.export` may move a frame up to a quarter of a frame later to show a row
  that would fall between two frames, and a whole recording ends with a frame at its
  last time.
- Every located event in an `EventOverlay` appears on at least one frame.
  Event types that have no positions are refused instead of drawn at the origin.
- `VideoOverlay` shows no frame while the camera was off, and `TimeSeriesOverlay`
  breaks its line across recording gaps. Both take `max_gap=` and `break_before=`.
- `VideoOverlay` refuses a calibration measured on another frame size.
- `HeadDirectionOverlay` warns when headings look like degrees, and an overlay
  whose times all fall before or after the animation gives a warning.
- Overlays on polar environments interpolate the angle the short way around the
  circle and draw every angle within the environment's own range.
- `calibrate_from_landmarks` takes `flip_y=` (default True: the environment's y
  increases up the image; pass False if it increases down the image), and
  `calibrate_video(flip_y=)` applies to landmarks too. Landmarks that fit only the
  other direction raise, because corners listed in a different order in the two
  arrays would otherwise give a mirrored calibration with no residual. Affine fits
  that come out mirrored are refused as well.
- Landmarks that fit poorly give a warning that names the likely cause: points
  paired in a different order, or a rigid fit on landmarks at another scale.
- Exported GIFs play at the requested frame rate. Above 50 fps, more than GIF can
  hold, a warning says so.
- Heading arrows and point regions have the same screen size in centimeters and
  meters in videos, HTML files and the notebook widget.
- Epoch panels with thousands of intervals open and redraw quickly.
- `Skeleton.from_ndx_pose` reads skeletons stored without edges.
- The napari view draws y pointing up, so left turns look like left turns and 3-D
  environments are no longer mirrored. It needs napari 0.6.2 or newer.
- In napari, trails, skeletons, headings, object vectors and region outlines keep
  the requested width in screen pixels in every unit and zoom, also beside layers in
  other units, and bin-center markers match the bin spacing.
- In napari, missing bins in 2-D fields are light gray, or clear over a video, and
  missing bins in 3-D fields no longer hide the bins behind them.
- Several scenes can share one napari viewer. Its orientation is restored when the
  last one closes.

### Annotation: drawings are kept and exported as drawn

- `annotate_video`, `annotate_project` and `annotate_track_graph` return their
  results after the napari window closes. In a script the call raised and the
  annotations were lost; in IPython it could hang after a cancelled close.
- An ellipse drawn as a boundary, hole or region is exported as the ellipse, not
  its bounding box.
- Done, saving, calibrating and changing the bin size finish a polygon still being
  drawn. The point under the cursor is no longer exported, and a polygon with
  fewer than three clicked points, or one stray click, is dropped instead of
  blocking Done and saving.
- A decimal bin size can be typed, and a refused bin size no longer stays in the
  box.
- The E, R and Ctrl/Cmd+S keys work with the Annotations layer active. The key for
  moving shapes is 5; the guide said 3, which deletes.
- Point regions passed as `initial_regions` are returned and saved in projects,
  and a region's own `role` metadata is kept.
- `annotate_video` and `annotate_project` take `wall_fit="snap"` or `"split"`.
- The default alpha-shape radius follows the positions, so inferred boundaries no
  longer depend on the units; `BoundaryConfig.alpha` defaults to `None`. Warnings
  advise a smaller alpha to join pieces. A trajectory in several pieces gives a
  warning with the share of samples outside the returned boundary.
- Annotation project files are version 2. Version 1 files are refused.
- `annotate_track_graph`: choosing a mode in the panel changes what a click does,
  and "Set as Start", "Apply Label" and "Delete Node" act on the node selected on
  the image. Before, connecting nodes after choosing "add_edge" in the panel added
  a new node at every click.
- `annotate_track_graph`: the automatic edge order follows each arm or loop to its
  end, so rings, and T and W mazes with waypoints, no longer get a scrambled
  linear position. The order can differ from
  `track_linearization.infer_edge_layout`, so rebuild environments and linear rate
  maps made from such tracks.
- `annotate_track_graph`: the editor names separate pieces of track and
  unconnected nodes, and warns if they are returned. It shows every gap, returns
  to automatic gaps after a new start node or edge order, and refuses gaps and
  zero-length edges that `to_environment()` refuses.
- `annotate_track_graph`: a calibration measured on another frame size raises
  `ValueError`.

### Datasets: paper reproductions moved to their own repository

- What neurospatial reproduces of each dataset's paper now lives in
  [neurospatial-reproductions](https://github.com/edeno/neurospatial-reproductions),
  where every number is tied to the neurospatial commit that produced it. The
  loaders, their checks, the pitfalls and `rec.params` stay in
  `neurospatial.datasets`.
- The dataset modules no longer hold `WORKED_RESULT` or the other result tables
  (`ACROSS_SESSIONS`, `AWAKE_RESULT`, `JUDGING_CHECK`, `PER_VISIT` and so on).
  Entries below that name them, `tests/datasets/test_worked_results.py` or
  `scripts/reproductions/` describe files now in that repository.

### Decoding: rate maps are decoded as given

- `decode_position`, `BayesianDecoder`, the replay nulls and
  `log_poisson_likelihood` no longer raise rates below 1e-10 Hz to 1e-10 Hz.
  The floor is now the smallest normal number of the rates' dtype (about
  2.2e-308 Hz for float64, 1.2e-38 Hz for float32), so it only keeps a zero
  rate from taking `log(0)`. The old floor gave every bin below 1e-10 Hz the
  same rate, which threw away the tails of smoothed fields, where rates still
  rank positions by distance from the field. On Carey et al.'s (2019) tuning
  curves, 35% to 39% of cell-bin rates were below it, and it moved the decoded
  position (MAP bin) in 5.3% of decoded time bins on R050-2014-03-29 (5.5% left,
  5.1% right; `scripts/reproductions/carey_2019/against_authors.py rows`).
  A spike from a neuron whose rate is zero in a bin still rules that bin out
  in practice. Decoded positions change wherever rate maps go below 1e-10 Hz.
  `min_rate=1e-10` restores the old floor in `log_poisson_likelihood`.
- Float16 rate maps are decoded in float32 and floored at float32's smallest
  normal number. Before, the floor was rounded to 0 in float16, so a zero
  rate still took `log(0)`.

### Replay: a method counts shuffles as its paper did

- `ReplayMethod` and `RankOrderMethod` take `p_count`, `p_ties` and
  `p_comparison`. `p_count="k/n"` makes each null's p-value the share of
  shuffles at least as extreme as the event, as many papers and their code
  computed it; the default, `"(k+1)/(n+1)"`, counts the event as one draw from
  the null, as before. `p_ties="exclude"` counts only shuffles strictly more
  extreme than the event, as papers that count the shuffles "greater than" the
  event do (a score within round-off of the event's is a tie, and `n` still
  counts it); the default, `"count"`, counts ties against the event, as before.
  `p_comparison="<="` keeps an event whose p-value equals `alpha`; the default
  is `"<"`, as before. Verdicts, `apply_alpha`, `matched_alpha` and
  `compare_replay_methods` follow the method's rule.
- Presets whose paper or code states the rule now use it, with the quote or
  file and line in their notes:
  - `p_count="k/n"`, `p_ties="exclude"`: `KARLSSON_FRANK_2009` (and
    `JADHAV_2016`, `TANG_2017`, `SHIN_2019`), `WU_2017`,
    `WIKENHEISER_REDISH_2013`, `BHATTARAI_2020`, `CHANG_2025`.
  - `p_count="k/n"`, ties counted: `TIROLE_2022`, `IGATA_2021`, `LIU_2023`,
    `OLAFSDOTTIR_2017` (and `OLAFSDOTTIR_2016`; the papers do not state ties).
  - `p_count="k/n"`, `p_comparison="<="`, ties counted: `DIBA_BUZSAKI_2007`;
    `MABOUDI_2018`, whose code counts ties half, which cannot be expressed, so
    ties count in full, the nearer rule that never calls replay an event the
    code rejects.
  - `p_ties="exclude"`, `p_comparison="<="`: `WIDLOSKI_FOSTER_2025`.

  Their p-values change, mostly from 1 / (n + 1) to 0 for an event no shuffle
  reaches. Verdicts change where alpha × n is not a whole number, where the
  paper keeps an event at alpha, or where shuffles tie the event:
  `OLAFSDOTTIR_2017` (100 shuffles at 0.025) now allows 2 shuffles as high, not
  1; `DIBA_BUZSAKI_2007` allows 25 of 500 in the event's tail, not 24;
  `MABOUDI_2018` allows 50 of 5,000, not 49; and under `p_ties="exclude"` a
  shuffle that ties the event no longer counts against it, such as a time-bin
  permutation that reverses a short straight line. Where the sources do not
  settle the rule (a percentile without its definition, or no formula), the
  notes say so and the preset keeps the defaults.
- `WU_2017` does not hold its alpha on events of 2 to 4 time bins with spikes,
  because its paper does not count shuffles that tie the event: of 600
  simulated events with random positions it calls 30% with 3 bins and 8% with 4
  replay, and every event with 2 bins. The notes and the replay guide say so,
  and how to require more time bins.
- `ReplayMethod` refuses `p_ties="exclude"` when the shuffles only test whether
  a segment is found (such as `IGATA_2021`'s), where a shuffle can only tie the
  event and every event with a segment would have the smallest p-value.
- `bhattarai_2020`: with ties excluded, the 534 bursts without the SWR
  requirement give 148 replays, not 147 (27.7%, against the permuted-cell
  null's 95th percentile of 19.9%, now pinned; the 20.1% recorded before is not
  what the test computes, under either count). The attempt (11 of 37, 27.3%)
  and `igata_2021`'s pinned counts do not move. The all-sets and planted-event
  numbers were measured with ties counted and are not re-run.

### Replay: one template of a joint decode is read from the joint decode itself

- `JointDecodingResult` stores `log_template_probability`, the log
  probability of each template in each time bin, as `decode_jointly` computes
  it; `template_probability` is its exponential. A template's share,
  `result.joint(name)`, underflows to exactly 0 in time bins where another
  template explains the spikes far better (with the new rate floor, one or two
  spikes of a cell whose rate is 0 on a template do this). The conditional
  posterior and the log probability keep both parts exact.
- `trajectory_metrics` and `replay_segments` gain `template=` and take the joint
  decode with it, as `replay_significance`, `detect_replay` and
  `event_properties` already did.
  Positions, jumps, spread and segments are read from the posterior given the
  template; peak probabilities, `well_decoded_fraction()` and
  `min_peak_probability` from the template's share. Segmentation treats a time
  bin where the template's probability is 0 in float64 as having no position
  on that template: it breaks segments as `valid_time_bins=False` does, for
  every segmenting preset and for the event's shuffles alike. A time bin whose
  probability is small but positive keeps its position, and its small peak
  probability fails any peak threshold (`IGATA_2021`, `MALLORY_2025`).
- Scores that need rows summing to 1 read the posterior given the template, in
  the event and in every shuffle. The weighted correlation with
  `row_normalization="none"` (`TIROLE_2022`) weighs each time bin by the
  template's probability, as the share does, scaled so that the most probable
  time bin has probability 1: the correlation does not change, and a share that
  underflows to 0 in every time bin still has weights. Such an event or shuffle
  now has a weighted correlation; before, it had none (no verdict, or a shuffle
  left out of the null). Re-judging `tirole_2022`'s 3,074 RUN candidates (9
  sessions) changed one score of 21,006 (track, event, part) entries (NaN to
  -0.0005, so one more p-value), and four other p-values by up to 0.011 (shuffles
  now kept, and the same seeded stream drawn differently after them); no verdict
  changed, so every pinned agreement stands. `tests/data/tirole_2022/ours.npz`
  holds the re-judged tables. The segment-detection test of `IGATA_2021` reads its
  shuffles decoded again as shares, as it reads the event.
- A tested trajectory quantity (`tested_quantities`) on a template of a joint
  decode reads the template's share as its criterion and `trajectory_metrics`
  do, in the event and in its shuffles. `mean_peak_probability` was read from
  the posterior given the template, so its tested value could differ from the
  same quantity as a criterion; the other testable quantities read positions
  and were already the same. No preset tests `mean_peak_probability`.
- `replay_significance` with one environment per template checks the joint
  decode's `template=` first, so a missing or misspelled template is refused
  with the decode's template names instead of a bare `KeyError`, and a joint
  decode without `template=` is no longer told it needs a joint decode. A
  mapping of environments with no environment for the template is refused with
  the environments it has.
- `replay_significance`'s observed score no longer depends on which nulls run:
  it is always read from the joint decode, and decoding again must reproduce it.
- A bare share is refused: `trajectory_metrics`, `replay_segments`,
  `replay_significance` and `detect_replay` refuse a posterior row whose mass
  does not sum to 1, and `template=` with a posterior that is not a joint
  decode, and say to pass the joint decode with `template=`.
  `weighted_correlation` itself still takes rows that sum to less than 1.
- A bare share whose rows sum to exactly 0 or 1 was still accepted: a time bin
  another template explains far better looked like one without spikes and was
  left out, which changed the score with no message. `replay_significance` and
  `detect_replay` now refuse a row without mass whose `spike_counts` are not
  zero, and warn about rows without mass when no counts are given.
- `replay_significance` refuses the `"pseudo_event"` null for one template of
  a joint decode when the score reads the template's probability
  (`weighted_correlation` with `row_normalization="none"`, or a tested segment
  or quantity). Rows drawn from other events have no such probability, so
  events without a sequence were called significant (27 of 40 in a
  simulation).
- `detect_rank_order_replay` with several templates runs the cell-order
  shuffle test only on the template it chooses (by criteria, active cells and
  |rho|, none of which need a p-value). The result is unchanged, bit for bit;
  with three templates it took about two thirds of the time.
- The notes of `TIROLE_2022`, `PFEIFFER_FOSTER_2013`, `PFEIFFER_FOSTER_2015`,
  `OLAFSDOTTIR_2016` and `SHIN_2019` keep the method differences and name the
  dataset whose worked result and docs page give the measured agreement.

### Replay and datasets: Ólafsdóttir et al. as their code ran it

- `detect_trajectory_radon` (and its `score_options` in a `ReplayMethod`)
  takes `off_track="zero"`, nothing where a line leaves the track;
  `min_on_track_fraction`, the smallest share of the time bins a line must lie on the
  track to be searched; and `zero_rows="zero"`, time bins without spikes
  scored 0 and kept in the mean. These are the choices of Ólafsdóttir et al.'s
  (2016) Supplementary Software, `lineTraj_decode.m`.
- `OLAFSDOTTIR_2016` now runs that code's line search: speeds from 1 m/s
  (the Methods say 2), zeros beyond the track (it gave Davidson et al.'s
  median), lines on the track for under a third of the time bins dropped, and
  time bins without spikes set to 0 (it kept them), with the file and line of
  each in its notes. Its verdicts change: on `olafsdottir_2016`'s default day
  688 of 1,118 rest candidates (61.5%) are replay, where the preset as first
  packaged called 681 (60.9%); both are recorded and pinned, and the worked
  result stays not met. A port of the code gives the preset's verdict on 29 of 30
  events and calls the other replay. The rest route now counts spikes to each
  event's last ms, as the code does.
- `olafsdottir_2016`: `params["lab_speed"]`, the speed of each track frame as
  the Barry lab's own code computes it (`postprocess_pos_data`: jumps over
  2 m/s dropped, gaps filled, a 0.4 s boxcar, both LEDs weighted); it matches
  that code bit for bit on all 10 days and is defined where the big LED is
  lost. The 2017 analysis takes it for every speed rule (the maps' 10 cm/s,
  the decoding error's running bins, the events' 3 cm/s). The lab's code
  weights the little LED by how often it was found and fills its gaps
  linearly, which can bias the head position; the analysis follows the code.
- `olafsdottir_2016` watch-outs give each day's fitted length against the
  stated one: `R2142-2014-08-06`'s header gives 390 pixels per metre, not 300,
  so its Z is 0.81 times the stated length and every cm threshold spans 1.3 to
  1.4 times as much of the apparatus. `R2192-2014-09-17`'s 71 CA1 units rule
  out the paper's session 1 (72 place cells), as the docs said.

### Datasets: `olafsdottir_2016` gives awake replay at the corners (Ólafsdóttir et al. 2017)

- `rec.epochs["corner_stops"]`, `["engaged"]` and `["disengaged"]`: each stay
  at a corner of the Z-track, and the sections Ólafsdóttir, Carpenter & Barry
  (2017) analyse awake replay in, the first and last 5 s of a stop and the time
  between; `params["corner_stop_direction"]` gives the run each stop arrived on.
  `olafsdottir_2016.corner_stops` and `engagement_sections` build them.
- A second worked result, `olafsdottir_2016.AWAKE_RESULT`, with its criterion
  fixed before the run: `literature_methods.olafsdottir_2017` candidates on the
  track and `OLAFSDOTTIR_2017` judgments, pooled over the deposit's days,
  against the paper's 38.1% (band 28.1% to 48.1%). Not possible yet: four
  readings, each made after the ones before were seen, are recorded and pinned
  in order. The run fixed beforehand (20 cm fields, session speed, (k + 1) /
  (n + 1)) gave 97 of 325 (29.8%), met; 40 cm fields, 99 of 372 (26.6%); the
  paper's count k / n, 127 of 372 (34.1%), met; and the Barry lab's speed for
  every speed rule, 218 of 563 (38.7%), met (engaged 43.0%, disengaged
  37.1%). A criterion met only after post-hoc changes is not counted as
  reproduced.
- `olafsdottir_2016.AWAKE_CONTENT`: the paper's main finding, engaged
  reactivations more congruent with the running direction than chance and than
  disengaged ones. Decoded as the Methods do, both directions on one scale
  (`decode_jointly`), at the lab's speed, 62.1% of engaged events are
  congruent (the paper 62.26%, chance 47.4%) and 56.8% of disengaged ones,
  engaged above disengaged in 97.8% of resamples: met, by the same late
  reading, so not counted as reproduced. At the session speed it was 60.4%
  and 60.0% (55.3%), not met. The decode fixed before the run normalized each
  direction apart, which misreads the Methods; it is kept as
  `pre_registered_separately_normalized` (40.7% engaged) and names the
  running direction in 52.9% of running bins, against 76.7% decoded jointly.
- `ripple_detection` leaves out an event with any sample of unknown speed (the
  big LED not found): at the session speed that removes 241 of the 613
  trajectory candidates that are otherwise slow enough; the lab's speed is
  known at every frame. The corner-stop watch-out now
  gives the share of samples with no speed (19.0% on the default day) and the
  slow share among the others (13.1%), where it counted samples with no speed
  as not slow (10.6%).
- `R2192-2014-10-01` loads with a warning: a rest tetrode file in the deposit
  is zero-filled from inside one spike to its end. The load keeps the spikes
  before the zeros. No unit loses spikes, but `rec.marks` has no spikes on that
  tetrode for the rest of the trial; the watch-outs give the span.
- The clock check counts the unsorted spikes in `rec.marks` as recorded data,
  so a trial with no sorted units (`R2335-2015-10-26`'s second open field) no
  longer fails it.
- Fixed: R2142's Z was fitted with a 15 cm diagonal and no runs, because its
  runways run along the camera's x axis and their directions split between 0
  and 180 degrees. The other days fit as before.

### Datasets: Pfeiffer & Foster's open-field session (`pfeiffer_2013`)

- `load("pfeiffer_2013")` gives rat 1 day 1 of Pfeiffer & Foster (2013), the
  one session released, as a sample recording, with Maboudi et al. (2018):
  212 dorsal CA1 units labelled excitatory (203) or inhibitory (9), 2-D
  positions in the declared 2 m arena, Pfeiffer's 322 candidate windows
  (`events["ripples"]`) and the 110 his file marks significant
  (`events["significant_ripples"]`, `params["significant"]`). No data license
  is stated (the repository's only license is MIT, and it does not say
  whether it covers the data); the file is
  fetched from eLife's archived copy at a pinned commit and SHA-256, never
  redistributed.
- The file is a `dill` pickle of `nelpy` objects. It is read without running
  any of it: `_pickled.read_dill_pickle` lists its imports from the opcodes,
  refuses anything outside an allow-list, rebuilds `nelpy`'s classes as inert
  containers and resolves `dill`'s helpers only to NumPy's array and scalar
  reconstructors. Neither `nelpy` nor `dill` is needed.
- Checks against the author's own output, pinned in `realdata` tests:
  `ripple_detection`'s `pfeiffer_2013` population-burst detector on the
  spikes overlaps 272 of his 322 windows and 291 of its 402 overlap his (the
  LFP detectors cannot run: the file has no LFP). On his windows, with
  place fields made as code by Pfeiffer's collaborators on his data makes
  them (Maboudi et al. 2018 through `nelpy` 0.1.2; Krause & Drugowitsch
  2022): spike counts divided by occupancy, unvisited bins 0 Hz, every bin
  raised to at least `nelpy`'s 0.01 Hz, the rate smoothed with a 4 cm
  Gaussian, every bin decoded, and the 202 of 203 excitatory units whose
  field peaks above 1 Hz, `PFEIFFER_FOSTER_2015` agrees with his labels on
  83.9% (kappa 0.610) and `PFEIFFER_FOSTER_2013` on 64.3% (kappa 0.168).
  `compute_spatial_rates` cannot build these fields itself
  (`method="binned"` smooths the rate with the diffusion kernel over visited
  bins); the tests use `Environment.compute_gaussian_kernel`. The worked
  result's criterion, fixed beforehand (80% agreement and kappa 0.6), was
  not met by the run fixed beforehand (diffusion-smoothed rate, 82.0%, kappa
  0.569). Three later readings, each chosen after the earlier results were
  seen, are kept beside it: counts and occupancy smoothed apart, then
  divided (`method="gaussian_kde"`, 84.2%, kappa 0.624, met; 65.5%, kappa
  0.208 for the 2013 preset), first recorded as "the papers' order", which
  the papers do not state; the collaborators' route without the floor
  (83.2%, kappa 0.595, not met); and with it (83.9%, kappa 0.610, met). The
  status stays "not possible yet": the criterion is met only after post-hoc
  changes, and whether kappa clears 0.6 turns on choices neither paper
  reports. A `realdata` test pins kappa for eleven readings of the place
  fields (0.569 to 0.624) and the effect of each choice: the order of
  smoothing 0.005 to 0.027, the floor -0.035 to +0.015, decoding unvisited
  bins -0.024 to +0.026; the dataset's
  page gives these numbers. Maboudi et al.'s `Figure6.ipynb` shows the 110
  labels are counted toward P&F 2015's 815 trajectory events, and
  `PFEIFFER_FOSTER_2013`'s notes now state the two candidate steps it does
  not apply (bounds trimmed to 2 spikes, at least 10% of units).
- `PFEIFFER_FOSTER_2015`'s notes say that Fig. S9's "total distance
  traversed" of 50 cm is ambiguous (start to end, or path length) and how
  to build either reading with `dataclasses.replace`, and describe the place
  fields as the papers and the collaborators' code do.
- A file holding another session is refused with the rats and days its
  `data` holds (it could raise `KeyError` instead), and the times evidence
  uses a session row's own `stated` rate where it has one.

### Datasets: `olafsdottir_2016`, Axona files and every spike's marks

- `load("olafsdottir_2016")` gives the 10 recording days of Ólafsdóttir,
  Carpenter & Barry (2016), Zenodo 5566548: dorsal CA1 and deep MEC tetrodes on
  a Z-track, then the rest, and on some days the open field, on one clock. The
  members of the 9.9 GB zip a day needs (0.3 to 1.2 GB) are read by byte range;
  the 4.8 kHz LFP comes with `rec.lfp.fetch`. The Z-track is fitted to the
  running samples as a track graph; runs are `rec.trials`, with their
  direction. The docs page says which of the paper's sessions each day may be,
  and that all of the paper's replay is from the rest, none from the track.
- Readers for Axona dacqUSB files (tetrode spike files, `.pos`, `.eeg`/`.egf`,
  `.set`) and Tint `.cut` files, from Axona's file-format document.
- `Recording.marks` (`SpikeMarks`): for a dataset that keeps every detected
  spike's waveform, each electrode's spike times, peak amplitude on each
  channel in microvolts, and the authors' cluster, the inputs of a clusterless
  decoder; `rec.marks.waveforms(electrode)` reads the waveforms on request.
- `scripts/build_dataset_registry.py` builds a registry read from members of
  one remote zip, hashing each member by byte range.
- The `OLAFSDOTTIR_2016` notes say how the paper's Supplementary Software
  (`lineTraj_decode.m`, `decode_calcPosterior.m`) differs from the preset, and
  how many verdicts that changes on real events.
- **Fix:** `rec.marks.select(electrode, intervals)` dropped spikes when the
  interval rows were unsorted or overlapping (`[[6, 9], [0, 3]]`,
  `[[0, 9], [2, 3]]`). It now reads them as every `epochs=` argument does
  (`in_epochs`: rows sorted and merged, half-open, bad rows refused).
  `rec.marks.waveforms` raises `InputError` when the reader's shape is wrong.
- The windows `rec.marks.select` keeps are passed as `epochs=`, keyword-only,
  as in every analysis that restricts data to some windows:
  `rec.marks.select("T10", epochs=rec.epochs["rest"])`. The argument was
  `intervals`, which elsewhere in the API means per-trial intervals.
- Axona data files must be exactly their header, stated data and `data_end`
  long; a file with bytes after its end, or a zero-filled end followed by
  more bytes, is refused naming both sizes instead of loading. All 482
  cached Axona data files meet the rule. `.cut` errors now name a malformed
  `Exact_cut_for:` line and a non-integer count.
- `.pos` frame times (frame k, counted from 1, at k / 50 s) now cite the
  Barry lab's own reader, which times them that way. The dacqUSB sentence
  cited before ("the Xth sample in the file was taken at time X/50 seconds")
  does not say whether frames count from 0 or 1; ephysiopy divides the frame
  counter, which starts at 0, by the rate, putting every frame 20 ms earlier.
- An `.egf` file whose `.set` slot is not saved is refused instead of
  skipped, and a track `.set` without `lightBearing_1` is refused instead of
  read as 0 degrees. Every registered day states both.

### Replay: `TIROLE_2022` requires 5 time bins, as the authors' code does

- **Behavior change:** `TIROLE_2022` judges an event with at least 5 time
  bins, as the Bendor-lab code scores one (`replay_scoring.m`), instead of
  at least 5 active cells. The paper's cell rule is a candidate-selection
  rule in its code (`extract_replay_events.m`), and the code tests an
  event's halves, which need not hold 5 active cells, with the same
  scoring. The notes now say how to test the halves (alpha 0.025) and that
  the code's p-value without the +1 calls the same events at 1,000
  shuffles.

### Datasets: Tirole et al. 2022, two novel linear tracks

- New `tirole_2022` loader (Zenodo 7114733, CC0, the mirror of Dryad
  10.5061/dryad.ksn02v76h): dorsal CA1 of five rats running two novel 2 m
  linear tracks between long rests. Nine sessions are offered under their
  Table 1 names. The deposit's labels are crossed in two sessions, so each
  spike and position file is paired with the LFP file on its clock, which
  Table 1's laps and rest durations confirm; Rat 4 session 1 is not offered,
  since only its LFP is in the deposit. Positions are in cm at the file's
  average scale, `rec.linearized` is the authors' 0-200 cm linearization,
  the epochs are PRE, each track, between them, POST and the rest-pot
  samples, and the four LFP channels (MATLAB v7.3) are fetched on request.
- Checked against the authors' MATLAB code run in Octave on the same files
  (its outputs in `tests/data/tirole_2022/`): `ripple_detection`'s
  `tirole_2022` finds 99.96% of the authors' candidate events with the file's
  own speed and 80.4% with the recording's; `TIROLE_2022` finds 90.6% of their
  significant replays and 95.5% of ours are theirs, against 96.7-98.0% for two
  runs that differ only in shuffles, the rest being neurospatial's decoding
  (no rate floors). Worked result, reproduced: the
  Figure 3A RUN regression gives B = 0.0538, R² = 0.464 over 225 stable cells
  (paper B = 0.05, R² = 0.41; the authors' code here 0.0502, 0.430). It was
  first B = 0.0537, R² = 0.461, from a port of the code's choice between
  tracks that kept both tracks of the code's exception events (first half
  significant on one track, second half on another); the code keeps one when
  its share of the posterior reaches 60%, which the corrected port now does,
  matching the code's choice on all 209 of the authors' events significant on
  several tracks. Rat 2 session 1 has four tracks (two re-exposures), and the
  paper does not say which re-exposure option of the code made Figure 3A: our
  run passes `[]`, and the option 2 of `remapping_pipeline.m` gives B = 0.0541,
  R² = 0.471. The dataset page now says the 30-min second track is Rat 2
  session 1's by the files (not Rat 4 session 3's), states the code's
  place-cell rule where it differs from the paper's text, and a realdata test
  checks that each LFP file's clock matches its paired spike and position
  files.
- `scripts/build_dataset_registry.py` fills a Zenodo registry: it locates
  each file a session row names in the record, checks the cached copy's MD5
  against the record's and pins its SHA-256.
- Spikes whose `spike_id` the file's `id_conversion` does not list are
  refused, naming the ids, instead of dropped uncounted. No session has any.
- The judging against the authors' code gives each half of an event only the
  spikes on its own side of the midpoint in the time bin the halves share, as
  the code does (`replay_decoding_split_events.m` lines 46 and 60), so a half
  with no spike of its own there has that bin zeroed, in the event and in its
  shuffles; before, any spike in the bin kept it. The two rules differ for 745
  first and 831 second halves of the 3,074 judged events. With the code's own
  decoding, the new rule gives the authors' stored half scores within 1e-6 for
  99.56% of the default session's 906 track-half pairs, including all 206
  where the rules differ; the old rule gives 2.4% of those 206. A half's
  p-values are compared as `number_of_significant_replays.m` does, skipping
  NaN as MATLAB's `max` does (none of the authors' verdicts changes).
  `tests/data/tirole_2022/ours.npz` is judged again with this rule and with
  `TIROLE_2022` counting shuffles as the code does (k/n, ties counted), both
  changed after the earlier results were seen. Per track, we find 1,502 of the
  authors' 1,658 significant pairs (90.6%, was 1,490, 89.9%) and 95.5% of our
  1,573 are theirs (was 95.0% of 1,568); after one track per event, 1,307 of
  their 1,409 (92.8%, was 92.0%) and 94.8% of our 1,379 (was 94.2% of 1,376).
  On the default session the code's floored maps find 97.5% of its significant
  pairs and the package's 94.1% (were 96.6% and 93.6%). Figure 3A goes from
  B = 0.0538, R² = 0.462, F(1,223) = 191.6 to B = 0.0538, R² = 0.464,
  F(1,223) = 193.3 over the same 225 cells (re-exposure option 2: 0.0540,
  0.468, 196.5 to 0.0541, 0.471, 198.3); all readings meet the criterion and
  the status stays reproduced. The earlier readings stay on the dataset page
  and in the record.
- The "unvisited bins left out" cause of the gap with the authors' code is
  dropped: every track's 10 cm map in these sessions has time in every bin.

### Datasets: Diba & Buzsáki (2007), Diba's rats in CRCNS hc-3

- `diba_2007`: the 27 CRCNS hc-3 sessions of Kamran Diba's three rats
  (`gor01`, `pin01`, `vvp01`), dorsal CA1 and CA3 on linear tracks, a T-maze,
  an open field, a wheel and sleep: hc-3's sorted units with its cell-type and
  region labels, and the LFP of every site on request. Six sessions are tied
  to the paper by inference (6 of the 12 recordings behind Maboudi et al.
  2018's 18 sessions "previously used by [Diba and Buzsáki, 2007]"); each
  registry row says whether, and why.
  hc-3 holds no position for any of them; the default,
  `2006-6-7_16-40-19`, takes its 2-D positions from Maboudi et al.'s sample
  file, whose spikes match hc-3's to 1 µs (95.3%). The other 26 load with
  `rec.times` on the LFP's sample clock and no positions.
- Registries can name sessions read from members of a CRCNS `.tar.gz`
  (`_fetch.crcns_url`): one stream of the archive fetches every member
  needed, the LFP member likewise on request, and the download warning gives
  the archive's size only when a member is missing, for the LFP too.
  `fetch_all` compares the free disk space with the members it keeps, not with
  the archives it reads. A row can state its own
  checked facts (`stated`), for a session tracked by other means than the
  rest of its dataset.
- Readers for NeuroSuite `.xml`, `.res`/`.clu` and `.eeg` files, and
  inert stand-ins for the functions, types and deques a `dill` pickle holds,
  so nelpy objects with HMMs and tuning curves can be read without running
  them. A pickle may call the functions the readers allow but not change
  them: one that tries (a `BUILD` on `numpy.dtype` that set its defaults
  made every later read in the process fail) is refused. So is an array whose
  pickled state is set twice, or does not hold the data its shape and dtype
  need: NumPy trusts that state, and a crafted `.npz` or `dill` file could crash
  Python.
- Worked result, not possible yet (its criterion is not met): on the one
  session with positions, `ripple_detection`'s
  `diba_2007` events judged with `DIBA_BUZSAKI_2007` put 41 of 46 significant
  reverse events after the run (89.1%, paper 85%) but 18 of 30 forward events
  before it (60.0%, paper 95%, p = 0.18 against one half). With hc-3's units
  the significant events are not significantly more than chance; Diba's own
  sorting of the same session gives 19.1% significant, 91.7% reverse after
  and 48.6% forward before. Events are 0.56 and 0.54 per second still on a platform. The
  paper's rate is a loose baseline: "averaging 19 events per session, or 0.1
  events per second of immobility", but 2,450 events in 69 sessions is 35.5
  per session. 43.6% of the detected windows (389 of 892) start after 60 ms
  with no spike from any pyramidal unit, the strictest reading of the
  paper's silence; those alone are 0.33 and 0.28 per second.
- The worked result's criterion, fixed before the run, assigned an event
  found for both directions among the significant templates first (18 of 29
  forward before, 62.1%, p = 0.13). After the result was seen, the
  assignment was changed to the paper's: the template with more
  participating cells, then the stronger correlation, significant or not
  (16 of 27, 59.3%, p = 0.22). Both results are recorded.
- Also after those results were seen, `DIBA_BUZSAKI_2007` took the paper's
  significance cut, at most 25 of 500 shuffles as extreme instead of 24
  (more correlated "than 95 percent of the shuffled events"). With it, 18 of
  30 forward events are before the run (60.0%, p = 0.18), or 20 of 32 (62.5%,
  p = 0.11) with significant templates first; reverse 41 of 46 either way.
  hc-3's units give 76 significant events of 714 (was 72), Diba's sorting
  183 of 956 (was 175). Every earlier result is kept in the record and the
  dataset page.
- hc-3's electrode table is read by position: a blank shank region is
  missing (`brain_region` None, with a watch-out) instead of shifting every
  later shank's region; no session of Diba's rats has a blank interior
  shank. A cell-table `cellType` other than `p`, `i` or `n` is refused
  instead of becoming a missing label. An empty `.clu` file is reported as
  empty.

### Datasets: Shin et al. (2019), W-maze learning with CA1 and prefrontal cortex

- `shin_2019`: DANDI 000978 (CC-BY-4.0), rats learning a W-maze alternation
  task in one day, eight run sessions between rest in a sleep box, with dorsal
  CA1 and prefrontal units and the LFP of every tetrode. All nine files are
  offered: the paper's six rats (ER1, KL8, JS14, JS15, JS17, JS21) and JS34 and
  ZT2, which the paper does not include. The dandiset names no paper; the link
  is inferred from the rats, the task and the correct-trial count (1,537 in the
  six files, 5 of them a session's first trial from the centre well back to
  it; 1,533 in the paper). The default, JS14, is checked by hand.
- The files are 28 to 47 GB, half of each a copy of the LFP, so they are never
  downloaded: `load("shin_2019")` reads the units, position, epochs and trials
  by byte range (47 MB in 20 s for JS14), and `rec.lfp.fetch(channels,
  stream=True)` reads the LFP the same way. A registry can now say its files
  are read by byte range (`archive.stream_only`); `load()` then streams them
  unless the file is already in the cache.
- **Fix:** `rec.lfp.fetch(channels)` without `stream=True` downloaded the
  whole 28 to 47 GB file, and `fetch_all("shin_2019")` every file. The LFP
  file now carries the session's stream-only reason (`LFPFile.stream_only`),
  so `fetch()` streams it unless it is cached, and `fetch_all` refuses a
  dataset with an uncached stream-only session before downloading anything.
  `fetch()` announces such a stream with a `DownloadWarning`, since it reads
  gigabytes and caches nothing.
- `rec.units["brain_region"]` reads the units table's `electrodes` column as
  the tetrode numbers it holds. pynwb reads it as rows of the electrodes table,
  which puts 35 of JS14's 72 units in the wrong area. The watch-out also warns
  that the files' electrode group objects are numbered differently from
  `group_name` (on JS14 the object `Tetrode22` holds `tetrode23`'s rows), so
  looking a tetrode up among them puts 14 of JS14's units on another tetrode
  or none.
- The W-maze is a track graph fitted to the run sessions' samples, with the
  three wells as regions; trials keep the file's start and end well,
  outbound or inbound, and correct. The trials conversion quotes the table's
  column descriptions, which name well 1 the centre, well 2 the left and
  well 3 the right.
- Worked result, not met: the paper's per-visit counts at the reward wells,
  attempted on its six rats with `ripple_detection`'s `shin_2019` detector and
  the `SHIN_2019` replay recipe. Over 1,488 visits the second run found 11.51
  s of immobility, 7.93 SWRs and 1.29 replay events per visit, against the paper's
  10.3 s, 7.3 and 0.9, and 87.0% of visits with two or more SWRs against
  85.7%, each within the mark fixed before the run; candidate events are 3.69
  per visit against 2.3, and 73.1% of visits hold two or more against 53.4%,
  outside their marks. The first run met five of the six marks (75.5% of
  visits with two or more SWRs failed); after it was seen, the visit was
  corrected to one stay when the head LEDs swing out of the 15 cm circle and
  back (116 visits had been 0 s), the 3 Hz place-cell peak is read before the
  15 cm well cut, and the templates leave out SWR times, as the paper and the
  lab's code do. The dataset's page lists what the files lack (the infrared
  beam times, interneuron labels, the ripple tetrodes) and the SWR counts
  measured without the detector's 15 ms minimum.
- The shin_2019 worked result was run a third time, after the second run's
  result was seen: the templates take correct trials only ("Only behaviorally
  correct trials were included for replay"), each from the well exit at its
  start well to the well entry at its end well, where the trials table's rows
  had run from leaving one well to leaving the next; and `SHIN_2019` counts
  shuffles as the lab's code does, k / n with ties not counted. Replay is now
  1.38 events per visit (was 1.29) and candidates 3.65 (was 3.69), 72.1% of
  visits holding two or more (was 73.1%); the same four of six marks hold.
  Of the 113 calls added by not counting ties, 46 are events no shuffle beats
  but many tie; no event has every shuffle tied. The second run's numbers are
  kept as `shin_2019.PER_VISIT_EARLIER`; where a trial starts and ends is our
  choice, and the place cells depend on it.
- The `shin_2019` dataset's page gives how the line fit of the Jadhav lab's
  sleep-replay script (its sampling and p-value, run on the same candidates)
  changes the verdicts (`SHIN_2019`'s notes point there): on JS14, 51 events
  are replay only for the recipe and 27 only for the script (21 in the second
  run). The differences come from its sampling and the random draws; both
  count shuffles as k / n with ties not counted.
- `datasets.load` works under pandas 3.1 with warnings as errors: pandas 3.1
  deprecates the `future.infer_string` option that mat-io's import sets, and
  the guard that restores it no longer raises that deprecation warning. The
  caller's setting is still restored on every pandas version (pandas 3.0 and
  3.1 still let it be turned off), so loading a dataset does not turn string
  inference on.

### Environment: bin sequences, region subsets and the cost of smoothing

- **Breaking:** `Environment.subset(region_names=...)` is now
  `subset(regions=...)`, the name the API contract gives several regions. It
  takes what `env.region_mask` takes (a name, a list, tuple or array of names
  or `Region` values, one `Region`, or a mapping) and keeps exactly the bins
  `env.region_mask(regions)` selects. `region_names=` raises a `TypeError`,
  and a single name no longer needs a list: `env.subset(regions="goal")`.
- **Breaking:** `bin_sequence` and `bin_sequence_with_runs` refuse an
  `outside_value` other than `-1` or `None`. Any other integer was accepted
  and the outside samples were marked `-1` all the same.
- **Breaking:** `transitions(lag=...)` takes a positive integer; a float such
  as `1.5` raised Python's slice `TypeError` and now raises a `ValueError`
  that names `lag`. `reachable_from(metric="hops")` refuses a fractional
  `radius`, which was rounded down without a word (`radius=2.9` gave 2 hops).
- `bin_sequence` documents what it always did: a sample with a NaN
  coordinate, and a sample that touches no valid interval, is removed from
  the sequence, with either `outside_value`. With `dedup=False` the result
  can therefore be shorter than `times` and does not index it; the docstring
  said such samples got `outside_value`. Use `env.bin_at(positions)` for one
  bin per sample. The spatial-analysis guide counted time outside the
  environment from the deduplicated sequence, which counts runs, not
  samples; it now uses `bin_at`.
- `Environment.occupancy(bandwidth=...)` smooths without building the
  `(n_bins, n_bins)` kernel, as `env.smooth` does. On a 6561-bin grid the
  peak working memory fell from 3.1 GB to 0.3 GB (0.5 GB to 0.2 GB at 2601
  bins). The result matches the kernel to about 1e-7 of its largest value and
  keeps the total; tolerance-level negative values far from the animal are
  set to zero. The first call computes the environment's diffusion
  eigenbasis, which later `occupancy`, `smooth` and `diffuse` calls reuse.
  For a bandwidth that is small for the arena that first call is slower than
  the kernel was (38 s against 8 s at 6561 bins and a 5 cm bandwidth, 5 s
  against 1.6 s at 2601 bins); for a 12 cm bandwidth it is faster (3 s
  against 9 s at 6561 bins).
- The first `env.smooth` or `env.diffuse` at a bandwidth that needs between
  a fifth and a half of the diffusion modes no longer runs a large truncated
  eigensolve first: it solves the full basis at once. On a 51 x 51 grid of
  2 cm bins with a 5 cm bandwidth the first call fell from 24 s to 4 s, and
  on a 26 x 26 grid with a 12 cm bandwidth from 1.2 s to 0.35 s. The
  threshold is the measured crossover: a truncated solve for 20% of the
  modes took 0.6, 3.2 and 32 s on 1225, 2601 and 6561 bins against 1.0, 3.8
  and 28 s for the full one. Results changed by at most 2e-7 of the largest
  value, inside the stated truncation tolerance. Grids of 6561 bins did not
  get faster: there the eigensolve itself takes about 30 s either way.
- `env.info()` (and `print(env)`) gains a `Connected Parts` line when no
  path joins some bins to the rest, as happens when `from_samples` builds
  bins from sparse positions or one stray tracking sample: path distances
  between parts are infinite and smoothing does not cross them. Nothing is
  printed for a connected environment.
- `distance_between(metric="euclidean")` says how to get the straight line
  (`np.linalg.norm` between two points, or `distance_to(...,
  metric="euclidean")` between bin centers) instead of only listing the two
  path metrics. `transitions(method="diffusion")` documents that its matrix
  holds `n_bins ** 2` values.
- `tests/test_package_layers.py` checks two rules of the contributing guide
  across the package: no import of another package's `_` module, and no read
  of an `Environment`'s private state outside `neurospatial.environment`.
  The 80 existing exceptions are listed in
  `tests/data/layering_exceptions.txt`, a list that only shrinks. Four
  imports that bypassed re-exports already in `neurospatial.environment` now
  use them.

### Documentation: measured false-positive rates of published nulls

- The notes of `TIROLE_2022`, `OLAFSDOTTIR_2015`, `BUSH_2022`,
  `OLAFSDOTTIR_2017`, `KUDRIMOTI_1999` and `LANSINK_2009` now give the rate
  at which each recipe calls simulated events or sessions without replay or
  reactivation significant, against its nominal rate, and name the test that
  pins the number. Each of Tirole's three nulls alone calls 1.3 to 2 times
  α (all three together hold α); the cell-identity shuffle calls 12%
  (`OLAFSDOTTIR_2015`) and 9.3% (`BUSH_2022`) at a nominal 4%;
  `OLAFSDOTTIR_2017` holds its α but gives too many p-values below 0.5;
  Kudrimoti's t test calls 4.0% at a nominal 2.5% (pairs share cells), and
  Lansink's bootstrap 0.1%. `LIU_2023` notes a smaller excess that no test
  pins: 4.8% of 5,000 such events at a nominal 4%, and 21.1% with p < 0.2
  against 19%. The recipes keep their papers' methods, so
  results still compare with the papers. `replay_significance`,
  `shuffle_cell_identity`, `shuffle_place_fields_circular`,
  `explained_variance_reactivation` and `ReactivationMethod(test=...)` say
  the same, and the replay and reactivation guides add a one-line caution.
  `shuffle_place_fields_circular` no longer says it is more conservative
  than the cell-identity shuffle: no test compares the two on the same
  events.

### Replay: the uncited 2-D place-field shuffle is removed

- **Breaking:** `neurospatial.replay.shuffle_place_fields_circular_2d` is
  removed. No named null used it, and it did not follow a published method.
  Pfeiffer & Foster (2013) tested trajectory events by "randomly shuffling
  each cell's place field in both the x and y dimensions", but neither the
  paper nor its Supplementary Information says how a field was moved, what
  happened at the arena walls, or what a moved field held in unvisited bins,
  and no code was published. A circular roll was our own choice, and it moved
  the NaN of unvisited bins into visited ones. In a 2-D arena, shift spike
  times with `shuffle_spike_times_circular` or permute cell identity with
  `shuffle_cell_identity`. The `PFEIFFER_FOSTER_2013` Notes now say this.

### Documentation: how well p-values and credible regions are calibrated

No p-value or interval changed. Each of these was checked against
simulated data where the null or the model holds, and the docstrings now
give the measured rates:

- `circular_linear_correlation` (CircStat's `circ_corrcl` p-value) is
  conservative for small samples. Its p-value is never below `exp(-n / 2)`,
  so with 5 or fewer pairs it cannot reach 0.05. It is calibrated at 0.05
  from about 20 pairs, and at 0.01 from about 200.
- `circular_circular_correlation` (CircStat's `circ_corrcc`) is calibrated
  from about 30 pairs and conservative below 10.
- The Wald test of `circular_basis_metrics` is calibrated from about 100
  spikes and conservative with 20 to 50. `is_modulated`'s magnitude gate
  lowers the false-positive rate only when there are many spikes.
- `compute_phase_precession`'s shuffle p-value is uniform for untuned cells
  with 10 to 100 independent spikes.
- `credible_region` says when a region's mass is its coverage. With rates
  fitted on 10 minutes of training, 95% regions covered 96% on a simulated
  track with the default estimator, 90% with unsmoothed binned rates, and
  84% in a simulated open field (95% after 50 minutes).
- `decode_jointly`'s template probability is calibrated on simulated
  spikes, including a template trained on part of its track.

### Place fields: a watershed way to split touching fields

- **Breaking:** `detect_place_fields`, `has_place_field`,
  `SpatialRateResult.has_place_field` and `population_coverage` take
  `subfields="core" | None` in place of `detect_subfields=True | False`.
  `"core"` (the default) is the FMAToolbox `MapStats` subfield rule, as
  before; `None` does not separate merged fields. The old name is gone.
- New `subfields="watershed"` keeps the fields that `"core"` finds, but each
  bin goes to the field whose peak it is reached from by flooding down the
  map (through `env.connectivity`, so on every layout), and each field ends
  at `threshold` times its own peak. With `"core"`, a weak field next to a
  strong one grows through the strong field's edge and around it: for a
  10 Hz and a 3.3 Hz field 24 cm apart (8 cm wide) the weak field has 184 bins
  and a centroid 12 cm off; with `"watershed"` it has 82 bins and a centroid
  1.4 cm off, and the strong field 122 bins (112 alone). It never reports
  more fields than `"core"`: on seeded noise maps and simulated untuned
  Poisson units it reported the same count or up to 3 fewer per map (a basin
  too small to be a field). This is neurospatial's own construction; the closest published
  method is the `MapStats` subfield rule.

### Cell-type verdicts: measured false-positive rates and power

- The circular-shift p-values of `place_cell_significance`,
  `head_direction_cell_significance`, `spatial_view_cell_significance`,
  `object_vector_cell_significance` and
  `egocentric_object_vector_cell_significance` reject untuned cells at the
  rate of an exact test and are uniform (600-1400 simulated untuned cells
  each; head direction measured on 90,000 cells, see below). The place-cell
  rate of 7.25% seen once on 400 cells sharing one
  trajectory was chance: 1400 cells on seven trajectories rejected 4.4%
  against 4.5% expected. No code changed.
- `is_place_cell`, `is_spatial_view_cell`, `is_object_vector_cell` and
  `is_egocentric_object_vector_cell` also need the bias-corrected
  information to reach `min_info`, which no untuned cell did: their
  false-positive rate is well below `alpha`. Their Notes now give the
  measured rates and how detection grows with peak rate.
- `is_head_direction_cell` Notes: on 90,000 simulated untuned cells the
  shuffle rejected 4.66% at 199 shifts with the default `min_shift` and
  4.58% with `min_shift=0`, where an exact test rejects 4.5% (standard
  error 0.07 points); the verdict at its default 1000 shifts rejected 5.0%
  of 6,600. Sets of 10,000 cells ranged from 4.4% to 5.2%. The default
  stays at 20 s.
- `is_spatial_view_cell` Notes: with `gaze_model="fixed_distance"` a place
  cell passes as a spatial view cell (all 50 simulated place cells at a
  10 cm view distance); with the ray-cast gaze none did. With the ray-cast
  gaze the shuffle alone was significant for 26-46% of simulated place
  cells (13 to 23 of 50), and none passed the verdict only because their
  bias-corrected information stayed below the 0.5 bits/spike cutoff (0.46
  at most); a lower `min_info` admits them (7 of 50 at 0.25).
- `DirectionalRateResult.tuning_pvalue` Notes: the false-positive rate for
  cells whose rate drifts slowly was given as 0-1%. It is about 5% when the
  heading diffuses smoothly, and 0.5% (conservative) for movement heading
  in a walled box, where wall reflections make the heading autocorrelation
  turn negative.
- `SpatialRatesResult.label_cell_types` Notes: untuned cells are labeled
  grid in 1.8% of cases and border in 15% (1 m square) and 11% (1 m circle)
  over 400 sessions each, but 0-63% from one session to the next and 6-23%
  over 20 sessions, because untuned cells score at or just below the
  session's `untuned_border_score`.
- `spatial_information_bias` Notes record its agreement with the
  information of simulated untuned cells: within 1 standard error at 1000
  spikes for both kernel estimators and a fixed-penalty GAM, and within 4%
  at 100 spikes. For `method="binned"` the bias is less accurate when bins
  are visited unevenly: smoothed maps over-predict by 6-20% at 100 spikes
  and 0-6% at 1000, so their screens are conservative, and unsmoothed maps
  under-predict by 7-8% at 1000 spikes.

### Behavior: VTE offers the Redish lab's velocity estimator, by default

- `head_sweep_from_positions`, `compute_vte_trial` and `compute_vte_session`
  take `method=`, how the orientation of motion and its change (dPhi) are
  estimated:
  - `"adaptive_window"` (default) follows Papale et al. 2012 and the Redish
    lab's code: the lab's adaptive-window estimator (`dxdt.m`, called by the
    lab's zIdPhi code with a 0.5 s window and 0.1 s smoothing), run over the
    whole recording and summed over the pass. On three synthetic paths, over
    samples away from the ends of the recording, IdPhi equals the lab's code
    run in GNU Octave to 1e-12 (times the sample interval: the lab sums
    rad/s, IdPhi here is in radians); real tracking, whole-pixel pauses and
    the first samples of a run have no stored lab value. It follows the
    published estimator, but at a cost: it fits x and y separately, so IdPhi
    depends on the camera's axes (rotating the same trajectories by 0.3 rad
    changed IdPhi by -25% to +68%, 5-95% of 46 Carey et al. 2019 passes); it
    captures about half the turn of a scan swinging once a second; and it
    counts a sharp reversal as 11π/15 at 30 Hz. Compare its raw IdPhi only
    within one camera setup.
  - `"line_fit"` is the previous estimator, neurospatial's own: the
    direction of the 0.1 s Gaussian line-fit velocity of the pass's samples,
    with IdPhi the sum of its changes. It is rotation-invariant, so use it to
    compare raw IdPhi across setups. Its results are unchanged.
- Over 24 Carey et al. 2019 sessions the two methods gave the same VTE
  verdict (zIdPhi within session) for 96-97% of trials.
- With the default, `compute_vte_trial` needs the recording around the pass,
  not the pass alone, because dPhi is estimated over the whole recording.
- The `min_speed` gate applies with either method, though the lab's code has
  none: with the lab's estimator and no gate, 0.3 cm tracking jitter on a
  still animal scored 5 to 17 rad over 1.5 s, against 3.5 to 4.9 rad for a
  real scan. The gate uses the same speed as the reported `mean_speed`, that
  of the pass's samples, so a pass with no sample above the gate has a NaN
  head sweep, not 0. With `min_speed=0` the adaptive window counts samples
  whose speed is exactly 0, as the lab's ungated sum does (its orientation
  at zero velocity is `atan2(0, 0) = 0`, read from the lab's code, not
  compared with its output), so a still pass has a head sweep of 0;
  `"line_fit"` gives a zero-speed sample no direction, so a still pass
  stays NaN. The adaptive window's run-edge rules and timing by the
  actual sample times are neurospatial's; the Notes of
  `head_sweep_from_positions` list what follows the lab's code and what
  does not, and the estimator's cost by sampling rate (about 1 s per
  recorded hour at 120 Hz, 20 s at 500 Hz and 90 s at 1 kHz).
- Tracking sampled at 4 Hz or slower has no adaptive-window head sweep,
  since the 0.5 s window then holds fewer than 3 samples; the VTE functions
  warn and say so.
- `head_sweep_magnitude(headings)` is unchanged: the discrete sum of wrapped
  heading changes that `method="line_fit"` uses.

### Distances: one any-angle geodesic, and a faster `bin_graph` metric

- A geodesic distance between two positions no longer depends on their
  order. When the straight segment stays inside the environment it is the
  straight line. Otherwise the path is grown from both ends and the shorter
  one is kept: the any-angle search (Theta*) is not always optimal, and near
  walls the path grown from one end could be longer than the one grown from
  the other: over every pair of bins, by at most 5.5% on square grids (5, 4
  and 2 cm bins in a 100 cm box with one or two walls), 7.2% on rectangular
  bins, 9.8% on hexagonal bins, 6.3% on a 3-D grid and 16.2% on a
  triangular mesh. This changes `decoding_error`, `shortest_path_length`,
  `step_lengths`, `traveled_path_length`, `mean_square_displacement` and
  the other behavior functions with `metric="geodesic"` where a wall is in
  the way; it is never longer than before. One exception remains: on
  hexagonal bins with missing hexagons, the test of whether a segment stays
  inside probes it at steps (1.5 cm for 3 cm hexagons) and can answer
  differently for the two orders of a pair, so a pair can still read
  differently by order (47 of 5,811 random pairs around 3 cm hexagons with
  7 missing), and a segment that counts as inside can cut up to 1.3 cm
  through a missing hexagon.
- `mean_square_displacement(metric="geodesic")` took the shorter of the two
  grown paths for every pair but never the straight line, so two positions
  that see each other could read up to 0.56 cm too far apart (100 cm box,
  2 cm bins, two walls). It now measures what `shortest_path_length` does.
- One-to-all distances (`distance_field`, `Environment.distance_to`,
  `neighbors_within`, `Environment.reachable_from` and the goal distances)
  are grown from the source only. Their Notes say so: such a distance is
  never shorter than the symmetric pair distance and never longer than the
  bin-graph distance, it exceeded the pair distance by at most the
  percentages above, and a geodesic neighborhood is therefore one-way near
  walls. `distance_field` also documents that with several sources a bin
  can read its distance to a source that is not the nearest: not on
  8-connected square or 26-connected cubic grids, but for 1.7% of bins on a
  4-connected square grid (by up to 1.3 bin spacings) and 1.0% on a
  triangular mesh.
- On a grid that joins only face neighbors (`connect_diagonal_neighbors=False`),
  a straight line through a cell corner no longer counts as blocked when
  every cell around the corner is a bin and every two of them that share a
  face are connected, on square, rectangular and 3-D grids. Before, a geodesic
  between bin centers in an open room of such a grid was up to 41% longer
  than the straight line for a third of the pairs; it is now the straight
  line. A corner that touches a missing cell, the outline or a wall still
  blocks. A grid rotated or reflected with `apply_transform` does not have
  this rule yet: joined by faces only, it still blocks such lines.
- On a triangular mesh a path may start or end at a vertex on the
  environment's edge. Before, such a path went by way of a triangle's
  centroid, up to 4.3 cm longer in a 30 cm room of 3 cm triangles.
- `metric="bin_graph"` is a third choice for every behavior function with
  `metric=` and for `decoding_error`. It walks the connections between the
  centers of the positions' bins. It is faster for long sessions, fine grids
  and many pairs, but every position in a bin gets its bin center's distance,
  and an oblique distance reads up to 8.2% long on a square grid, 15.5% on a
  hexagonal grid and 12.8% on a 26-connected 3-D grid. It is exact between
  bin centers on a track, and it works on egocentric polar environments.
- `metric="geodesic"` on an egocentric polar environment raises
  `CartesianOnlyError`, whose message suggests `metric="bin_graph"`. The
  behavior functions already refused it; the `ops` distances, the basis
  center selection and `Environment.distance_between` accepted it before and
  walked the bin graph.
- `rate_map_centroid` takes `method="bin_graph"`, the medoid along the bin
  graph. `fields_table()` uses it for the centroid on a polar environment,
  where it used the bin-graph geodesic before, so polar centroids do not
  change.
- `distance_field`, `pairwise_distances`, `geodesic_distance_matrix` and
  `neighbors_within` take the environment as their first argument instead
  of its graph, and `metric="geodesic"` (the default) now measures the
  shortest path inside the environment at any angle, as the behavior
  functions do: the straight line between bin centers when nothing is in the
  way. Before, they walked the bin graph, which reads an oblique distance up
  to 8.2% long on a square grid (15.5% on a hexagonal grid). The bin-graph
  walk is `metric="bin_graph"` and gives exactly the old values. `weight=`
  and `bin_centers=` are gone: lengths come from the environment, and edge
  counts are `Environment.reachable_from(..., metric="hops")`. Geodesic
  matrices are symmetric (the shorter of the paths grown from either bin)
  and cost one any-angle field per bin that some other bin cannot see:
  2.6 s for 2,500 open bins and 32 s with walls, against 0.6 s for
  `metric="bin_graph"`.
- `geodesic_distance_between_points` is removed; use
  `Environment.distance_between`.
- `Environment.distance_between`, `Environment.distance_to` and
  `Environment.reachable_from(metric="geodesic")` measure the any-angle path
  too, and take `metric="bin_graph"` for the old walk. `distance_between`
  with `points=` now measures between the points themselves rather than
  their bins' centers. Its `edge_weight=` argument is replaced by `metric=`.
- `graph_convolve` applies a callable kernel to the any-angle distance, so a
  kernel of distance is round in an open arena; `metric="bin_graph"` gives
  the old octagonal kernel.
- `spatial_autocorrelation` on layouts without a regular grid (hexagonal
  bins, meshes, tracks) groups bin pairs by the any-angle distance. Before,
  the bin graph read distances on a hexagonal layout a median of 11.5% and
  up to 15.5% long, so the radial profile's peak, and a grid spacing read
  from it, sat that much too far out. `spatial_autocorrelation_radial`
  measures an environment's pair distances once and keeps them with the
  environment (up to about 5,600 bins, a 256 MB matrix), so the other units
  of a population reuse them; larger environments measure them per map.
- `geodesic_rbf_basis` measures each basis function's distance along the
  any-angle path, so a basis function is round in an open arena instead of
  an octagon; `metric="bin_graph"` gives the old basis exactly.
  `select_basis_centers(method="farthest_point")` takes the same `metric=`,
  and `geodesic_rbf_basis` passes its own. The heat-kernel and Chebyshev
  bases, which are built on the bin graph, still spread farthest-point
  centers along it.
- Distances that build on these functions follow them: the geodesic
  `rate_map_centroid` and `field_shift_distance`, the geodesic place-cell and
  object-vector-cell simulations, and the object distances behind
  geodesic object-vector maps.
- The default `distance_range` of the object-vector and egocentric rate
  maps is now an upper bound on the distance from every position inside the
  environment. With `metric="geodesic"` it is the path through bin centers
  plus the farthest a position can be from its bin's center, with a margin
  for rounding, so time at exactly the farthest distance (the far end of a
  150 cm track from an object at its start) falls in the last ring. It is
  usually one ring longer than before (145 cm instead of 140 cm in a 100 cm
  box of 2 cm bins with the object at (0.1, 0.1)). With
  `metric="euclidean"` it uses the arena's own box, which includes a
  track's width, and for an object at a fixed position outside that box it
  reaches the box's far corner. Before, positions across a track's width
  and fixed objects outside the environment could be beyond the range and
  dropped out of occupancy and spike counts. For an object inside an open
  arena the Euclidean default is unchanged.
- An object whose position changes over the session (positions per sample,
  or a line or polygon landmark) keeps the arena's diagonal as its default
  range, as before: pass `distance_range` if it leaves the arena. Time when
  it is farther away is reported by `fraction_of_time_in_distance_range`.
  Bins found by nearest center are covered out to their `max_distance`, and
  with no finite `max_distance` at their centers, as before. A fixed object
  with a NaN or infinite coordinate is left out of the default range.

### Place fields: a field next to a split field is no longer lost

- `detect_place_fields` set aside the whole region of a candidate it then
  discarded as the flank of an earlier field. After the subfield rule split
  two touching fields, that region could include the second field, which was
  then never reported. A flank candidate now sets aside only its own bin, so
  the neighbouring field is found from its own peak, as the Notes describe.
  Found by comparing with FMAToolbox `MapStats`; on noisy simulated maps a
  few more fields are reported; smooth maps take the same time as before
  and noisy maps less.

### Decoding: geodesic error follows the any-angle path

- `decoding_error(..., metric="geodesic")` measures the shortest path inside
  the environment between the decoded and actual positions, as the behavior
  functions with `metric="geodesic"` do. Before, it walked the bin graph
  between bin centers, which in an open arena overstates a straight-line
  error by up to about 8% and rounds it to bin-graph steps. A position
  outside every bin is measured, on a track, from its projection onto the
  track like any other position; on hexagonal, mesh and rotated-grid bins,
  from the nearest point of the environment; and on other grids from the
  nearest point of the bin with the nearest center. Errors stay continuous
  across the environment's edge.

### Documentation: what the distance functions measure

- The bin-graph distance functions (`distance_field`, `pairwise_distances`,
  `geodesic_distance_matrix`, `Environment.distance_between` and others) now
  say that they walk the bin graph between bin centers, which can exceed the
  straight line by up to about 1.082 times on a square grid, 1.155 on
  hexagonal bins and 1.128 on 3-D grids.
- `Environment.compute_kernel` names the polar distance correctly: the
  chord between the places, or `r1 + r2` across an open angular seam.
- `heat_kernel_basis` says that it matches the columns of
  `compute_kernel(..., mode="average")`.
- `rayleigh_test` says its p-value is 0.0 when it is below the smallest
  float, as in CircStat, and that `exp(-z)` is conservative for small
  samples, not anti-conservative.
- `simulate_trajectory_ou` explains that its 8 cm/s default speed is
  RatInABox's 1-D value; RatInABox's 2-D default has mean 10.0 cm/s.

### Statistics: one name for the time-bin shuffle

- `shuffle_time_bins_coherent` is removed. It returned exactly what
  `shuffle_time_bins` returns, which already permutes the time bins of all
  neurons together. Use `shuffle_time_bins`.

### Behavior: VTE follows Papale et al. 2012

- `compute_vte_session` measures each trial over its first pass through the
  choice-point zone `region`, as Papale et al. 2012 did. The window starts at
  the trial's first sample in the region and ends before the first later
  sample outside the region, outside `epochs`, or past a `max_gap` gap or a
  declared break. A later re-entry in the same trial is not used. Before, the
  window was a fixed time before the first entry.
- `window_duration` is removed from `compute_vte_session`. `window_start` is
  now the entry time. `window_end` is the time of the first sample after the
  pass, or the trial's `stop_time` when the pass lasts to the trial's end.
- Define `region` as the zone the animal passes through while it deliberates,
  for a T-maze from partway up the stem to the entrances of the arms. A small
  point at the junction holds too few samples, and such trials are marked
  `"too_few_samples"`.
- `compute_vte_trial(times, positions, start_time, stop_time, ...)` replaces
  `compute_vte_trial(times, positions, entry_time, window_duration=...)`. It
  measures the samples in `[start_time, stop_time)` within the time segment
  that holds `start_time`. Passing a session trial's `window_start` and
  `window_end` measures the same samples.
- `head_sweep_weight` defaults to 1.0 in `compute_vte_session` and
  `vte_index`, so the VTE index is zIdPhi alone, as in Papale et al. 2012.
  Before, it was 0.5, an equal blend of head sweep and slowing. Pass
  `head_sweep_weight=0.5` for the old blend. With the default, a session whose
  speeds do not vary no longer warns, since speed does not enter the index.
- The `vte_threshold=0.5` cutoff is unchanged. It is neurospatial's choice:
  Papale et al. state no cutoff.

### Spatial bases: heat-kernel basis in physical units

- `heat_kernel_wavelet_basis` is renamed `heat_kernel_basis`. Its functions are
  low-pass heat kernels, not wavelets. It takes `bandwidth=` in environment
  units, as `geodesic_rbf_basis` and `env.smooth` do, in place of `scales=` in
  bin-spacing² units. Each kernel's standard deviation is its bandwidth at any
  bin size, and column c equals column c of `env.compute_kernel(bandwidth=b)`.
  To keep an old basis, pass `bandwidth = sqrt(2 * scale) * env.bin_spacing`.
- `heat_kernel_basis` and `geodesic_rbf_basis` default to `bandwidth=None`:
  5 cm, the rate-map smoothing default, converted to `env.units` (0.05 for
  meters). Without metric units they refuse and ask for `bandwidth=`. Before,
  `geodesic_rbf_basis` used 5.0 in whatever units the environment had, so an
  arena in meters got 5 m kernels that covered it whole.

### Simulation: grid cells follow Solstad et al. 2006

- `GridCellModel` maps the three-cosine pattern onto [0, 1] by
  `(2/3) (g + 1/2)`, Solstad, Moser & Einevoll 2006 eq. 2. It used to
  rectify, `max(0, g)`, which set the rate to `baseline_rate` over the whole
  space between fields and narrowed every field. The rate is now `max_rate` at
  field centers and `baseline_rate` only at the points farthest from them.
  Simulated grid maps and the rate maps fit to them change; the grid-score,
  simulation and validation tests pass unchanged.

### Decoding: posterior entropy is measured over space

- `posterior_entropy(env, posterior)` takes the environment, like `map_bin`
  and `credible_region`, and weights each bin by its size:
  `H = -sum(p * log2(p / w))` with `w` the bin size over the mean bin size.
  That is `log2(n_bins)` minus the divergence from the uniform-over-space
  prior. On equal bins it is the Shannon entropy over bins as before. On
  unequal bins a posterior flat over space now has the maximum,
  `log2(n_bins)`; before, entropy counted bins and called it less certain.
- `DecodingResult.posterior_entropy` and the streamed summary use the same
  rule. On an environment that mixes lengths and areas, `posterior_entropy`
  refuses, as `map_bin` does, and `summary()["mean_entropy"]` is NaN.

### Replay scores follow the published method by default

- `fit_linear_trajectory` takes `n_samples_per_time_bin=10000` in place of
  `n_samples`. The default now samples 10,000 positions from every decoded time
  bin, as Karlsson & Frank 2009 did. Before, it drew 10,000 in total, which
  matched neither Karlsson & Frank nor the Jadhav-lab code. The estimate is the
  same; its Monte Carlo spread in R² is 4 to 7 times smaller on simulated sweeps
  of 10 to 40 time bins, at the same run time. With `allocation="spikes"` the
  count is the mean per time bin. Replay recipes pass it straight through.
- `bias_similarity` and `bias_similarity_significance` compute the cosine as
  Liu et al.'s lab code does (neuro_py `cosine_similarity_matrices`): an
  undefined pair counts as 0 in each matrix and stays in that matrix's norm.
  Before, the cosine ran over the pairs both matrices define. Template pairs
  whose cells are silent in the event now lower the similarity. Cosines are
  smaller in size than before when either matrix has undefined pairs.
- `mean_pairwise_bias` keeps the paper's mean over theta cycles. Its Notes and
  the `LIU_2023_BIAS` recipe now show the lab code's form, one matrix over all
  task theta spikes, as `pairwise_bias_matrix` of the theta-restricted spikes.

### Datasets

- `load("huszar_2022")` no longer raises `KeyError` for its reward table after
  `ndx_events` has been imported in the same Python session, and `kanter_2025`
  and `valero_2022` no longer show pynwb's "Ignoring ... cached namespace"
  warning. These files were written with ndx-events 0.2.0. Once a newer
  ndx-events was imported, pynwb read them with the imported version and left
  out every object of a type that version does not define. The loaders now read
  each NWB file with the extension version stored in the file, so the result
  does not depend on what was imported first. The values of the three default
  sessions are unchanged. This needs hdmf 4.1.0 or later: with an older hdmf,
  such a file raises an error that names both versions and says what to do.
  With hdmf 5 or later, hdmf's `DeprecationWarning` for `TypeMap.copy_mappers`
  comes with such a read.
- Loading `forli_2025` or `vollan_2025` no longer changes pandas settings for the
  rest of the session. Importing mat-io turns on `future.infer_string`, so text
  in every later table became string dtype. Text columns of these two datasets
  now follow your own setting: `object` in pandas 2 by default. Their values are
  unchanged on the sessions checked.

### Spatial bases

- `chebyshev_filter_basis` rounds its spectral radius to 12 significant digits,
  so rounding noise in the ARPACK estimate no longer changes the basis between
  calls with the same `rng`. The radius changes by at most 5e-12 relative to
  before. A radius within a few ULP of a rounding boundary can still differ
  between calls, about 0.2% of values.

### Decoding

- `decode_position` and `decode_position_summary` take `fractional_counts=True`
  for smoothed spike counts, such as a Gaussian spike density summed over a
  window, while still refusing NaN, Inf and negative values. Without it fractional
  values are refused as before, and that message now names the option.

### Event tables

- `add_positions`, `align_events`, `events_to_intervals` and
  `filter_by_intervals` now read times in pandas' nullable `Float64` and `Int64`
  columns; they used to stop with a NumPy `TypeError`. `pd.NA` counts as a
  missing time.
- A time column of text in pandas' string dtype, the default from pandas 3, now
  gets the "non-numeric" `ValueError` that says how to convert it, not a NumPy
  `TypeError`. So does a category or a timezone-aware datetime column.
- A timedelta time column is now refused. It used to pass as numbers, and the
  times were read in nanoseconds rather than seconds.

### Several sessions

- The interoperability guide shows how to keep settings when joining tables.
  `pd.concat` silently empties `attrs` that differ between tables, even by one
  value, at the step the replay and reactivation guides recommend.

### Comparing maps

- The `field_stability` docs no longer give stable and unstable bands, which had
  no source, and they now say that `np.nanmean` leaves out cells that fell
  silent. The guide points to `compare_spatial_rates`, which gives the same
  correlation per unit with a `status` for each unit not scored.
- The `population_vector_correlation` docs no longer say it is near 0 wherever
  the code is unrelated. Cells that keep their rates give a positive value with
  every field moved: 0.16 to 0.72 in simulation. The guide shows how to compare
  each location with distant locations.

### Phase precession

- `PhasePrecessionResult.correlation` is replaced by `rho`, the circular
  correlation between phase and position wrapped at the fitted slope, negative
  for precession. It keeps its own sign, as in the example the Kempter lab
  publishes for its 2012 method, so a weak value can oppose the slope. Of 15
  precession papers read, 6 report
  this coefficient and 2 the old one. The old value was the circular-linear
  correlation, which falls as the slope steepens even on a noiseless line
  (0.78 at one cycle across the field, 0.39 at two) and did not use the fit, so
  it did not say how tightly spikes follow the line, as the guide claimed.
  `rho` also changes with the slope, and it is noisy near one cycle: compare
  cells and conditions with `mean_resultant_length`, and compare with papers
  with `rho`. `circular_linear_correlation` is unchanged.
- The docs for `compute_phase_precession`, `has_phase_precession` and
  `rayleigh_test` now say their p-values assume independent spikes. With burst
  sizes measured on running CA1 spikes, simulated null cells reached `p < 0.05`
  in 10-19% (precession) and 12-17% (Rayleigh) of cells, not 5%. Testing one
  phase per burst gave 4-6% for Rayleigh.

### Laps

- `detect_laps(method="auto")` warns when trips along another route are common.
  It keeps only laps like the first circuit, so on continuous alternation it
  returned 10 of 20 laps, all one way, with no warning. `method="region"` with
  the start region on the shared stem gives both routes.
- `detect_laps(method="auto")` also warns when it finds no circuit at all. A
  recording that starts at a junction used to return no laps with no message.

### Trials

- `detect_trials` and `detect_region_visits` take `min_dwell=`, the shortest
  visit that counts, in seconds. The default, 0, keeps every entry. An entry to
  a region is an arrival, so on a task with wells along a route, walking past a
  well ended the trial: 40 simulated runs gave 56 trials, and `min_dwell=1.8`
  recovered 40.
- `detect_trials` warns when many visits crossed their region without slowing
  down, and the docs say that duration cannot find a trial that stepped out of
  a region, stood and came back.
- `Trial.success` is removed. It meant "reached some other region", so a wrong
  arm counted as a success. Use `trial.outcome == "reached"`, and add your
  task's own correct and error labels with `Intervals.with_fields`.

### Replay tables say when each event happened

- `compare_replay_methods` and `event_properties` gain `start_time`, `stop_time`
  and `interval_id` columns, so an event can be joined to behavior, trials or
  sleep state. `event` is still the position in the list passed in, which
  changes when the list is filtered. `start_time` and `stop_time` are the start
  of the first decoded window and the end of the last, in seconds: a remainder
  shorter than `dt` is not included. They are NaN when neither the event's
  `time_support` nor `dt` gives the window width.
- `DecodingResult.interval_id` is new. `decode_intervals` records the
  `Intervals` id, or the row of an array, and now records `time_support` on the
  events it decodes in one pass, as it already did one interval at a time.
  Joint decodes have no `interval_id`: use `start_time` to join them.

### Overlapping decoding windows

- `decode_intervals` and `bin_spikes_in_time` take `step=`, the time between the
  starts of windows of width `dt`, so the overlapping windows that 12 recipe
  settings record (`time_bin`, `time_step`) can be run directly: 20 ms stepped
  by 5 ms is `dt=0.02, step=0.005`. Windows are whole, a spike counts in every
  window that holds it, and `step` must be at most `dt`.
- `replay_significance`, `detect_replay`, `compare_replay_methods`,
  `dataset_values` and `shuffle_events` refuse `column_cycle`,
  `column_cycle_weighted`, `time_bin_permutation`, `pseudo_event` and
  `spike_train_circular` on overlapping windows. Those windows share spikes, so
  neighboring rows are correlated without any sequence, and these shuffles lose
  that. On simulated events with no sequence a 5% test of a linear fit rejected
  about 12% of events at 20 ms stepped by 10 ms, 24% at 20 ms stepped by 5 ms
  and 61% at 80 ms stepped by 5 ms (`spike_train_circular`: 6% and 26% at the
  last two). `unit_identity` and `place_field_circular` stayed close to their
  rate on tiled bins and still run. A method whose `decoding` settings publish
  overlapping windows warns instead, so it can be run as published: of the 12
  such recipes this applies to `WU_2017`. `dataset_values` and `shuffle_events`
  take the null directly, so they refuse it for every method.
- `DecodingResult.dt` is new: the decoders record each window's width, and it
  decides whether rows overlap, ahead of any `dt=` passed to a replay function.
  A posterior passed as an array records nothing, so pass `dt=` for it to be
  checked. `shuffle_events` now keeps each event's `dt`, `interval_id` and
  `time_support`.

### Documentation corrections

- The replay guide and `decode_intervals` now say that overlapping windows also
  affect recipes with fixed criteria, which have no null to refuse. On simulated
  events with no sequence, at published windows, `CAREY_2019` called 3 to 90% of
  events replay and `WIDLOSKI_FOSTER_2022` 2 to 29%, depending on event length
  and firing rate. The guide shows how to measure this with `null_events`.
- The replay guide no longer says published replay scores correlate weakly in
  general. Tingley & Peyrache's rank-order values (R = 0.003 to 0.126) come from
  released code that correlates sort orders, so they depend on cell numbering.
- `differential-operators.md` no longer cites Stachenfeld et al. 2017 for flow
  fields, which that paper does not discuss, or claims a successor
  representation that the example does not compute.
- `FieldOfView.rat()` cites Wallace et al. 2013 with its correct title and
  journal (Nature 498:65-69). The rat, mouse and primate presets now say their
  angles are approximations: the paper reports a binocular region of about 40
  to 110 degrees that changes with head pitch, not the preset's fixed values.
- `field_shape_metrics`, `spatial_coverage_single_cell` and the metrics guide
  no longer cite a Muller & Kubie paper under a title and volume that do not
  match. The guide now credits the 0.2 place-field threshold to `MapStats` in
  FMAToolbox and neurocode.
- `heat_kernel_wavelet_basis` no longer cites diffusion wavelets or graph
  wavelets. Its functions are low-pass heat kernels, not wavelets, and the
  docstring now says so.
- `grid_score` separates the steps it shares with opexebo `grid_score` from
  its own two choices: the central-peak region rule and starting the annulus at
  twice the central-peak radius.
- `GridCellModel` cites Solstad et al. 2006 only for the three-wave pattern
  and says its rectification has not been checked against the paper.
- About 35 methods and options that are neurospatial's own construction now
  say so in their Notes and name the closest published method. Among them are
  `vte_index`, `detect_laps`, `path_progress`, `object_vector_score`,
  `tuning_pvalue`, `simulated_null_events`, `null_events(kind="spike_shift")`,
  NMF assemblies and the border, object-vector and spatial-view cell models.
- References that no sentence relied on were removed from the decision,
  navigation, trajectory, smoothing, graph and egocentric modules, and from the
  differential-operators guide. `decode_position` names Davidson et al. 2009 as
  the source of the flat prior over bins.

### The 5 cm default bandwidth warns on large bins

- A kernel method with the default bandwidth now warns when 5 cm is below a
  quarter of the bin size, as an explicit bandwidth already did. On 1 m bins
  it smoothed by almost nothing without saying so. The warning also catches an
  `Environment` whose `units` are wrong. Pass `bandwidth=` to silence it.

### Dataset loaders

#### Loading and cataloguing

- New `neurospatial.datasets` module and `datasets` install extra
  (`pip install 'neurospatial[datasets]'`). Downloads are cached in
  `$NEUROSPATIAL_DATA_DIR`, else `~/.cache/neurospatial/datasets`
  (`%LOCALAPPDATA%\neurospatial\datasets` on Windows). The survey harness's
  download code moved into the package; the survey's default cache is no longer
  the repository's `data/datasets/`. A user guide (`user-guide/datasets.md`)
  and one page per dataset (`docs/datasets/`) say what was recorded, the
  conversions and their basis, the pitfalls, the worked result and how to
  cite.
- `neurospatial.datasets.load(dataset, session=None, *, cache=None,
  stream=False, accept_failed_checks=())` fetches one session (the
  dataset's default when `session` is None), verifies its SHA-256, reads it
  and runs the checks. A verified file's digest, size and modification time
  are recorded under the cache's `.verified/` directory, so later loads hash
  it again only when its size or time changes; `stream=True` reads a DANDI file by byte range after
  checking the archive still publishes the pinned SHA-256. Without the
  `datasets` extra it says how to install it before downloading anything.
  `catalog()` lists every session of every dataset (dataset, session,
  species, brain regions, apparatus, unit count where known, whether it is
  checked by hand, the default, license as the archive states it, archive,
  size and citation) without downloading. `fetch_all(dataset, *,
  cache=None)` downloads every session, giving the total size first and
  refusing to start when the cache's disk lacks the room. Before each
  download, `load` and `fetch_all` issue a
  `neurospatial.datasets.DownloadWarning` (a `UserWarning`, shown by default
  and attributed to your call) with its size, URL and cache directory;
  `warnings.simplefilter("ignore", DownloadWarning)` silences it. A
  whole-file download or a DANDI checksum request gives up after 300 s
  without data. The summary's `Source` line gives the file's size and URL.
  Each dataset's
  sessions, checksums and stated facts are in
  `neurospatial/datasets/registry/<dataset>.json`;
  `scripts/build_dataset_registry.py` fills a DANDI registry from a pinned
  published version. It lists only NWB files as sessions, only those of the
  registry's `archive.variant` where a dandiset publishes each session more
  than once (DANDI 000568: `-no-raw-data`, dropped from the session id), and
  lists the files in a folder named after an NWB file's stem, the videos its
  ImageSeries name, under the session's `videos`, keeping the hand-set
  `landmarks` and `led_fit` of each, but only while their `video_sha256` is
  the video's own. A session whose file has a new SHA-256 is reset to
  unverified (its `verified`, `n_units` and `verification` cleared, its
  `default` kept), and the reset is printed.
- A registry session may come from a second archive, with its own license
  as that archive states it ("not stated" where it states none) and its own
  data citation; `scripts/build_dataset_registry.py` keeps such rows. A
  session read from members of a remote zip fetches only those members, by
  byte range, each verified against its own SHA-256, into
  `<cache>/<dataset>/<session>/`; `catalog()`'s
  `size_bytes` is what loading a session downloads. A dataset that needs `mat-io`
  says on Python 3.10 that it installs only on Python 3.11 or later.

#### The recording and its checks

- `neurospatial.datasets.Recording` holds a loaded session as the arrays
  analyses take (`times`, `positions`, `headings`, `spike_times`, `epochs`,
  `events`, ...), the unit table (`units`, indexed by `unit_id`, with
  `n_spikes` and `fires_in_epochs`), every conversion the loader applied
  (`Conversion(text, basis, evidence)`, `basis` `"stated"` or `"inferred"`,
  evidence required when inferred), where the file came from (`Provenance`)
  and the session's pitfalls (`watch_outs`). Its arrays are read-only. Bad
  shapes, unsorted times, repeated unit ids and headings outside [−π, π] raise
  `InputError` naming each field. `summary()` gives `n_units`, `duration`,
  `n_dims`, `sampling_rate`, `tracked_fraction`, `longest_gap`,
  `median_speed`, `speed_p95` and `verified`, each also a property.
  Printing a recording shows its full summary: identity, time and epochs,
  tracking, environment, neurons, and "Watch out" (headed "Not yet checked
  by hand" for a session nobody has checked).
- Every session is checked before it is returned. The clock check (spikes
  within the tracked span or an untracked epoch such as sleep, events within
  the recording, epochs within it and not overlapping within a name; "within"
  allows 1% of the span, at most 10 s, at the edges of the tracked span and
  of each stretch of untracked epochs, rows that close together forming one
  stretch) and the
  units check (largest position span within the stated range, sampling rate
  within 1% of the stated one) refuse with `DatasetCheckError`, which names
  the numbers and the `accept_failed_checks=("clock",)` value that loads the
  session anyway; an accepted failure is kept in `rec.failed_checks` and
  heads "Watch out". Only a value a source states refuses: each sampling
  rate and position span the dataset gives is marked stated (with its
  source) or inferred from the files (with its evidence), and a session
  that disagrees with an inferred value loads with a watch-out naming the
  evidence. Samples at exactly the origin (more than 0.1%), runs of 11 or
  more identical positions, steps faster than a stated speed limit, tracked
  samples outside the environment and units with no spikes in the analysed
  epochs are reported in "Watch out" with their numbers; no array is
  changed. On a declared track, samples outside its footprint are reported
  as tracking spread (a tracked head swings past the edge), not as misfit.
  Where the track's width was sized from the same samples, which
  `rec.track_width_quantile` records (0.99 on the `comrie_2026`,
  `valero_2022` and Grosmark circle tracks, 0.95 on Grosmark's linear
  tracks), the finding says the share holds by construction (about 1 %, or
  5 %) and measures nothing. On any environment the outside share is split into stopped and moving
  samples at `params["min_speed"]` where the dataset sets it.

- `Recording.lfp` holds the session's local field potential where the dataset
  publishes it, as a new `neurospatial.datasets.LFPSource`, and is None
  otherwise: the files or zip members with their checksums and sizes, the
  sampling rate, what each channel is, the channels the paper chose for
  ripple detection, and the unit and clock, each with a `Conversion`. Nothing
  is fetched at load, and the summary gives its size.
  `rec.lfp.fetch(channels=None, *, cache=None, stream=False)` downloads only
  the files the channels need and returns the samples and their times on the
  recording's clock, refusing a reader whose arrays break that contract. With
  no channels it reads `ripple_channels` where the dataset states them, else
  every channel up to 32; a larger source with none stated (`huszar_2022`'s,
  in files of up to 184 GB) raises an `InputError` with its size, telling you to
  choose from `rec.lfp.channels`, and the summary prints
  `rec.lfp.fetch(channels)` for it. `tuple(rec.lfp.channels)` reads them all.
  A registry row pins the files in `lfp_files`.
- `forli_2025`'s ripple tables are `rec.events`: `ripple_candidates_probe<n>`
  every row of a probe's table, `swr_probe<n>` the rows at the paper's minimum
  correlation of 0.2, by their peak times, with `params["ripple_probe"]` the
  file's best probe. The session now fetches 1.1 GB rather than 260 MB, since
  the tables sit in files that also hold each event's waveforms.
  `rec.lfp` reads any of its 384 channels from the three LFP members (2.2 GB),
  in arbitrary units, since the files state none.
- `forli_2025.OWN_3D_ANALYSIS` records our own decode of the bat's ripple events
  in the room's voxels, which is not the paper's 1-D replay analysis and is not
  compared with its numbers. Its test against chance, fixed before the run, was not
  met: 2 of 2,535 windows judged trajectories, against 95th percentiles of 2
  and 4.1 with shifted spikes. It says nothing about replay in this session:
  held-out flights decode to a median 2.2 m from the bat against 2.4 m by
  chance, and a watch-out says so.
- `ripple_detection`, pinned to a commit, joins the `dev` dependency group, not
  the `datasets` extra: it is unreleased, and PyPI refuses git dependencies.
  The private `neurospatial.datasets._ripple.ripple_recording` builds its
  recording from a session and its fetched LFP for the worked results.

#### Looking at a session

- `Recording.plot_overview(*, fig=None)` draws six panels: the environment with
  the path, occupancy (never-visited bins drawn as missing), speed with
  `params["min_speed"]` marked, head direction beside heading minus direction of
  travel, units per brain region with spikes per unit, and the first 60 s of
  position with the spike raster. A panel the dataset has no data for says "not
  in this dataset". `Recording.animation(*, time_range=None, trail_length=None,
  video=False)` returns an `Animation` of the session: occupancy over the
  environment with the path, headings, spike raster, events and epochs on top,
  from the first 60 s of tracking by default (30 frames a second when tracking
  is faster), to open with `.show()` or write with `.export()`. A session
  without positions raises `InputError`.
- `Recording.video` is a `VideoSource` where the dataset publishes the session's
  camera video, None otherwise: the file (asset id or URL, SHA-256 and size from
  the registry), one time per frame and a pixel-to-cm `VideoCalibration`, each
  with its basis as a `Conversion`. `VideoSource.fetch(*, cache=None)` downloads
  the video once, verified, beside the session's NWB file at the path that file
  names. `Recording.animation(..., video=True)` fetches it and draws the frames
  below the data through the calibration, occupancy at most half opaque and
  see-through where it is low, so the frames show through every bin; a track
  session, whose bins are drawn along the track, is drawn over its video on a
  2-D grid covering the track's footprint, with the track as the along-track
  panel. Frame times are the video's own timestamps, unless the video and the
  position series hold the same frames on two clocks (equal counts, position
  times an offset and rate of the video's to within half a frame); then the
  position times are used, as an inferred `Conversion`, and the offset is a
  watch-out; when the counts differ and the video's own span is more than a
  frame off the positions', that is a watch-out too. The calibration comes from
  a transform the file states, else a least-squares fit from the file's pixel
  tracking to its positions, else landmarks placed by hand and kept in the
  registry, else a robust fit of the LED detected in the video to the positions
  (a Huber affine, then least squares over the detections within 5 cm of it),
  run once by `scripts/fit_video_led_calibration.py` and kept in the registry
  keyed to the video's SHA-256 (method, affine, frame size, frames used, median
  and 90th-percentile residuals in cm and px, outlier share, and the residual at
  frame-to-sample lags). A fit from pixel tracking or landmarks with a
  root-mean-square residual over one bin, or an LED fit with a median residual
  over one bin, is refused. Without a calibration, or without a video,
  `animation(video=True)` raises `InputError` naming the four sources tried; the
  frames are never stretched over the environment's extent.

#### The datasets

- `comrie_2026`: Comrie et al. (2026) rat j16, run epoch 02_r1 of the spatial
  bandit maze, 203 hippocampal units (Zenodo 23020757, CC-BY-4.0), checked
  by hand. Positions are cm (inferred: the graph's edges match the stated
  53 cm hallways and the file's head_speed matches the positions' speed
  in correlation and in scale, its median-speed ratio within a factor of 2
  of the 1.26 measured on the file),
  500 Hz, on the Unix clock. The declared environment is the authors' track
  graph with every edge, in the file's own edge order and 15 cm spacing, so
  `env.to_linear` reproduces the file's linearized position; its
  `track_width` is a placement tolerance measured from the samples (36.9 cm),
  not the 6.5 cm hallway width, beyond half of which 64% of head samples lie
  (79% of those below `params["min_speed"]`, the preprint's 10 cm/s
  locomotion threshold). `head_orientation` is 13° off the direction of
  movement, so it is kept in `params["head_orientation"]`, not used as
  headings.
- `grosmark_2016`: Grosmark & Buzsáki (2016) rat CA1 on a novel maze between
  two sleeps. A session is one archive file, one maze. The default,
  `Achilles_10252013`, is the OSF `hu5ma` file NeMoS's place-cell tutorial
  downloads (license not stated on OSF), checked by hand against DANDI
  000044's copy of the same session: the same 137 units and spike times,
  positions on DANDI's sample times. Its position is 1-D, the head's distance
  along the linear maze's axis on the track only (a projection of DANDI's 2-D
  positions, not DANDI's rescaled linearized position), and the declared
  environment is the stated 1.6 m stem as a 1-D track. The file has no
  epochs, so `pre`, `maze` and `post` are DANDI's (an inferred
  `Conversion`), and `maze_before_track` covers the 111 s before its first
  position sample, when the rat was off the track. The eight files of DANDI
  000044 (version 0.261005.2101, CC-BY-4.0, 5 to 9 GB each; load them with
  `stream=True`) are the other sessions: 2-D positions in cm, the authors'
  linearized position in `rec.linearized`, the PRE/MAZE/POST epochs and the
  sleep states. Their declared environment is the stated linear maze (reward
  area, stem, reward area) as a straight track along the line the linearized
  position traces, or the stated 1 m circle as a closed loop centred by a
  robust fit, each with a placement tolerance measured from the samples. The
  paper states tracking at 39.69 Hz; the files sample at 39.06 Hz. On the
  circle, `rec.linearized` increases counter-clockwise while the rat runs
  clockwise, so it decreases along a run.
- `peyrache_2015`: Peyrache et al. (2015) mouse anterior thalamus
  head-direction cells. The default, `Mouse32-140822`, is the OSF `jb2gd` file
  pynapple's and NeMoS's head-direction tutorials download (license not
  stated on OSF), checked by hand: 49 units (31 in ADn), head direction at
  39 Hz during the wake epoch, and the wake, sleep, slow-wave and REM epochs.
  It has no positions, so `rec.env` is None. Its heading frame is not stated
  anywhere read, so the package frame is assumed (an inferred `Conversion`).
  DANDI 000056 holds the dataset's other sessions in a raw-pixel layout
  this loader does not read, so they are not listed.
- `sargolini_2006`, Sargolini et al. (2006) rat medial
  entorhinal cortex in a 1 m box, all 118 sessions of DANDI 000582 (version
  0.251111.2151, CC-BY-4.0). The default, `sub-10073_ses-17010302` (the
  session pynapple's DANDI tutorial streams, 8 units), and
  `sub-10884_ses-03080402` are checked by hand. Positions are cm, from the
  first tracking LED; there are no headings, because the files hold one LED or
  do not say which of two is at the front. The declared environment is the
  stated 100 cm square at the samples' midrange, with 2.5 cm bins; how far
  the samples' range on each axis falls short of or past 100 cm is in its
  `Conversion`. The 50 Hz rate is inferred from the files' timestamps, so a
  session at another rate loads with a watch-out. A session spanning more
  than 120 cm is refused by the units check: of the 12 sessions opened, two
  1200 s sessions span about 1.5 m and 2 m, and no source read states their
  box.
- `forli_2025`: Forli et al. (2025) Egyptian fruit bat dorsal hippocampus
  during free flight, the demo session `Dataset_3_14543_240419` of Zenodo
  15738988 (CC-BY-4.0), checked by hand: 289 units on three Neuropixels
  probes, 3-D positions in metres (inferred from the room's size and the
  flight threshold) at 120 Hz, 38 flights. Only the nine needed members of
  the 3.3 GB zip are fetched (1.1 GB). Putative duplicate units are pooled
  and spikes within 1 ms dropped, as the record's `NP_Bat_Demo.m` does. The
  declared environment is the room the file's `r_lim` bounds, every voxel
  active; 3.7% of samples (0.1% of them in the file's flights) lie past its -y
  bound and are kept; a watch-out gives the stopped and the moving share of
  them at the 0.5 m/s flight threshold. Needs `mat-io`, so Python 3.11 or later.
- `valero_2022`: Valero et al. (2022) mouse CA1 units on a 110 cm x 6.35 cm
  linear track, the 28 DANDI 000568 files without raw voltage (version
  0.230705.1633, CC-BY-4.0), the first dataset with video: each session's `.avi`
  is `rec.video`, fetched only on request. The default,
  `sub-fCamk2_ses-fCamk2-201014-sess3` (35 units), is checked by hand. Positions
  are cm as stored, every 1/30 s; the declared environment is the stated track
  as a one-edge graph along the samples' principal axis, with a placement
  tolerance measured from the samples. The video's own timestamps are 22.55 to
  23.12 s earlier than the position timestamps for the same 67,131 frames; the
  video follows the position clock, on which the units' spatial information is
  highest. The file states no pixel size and stores no pixel tracking, so the
  default session's video is calibrated by an LED fit (median residual 0.95 cm,
  90th percentile 9.80 cm, over 2,238 frames, 17.2% of detections more than 5 cm
  off and left out), and a watch-out says the overlay is aligned with the
  tracking by construction: it does not check the tracking or the declared
  track, and the track is not visible in the video. Another watch-out says the
  scene shows the video mirrored from the raw file, since the file's y grows
  down the camera's rows. Every session also carries a watch-out that baseline
  and optogenetic stimulation runs are interleaved, which the loader cannot
  separate: the stimulus group is empty in 26 of the 28 files, and the two that
  store optogenetic series (`sub-fCamk1_ses-fCamk1-200827-sess9`, `-200901-sess12`)
  are named in it. Other sessions refuse
  `animation(video=True)` until the fit is run for them. All 28 sessions load;
  one (`sub-fCamk2_ses-fCamk2-201013-sess2`, an epoch ending 50 s after the
  recording) only with `accept_failed_checks=("clock",)`. The epochs holding
  position samples are the rows of `track` (two in the 16 sessions that run the
  track twice), the others `epoch_<k>`, and each track epoch's stretches before
  its first and after its last sample are `track_before_tracking` and
  `track_after_tracking`. A session whose video is split across two files has
  `rec.video` None. The session scene's epoch panel shows only the epochs its
  window meets.

- Eight more datasets, chosen to cover what the first six could not show:
  grid cells with the authors' grid scores, head direction together with
  position, graph mazes, objects and a climbing structure. Each loads with
  the automatic checks and its watch-outs; each verified session lists in
  `EXPECTED_WATCH_OUTS` the problems the checks or the loader compute on it,
  and a `realdata` test fails if one stops being reported.
- `vollan_2025`: Vollan et al. (2025) rat medial entorhinal cortex and
  hippocampus Neuropixels units, all 38 open-field and linear-track files of
  EBRAINS 10.25493/R5FR-EDG (CC-BY-SA-4.0, a public bucket with no login),
  read with `mat-io`. The default, `of_26018_2` (644 units, three grid
  modules), and `lt_27764_1` are checked by hand. Positions are cm, headings
  the file's `hd` checked against movement, times as stored: the authors
  removed every sample slower than 5 cm/s, so `rec.times` has gaps, and
  `params["max_gap"]` (0.015 s) keeps `compute_spatial_rates` from counting
  them as occupancy. The authors' cell class, grid module and grid flag are
  `units["label"]`, `units["module"]` and `units["is_grid"]`, each module's
  grid scores and spacing are in `params`. The arena follows the session
  type: the stated 150 cm box, the 150 cm circle (inferred for the lit and
  dark sessions), or the 200 cm track along the samples' principal axis.
  Two files, `of_25843_5` and `of_26820_2`, list their darkness session
  wholly before the samples, by more than the recording's length, and load
  only with `accept_failed_checks=("clock",)`.
- `gardner_2022`: Gardner et al. (2022) rat medial entorhinal cortex grid
  modules in a 1.5 m open field, the four recordings of Figshare 16764508
  (CC0), two members of a 320 MB zip read by byte range per recording. The
  default, `rat_r_day1` (483 units in modules 1 to 3), is checked by hand.
  The spike trains are pickled object arrays, read by a restricted unpickler
  that lists each pickle's imports before running it and resolves only
  NumPy's array reconstruction. Headings are the file's azimuth, checked
  against movement; only the open-field session is loaded, its valid times
  as `epochs["open_field"]`, with the paper's 3 cm bins and 2.5 cm/s speed
  threshold in `params`.
- `peyrache_rsc`: Peyrache lab mouse retrosplenial cortex, all 14 sessions
  of DANDI 000987 (CC-BY-4.0), with sleep and square or 70 cm circular
  arenas. The default, `sub-A7803_ses-20240509T213129` (37 units), is checked
  by hand. Positions are the motion-capture floor plane in cm (metres
  inferred), headings `ry` kept as stored: heading minus the direction of
  movement is computed per tracked epoch, and on the default it is +0.51 rad
  with a 49 degree spread, so the frame is reported as not verified. Three
  sessions sample at 100 Hz, not the preprint's 120 Hz, and say so.
- `kanter_2025`: Kanter et al. (2025) rat lateral and medial entorhinal
  cortex and hippocampus Neuropixels units in 1 to 2 m open fields, the 31
  foraging and novel-object sessions of EBRAINS 10.25493/GTVB-FQR
  (CC-BY-SA-4.0, public bucket). The default, `29629_2024-Oct-29_15-05-13`
  (156 LEC and 224 CA1 units), is checked by hand. Novel-object sessions have
  the epochs `empty` and `object_1` to `object_3`; the archive holds no
  object positions, and a watch-out says so. The units table repeats ids
  across probes, so units are named `<area>-<id>`. The head-direction frame
  is not verified by movement in 24 of the 30 sessions that load: a
  constant offset, -0.33 rad in the default, not a mirrored frame. One session
  (`26965_2020-Dec-08_11-29-48`, a fifth of its spikes after tracking stops)
  loads only with `accept_failed_checks=("clock",)`.
- `shipley_2026`: Shipley et al. (2026) mouse CA1 tetrode units on an 8-arm
  radial maze with rest, App NL-G-F and wild-type mice, 36 days of UCL RDR
  30902972 (CC-BY-4.0), four members of a 4.4 GB zip read by byte range per
  day. The default, `m4005_2020-09-26` (71 units), is checked by hand. The
  file stores no position times, so they are rebuilt per trial from its
  spike-to-sample map (an inferred `Conversion`: about 30.05 Hz, not the
  header's 30 Hz, largest residual 41 ms). A recording whose fitted rate is
  more than 8 robust standard deviations below its day's trials', where the
  camera dropped frames, has a watch-out giving how far its positions may be
  off in time (3 of the 36 offered days). The 14 days whose rebuilt clock
  does not increase or cannot be fitted are not offered; the module and its
  page list them with the cause the files show: fitted lines of adjoining
  recordings crossing by under a millisecond (8), a recording whose camera
  dropped frames running into the next (4), or sorted spikes that start
  after a trial ends (2). The environment is a star of the stated
  80 cm arms from a 24.7 cm platform; the paper's 2 cm bins and 2 cm/s speed
  threshold are in `params`.
- `huszar_2026`: Huszár et al. (2026) mouse CA1 and CA3 units on a
  cheeseboard maze, all 42 sessions of DANDI 001880 (CC0-1.0). The default
  (49 units) is checked by hand. The environment is the paper's 90 cm disc,
  centred midway between the 0.5th and 99.5th percentiles of the on-maze
  samples, with the two reward wells as regions; `rec.trials` holds the learning
  trials, `events` the ripples and reward times, `epochs` the maze and box
  intervals, PRE, Learning and POST and the sleep states. 29% of the
  default's frames are held, mostly the tracker's last fix at the platform's
  edge while the mouse is in the unseen holding box, so
  `params["analysis_epochs"]` is the on-maze intervals.
- `grieves_2020`: Grieves et al. (2020) rat CA1 place cells in a 3-D
  climbing lattice, aligned or tilted, the 57 sessions of UCL RDR 9926477
  (CC0), one Deflate64 member of a 12 GB zip each, read by byte range. The
  default, `926_06042018`, is checked by hand. Positions are cm (the stored
  velocity shows the file's mm); headings are the head azimuth turned into
  the positions' frame by the file's own map between its 2-D and 3-D
  positions, checked against movement; the square-arena parts are epochs;
  the lattice's 147 bars are in `params["lattice_bars"]`; the environment is
  the authors' 5 cm voxel grid. Samples whose azimuth `poh` and 2-D speed
  `pov` are both exactly 0 (25.5% of the default's), which the head moves
  through in no preferred direction, are NaN headings (an inferred
  `Conversion`); a 0 with `pov` not 0 is kept. The heading frame is
  verified by movement in 47 of the 57 sessions. One session
  (`951_13092018`, a 207.7 cm span) loads only with
  `accept_failed_checks=("units",)`.
- `igata_2021`: Igata et al. (2021) rats learning a new route to reward with
  dorsal CA1 units and LFP, 40 sessions of Mendeley Data 4xk5w69yr5
  (CC-BY-4.0) including the paper's five rats, one checked by hand. Each
  session is stitched from its per-trial files. The worked result says nothing here
  is presented as replay: on the default session the paper's candidate events
  do not stand out from a shifted-spike baseline fixed before detection, and
  `IGATA_2021` judges none of the 596 events that pass it, over four rats'
  sessions. It also judges 0.7% of planted replay, so that is not evidence of no
  replay. Trials to the learning point match the paper (25.8 +/- 9.1 against
  26 +/- 9), recorded apart in `igata_2021.LEARNING_RESULT`.
- A session can be held in several whole files (a registry member with its own
  `url`, fetched into the session's folder as zip members are), and downloads
  send `User-Agent: neurospatial`, which Mendeley Data requires.
- `bhattarai_2020`: Bhattarai et al. (2020) rat dorsal CA1 in a spatial
  sequence memory task, 25 session sets (Figshare 10032866, CC0), with trials
  labelled by block, sequence, choice and reward, the paper's complex-spike rule
  (648 of 698 units, its number), one LFP channel on request, and
  `rec.params["sequence_tracks"]`, each sequence's linear path. The worked
  result does not reproduce the paper: the archive's one LFP channel, clipped in
  the file, passes 37 candidate events where the paper has 278 on the default
  set. Of them 11 are judged replay (29.7%), above the 27.3% that permuting cell
  identities gives at its 95th percentile, by one event and not firmly. The
  low count is not caused by the clipping; the channel itself is the likelier
  cause (inferred). Planted replay is judged 18.6% of the time, so the share is
  not a rate of replay.
- `neurospatial.replay.methods.BHATTARAI_2020`: the line fit of Bhattarai et al.
  (2020) on the MAP positions, tested against 1,000 circular shifts of the
  decoded positions in time at alpha 0.05, so an event has a `p_value`.
- `replay_significance` (and `detect_replay`, `dataset_values`,
  `shuffle_events`) gain the null `"time_bin_circular"`: the posterior's time
  bins shifted circularly by 1 to n - 1 bins, which keeps the order of the
  decoded positions and moves where the sequence starts. It differs from
  `"time_bin_permutation"`, which breaks the order. An event of n time bins has
  n - 1 distinct shifts, so under 20 time bins p < 0.05 needs no shift to score
  as high as the event.
- The replay methods guide explains why `"place_field_circular"` calls events with
  no sequence content replay above α, and how to test with `"time_bin_permutation"`
  as well. `IGATA_2021`'s notes now say what its p-value measures.
- `huszar_2022`: Huszár et al. (2022), DANDI 000552 (CC-BY-4.0): mouse CA1 on a
  figure-eight maze with sleep states, ripples and rewards, 65 sessions, one
  checked by hand; the environment is a track graph with both loops closed. LFP
  for 12 sessions lies in sibling raw files of 5.6 to 184 GB, read by byte range
  with `stream=True`; no source names its ripple channels, so `fetch()` needs
  channels. The worked result is a test against chance of our own analysis, not the
  paper's: 5 of 20 `yang_2024` ripple candidates on the maze are judged
  trajectories by `PFEIFFER_FOSTER_2013`, none in 40 shifted-spike draws. Twenty
  candidates give no rate, a null of zeros cannot show calibration (the criterion
  would pass on 1 of 20), and this judge passes 8.7% of planted replay. Yang et
  al. (2024)'s events for `e15_13f1_220118`: 94.3% of theirs overlap one of ours,
  and 50.1% of ours overlap one of theirs. Under their code's bound and their
  file's four-bin selection the shares are 96.0% and 89.7%. Their stored list on
  `e13_26m1_210913` is reproduced from every unit, not from pyramidal cells.
  `scripts/build_dataset_registry.py` lists a
  sibling `-raw_ecephys` file as the session's LFP, not as a session.
- `carey_2019`: Carey et al. (2019) rat dorsal CA1 on a food-or-water T-maze, 24
  sessions of DataLad `MotivationalT` (ODC-PDDL-1.0), read by new private
  Neuralynx and MClust readers: every sorted unit with its `quality`, the T-maze
  from the authors' drawn trajectories, trials with left and right matched as
  the paper does, pedestal rests, photobeam and dispenser events, 50 hand-labelled
  ripples, and the LFP on request with the paper's channel first. Our joint
  ripple and multi-unit score matches the score stored in the paper's candidate
  file (r = 0.9999997). `ripple_detection`'s `carey_2019` overlaps 73.5% of the
  paper's 1,654 events and 91.6% of its own 1,328 are the paper's; with the paper's
  speed and theta channel that becomes 98.6% and 97.2%. The worked result is a
  test against chance on the route of the paper's code where it differs from the
  text (5 cm/s, an exposure of 5 ms, a 2 ms spike density, 111 bins per trajectory,
  spike counts and occupancy smoothed apart as `TuningCurves.m` does, sequences
  over the whole session): 40 sequences on those candidates, above the
  shifted-spike null (95th percentile 10.0) and not above the shifted-maps null
  (60.2), so its fixed criterion is not met. Planted replay is judged 6.2% of the
  time, so that count
  is not a rate of replay. Over the paper's 19 sessions the left share differs by
  restriction as in the paper, and as much with shifted rate maps, and it follows
  the units kept on each side, so on this analysis it is not a reproduction. The
  page does not assess the paper's own finding. Every number of the records and
  the page comes from a realdata test or from a script under
  `scripts/reproductions/carey_2019`.
- The MClust reader `carey_2019` uses gives a spike's time as ticks / 10,000, as
  MClust and the lab's `LoadSpikes.m` compute it, not ticks times 1e-4, which
  binary floating point cannot hold exactly. A spike time changes by at most one
  bit. The bit matters for a spike on a time-bin edge: with it, the port of
  Carey et al.'s route reproduces the authors' Octave run exactly.
- Epochs a file lists past the end of its data are clipped to the recording
  (its first to last sample or spike) by one rule for every loader, when
  they overhang by more than the clock check allows; a row wholly outside is
  dropped. The cut is an inferred `Conversion` listing each row, and a
  watch-out. Four Kanter sessions, two Grieves sessions and Vollan's
  sessions truncated to a multiple of 100 s load this way. A row that
  overhangs by more than the recording's own length is not a truncation and
  is left as listed for the clock check, which refuses it: Vollan's
  `of_25843_5` and `of_26820_2`, whose darkness session lies wholly before
  the samples, load only with `accept_failed_checks=("clock",)`.
- A session whose loader sets `params["max_gap"]` (Vollan's speed-filtered
  times) uses it for the summary's speed, the overview's occupancy and
  travel direction, and the scene's overlays, so printing it no longer
  warns that its times look boolean-masked.
- `Recording.animation()` draws a 3-D session's headings as horizontal
  arrows; it raised for every 3-D session with headings.

#### Worked results

- Each dataset module's `WORKED_RESULT` records a finding of its paper
  reproduced on the default session with public neurospatial functions,
  with the quote, the parameters, our number and every parameter that could
  not be matched; `tests/datasets/test_worked_results.py` (`realdata`)
  recomputes each one, a level B property against a null computed on the
  same pipeline. `peyrache_2015` (level A, a number): 20 of 31 ADn units
  (65%) are head-direction cells by the paper's criteria, against its 71%.
  `grosmark_2016` (level B, a property): 50% of directional rate-map peaks
  lie within 20 cm of a stem end, against at most 36.5% with shifted spikes.
  `comrie_2026` (a test against chance, not a finding of the preprint): 92% of
  held-out running time bins decode to the rat's own track segment, against
  35% for always naming the most visited segment and at most 29% with
  shifted spikes. `forli_2025`, `sargolini_2006`, `valero_2022` and the
  eight new datasets say why no result is possible yet (the bat's place cells need 1-D flight-path
  fields; Sargolini's paper and Valero's methods could not be read, and
  Valero's files hold no cell types or stimulation times); the bat's 3-D
  attempt (15% of flight-active units stable, against the paper's 71%) is
  kept in its record. `vollan_2025` records an attempt: neurospatial's grid
  score matches the authors' median module grid score for modules 1 and 2
  (1.176 against 1.114, 0.981 against 0.986) but not module 3, the widest
  spacing (0.185 against 0.685).

#### Readers, overlays and tests

- `io.nwb.read_position(..., position_name=)` and
  `read_head_direction(..., compass_name=)` read a TimeSeries stored outside
  any Position or CompassDirection container when given its full path, as in
  `read_position(nwbfile, position_name="acquisition/position")` for the
  NeMoS tutorial file of Grosmark & Buzsáki (2016). Such a series is never
  chosen without being named; the error for a file with no container lists
  these series' paths. For `read_position` only the series whose unit is a
  length or pixel unit are listed, and naming a series with another unit, such
  as `acquisition/theta_phase` in radians, raises `InputError` that names it,
  since reading it would bin a phase or a speed as a spatial coordinate. For
  `read_head_direction` only angles in radians or degrees and `(n, 2)`
  direction vectors without a length unit are listed or read; an `(n, 2)`
  series in cm is a position and raises `InputError`.
- `io.nwb.read_intervals(..., interval_name=)` reads a TimeIntervals table
  kept in a processing module by its path, as in
  `read_intervals(nwbfile, interval_name="processing/behavior/states")` for
  the sleep states of DANDI 000044; the error for an unknown name lists
  these paths too.
- A video file whose container reports more frames than it decodes (as the
  AVI files of DANDI 000568 report one frame more) gives `VideoOverlay` its
  real frame count, so frame times of that length are accepted; up to 16
  trailing frames are probed when the file is opened.
- The position, bodypart and object-vector overlays warn about coordinates
  outside the environment only beyond its arena's domain as well as its bins'
  cells: on a track, whose cells span the centerline alone, a tracked head
  within the track's width is no longer reported outside.
- `env.plot()` draws a track graph whose nodes have 1-D positions (one
  coordinate per node) along the x axis, at y = 0; it raised `IndexError`
  before, so `rec.plot_overview()` failed on the `grosmark_2016` default.
- `AnimationField(..., max_opacity=1.0)` caps how opaque a field is drawn
  (0 to 1) in the Matplotlib, napari and fastplotlib views, on top of the
  see-through rule over a video below, so the video shows through every
  bin; the along-track panel stays opaque.
- The `realdata` pytest marker selects tests that download public sessions;
  they are deselected by default (`pytest -m realdata` runs them).
- `data/load_bandit_data.py` and its command line are removed. The
  real-data tutorial (`examples/04_real_data_analysis`) loads the J16
  recording with `neurospatial.datasets.load("comrie_2026")`, which caches
  the file under `$NEUROSPATIAL_DATA_DIR` or `~/.cache/neurospatial/datasets`
  instead of `data/`, and takes the track graph, edge order and edge spacing
  from `rec.env.binning.linearization`; its analysis outputs are unchanged.
  `scripts/profile_napari_animation.py` loads it the same way.

#### Fixes from running the loaders as a user

- The Matplotlib scene (`render_frame`, `export` and the notebook widget)
  draws a linearized track's field against distance along the track, and
  now draws positions, their trails, body parts and events there too, at
  their distance along the track (`env.to_linear`), with no trail step
  between two segments of the track. They were drawn at their raw `(x, y)`
  (or, on a 1-D track, their native coordinate) on the distance-by-value
  axes: on `comrie_2026` the animal's dot sat at (230.8, 125.4) instead of
  188.4 cm along the track, and on the `grosmark_2016` stem 5.3 cm off. Head
  direction arrows, object vectors, videos and regions have no place on that
  axis; the Matplotlib scene now leaves them out with a warning that names
  them and the views that draw the track in its plane (fastplotlib, napari).
- `Animation.export(..., time_range=)` accepts a range whose ends lie up to
  one frame interval outside the scene's clock and clips it to the clock, so
  `rec.animation(time_range=(a, b)).export(path, time_range=(a, b))` works:
  the 30 frame/s clock starts at the first sample after `a` and ends a frame
  before `b`. A stop clipped to the clock includes its last time, and one
  interval is measured with a relative slack of 1e-9, so a clock built as
  `np.arange(a, b, 1 / 30)` (whose last time falls a hair more than one step
  short of `b`) still qualifies. A range farther outside still raises
  `ValueError`, which now gives the range, the clock and the frame interval.
  `rec.animation()`'s 30 frame/s clock now runs through the window's last
  sample (never at or past its stop), so it ends within one frame of the
  window on every session; the bat's ended 33 ms before it.
- The overview's time panel, now titled "First 60 s of tracking with
  spikes", and `rec.animation()`'s default window start at the later of the
  first tracked sample and the first spike, so a session whose neural
  recording starts after its tracking shows spikes: the `forli_2025` bat's
  panel showed −94 to −34 s, before its first spike at −12.7 s, and its raster
  was empty. Where `params["analysis_epochs"]` names the analysed behaviour,
  the window then moves to the first analysed epoch at or after that time, so
  the bat's opens on its first analysed flight (112.1 s) instead of on the
  perch.
- The overview's speed histogram stops at the 99.9th percentile of speed and
  says how many samples lie beyond it and the fastest, so a few tracking
  jumps no longer set its axis (the `forli_2025` bat: fastest 17.8 m/s, 99.9th
  percentile 4.37 m/s, median 0.0004 m/s). The summary's Tracking line gives
  the fastest step beside the median and 95th percentile.
- A new automatic watch-out: when the fastest speed sample is more than twice
  the 99.9th percentile, it gives how many samples are faster than twice the
  99.9th percentile and the fastest, as likely tracking jumps. The rule is a
  heuristic, not a stated limit; positions are kept as stored, and the
  stated-limit fast-sample count still applies where a source states a limit.
  Of the six default sessions only `forli_2025` gives it (200 samples faster
  than 8.73 m/s). The held-run finding's "so fast steps are not counted"
  now reads "so no samples are counted against one" (a limit). When most
  samples fall in the histogram's first bar (the bat, still on its perch),
  the speed panel's counts are on a log scale, so the moving samples show.
- Five default sessions' registries state a speed limit, so the stated-limit
  fast-sample count runs on them: rats (`comrie_2026`, `grosmark_2016`,
  `sargolini_2006`) 393 cm/s and mice (`valero_2022`) 526.5 cm/s, from the
  maximum running speeds in Iriarte-Díaz (2002, J. Exp. Biol., Table 1:
  Rattus 2.62 m/s, Mus musculus 3.51 m/s), each times 1.5 because the
  tracked point is a headstage LED that swings with the head (no source read
  states head speed); the `forli_2025` bat 15.3 m/s, Tsoar et al.'s (2011,
  PNAS) commuting flights of at most 55 km/h, with no margin, since no source
  shows a bat's head-mounted markers moving faster than its body in flight. A
  registry's `speed_limit` must have basis `"stated"`. The relative
  speed-jump watch-out now runs only where no limit is stated, as a
  fallback: it misses jumps in more than 0.1% of samples. No rat or mouse
  default session exceeds its limit; the bat's default session has 121
  samples (0.019%) beyond 15.3 m/s, its fastest step 22.0 m/s.
- Every spatial view of an `Animation` (the Matplotlib scene and the
  fastplotlib viewer, 2-D and 3-D) frames the position overlays' samples on
  the scene's clock as well as the environment, so an animal tracked outside
  the environment stays in view: the `forli_2025` bat on its perch, at y
  −4.23 to −2.76 m beside a room bounded at −2.6 m, was off-screen.
- The fastplotlib viewer converts every overlay color to RGBA before handing
  it to pygfx, so Matplotlib color names such as `"tab:cyan"` work on epochs,
  events, positions, body-part skeletons, time cursors and labels:
  `forli_2025`'s `rec.animation(time_range=(105, 165)).show(backend="fastplotlib")`
  raised `ValueError: Unknown color: 'tab:cyan'`.
- `env.plot()` draws a track whose nodes have 1-D positions as a horizontal
  track with no y axis, each node's name above its node and staggered where
  two names would meet; the names were drawn over the track and over each
  other on the `grosmark_2016` stem.
- On a 1-D environment the overview's "Environment and path" panel shows the
  tracked samples' positions along the track as a histogram below it, one
  bar per bin, instead of "path not drawn for 1-D positions".
- For a 3-D session (the `forli_2025` bat) the overview's environment and
  occupancy panels draw a top view instead of "3-D environment: open
  rec.animation()": the x–y path inside the room's x–y bounds, and occupancy
  summed over the vertical axis per x–y column, gray where never visited;
  both are titled "top view (x–y, summed over z)".
- For a hippocampal recording (brain regions naming the hippocampus, CA1, CA3
  or DG, in any case) on a 1-D environment (a track, linearized graph or 1-D
  grid), the overview's raster, labelled "units, sorted by place-field peak",
  and the scene's raster order units by their rate-map peak along the track:
  `compute_spatial_rates` on `rec.env` with `params["min_speed"]`, computed
  once per recording. Units with no peak (no finite rate above zero) go last,
  in file order. Other recordings keep the file's order. The overview's
  raster shows every unit's row, those silent in the window too. On `comrie_2026`
  (203 units, 709k samples) the rate maps add about 4.7 s to the first
  `plot_overview()` (3.3 s to 8.0 s).
- The overview's time panel is ticked in seconds from the session's first
  sample, with the start on the recording's clock in the axis label, so a
  Unix-clock session (`comrie_2026`) no longer prints "+1.625935e9". The drawn
  data keep the recording's clock.
- The Matplotlib scene's spike raster labels as many rows as its height
  holds without the labels touching (every k-th row, each still its own
  unit's id) and says so in the axis label, "Unit (1 in k labelled)"; with
  100 or more units the labels ran together into a black bar.
- In the fastplotlib viewer, epoch bands behind a spike raster are drawn at
  0.3 of the epoch's alpha (`RASTER_EPOCH_OPACITY`), blended as Matplotlib
  blends that alpha, so the white spike ticks stay readable; behind time
  series they are unchanged. The Matplotlib scene draws epochs in their own
  panel.
- The fastplotlib viewer's time axes print a tick within roundoff of 0 as
  `0`; the tick at the slider's time read `-5.55e-17`.
- Over a 3-D field the animal's position marker, trail, heading line and
  body parts are always visible: the fastplotlib viewer draws them after the
  field with no depth test, and the Matplotlib scene draws 3-D artists in
  zorder (`computed_zorder=False`, markers without depth shading), so the
  field's voxels no longer hide the `forli_2025` bat.

### Fixes from the review of the result contract, warnings and simulators

**Breaking**

- `PlaceFieldsResult.to_dataframe()` is one row per bin, as for every rate
  result: `unit_id`, `bin`, `bin_center_*`, `field` (the field holding the
  bin, `<NA>` outside fields) and `firing_rate`. The per-field table is the
  new `fields_table()`. Fields never share a bin, and `PlaceFieldsResult`
  refuses fields that do. A field centroid on a track is the rate-weighted
  mean along the track, mapped back onto it, so a field round a corner no
  longer gets a centroid off the track; a field across a junction gets its
  geodesic medoid.
- Every public function that takes `rng` gives the same result for `rng=0`
  and `rng=np.random.default_rng(0)`, and successive calls with one
  generator differ. The shuffle tests (`*_significance`, `run_shuffle_test`),
  the replay and reactivation recipes, `shuffle_events` and
  `detect_assemblies` derived a generator's streams differently from an
  int's. Every stream of a call now derives from one entropy, the first
  draw of `np.random.default_rng(rng)`, so a generator's state counts: a
  generator restored to `default_rng(0)`'s state gives `rng=0`'s result,
  and an advanced one does not. Seeded outputs change. `rng_entropy` is
  that int for every `rng`, including a generator: each stream is
  `np.random.default_rng(np.random.SeedSequence(rng_entropy,
  spawn_key=key))`. The tables of `compare_replay_methods`,
  `dataset_values` and `compare_reactivation_methods` also record
  `rng_seed`, the int that repeats the table when passed back as `rng`
  (drawn from the operating system for `rng=None`); it is None for a
  generator, which no int seed reproduces.
- `DirectionalRateResult.preferred_direction_deg` and `.tuning_width_deg`
  are removed; use `np.degrees(result.preferred_direction)`. The
  head-direction simulator's ground truth drops its `preferred_direction_deg`
  and `tuning_width_deg` keys too.
- `DirectionalPlaceFields.to_dataframe()` has a `unit_id` column (from a new
  `unit_id=` field, `<NA>` without one) and `bin_center_*` columns in place
  of `coord_*`. Its `summary()` shows the peaks as
  `peak_firing_rates[<label>]`, read from the new `peak_firing_rates`
  mapping, and drops `correlation`, which needs two labels: call
  `correlation()`.
- `detect_place_fields` refuses a `bandwidth` other than None or 0 for a
  `method="glm"` rate result, which has no kernel to match; it used the
  value silently.
- `detect_laps` refuses a `direction` the environment cannot produce:
  `"increasing"` or `"decreasing"` round a loop, `"clockwise"` or
  `"counter-clockwise"` on a linear track. Such a filter matched no lap and
  returned none without a word.
- Unsmoothed object-vector and boundary-vector maps (`method="binned"`)
  record `bandwidth=0.0`, as spatial binned maps do; `None` now means only
  a method without a kernel (`"glm"`).
- The result screens (`is_place_cell()`, `classify()`,
  `label_cell_types()` and the significance results) refuse `None` for a
  threshold such as `min_info` with an `InputError`, as `min_occupancy`
  does, instead of failing on a comparison.

**Fixed**

- Cell models built from one generator differ. `PlaceCellModel`,
  `HeadDirectionCellModel` and `BoundaryVectorCellModel` copied a generator
  `rng` without advancing it, so `[PlaceCellModel(env, rng=g) for _ in
  range(n)]` gave `n` cells with the same center. The draw now advances the
  generator and the model keeps the drawn value, so `replace` and pickling
  rebuild it; `rng=0` and `rng=np.random.default_rng(0)` still give the same
  model.
- `tmaze_alternation_session(rng=g)` draws the first arm from a stream
  spawned like the rest of the session, so sessions from one generator no
  longer all start on the same arm. An int `rng` now picks a different first
  arm than before (`rng=42` starts on the right).
- `chebyshev_filter_basis` returns the same floats on every call with the
  same `rng`. Its spectral-radius estimate started ARPACK from an unseeded
  random vector, so repeated calls differed by about 1e-15; it now starts
  from a fixed one.
- Every public result's `summary()` key reads back from the result:
  `DecodingSummary.mean_peak_probability`, `AssemblyPattern.n_members`,
  `NullSpikeData.n_cells` and `.n_spikes`, `ReplayEventSimulation.n_spikes`
  and `.n_active_cells`, `DecisionBoundaryMetrics.mean_distance_to_decision_boundary`,
  `ShuffledDataset.n_events`, `DirectionalPlaceFields.n_bins` and
  `.n_directions`, and the interval forms of `PathEfficiencyResult` and
  `GoalDirectedMetrics` (`n_intervals`, `mean_efficiency`, `n_reached`, ...)
  are properties. The contract test now covers every `ResultMixin` class.
  `GoalDirectedMetrics(..., interval_ids=...)` accepts the default scalar
  `arrival_tested`.
- A count matrix passed as a list of rows, such as `[[0, 2, 9], [0, 1, 7]]`,
  is read as counts; it was refused as spike trains when its rows increased,
  as the counts of units ordered by rate often do. Rows of one length are
  read as spike trains only when they are fractional (times in seconds) and
  each rises; ragged rows are always trains. Spike trains of one length
  given as whole-number sample indices are read as counts.
- The boolean-masking warning catches fragmented masks (kept runs of a few
  frames between long removed runs), which inflated occupancy several-fold
  with no warning. It reads regular sampling as steps that cluster at whole
  multiples of one sampling interval, estimated from the short steps so
  camera jitter does not shorten it, with a chance check so irregular
  sampling stays silent, also when its timestamps are rounded to a clock
  tick. The percentage it reports is the bridged time. The message names
  both causes, a boolean mask or dropped tracking frames, and the fix for
  each.
- An `Environment` passed in another positional slot is caught, also when
  the call still binds (`decode_position(counts, env, rates, dt=0.1)`), and
  the error says to move it first. The advice to build an environment
  includes `units="cm"`.
- The small-bandwidth warning fires after the inputs are validated, so a
  length mismatch raises its `InputError` under warnings-as-errors; a
  non-numeric `bandwidth` is an `InputError`.
- A unit with no spikes inside `epochs` no longer gets the "check that
  spike_times and times share units" warning; spikes on another clock still
  warn.
- The millisecond-`dt` refusal of `decode_position` applies when `dt` is
  longer than 1 s and at least 1000 steps of `times`, or 5 s or longer and
  at least 100 steps, so `dt=25` with 1 ms steps and `dt=15` over 60 Hz
  frames are refused, and overlapping windows (600 ms every 1 ms, 2 s every
  10 ms, 3 s every 5 ms) decode. A `dt` of 1 s or less is never refused. The fix names the
  seconds value (`dt=0.025` for 25 ms).
- `compute_vte_session(..., head_sweep_weight=0.0)` classifies trials on
  speed alone, also trials with no headings, instead of leaving `is_vte`
  empty and warning about head sweeps; `head_sweep_weight=1.0` uses the head
  sweep alone.
- `detect_place_fields` refusing a bandwidth for a `method="glm"` map says
  the map has no kernel and names a kernel method to use instead.
- `CellTypeSignificanceResult.summary_table(alpha=None)` refuses `None` with
  an `InputError`, and the small-bandwidth warning also fires for a
  population with no units.
- The all-intervals-excluded refusal states what, why and how to fix.

### The units-free default bandwidth warns

**Changed**

- `bandwidth=None` on an environment without metric `units` (unset, `"px"`
  or a custom unit) resolves to 2.5 times the median bin spacing, not 5 cm,
  so `Environment.from_samples(positions, bin_size=5.0)` smoothed with 12.5
  silently. The kernel methods of spatial and view rate maps and the
  decoders built on them now warn, once per call and after the inputs are
  validated, with the resolved value and the fix: with unset units, declare
  the units positions are in (`units="cm"` gives the 5 cm default); with
  pixel or custom units, convert to a metric unit or pass `bandwidth=` in
  those units. The value is unchanged. Metric units, an explicit bandwidth
  and `method="binned"` without a bandwidth stay silent. Object-vector and
  boundary-vector maps already require metric units or an explicit
  `bandwidth=` for their kernel methods.

### Result reprs show physical units

**Changed**

- The repr and the Jupyter table of a result write the unit after each
  number that has one: `SpatialRateResult(n_bins=117,
  peak_firing_rate()=1.642 Hz, spatial_information()=0.05892 bits/spike,
  sparsity()=0.9105, total_occupancy=50 s, ...)`. Rates are Hz, times s,
  information bits/spike (decoding entropy bits) and angles rad. Distances
  and speeds carry the environment's units (`preferred_distance=42.5 cm`,
  `mean_speed=12 cm/s`) only when the result records them, and show no unit
  otherwise; a tuning curve's `peak_location()[0]` takes the variable's
  `units`. Scores, correlations, probabilities, counts and missing (NaN)
  values have no unit.
  Units cover the rate results (spatial, view, directional, object-vector,
  boundary-vector, tuning; single and population), peri-event histograms,
  continuous event alignment, decoding, phase precession, grid properties,
  VTE, decision, path-efficiency and goal metrics, trajectory and MSD
  results, simulation validation and the replay timing and distance results.
  `summary()` values and table columns stay plain numbers.

### First-run mistakes get a What/Why/Fix error

**Fixed**

- `Environment.from_samples(positions)` without `bin_size` and
  `Environment.animate_fields(fields)` without `frame_times` now say what is
  missing, why there is no default and show a runnable call, instead of
  Python's bare "missing keyword-only argument" message.
- Calling a function without the environment, such as
  `compute_spatial_rate(spike_times, times, positions)`, used to blame the
  last argument (`missing 1 required positional argument: 'positions'`). It
  now says the first argument is the environment and shows the canonical
  order, `compute_spatial_rate(env, spike_times, times, positions)`. An
  environment passed in the wrong place (`env=` after positional data, or as
  the second argument) gets "env must be the first positional argument". A
  misspelled option, or an `env` of `None` or a mapping of environments where
  the function accepts one, keeps Python's own message, including its "Did you
  mean" hint. Covered: every function with a leading `env` in `encoding`
  that reads recordings (`compute_spatial_rate(s)`, `compute_directional_place_fields`,
  `compute_view_rate(s)`, `compute_egocentric_rate(s)`,
  `compute_object_vector_rate(s)`, `compute_boundary_vector_rate(s)`,
  `has_place_field`, the `is_*_cell` predicates and the `*_significance`
  functions), in `decoding` (`decode_position`, `decode_position_summary`,
  `decode_session`, `decode_session_summary`, `decode_jointly`,
  `decoding_error`, `median_decoding_error`, `decoding_correlation`) and in
  `replay` (every public function that takes `env` first and reads
  recordings, among them `detect_replay`, `rank_order_significance`,
  `pairwise_order_significance`, `replay_significance` and
  `decode_intervals`). Valid calls and errors raised inside the function are
  unchanged.

**Changed**

- The warning for a `bin_size` at least as large as the data extent now shows
  the extent to four significant figures, says it is often a units mistake
  (positions in m but `bin_size` meant in cm, for example) and suggests a
  rounded size (`bin_size=2.0`, not `1.999`).
- An option passed by position to one of the decorated functions above now
  gets the list of keyword-only options instead of Python's short "takes N
  positional arguments" message. `Environment.animate_fields` names
  `frame_times=` for a time array passed by position.

### A place screen in arenas without measured walls

**Added**

- `summary_table()` of spatial rate results (single and population) and of
  `spatial_cell_type_significance` has an `is_place` column, next to
  `cell_type`: True for a unit that passes the spatial-information test and
  was not shown to be a grid or border cell; `<NA>` when the information test
  is unknown, except False for a known grid or border cell. On an
  environment without measured walls, such as one from
  `Environment.from_samples`, the border score cannot be computed and every
  `cell_type` is `"undetermined"`, because any cell could be a border cell.
  `is_place` still screens information there, but border cells are not
  excluded, so a True is a place-or-border candidate. It tests more than
  `classify()` and `is_place_cell`, which test information alone: a grid
  cell that passes information is True for them and False for `is_place`.

### Spike times in milliseconds warn with `epochs`

**Fixed**

- Spike times in milliseconds passed silently when `epochs` or
  `spike_window` were given and the tracking outlasted the spike recording
  (DANDI 000165: 270 s of spikes, 1504 s of tracking). The milliseconds
  spikes of the recording's first 0.27 s landed inside the windows, so the
  rest counted as excluded by the selection. Spike times that span more
  than about 32 times the tracked time (10^1.5, halfway between the same
  clock and milliseconds on a log scale) and reach more than that times
  every time and window bound now count in full, so the spike-drop warning
  fires.

**Changed**

- A spike recording in seconds more than about 32 times longer than
  tracking that starts with it (10 min of tracking at the start of 6 h)
  looks like milliseconds by the same measure and now gets the spike-drop
  warning even with `epochs`. Pass `warn_on_drop=False` to silence it.

### The boolean-masking warning ignores irregular sampling

**Fixed**

- The boolean-masking warning ("runs of removed samples lasting 0.25 s to
  max_gap") fired on irregularly sampled `times`, where some steps land near
  a whole multiple of the median step by chance. It now looks for removed
  samples only when at least 75% of the steps lie within half of the median
  step, as in a regular recording, timestamp jitter included. Positions
  sampled at spike times (DANDI 001754) no longer get this warning, whose
  speed-mask diagnosis did not apply to them.

### A first-timer, or an assistant, can find the right function

**Breaking**

- `compute_*` now means raw recordings in: every public module-level
  `compute_*` function takes `times` or `spike_times`, except
  `compute_phase_precession`, which takes the position and theta phase of
  each spike, and a test enforces it. Methods are not covered
  (`Environment.compute_kernel` and `compute_gaussian_kernel` take no times).
  Functions that derive a quantity from other arrays lose the prefix. No old
  name is kept:

  | Old name | New name |
  | --- | --- |
  | `behavior.compute_step_lengths` | `behavior.step_lengths` |
  | `behavior.compute_vte_index` | `behavior.vte_index` |
  | `encoding.compute_field_emd` | `encoding.field_emd` |
  | `encoding.compute_region_coverage` | `encoding.region_coverage` |
  | `ops.compute_boundary_distances` | `ops.boundary_distances` |
  | `ops.compute_diffusion_kernels` | `ops.diffusion_kernels` |
  | `ops.compute_egocentric_bearing` | `ops.egocentric_bearing` |
  | `ops.compute_egocentric_distance` | `ops.egocentric_distance` |
  | `ops.compute_view_field` | `ops.view_field` |
  | `ops.compute_viewed_location` | `ops.viewed_location` |
  | `ops.compute_viewshed` | `ops.viewshed` |
  | `ops.compute_viewshed_trajectory` | `ops.viewshed_trajectory` |
  | `stats.compute_shuffle_pvalue` | `stats.shuffle_pvalue` |
  | `stats.compute_shuffle_zscore` | `stats.shuffle_zscore` |

- Each name is public at one path. `neurospatial.replay.arms`,
  `.calibration` and `.pairwise_order` are no longer public namespaces, and
  `replay.methods` and `replay.dataset` list only their recipe constants and
  `DatasetTestRecipe`; import every class and function from
  `neurospatial.replay` (for example `from neurospatial.replay import
  detect_replay`). `ScaleBarConfig` is public at `neurospatial.layout` only;
  `neurospatial.animation.ScaleBarConfig` is gone.
- `neurospatial.simulation.mazes` is now pinned in the public API snapshot, and
  its options are keyword-only: every `make_*_maze` builder and
  `make_linear_track` take `dims` positionally and `bin_size`, `include_track`,
  `escape_hole_index` and `platform_position` by keyword
  (`make_t_maze(dims, bin_size=4.0)`, not `make_t_maze(dims, 4.0)`).
  `make_corridor_polygon` and `make_buffered_line` take `start, end` positionally
  and `width=` by keyword, `make_circular_arena` takes `quad_segs=` by keyword,
  and `union_polygons` takes `simplify_tolerance=` by keyword.
- `dir()` of a public package lists its `__all__` and nothing else, so private
  submodules no longer appear in autocomplete.

**Added**

- `neurospatial.decode_session`, the one-call decoder from spike times, at the
  root. `decode_position` is now described as decoding a precomputed
  spike-count matrix with rate maps.
- Start Here blocks in the `encoding` and `behavior` package docstrings, a
  "Which place-cell function?" table in the neuroscience-metrics guide, and
  glossary entries for epoch, interval, trial, lap, `max_gap`, `spike_window`,
  posterior, PSTH and `dt`.
- `neurospatial.io.nwb` is listed in `neurospatial.io` and in `dir()`.
- `encoding.spatial_autocorrelation_radial`, the grid-autocorrelation profile
  that works on every layout, is public at `neurospatial.encoding`.
- `docs/llms.txt`, a plain-text map of the public API with the scientific
  conventions and argument order, generated by
  `scripts/generate_llms_txt.py` and served at the documentation root.

**Changed**

- The docs, README and top-level docstring import from public package paths
  only, and the docs home leads with a rate-map question and example.
  "Place field" now means a thresholded region of the rate map in the README,
  quickstart and glossary.

### Every result class meets the result contract

**Breaking**

- `place_cell_significance` returns a `PlaceCellSignificanceResult` instead of
  a `dict` of `ShuffleTestResult` keyed by unit label. It holds each unit's
  observed spatial information, null scores, `p_value`, `null_mean`,
  `null_std`, `z_score` and `spatial_information_bias`, with
  `statistic="spatial_information"` and `statistic_units="bits/spike"`.
  `summary_table()` gives one row per unit indexed by `unit_id`, `classify()`
  the place screen (`p_value < alpha` and bias-corrected information
  `>= min_info`, the rule of `is_place_cell(..., criterion="shuffle")`), and
  `plot(i)` one unit's null distribution. Replace `results[label]` with
  `result.sel(unit_id=label)` and `results.values()` with iteration over the
  result. The p-values are unchanged.
- `detect_place_fields` segments one rate map per call and refuses a
  population `SpatialRatesResult` (`TypeError`): loop over its units,
  `[detect_place_fields(env, unit) for unit in rates]`.
- `detect_place_fields` returns a `PlaceFieldsResult` that keeps its map:
  `env`, `firing_rate`, `bandwidth` and `unit_id` are required fields.
  `to_dataframe()` is one row per field bin (`unit_id`, `field`, `bin`,
  `bin_center_*`, `firing_rate`), and the per-field table (`unit_id`,
  `field`, `n_bins`, `area`, `peak_rate`, `mean_rate`, `centroid_*`) is
  `fields_table()`.
- No-argument scalars on single-unit results are properties, not methods:
  `DirectionalRateResult.mean_vector_length`, `.preferred_direction`,
  `.tuning_width`, `.tuning_pvalue` and `.largest_unvisited_arc` (also on
  `DirectionalRatesResult`); `ObjectVectorRateResult.preferred_direction`
  and `.preferred_distance`; `BoundaryVectorRateResult.preferred_direction`
  and `.preferred_distance`. Drop the `()`.
- Directional, object-vector and boundary-vector `summary_table()`s give
  angles in radians only: the `preferred_direction_deg` and
  `tuning_width_deg` columns are removed (`np.degrees` converts).
- `PopulationPeriEventResult.plot()` draws a units-by-time heatmap; the
  population mean is `plot(kind="mean")`, titled "Population mean of N
  units".
- Directional xarray exports spell their angle unit `"rad"`, as the tables
  do, not `"radians"`.
- Region goals are measured to the region's edge, not to its nearest bin
  centre. The distance is 0 inside the region; `metric="euclidean"` is the
  distance to the region's polygon; `metric="geodesic"` is the shortest path
  inside the environment to the region's edge (on a track, to where the
  centerline crosses it; round walls, through bin centres and then straight
  to the edge, at most about one bin longer than the exact path). Distances,
  efficiencies and directions to a region goal shift by up to about one bin
  (a bin diagonal in 2-D), and arrival is the first sample inside the
  region's polygon instead of the first in one of its bins. This changes
  `distance_to_goal`, `compute_path_efficiency`,
  `compute_goal_directed_metrics`, `approach_rate`, `goal_bias`,
  `angular_efficiency`, `instantaneous_goal_alignment`,
  `compute_subgoal_efficiency`, `compute_decision_analysis`,
  `distance_to_decision_boundary` and, for region goals,
  `geodesic_voronoi_labels`. Unchanged: point goals everywhere (a point goal
  of `geodesic_voronoi_labels` is still measured from its bin's centre);
  `distance_to_goal(cost_map=...)` and `terrain_difficulty=`, whose cost is
  measured between bin centres (now 0 inside the region); and
  `path_progress`, whose start and goal are regions' bins, the ends of a
  harmonic coordinate over bins. A per-trial path still ends at the last
  sample before the trial's `stop`, so a trial that ends on entering the
  goal region has an efficiency above 1 by at most that last step over its
  traveled length.
- Every name in a result's repr reads back from the result as written:
  methods show as `name()=` (`SpatialRateResult(..., spatial_information()=2.807, ...)`),
  and results gained properties for their summary values (`n_units`,
  `n_bins`, `total_occupancy`, `max_peak_firing_rate` on rate results;
  `peak_rate`, `peak_latency`, `baseline_rate` on PSTHs; and the counts and
  headline values of the decoding, behavior, replay, reactivation,
  simulation and feature-sampling results). Summary keys that name a nested
  value are now spelled as its path: replay significance results use
  `observed.score`, `shuffles[<null>].p_value` and
  `n_shuffles_used[<null>]` (were `score`, `<null>_p_value`,
  `<null>_n_shuffles_used`); `RankOrderSignificanceResult` uses
  `shuffle.z_score`; `RecurringSequencesSignificanceResult` uses
  `observed.n_recurring` and `p_values[<kind>]`;
  `TemplateMatchDatasetResult` uses `shuffle_group` (was `group`);
  `ContinuousEventResult` uses `n_dropped[<reason>]` (was
  `n_dropped_<reason>`); `ReplayDetectionResult` and the
  `compare_replay_methods` table use `criteria[<label>]`, `values[<label>]`,
  `z_scores[<null>]`, `tested_values[<name>]` and
  `tested_p_values[<name>]` (were `passes[...]`, `value[...]`,
  `z_score[...]`, the bare quantity name and `p_value[...]`), and its
  `summary()["n_shuffles_used"]` is None, as the attribute is, when no
  shuffle was scored; `TemplateMatchDatasetResult` keys its pooled row as
  `n_trials[<row>]`, `n_matches[<row>]`, ...; a single
  `TuningCurveResult` shows its peak as `peak_location()[0]`.
- `compute_vte_session` leaves every trial unclassified (`is_vte` is `<NA>`)
  when the trials' head sweeps do not vary (session standard deviation below
  1e-10 rad, as on straight runs), and says so in its warning. It used to
  classify such trials on speed alone. `trials_table()["is_vte"]` is a
  nullable boolean column.

**Added**

- `detect_place_fields(env, rates[i])` accepts a `SpatialRateResult` and
  uses the bandwidth the result records; with an array, `bandwidth=` is still
  required and the error says where to find it. `PlaceFieldsResult` gains
  `summary_table()`, `plot()`, `peak_location()`, `n_fields` and
  `total_bins`, and `attrs["units"]` on its tables.
- Population `plot(idx=None)`: PSTH, tuning-curve and directional populations
  draw a heatmap of units by time, value or direction, sorted by peak, with a
  colorbar in Hz. Spatial, view, object-vector and boundary-vector
  populations raise one actionable error naming how to pick a unit.
- `ShuffleTestResult` has `statistic` and `statistic_units`, shown in its
  repr and on its plot's x-axis; the significance tests fill them in.
- `attrs["units"]` on `DecodingResult.to_dataframe()`,
  `DecodingSummary.to_dataframe()`, the PSTH and peri-event distance tables,
  `Intervals.intervals_table()`, `VTESessionResult.trials_table()`,
  `ResampledPathResult.samples_table()`, the continuous-event tables,
  `SpikeWordsResult.words_table()` and `TemplateMatchDatasetResult.groups_table()`.
  Rate-result xarray exports carry `units` on each variable and coordinate.
- `VTESessionResult.units` records the positions' length unit, so
  `trials_table()` gives speeds in `units/s`.
- `detect_laps(method="reference")` on an environment without a loop (a
  linear track) reports each lap's direction as `"increasing"` or
  `"decreasing"` along the track instead of `"unknown"`, and
  `direction=` filters on them.
- `Environment` repr shows the typical bin size and units:
  `Environment(name='', 2D, 2601 bins @ 2 cm, RegularGrid)`.

**Fixed**

- A standalone `PeriEventResult` or `PeriEventDistanceResult` shows its
  missing `unit_id` as `<NA>` in its tables, as the rate results do, not
  `None`.
- `CellTypeSignificanceResult`'s repr shows only `n_units` and `n_shuffles`;
  the label counts, which depend on `alpha`, stay in `summary()`.
- The directional result docstrings explain why `peak_location()` (the peak
  bin) and `preferred_direction` (the rate-weighted circular mean) differ.

### Errors name the call to make

**Breaking**

- A selection that leaves no usable sampling interval now raises
  `InputError` instead of warning and returning an empty map, zero
  occupancy or all-NaN values. This covers `times` in milliseconds or a
  `pd.DatetimeIndex`, `epochs` on another clock, positions that are all NaN
  or all outside the environment, and a `min_speed` above every speed, in
  every analysis that gates sampling intervals (rate maps, `env.occupancy`,
  `bin_sequence`, `transitions`, decoders, behavior detectors including
  `detect_region_visits`, `visibility_occupancy`). The message is the one the
  warning gave, and names the positions only when the positions excluded
  intervals. `warn_on_drop=False` does not silence it. Calls whose result
  stays meaningful at the exact samples still warn and return:
  `add_positions`, `heading_from_velocity(allow_all_nan=True)`, animation
  overlays and decoding ground truth. A deliberately empty selection (an
  `Intervals` with no rows) still warns, and a label of
  `compute_directional_place_fields` with no analyzable time still gets a
  NaN map with zero occupancy.
- These inputs raise `TypeError`, naming the call that takes them, where
  they raised `ValueError` before:
  - a list of spike trains, or equal-length trains stacked in a 2-D array,
    passed to a single-unit function (`compute_spatial_rate`,
    `is_place_cell`, `compute_directional_rate`, `is_head_direction_cell`,
    the other single-unit rate functions and predicates,
    `compute_directional_place_fields`, `add_modulation`);
  - `decode_position` and `decode_position_summary` given a list of spike
    trains or the `(counts, bin_edges)` tuple of `bin_spikes_in_time` as
    counts, or a one-unit `SpatialRateResult` as rate maps;
  - `spatial_information`, `sparsity`, `selectivity` and
    `information_per_second` given a rate result instead of an array;
  - `population_coverage` given a rate result (an `AttributeError` before);
  - `BayesianDecoder.fit` given a spike count matrix (a 0/1 raster still
    raises the raster `ValueError`).
- `detect_laps(method="auto" | "region")` reads the topology of the space
  instead of counting cycles of the bin graph, whose grid neighbours and
  junction bins always form short cycles. It refuses an open arena and a
  tree, plus or W maze, which it used to cut into "laps", and accepts a
  track graph with a cycle (a figure-eight) or a 2-D area with a hole whose
  inscribed circle has a radius above one bin (an annulus; bins from
  `from_samples` shrink a ring's hole by up to a bin on each side). A 3-D
  environment is refused.

**Added**

- `neurospatial.InputError`, a `ValueError` and `NeurospatialError`, raised
  for unusable arguments at the public boundary: the shared `times` /
  `positions` validation, a selection with no usable interval, `unit_ids` of
  the wrong length or with repeats, spike counts and rate maps with
  different numbers of neurons, an angular `bin_size` wider than half a
  circle, a decoding `dt` in milliseconds and `detect_laps` in a space with
  no loop. `except ValueError` still catches all of them.
- Wrong-kind messages name the fix: `r.spatial_information()` for a result
  passed to `spatial_information`, `compute_spatial_rates` for a one-unit
  result passed to `decode_position`, `.firing_rates` for
  `population_coverage`, `bin_spikes_in_time` for trains passed as counts,
  and `decode_position` for a count matrix passed to `BayesianDecoder.fit`
  (which used to suggest a fix for MATLAB zero padding). A table of
  `(spike time, unit)` rows gets a fix that splits it by unit.
- Typos get "Did you mean ...?": keywords of `open_field_session`,
  `linear_track_session` and `simulate_session` (reported under the function
  called), `decode_session` and `decode_session_summary` keywords, and every
  option checked by the shared choice validator, which now names the
  calling function (`method="gaussian"` suggests `"gaussian_kde"`).
- `warn_on_drop=` on every encoding function that can warn about dropped
  spikes: `compute_directional_rate(s)`, `is_head_direction_cell`,
  `head_direction_cell_significance`, `compute_egocentric_rate(s)`,
  `compute_object_vector_rate(s)`, `is_object_vector_cell`,
  `is_egocentric_object_vector_cell`, `object_vector_cell_significance`,
  `egocentric_object_vector_cell_significance`, `compute_view_rate(s)`,
  `is_spatial_view_cell`, `spatial_view_cell_significance`,
  `compute_tuning_curve(s)` and `compute_directional_place_fields`.

**Changed**

- Messages use `Why:` instead of `WHY:` and no longer start with `WHAT:`.
  `Environment()` (E1006) gives its fix once. The messages of
  `spatial_autocorrelation_radial`, `credible_region`, `confusion_matrix`,
  `population_coverage`, `plot_field`, `decode_position` (fractional counts)
  and the replay spike-count check now say why and how to fix the input.

**Fixed**

- The spike-drop warning ("N/M spike_times (P%) fell outside the position
  time window") counted every spike outside the tracked time, even spikes
  outside the requested `epochs` or `spike_window`. Head direction tracked
  only during wake, analysed with `epochs=wake`, warned that the sleep
  spikes were lost. Only spikes inside the analysed windows count now.
  Spikes on another clock still count in full: milliseconds, spike times
  far beyond every time and window bound, or spikes of which none falls
  inside the windows or inside the tracked time (a clock offset).

### Consistent defaults and one return type per function

**Breaking**

Cell-type predicates on raw arrays now give a verdict by default. The five
free predicates `is_place_cell`, `is_head_direction_cell`,
`is_object_vector_cell`, `is_egocentric_object_vector_cell` and
`is_spatial_view_cell` default to `criterion="shuffle"`: 1000 circular shifts
of the spike train (pass `rng=` to reproduce a verdict). The shuffle needs a
recording longer than `2 * min_shift` (40 s by default).
`criterion="threshold"` is still the fast screen. Result methods are screens
only: `SpatialRateResult.is_place_cell()` no longer takes `criterion=`, and
passing it raises `TypeError`.

`method="binned"` is now the unsmoothed occupancy-normalized histogram, spike
count divided by occupancy in each bin. It used to smooth with the kernel
methods' 5 cm default bandwidth unless `bandwidth=0` was passed. Pass
`bandwidth=` to smooth a binned map. This changes binned rate maps and the
statistics computed from them: spatial information, bias, peaks and fields,
and decoders and shuffle tests run with `method="binned"`. Spatial rate maps
(`compute_spatial_rate(s)`, `has_place_field`, `is_place_cell`,
`place_cell_significance`, `spatial_cell_type_significance`,
`compute_directional_place_fields`, `decode_session(_summary)`,
`BayesianDecoder`) and view rate maps (`compute_view_rate(s)`,
`is_spatial_view_cell`, `spatial_view_cell_significance`) change. An
unsmoothed map has as many independent bins as visited bins, so on short
recordings a binned verdict can become undetermined: a unit with fewer spikes
than that has an unknown information bias, so its place screen and verdict
are False ("undetermined" in labels). Pass `bandwidth=` or record longer.
Directional,
tuning-curve, object-vector and boundary-vector binned maps were already
unsmoothed. Object-vector and boundary-vector binned maps used to ignore an
explicit `bandwidth` silently; a positive `bandwidth` with `method="binned"`
now raises `ValueError` there. Use `method="diffusion_kde"` (or
`"gaussian_kde"`) to smooth, or omit `bandwidth`. This applies to
`compute_object_vector_rate(s)`, `compute_egocentric_rate(s)`,
`compute_boundary_vector_rate(s)`, the object-vector significance tests and
predicates.

| Default | Old | New |
| --- | --- | --- |
| `criterion` of the five free `is_*_cell` predicates | `"threshold"` (`is_place_cell`: required) | `"shuffle"` |
| `bandwidth` with `method="binned"` (spatial and view rate maps) | 5 cm in metric units, else 2.5 graph-edge lengths | 0, no smoothing |
| `n_shuffles` of `has_phase_precession` | 200 | 1000 |
| `n_shuffles` of `pairwise_order_significance` and `PairwiseOrderMethod` | 300 | 1000; the `GUPTA_2010` recipe keeps the paper's 300 |
| `n_shuffles` of `bias_similarity_significance` and `BiasSequenceMethod` | 100 | 1000; the `LIU_2023_BIAS` recipe keeps the paper's 100 |

The 1000-shuffle tests run in under 50 ms on their documented examples.

These defaults keep their values but are now written in the signature instead
of a `None` that resolved to them:

| Parameter | Functions | Was `None` meaning |
| --- | --- | --- |
| `min_info` | the free and result-method place, view and object-vector screens, `classify()`, `count_place_cells` | 0.5 bits/spike (0.3 for object-vector cells) |
| `alpha` | the free predicates, `DirectionalRateResult.is_head_direction_cell`, `DirectionalRatesResult.classify`, `CellTypeSignificanceResult.label_cell_types` and `.summary_table` | 0.05 |
| `n_shuffles`, `min_shift` | the free predicates | 1000, 20.0 s |
| `min_mvl` | `is_head_direction_cell`, `DirectionalRateResult.is_head_direction_cell` and `.interpretation`, `DirectionalRatesResult.classify` | 0.4 |
| `min_spatial_info`, `min_grid_score`, `min_border_score` | `SpatialRatesResult.label_cell_types` | 0.5, 0.4, 0.5 |
| `min_spatial_info` | `CellTypeSignificanceResult.label_cell_types` and `.summary_table` | 0.5 |
| `min_occupancy` | `compute_spatial_rate(s)`, `has_place_field`, `is_place_cell`, `place_cell_significance`, `spatial_cell_type_significance`, `decode_session(_summary)`, `BayesianDecoder` | 0.0 s |

`env.occupancy(times, positions, min_speed=...)` without `speed=` no longer
raises. It derives speed from the positions as `compute_spatial_rate(s)` and
`BayesianDecoder.fit` do: `compute_speed`, the magnitude of the 0.1 s
Gaussian-smoothed velocity. The same helper serves all three, so the
occupancy of `env.occupancy` and of a rate map with the same `min_speed`
match bin for bin. On a polar environment `env.occupancy(min_speed=...)`
still needs `speed=`, because speed cannot be derived from (distance, angle)
rows; it raises `CartesianOnlyError`. `compute_tuning_curve(s)` still needs
`speed=` with `min_speed`, because it has no positions to derive speed from.

`min_occupancy` is now `0.0` seconds (no masking) on every encoder and
decoder, and `min_occupancy=None` raises `ValueError` everywhere: pass
`min_occupancy=0.0` for no masking. `method="glm"` fits every bin and accepts
only `0.0`; a positive value with `"glm"` still raises.
`DirectionalRateResult.interpretation` takes `alpha=` (default 0.05) next to
`min_mvl=`. A shuffle predicate keyword left at its
default no longer counts as passed for the other criterion. For example,
`criterion="threshold", n_shuffles=1000` is accepted; a non-default value
still raises.

One return type per function:

- `compute_path_efficiency` always returns a `PathEfficiencyResult`. With
  `intervals`, each metric is an array with one value per interval,
  `interval_ids` names them, and `result.summary_table()` gives the old
  per-interval table. That table is indexed by `interval_id`, holds
  `attrs["units"]`, and has a bool `fully_observed` column. Its `goal`
  column is a string column, present only for region goals. Without a
  `reference_speed`, `time_efficiency` is NaN instead of None. The result
  gains `interval_ids` and `units` fields. `fully_observed` describes
  tracking only, so an interval with an unknown goal still says whether its
  tracking was complete. The segments of `subgoal_efficiency` are
  `PathEfficiencyResult`s too: their `time_efficiency` is NaN instead of
  None, and they carry `units`. Both results refuse `None` for a metric:
  pass NaN for a value that was not measured.
- `compute_goal_directed_metrics` always returns a `GoalDirectedMetrics`,
  laid out like `PathEfficiencyResult`: with `intervals`, each metric is an
  array per interval, with `interval_ids`. `result.summary_table()` gives
  the old per-interval table, with `attrs["units"]` and a bool
  `arrival_tested` column. `time_to_reach_goal` is now always a float: NaN
  when the goal was never reached or arrival was not tested. The new
  `arrival_tested` field is False for a point goal without `goal_radius`,
  which used to be `time_to_reach_goal=None`.
- `regions_containing_points` always returns the bool DataFrame; its
  `return_dataframe=` flag is removed. For each position's region names, use
  `[list(table.columns[row]) for row in table.to_numpy(dtype=bool)]`,
  which also works with no regions.
- `simulate_trajectory_laps` always returns `(positions, times, metadata)`;
  its `return_metadata=` flag is removed. Unpack with
  `positions, times, _ = simulate_trajectory_laps(...)`.

### One name per concept in every argument

**Breaking**

A concept has one argument name across the public API. The old keyword is
removed with no alias, so a call that uses it raises `TypeError`. Results and
`analysis_settings` that record a renamed argument use the new name too.

| Concept | Old | New |
| --- | --- | --- |
| Randomness (`rng=0` and `rng=np.random.default_rng(0)` now give the same result) | `seed=` in `simulate_session`, `open_field_session`, `linear_track_session`, `tmaze_alternation_session`, `border_cell_session`, `grid_cell_session`, `simulate_trajectory_ou`, `simulate_trajectory_laps`, `simulate_replay_event`, `generate_poisson_spikes`, `generate_population_spikes`, `add_modulation`, `animation.estimate_colormap_range_from_subset` and the `PlaceCellModel`, `BoundaryVectorCellModel` and `HeadDirectionCellModel` fields | `rng=` |
| Random lines of the Radon search | `detect_trajectory_radon(line_seed=0)` | `rng=0` |
| One region | `region_name=` in `distance_to_boundary`, `detect_region_crossings`, `region_reward_field`, `Environment.bins_in_region`, `regions.mask_to_region` | `region=` |
| One region | `detect_goal_directed_runs(goal_region=)`, its `goal_region` interval field and setting | `region=`, `region` |
| One region | `compute_vte_session(decision_region=)` | `region=` |
| Time-bin width in seconds | `peri_event_histogram(bin_size=)`, `population_peri_event_histogram(bin_size=)`, the `bin_size` field of the PSTH results | `dt=`, `dt` |
| Time-bin width in seconds | the `bin_size` field and constructor argument of `ReactivationMethod` and its published recipes (`dataclasses.replace(KUDRIMOTI_1999, bin_size=0.2)`) | `dt` |
| Pre-entry window length | `compute_decision_analysis(pre_window=)` | `window_duration=` |
| Paired inputs | `field_stability(rate_map_1, rate_map_2)`, `compute_field_emd(firing_rate_1, firing_rate_2)`, `field_shift_distance(env_1, firing_rate_1, field_bins_1, env_2, firing_rate_2, field_bins_2)`, `population_vector_correlation(firing_rates_1, firing_rates_2)` | the same names with `_a` and `_b` |
| Paired inputs | `field_overlap(field_bins_i, field_bins_j)` | `field_bins_a`, `field_bins_b` |
| Paired inputs | `circular_circular_correlation(angles1, angles2)` | `angles_a`, `angles_b` |
| Unit selection | `replay.null_events(cells=mask)`, `replay.spike_words(cells=mask)`, a boolean mask | `unit_ids=`, now unit ids: the labels a spike group carries (a dict's keys, a `TsGroup`'s index), else positions in the list of trains, e.g. `unit_ids=np.flatnonzero(mask)`; a boolean array, unknown ids (the message lists the available ones) and repeated ids raise |
| Smoothing width counted in bins | `generate_inhomogeneous_poisson_surrogates(smoothing_window=)` | `smooth_bins=` |
| Significance level only | `compute_vte_index(alpha=)`, `compute_vte_session(alpha=)` (the head-sweep weight) | `head_sweep_weight=` |
| Matplotlib target | `plot_peri_event_response(axes=)` | `ax=(raster_ax, histogram_ax)` |
| Matplotlib target | `ax` by position in `plot` methods and plot functions, such as `result.plot(0, ax)` | `ax=` by keyword |
| Field resampling order | `resample_field(field, src_env, dst_env)` | `resample_field(source_env, target_env, field)` |
| Graph input in `ops` | `G` in `distance_field`, `neighbors_within`, `geodesic_distance_matrix`, `geodesic_distance_between_points`, `pairwise_distances` | `graph=` |
| Sample times | `in_epochs(t, ...)` | `in_epochs(times, ...)` |

`SimulationSession.metadata["seed"]` is now `metadata["rng"]`: the int that was
passed, or, for `rng=None`, the entropy drawn (pass it as `rng` to repeat the
session), or `None` when a generator was passed (pass an int seed to make a
session reproducible from its metadata). An integer `rng` reproduces the output
of the same integer `seed` before. A generator passed to a simulator that makes
several streams spawns them from its own seed sequence, as `Generator.spawn`
does, so the same generator gives a different session each time; the cell
models copy a generator when built, so `dataclasses.replace` keeps their draws
and the caller's generator is not advanced.

`behavior.in_epochs` now reads a pynapple `Tsd` as its times (`.t`), not its
values.

### First run works: quickstart, simulators and 1-D plots

**Fixed**

- The quickstart built its arena from 2000 random points and simulated 5
  minutes, so the trajectory covered about 6% of the bins and the text called
  a mostly-NaN map "a smooth bump over the arena". It now builds the arena
  with `Environment.from_polygon(box(0, 0, 100, 100), ...)`, simulates 30
  minutes, and asserts that most bins have a finite rate.
- `open_field_session` and `grid_cell_session` build their arena with
  `Environment.from_polygon`, so it declares its walls and spans exactly
  0 to `arena_size` (2500 bins at the defaults, where the sampled grid gave
  2601). Before, border scores were unavailable and
  `spatial_cell_type_significance(...).summary_table()["cell_type"]` labelled
  every simulated place cell `"undetermined"`; now place cells label `"place"`.
  Seeded sessions have a different bin layout and trajectory than before.
  `border_cell_session` builds the same arena.
- The `make_t_maze` regions (`start`, `junction`, `well_left`, `well_right`),
  and so those of `tmaze_alternation_session`, are discs as wide as the
  corridor, not points, so `detect_trials(env, times, positions,
  regions=[...])` accepts them. `path_progress` values on the T-maze change,
  because its start and goal are now discs of 5 cm radius. At a `bin_size` near the
  corridor width (10 cm, for example) a disc covers no 2-D bin, and
  `make_t_maze` warns and names the regions.
- `env.plot()` on a one-dimensional grid, such as `linear_track_session().env`,
  draws the bin edges along a line with the x-axis in the environment's units,
  and marks point regions and landmarks with labels. It raised
  `NotImplementedError`, and `plot_1d`'s refusal sent you back to it.
- README: `max_gap` is 1.0 s, not 0.5 s, and the package map lists `arena`,
  `binning`, `landmarks` and `testing` and no longer lists `composite.py`.
- `docs/user-guide/workflows.md`: Workflow 3 and "Handling Edge Cases" use
  `Environment.occupancy` and `compute_spatial_rate` and run in the docs
  tests; they called a function that does not exist.
- The `read_position`, `to_file`, `from_file` and package-level doctests write
  to a temporary directory instead of the current directory.

### Static plots show physical axes, keep missing bins distinct and respect your axes

**Breaking**

| Change | Old | New |
| --- | --- | --- |
| One name for the colorbar flag | `plot_object_vector_tuning(add_colorbar=False)` | `colorbar=True` (the colorbar is on by default and labelled "Firing rate (Hz)") |
| Colorbar by default | `DecodingResult.plot(colorbar=False)` | `colorbar=True` |
| 2-D posterior plot | `DecodingResult.plot()` returned one `Axes` showing bin numbers on the y-axis | on a 2-D environment it returns the pair `(ax_x, ax_y)` of stacked x(t) and y(t) marginals; pass `ax=(ax_x, ax_y)` to draw into your own. A 1-D environment still returns one `Axes`; three or more dimensions raise |
| Directional place fields on a 2-D environment | `DirectionalPlaceFields.plot()` drew one line per direction against bin index | returns one `env.plot_field` panel per direction (a tuple of axes); `ax=` takes one axes per direction |
| Summary raster | `plot_session_summary(session, unit_ids=[...])` drew every unit in the raster | the raster shows the requested units, in the requested order |
| Polar plot on Cartesian axes | `plot_object_vector_tuning(result, ax=cartesian_ax)` drew a heatmap | raises `ValueError`; use `result.plot(ax=ax)` for a Cartesian map |
| 3-D environments | `DirectionalPlaceFields.plot()` drew lines against bin index | raises `ValueError` (use `to_dataframe()`) |
| Default `env.plot()` title | "RegularGrid (2D Grid)" | the name and layout, `"<name> (<layout>)"`, or just the layout when the environment has no name; supplied axes keep your title |

**Fixed**

- `plot_population_coverage(show_field_count=True)` drew bins no map observed as
  zero fields. They are NaN, so they stay blank, and the count uses one colour
  per integer with a "Fields per bin" colorbar. The binary map no longer draws
  a 0 to 1 colorbar.
- `DecodingResult.plot` on a track or 1-D environment draws position in
  `env.units` instead of bin numbers, with a legend for the MAP and actual
  position. Bins sit at their own positions, so the gaps between track
  segments are blank and unequal bins keep their widths; MAP and actual
  position are drawn at their bin centres. The values of the posterior and of
  every overlay are unchanged. On a 2-D environment both marginal panels share
  one color scale, and the marginals use one bin-side-wide column on rotated
  grids.
- `DirectionalPlaceFields.plot` on a 1-D environment draws position in
  `env.units`, not "Bin index".
- Polar plots on an axes that is not polar (`plot_head_direction_tuning`,
  `DirectionalRateResult.plot`, `plot_object_vector_tuning`,
  `plot_circular_basis_tuning`) raise a `ValueError` that shows how to make a
  polar axes. `plot_head_direction_tuning` raised an `AttributeError`, and
  `DirectionalRateResult.plot` silently drew an unlabelled Cartesian curve.
  Head-direction polar plots label the radial axis "Firing rate (Hz)" and move
  its tick labels off the preferred direction.
- Plots keep the title you set on your own axes: `env.plot`, `env.plot_field`
  on a track, `plot_peri_event_histogram`, `plot_population_coverage`,
  `DirectionalPlaceFields.plot` and `DecodingResult.plot` title only the axes
  they create (or the `title=` you pass). `plot_peri_event_response` titles
  its PSTH panel itself when it creates the figure. `plot_session_summary` and
  `plot_basis_functions` set their figure title only on a figure they create,
  but always label each panel ("Cell N", "Basis N"), since the label says which
  unit or basis it shows.
- Rate colorbars read "Firing rate (Hz)" on the object-vector, boundary-vector,
  view, egocentric and spatial `plot` methods.
- `plot_phase_precession` labels its y-axis in the unit of `angle_unit`.
- `plot_regions` draws to scale (equal aspect, so a circle stays a circle),
  colours regions from the default colour cycle, and puts the legend inside
  the axes instead of clipping it. Inside `env.plot`, a polar environment
  keeps its own aspect.
- `env.plot` and `layout.plot()` keep the axis ticks (drawing the bin graph
  hid them), and the bin-centre markers of a 2-D grid shrink with the grid so a
  2 cm grid is no longer a solid block.
- `plot_session_summary` and `plot_basis_functions` accept `ax=` (an array of
  axes) and create a figure only when it is None.

### Warnings and refusals for silently wrong results

Inputs that ran to completion and returned a plausible but wrong number now
warn or raise, with what was lost, why and the fix. The threshold for
discarded data is 5% of the input. `docs/errors.md` lists every message under
"Data discarded at the boundary".

**Breaking**

- `compute_directional_rate(s)`, `head_direction_cell_significance` and
  `is_head_direction_cell` refuse a `bin_size` wider than π radians, which
  leaves fewer than two bins (mean vector length 1, a perfect-looking cell),
  and a non-finite `bin_size`. `bin_size=6` meant as 6° now raises and
  suggests `angle_unit="deg"`. A `bin_size` wider than π/4 (fewer than eight
  bins, as `bin_size=3` meant as 3° gives) and a `bandwidth` wider than
  1 radian (57°) warn, in one warning when both apply.
- `spatial_information`, `sparsity`, `selectivity` and
  `information_per_second` take `occupancy` by keyword only. Before:
  `spatial_information(rate, occupancy)`; now:
  `spatial_information(rate, occupancy=occupancy)`. A swapped positional
  pair returned plausible values.
- `detect_laps` with `method="auto"` or `"region"` raises on an environment
  whose bins connect without a cycle (a 1-D linear track or arm), where it
  returned round trips with direction `"unknown"`. Use
  `detect_trials(env, times, positions, regions=[start, end])` for
  back-and-forth runs, or `method="reference"` with a template round trip.
- `decode_position` and `decode_position_summary` raise when `dt` is at
  least 100 times the median spacing of `times`: `dt=25` meant as 25 ms on
  25 ms bins made the posterior about 1000 times overconfident. Overlapping
  windows, such as 20 ms windows stepped by 10 ms, are still accepted.

**Changed**

- Analyses that bridge gaps up to `max_gap` warn when the kept intervals
  bridge runs of removed samples lasting 0.25 s to `max_gap` that add up to
  more than 5% of the analysed time. `times[speed > 5], positions[speed > 5]`
  gives this: the removed rest periods were bridged as occupancy, so their
  time and spikes still counted. Dropped frames and short DeepLabCut-style
  deletions stay silent, and `max_gap=None` (bridge every gap) skips the
  check.
- Spike drops warn above 5% of spikes, down from 50%: spikes outside the
  position time window (a clock offset dropped 28% without a warning) and
  spikes at positions outside the environment. `warn_on_drop=False` still
  silences them. A call emits at most one discarded-data warning; when it
  finds several problems, such as masked times and a clock offset, the one
  warning names them all.
- `decode_position`, `decode_position_summary` and `BayesianDecoder.predict`
  warn when raw rates without a prior or `spatial_support` have rate 0 for
  every neuron in more than 5% of the bins, as
  `np.nan_to_num(rates.firing_rates)` gives. The default uniform prior gave
  those unsupported bins full weight. The fix names the rate result,
  `prior=rates.spatial_support * env.bin_sizes`, or
  `BayesianDecoder.from_rates(rates)`.
- `bin_spikes_in_time`, `decode_position`, `decode_position_summary`,
  `decode_session` and `BayesianDecoder.predict` warn when `dt` is longer
  than 1 s, which is usually milliseconds: position-decoding bins last
  milliseconds to hundreds of milliseconds.
- Spatial rate maps warn when an explicit `bandwidth` is below a quarter of
  the median bin length (the radial ring width for polar maps), which barely
  smooths and usually means another unit (metres on a cm environment).
  `method="binned", bandwidth=0` stays silent.

### One goal argument for every goal measure

Every behavior function that measures movement toward a goal takes the
environment, times and positions first, then the goal by keyword, the way
`path_progress` and `distance_to_goal` already did. A goal is a region name
(a reward well, an arm), a point, or one per trial, so efficiency, goal bias
and approach rate come per trial in one call.

**Breaking**

- `approach_rate`, `angular_efficiency`, `goal_bias`,
  `instantaneous_goal_alignment`, `compute_path_efficiency` and
  `compute_goal_directed_metrics` take
  `(env, times, positions[, intervals], *, goal=...)`. `env` is required and
  first; `goal` is keyword-only. Before:
  `goal_bias(times, positions, goal, min_speed=5.0)`; now:
  `goal_bias(env, times, positions, goal="reward")`.
- Their default `metric` is now `"geodesic"` (the shortest path inside the
  environment, around walls), as for `distance_to_goal`; four of them used
  `"euclidean"`. In an arena with no walls between the animal and the goal
  the two agree; pass `metric="euclidean"` for the straight line.
- `goal_bias` and `instantaneous_goal_alignment` take `metric=`, and
  `min_speed` defaults to 5 cm/s in `env.units`, as in
  `compute_goal_directed_metrics`.
- A position outside the environment has no distance or direction to the
  goal, under both metrics: it is NaN, and bridged like a lost frame where a
  rate or a step's angle is measured. Before, the straight-line measures
  counted it. Path lengths are unchanged: `traveled_length` follows
  `traveled_path_length`.
- `PathEfficiencyResult.goal_position` and `GoalDirectedMetrics.goal_position`
  are `goal`: the goal as given, a region name or a point.
- `cost_to_goal` is removed. `distance_to_goal(..., cost_map=,
  terrain_difficulty=)` gives the travel cost, from goal regions or points
  instead of bin indices.
- `compute_home_range(env, times, positions, ...)` replaces
  `compute_home_range(position_bins, env, times=...)`. Occupancy is always
  time-weighted, as in `env.occupancy`, and a lost frame is bridged like a
  deleted row.
- `geodesic_voronoi_labels(env, goals=[...])`,
  `distance_to_decision_boundary(env, times, positions, goals=[...])` and
  `detect_boundary_crossings(env, times, positions, goals=[...])` take goals
  as region names or points instead of bin indices; crossings name goals by
  their index in `goals`. The boundary distance is measured from the
  position, not its bin centre.
- `graph_turn_sequence(env, times, positions)` and
  `trajectory_similarity(env, positions_a, positions_b)` take positions
  instead of bin indices.
- `distance_to_goal` with a point goal measures to the point itself; it used
  to measure to the centre of the bin holding it.
- `compute_decision_analysis` measures each goal region to its nearest bin;
  it used the bin nearest the region's centroid.

**Added**

- With trials (an `Intervals`) as the fourth argument, `goal` can be one per
  trial, such as `goal=trials.end_region`. Per-sample measures
  (`approach_rate`, `instantaneous_goal_alignment`) are NaN outside the
  trials; `angular_efficiency` and `goal_bias` return a Series, and
  `compute_path_efficiency` and `compute_goal_directed_metrics` a table, with
  one row per trial indexed by `interval_id`. Each trial is measured from its
  own samples, so nothing spans two trials.
- `graph_turn_sequence(env, times, positions, trials)` gives one turn
  sequence per trial.
- A region goal is approached at its nearest bin: the goal direction is the
  direction of the shortest path to the region's nearest bin, the direction
  in which `distance_to_goal` falls fastest, so goal bias and approach rate
  measure the same approach. For a round well
  (`regions.add(name, point=..., radius=...)`) this is the direction to its
  centre. `compute_goal_directed_metrics` times arrival as entering the
  region; `goal_radius` is for point goals.

**Fixed**

- `path_progress` and `distance_to_goal` with no samples said "cannot reshape
  array of size 0"; they now say that `times` and `positions` are empty.

### Trials aligned by time

Trials, visits or laps can be laid out by time since their start or until
their stop, with exact timing when frames are dropped and each row labelled
by its trial.

**Added**

- `align_continuous_to_events`, `peri_event_histogram`,
  `population_peri_event_histogram` and `align_spikes_to_events` take an
  `Intervals` as `event_times`, with `align="start"` (default) or
  `align="stop"`. Each trial's window ends at its other bound, so a short
  trial never borrows data past it. The side of the alignment point is kept
  as for any event and is not cut at the neighbouring trial: a window longer
  than the time at the well reaches into the previous run (aligned at the
  start) or the next one (aligned at the stop).
  Values are sampled by time, not by sample index, so dropped frames do not
  shift later values.
- Continuous results label their rows by `interval_id` (`event_ids`) and
  record `align`. Each cell is averaged over the trials under way at that
  time (`counts`).
- PSTH results have `events_per_bin`, the trials under way for the whole of
  each bin (the bin's mean is over them; NaN where none is), `align`, and
  `event_ids`, the `interval_id` of each retained trial. A bin that a trial
  covers only in part does not count for that trial, so late bins average
  only the longer trials. PSTH tables gain an `events_per_bin` column, and
  every PSTH and continuous table records `align` in `df.attrs`.
- `align="stop"` refuses trials whose `outcome` is `"censored"`: their stop
  is where observation ended, not an arrival. Select
  `trials[trials.outcome != "censored"]`.
- An empty event selection (an `Intervals` without rows or an empty array)
  gives a NaN result with a warning, like an empty `epochs=` selection,
  instead of raising, so a loop over conditions does not stop at an empty
  one.
- `plot_peri_event_response` takes the same `Intervals` for a trial
  histogram, and cuts each raster row like the histogram's bins; plain times
  with a trial result (or the reverse) are refused.

### Trial analysis: review fixes

**Changed**

- `Intervals.from_dataframe` takes the ids from the table's integer index
  when no `id_column` is named, so a mask built from a sorted task log
  (`trials[log.outcome == "correct"]`) selects the right trials. A
  non-integer, repeated or negative index is refused; pass `id_column=` or
  call `reset_index(drop=True)`.
- `Intervals.from_dataframe` and `Intervals.from_arrays` refuse rows out of
  time order (by start, then stop): the container keeps time order, so an
  array or mask in the input's row order selected other rows. Sort first
  (`log.sort_values("start_time")`). `read_intervals`, `read_trials`,
  `from_pynapple` and `events_to_intervals` still sort what they read.
- `epochs=` refuses a (2, 2) array whose rows overlap while its columns are
  two ordered windows (`[starts, stops]` stacked as rows), and refuses
  timedelta, datetime, bool and text values (convert to float seconds). A
  table with `start_time`/`stop_time` columns is read by those names; an
  NWB `TimeIntervals` points to `read_intervals`.
- An explicit `epochs=` is intersected with a pynapple sample's
  `time_support` instead of replacing it, including a `Tsd` passed as
  `values` to `compute_tuning_curve(s)`. Epochs that miss the support get
  the same clock-mismatch diagnostics as with plain arrays.
- `from_pynapple` reads whole-number float `interval_id`s as ids and refuses
  ids that are not whole numbers or repeat, instead of renumbering.
- `Intervals` checks every record's times (finite, start <= stop) and
  refuses records of a dataclass that is not frozen; `with_fields` checks a
  replaced field against the record class's rules (a `Trial` with
  `outcome="reached"` needs an `end_region`).
- `Interval` refuses the field names `Intervals` reserves;
  `sel(interval_id=...)` refuses ids that are not one-dimensional.
- `RegionVisit.visit_id` is removed: `interval_id` is the identity.
  `RegionVisit` requires finite times and non-negative indices; `Trial`
  requires region names, and a reached trial ends at a different region.
- `detect_region_crossings`, `detect_laps` and `detect_goal_directed_runs`
  bridge a NaN position like a deleted row, as visits and trials do. A
  position outside the environment still breaks observation.
- The behavior detectors warn when more than half of the tracked positions
  inside `epochs` fall outside the environment (often mm against cm), and
  `detect_trials`/`detect_region_visits` warn when nothing is observed
  (epochs on another clock, all-NaN positions), as crossings did.
- `Intervals.spike_counts` warns when the spikes' time span misses every
  interval (spikes on another clock); a cell silent in the trials does not
  warn.
- `time_to_goal` refuses trials without an `outcome` field or with outcomes
  other than `"reached"`, `"returned"` and `"censored"`, instead of
  returning all NaN; it and `compute_vte_session` accept any `Intervals` in
  type checking.
- VTE `trials_table()` is indexed by `interval_id` (it was the row
  position), so it joins the trial table correctly; `VTESessionResult` gains
  `interval_ids`.
- `compute_tuning_curve(s)` warn when the samples outside
  `bin_edges`/`value_range` look like another unit or frame: most of them
  outside with values spanning ten times the edges, or at least 95%
  outside. A deliberately narrow range does not warn.
- Rate results refuse negative firing rates, occupancy and spike counts,
  and tuning results refuse `analysis_settings` that contradict a field.
- PSTH results check at construction that NaN marks exactly the bins
  without trials (or, for the SEM, with fewer than two) and that
  `events_per_bin` fits `n_events` and `align`; `ContinuousEventResult`
  aligned on trials needs one unique `interval_id` per trial.
- `peri_event_distance_histogram` says to pass `trials.start` or
  `trials.stop` for an `Intervals`.
- NWB writers name the real cause when a field mixes None with numbers.

**Fixed**

- A spike exactly at the event is counted in the bin starting at 0: PSTH
  bin edges on the `bin_size` grid are exact grid values (with a window
  such as `(-0.3, 0.3)` the zero edge was 5.6e-17).
- fastplotlib figures no longer show numpy division warnings from pygfx's
  axis setup, and playback no longer warns of a slowdown when every frame
  fits exactly in `max_playback_fps`.

### Every rate result records which trials it used

**Changed**

- Spatial, directional, view, object-vector, egocentric and
  boundary-vector rate results record `analysis_settings["epoch_interval_ids"]`
  when `epochs` is an `Intervals` (None otherwise), as tuning curves already
  did. One resolver handles `epochs`, `spike_window` and pynapple time
  supports for every analysis.
- With pynapple `positions`, `headings` or tuning `values`,
  `epoch_interval_ids` lists only the trials that overlap the sample's
  `time_support`; a trial entirely inside a gap of the support is no longer
  listed.
- A result's empty `spike_window` (from an `Intervals` with no windows)
  passed back as `epochs=` or `spike_window=` to another analysis is refused
  like any empty array; pass the `Intervals` instead.
- `peri_event_distance_histogram` says that `epochs` and `spike_window` do
  not overlap, instead of "epochs has no rows".

### Trials keep their record type; pynapple IntervalSet as trials

**Changed**

- `Intervals.with_fields` keeps the record class when it only replaces
  fields the class defines, so re-scored trials stay `Trial` records with
  `success`; a new field still gives `Interval` rows.
- `trials_between_visits`, `time_to_goal`, `path_progress`,
  `distance_to_goal`, `compute_vte_session`, `write_trials` and
  `write_laps` accept a pynapple `IntervalSet` and read it as
  `from_pynapple` does: metadata as fields, `interval_id` as the ids, the
  inclusive end as the half-open stop. Given anything else they say how to
  build an `Intervals`, including `Intervals.from_dataframe(table)` for a
  table.
- `Intervals(record_type=..., fields=...)` refuses repeated field names
  even with no records.

### Faster trial and route analyses

**Changed**

- `path_progress` and `distance_to_goal` group samples by trial once
  instead of scanning every sample per trial, and `distance_to_goal` makes
  one distance query per distinct goal (geodesic, 10^6 samples × 1000
  trials: 0.93 s → 0.48 s).
- `Intervals.sel` looks ids up in a cached index (10^4 lookups at 10^4
  rows: 3.4 s → 0.03 s), and `Intervals.spike_counts` no longer re-sorts
  each train (300 units × 1000 trials: 0.23 s → 0.03 s).
- `compute_tuning_curves` checks for recording-wide population silence with
  a quick binned pre-check before the exact one (0.99 s → 0.58 s at 300
  units × 36k spikes); the warning is unchanged.
- `basis_at_positions` gathers the basis in one step, halving its peak
  memory.

### One row per trial

**Added**

- `Intervals.spike_counts(spike_times)`: spikes of each unit in each
  interval, a table indexed by `interval_id` with one column per unit. Join
  the trial fields with `trials.intervals_table().join(counts)`; divide by
  `trials.durations` for rates.
- A single interval record (`Interval`, `Trial`, `RegionVisit`: one trial
  from `sel(interval_id=...)` or from iterating an `Intervals`) is accepted
  wherever `epochs=` or `spike_window=` is, as its own window.
  One curve per trial is `compute_tuning_curve(..., bin_edges=edges,
  epochs=trials.sel(interval_id=[i]))` for each id, which records the id in
  `analysis_settings["epoch_interval_ids"]`; on shared edges the
  occupancy-weighted mean of these curves is the pooled curve (tested).

### Compute on trials and segments guide

**Added**

- A guide, "Compute on trials and segments": restrict to trials, lay them
  out by time and along the route, tabulate one row per trial, build
  per-sample model inputs with trial-blocked cross-validation groups, and
  the same steps with pynapple (`build_tensor`) and NeMoS, stating what each
  hand-off keeps and drops.

### Spatial bases at the animal's positions

**Added**

- `ops.basis_at_positions(env, basis, positions)` evaluates a spatial basis
  (`spatial_basis`, `geodesic_rbf_basis`, ...) at each sample, shape
  `(n_samples, n_basis)`, with NaN rows outside the environment or where a
  coordinate is missing, so the rows stay aligned with `times` and stack
  with other per-sample features. The basis examples use it.

### Trials from positions or port visits

**Added**

- `detect_trials(env, times, positions, *, regions, max_gap, epochs,
  break_before)`: trials from tracked positions, the runs between
  consecutive visits to the named regions (wells, ports, start boxes). A
  trial is `[departure, arrival)`: from the first sample outside the region
  the animal left to the first sample inside the next one, whichever it is,
  so single-start (T-maze) and multi-start (W-track alternation) tasks are
  the same call. `outcome` is `"reached"`, `"returned"` or `"censored"`; no
  trial spans a tracking gap, an epoch edge or a declared break.
- `trials_between_visits(visits, *, region="region")`: the same trials from
  visits you bring, such as a table of port pokes read with
  `Intervals.from_dataframe` (map port names to region names first).
  Overlapping visits raise and name both `interval_id`s.

**Changed**

- The behavior detectors take `(env, times, positions, *, ...)` and find
  each position's bin themselves: `detect_region_visits`,
  `detect_region_crossings`, `detect_laps`, `detect_goal_directed_runs` and
  `decision_region_entry_time` (before: `(position_bins, times, env)`). For
  `detect_region_visits` and `detect_trials` a NaN position is a missing
  sample, bridged like a deleted row when the samples around it are no more
  than `max_gap` apart (before, every NaN row ended the run and censored the
  trial under way); a position outside the environment still ends
  observation. The other detectors read a NaN position as the unlocated
  sample a `-1` bin was, and their results are unchanged. `detect_region_visits` takes `regions=` (was
  `region_names=`).
- Every detector returns an `Intervals`: `detect_region_visits` gives
  `Intervals[RegionVisit]`, `detect_laps` `Intervals[Lap]`, and
  `segment_by_velocity` and `detect_goal_directed_runs` `Intervals[Interval]`
  (the latter with a `goal_region` field) instead of an `(n, 2)` array, whose
  `.windows` is that array. Their parameters are in `analysis_settings`.
- Records name their bounds `start_time`/`stop_time`: `Lap.end_time` and
  `RegionVisit.end_time` are now `stop_time`, and `RegionVisit.region_name`
  is `region`. `Trial.outcome` no longer has `"timeout"` (no detector makes
  it); a task's timeout is a label you add with `with_fields`.
- `detect_region_visits` and `detect_trials` refuse point regions: a one-bin
  well misses an animal that stops beside it. Give the well its size with
  `Regions.add(name, point=..., radius=...)`.
- `write_laps` takes an `Intervals` only; it stores the `interval_ids` in an
  `interval_id` column and every field
  as a column (its `start_times`/`stop_times`/`directions` arrays are
  removed). `to_pynapple` takes an `Intervals` for interval records and
  refuses a list of them; lists of region crossings are unchanged.

**Removed**

- `segment_trials` and `detect_runs_between_regions`: use `detect_trials`
  (there is no `min_duration` or `max_duration`; select by
  `trials.durations` or label a timeout yourself).
- `region_transitions` and `RegionTransition`: entry-to-entry intervals
  mixed time at the first region into travel time; the trials between visits
  replace them.
- The `Run` record, `runs_to_direction_labels` and
  `running_direction_labels`. For inbound/outbound labels, use the reached
  trials' regions:
  `trials[trials.outcome == "reached"].sample_values(times, ("start_region", "end_region"))`.

### Events and readers return Intervals

**Changed**

- Reading NWB interval tables and pynapple `IntervalSet` metadata: list
  cells (NWB `tags`) become tuples and `""` becomes None; columns that cannot
  be fields (references to other tables, nested arrays, names `Intervals`
  uses such as `start`) are left out with a warning naming them.
- `events_to_intervals` returns an `Intervals` instead of a DataFrame: the
  other columns of the start events (including `match_by`) become fields,
  `durations` replaces the `duration` column, and an `interval_id` column
  gives the ids, so `intervals_to_events` and back keeps them.
- `intervals_to_events` and `filter_by_intervals` take an `Intervals` or a
  pynapple `IntervalSet` (its metadata as fields). A DataFrame raises
  `TypeError` naming `Intervals.from_dataframe`, which states the columns
  and which column holds the ids. `intervals_to_events` adds the
  `interval_id` of each event's interval and copies fields with
  `preserve_fields=`.
- `read_intervals(nwbfile, interval_name=...)` returns an `Intervals` for
  any NWB TimeIntervals table: an `interval_id` column (as `write_trials` and
  `write_laps` store) or else the table `id` gives the `interval_ids`, the
  other columns become fields, `""` reads as `None` and NWB `tags` as a
  tuple. Select rows by field, for example
  `epochs[epochs.tags.map(lambda tags: "run" in tags)]`. `read_trials` is
  `read_intervals(nwbfile, interval_name="trials")`.
- `from_pynapple(IntervalSet)` returns an `Intervals` instead of an
  `(n, 2)` array: metadata columns become fields (text `""` as `None`) and
  an `interval_id` column gives the ids, so
  `from_pynapple(to_pynapple(trials))` keeps ids and fields.
- The per-event replay functions (`null_events`, `decode_intervals`,
  `relative_rank_template`, `dataset_values` with intervals,
  `template_match_dataset_test`, `mean_pairwise_bias`) take an `Intervals`
  of events, read row by row in time order, so `source_events` and other
  per-event results index its rows (`events.interval_ids[...]` gives the
  ids). A zero-duration event is refused, naming its id, not dropped. A
  pynapple `IntervalSet` is read with its inclusive `end` (the stop is the
  next float above it), so a spike at `end` belongs to the event, as in
  pynapple.

**Removed**

- The `start_column` and `stop_column` arguments of `intervals_to_events`
  and `filter_by_intervals`, and `preserve_columns` of
  `intervals_to_events` (now `preserve_fields`). Build the intervals with
  `Intervals.from_dataframe(table, start_column=..., stop_column=...)`.

### Labels as Intervals

**Changed**

- `labels_to_epochs` returns an `Intervals[Interval]`, one row per epoch
  with a `label` field, instead of a mapping from label to windows. The
  epochs are the same. Select a condition with
  `conditions[conditions.label == "outbound"]` and pass it as `epochs=`;
  its total time is `.durations.sum()`. `analysis_settings` records the
  labels with epochs, the `unsupported_labels` (labels with no kept
  interval), `max_gap`, `epochs`, `missing_label` and `n_declared_breaks`.
  `to_pynapple` exports it with `interval_id` and `label` columns. The
  empty string is refused as a label, because NWB reads it back as missing;
  pass `missing_label=""` if it means "no label".
- Per-sample lap labels refuse overlapping laps instead of giving a sample
  in two laps the later lap's direction (last writer wins): `sample_values`
  raises, naming both `interval_id`s. Select non-overlapping laps first.
  `detect_laps` never returns overlapping laps; this affects hand-built or
  merged laps. (Laps with direction `"unknown"` are left out before
  labelling, so one overlapping a known lap does not raise; its samples take
  the known lap's direction.)
- Selecting a condition by a label no recording has
  (`conditions[conditions.label == "outbond"]`) gives an empty selection, not
  the `KeyError` listing the labels that `LabelEpochsResult` raised; loop over
  `conditions.analysis_settings["labels"]` to use the labels found.

**Removed**

- `LabelEpochsResult`, with its `epochs_table()`, `durations` and
  `summary()`: use `intervals_table()` and the `Intervals` columns. The
  per-interval provenance (`interval_labels`, `interval_supported`,
  `epoch_intervals`) is gone.
- `laps_to_direction_labels(laps, times)`: use
  `laps[laps.direction != "unknown"].sample_values(times, "direction")`.
- `goal_pair_direction_labels(times, trials)`: use
  `trials[trials.outcome == "reached"].sample_values(times, ("start_region", "end_region"))`.
  Each label is a `(start_region, end_region)` tuple instead of a
  `"start→end"` string; `compute_directional_place_fields` and
  `labels_to_epochs` take tuple labels as they are.

### Trial fields, labels and wells with a size

**Changed**

- A field of an `Intervals` (`trials.outcome`) is now a `pandas.Series`
  indexed by `interval_id` instead of an array, so it stays one value per
  trial wherever it is passed. Selecting with a Boolean Series
  (`trials[trials.outcome == "correct"]`) matches rows by id; a plain
  Boolean array still selects by position. The Series is a copy: editing it
  never changes the trials. Indexing a field with a number now looks up a
  trial id (`left.outcome[4]` is trial 4); use `.iloc[k]` for the k-th row.
- `path_progress` and `distance_to_goal` refuse well numbers as per-trial
  targets in 2-D and 3-D environments: a field of numbers, or integers with
  one per trial (read as one coordinate, they gave wrong progress without an
  error). The message says to map numbers to region names. In 1-D a number is
  still a position.

**Added**

- `Intervals.with_fields(**columns)`: the same intervals with your labels
  (instructed goal, correct/error) added or replaced, ids and times kept.
- `Regions.add(name, point=..., radius=...)` stores a disc around the point,
  so a reward well has the size of the place where the animal stops.

### Tuning curves over a behavioral variable

**Added**

- `compute_tuning_curve(spike_times, times, values, *, ...)` and
  `compute_tuning_curves(...)` (in `neurospatial.encoding`): firing rate
  against one variable sampled with the trajectory, such as `path_progress`,
  `distance_to_goal`, running speed or time in a trial. Each bin's spike count
  is divided by the time spent in it, pooled over the analyzed intervals.
  Give exactly one of `bin_size` and `bin_edges`; `value_range` is an
  exclusion boundary that `bin_size` must tile exactly; edges derived from the
  data lie on multiples of `bin_size`, so sessions share them. The last bin is
  closed, as in `numpy.histogram`, so progress of exactly 1 is counted. A NaN
  value (progress between trials) excludes its sampling interval instead of
  being filled from the previous sample. `epochs=` takes a selection of trials
  (an `Intervals`, whose `interval_ids` are recorded); with `bin_edges` or
  `value_range`, an empty selection gives NaN rates, zero occupancy and a
  warning; `speed=` with `min_speed=`
  excludes slow intervals from spikes and occupancy alike; `bandwidth=`
  smooths counts and occupancy separately. A pynapple `Tsd` of values gives
  its time support as `epochs`.
- `TuningCurveResult` / `TuningCurvesResult`, with `firing_rate(s)`,
  `occupancy`, `spike_counts`, `bin_edges`, `variable` and `units`;
  `to_dataframe()` has a `bin_center` column, `peak_location()` is in the
  variable's units and `plot()` labels the axis with the variable's name.
- Workflow 9 in the workflows guide, "Firing Along the Route to a Goal", in
  four steps: the environment (wells with a size), the trials (one
  `detect_trials` call for an alternation task, labelled with the task's
  rule), progress to each trial's instructed goal, and tuning curves with
  shared edges per condition, including an empty condition and running time
  only; then what the curves can and cannot show.

**Changed**

- Workflow 9 and the `compute_tuning_curve(s)` Notes now say only what
  simulations measured: correct trials alone cannot separate goal from
  choice coding (error trials can, given enough of them); a matching peak in
  slower and faster trials does not show speed independence; the odd/even
  correlation can be inflated by firing at stops or with speed, with a
  circular-shift reference for chance.
- The error for `min_speed=` without `speed=` names `compute_speed` as a way
  to get a speed array.

### Progress and distance to the goal

**Changed**

- `path_progress(env, times, positions, intervals=None, *, start, goal,
  point_radius=None)` replaces `path_progress(position_bins, env, *,
  start_bins, goal_bins, metric)`. Progress is now the harmonic (committor)
  coordinate: 0 on the start, 1 on the goal, and in between the probability
  that a random walk on the environment's conductances reaches the goal
  first. It works in 1-D, 2-D and 3-D, has no false peaks or dips, is exactly
  the route fraction along a tree-shaped linearized track, and is flat in
  dead ends there. The old ratio `d_start / (d_start + d_goal)` rose down a
  wrong arm whenever the goal was farther from the junction than the start.
  `start=` and `goal=` take region names, points or per-interval values (for
  example `goal=trials.end_region`, with `None` for an unknown goal); in 2-D
  and 3-D, point starts and goals need `point_radius=`, the size of the site.

**Added**

- `distance_to_goal(env, times, positions, intervals=None, *, goal,
  metric="geodesic")`: the distance from each position to the nearest goal
  bin, with the same path engine as every other geodesic behavior measure,
  per trial with `intervals=`.

**Removed**

- `distance_to_region` (use `distance_to_goal`) and `trials_to_region_arrays`
  (pass the trials as `intervals=` with `start=` and `goal=`).

### Trials as one table: `Intervals`

Detected trials, a task log and an NWB trials table are now one object,
`neurospatial.Intervals`, with stable ids and named fields. Select a
condition by field, pass it as `epochs=` anywhere, and get each sample's
trial in one call.

**Added**

- `Intervals` and `Interval` (top level). An `Intervals` holds one row per
  half-open `[start, stop)` window, sorted by time, with an `interval_id`
  that stays with the row through selection, pickling, NWB and pynapple, and
  a fixed field schema that empty selections keep. `[]` selects by
  position and `sel(interval_id=...)` by id; a field reads as a
  `pandas.Series` indexed by `interval_id` (`trials.outcome`). `sample_interval_ids`, `sample_values` and
  `sample_slices` assign samples to rows (overlapping rows are refused where
  a sample would get two rows; outside every row values are `NaN` or `None`,
  never 0 or `""`). `intervals_table()` gives a DataFrame, and
  `Intervals.from_arrays` / `Intervals.from_dataframe` build one from your
  own arrays or task log. A row without duration stays in the table but holds
  no time. `interval_id` cannot be a field name: it names the ids.
- Every `epochs=` and `spike_window=` argument accepts an `Intervals` (any
  object with a `windows` attribute). One with no windows, such as a
  condition with no trials, is an empty selection: rate maps are NaN and
  occupancy zero, with a warning that says the selection is empty, and
  `peri_event_histogram`, `population_peri_event_histogram` and
  `peri_event_distance_histogram` return NaN results with `n_events == 0`
  and a warning instead of raising; `align_continuous_to_events` marks every
  event `"outside_epochs"` and returns NaN summaries with `n_events == 0`. Windows with duration that keep no
  event still raise (usually another clock), and a plain array without rows
  is still refused. `spike_words` reads `epochs=` the same way, and
  `bin_spikes_in_time` says the selection is empty instead of reporting a
  zero window span.

**Changed**

- `Trial.end_time` is now `Trial.stop_time`: the trial is the half-open
  window `[start_time, stop_time)`.
- `time_to_goal` and `compute_vte_session` take an `Intervals` and read
  fields, so trials read back from NWB or a task log work too.
  `time_to_goal` now treats trials as half-open (the arrival sample is NaN,
  not 0), needs strictly increasing `times` and refuses overlapping trials
  instead of letting the later one win.
  `compute_vte_session` results follow the row order of the trials (sorted
  by time). Every trial consumer now reads a trial as `[start, stop)`:
  `compute_vte_session` no longer includes the stop (arrival) sample, and a
  VTE trial without duration has status `"no_samples"` without a clock
  warning.
- `write_trials(nwbfile, trials)` takes an `Intervals`: `interval_ids` are
  stored in an `interval_id` column (the table `id` stays the row number, so
  pynapple's `load_file` reads a selection of trials too) and every field a
  column, with `None` stored as `""`. A field named `id` is refused, since
  NWB reserves it for the row ids.
  `read_trials` returns an `Intervals` with those ids and fields, reading
  `""` back as `None`, so a trial that reached no end region stays missing.
- `to_pynapple(intervals)` exports an `Intervals` with `interval_id` and the
  fields as metadata.

**Removed**

- The parallel-array keywords of `write_trials` (`start_times`,
  `stop_times`, `start_regions`, `end_regions`, `outcomes`): build an
  `Intervals` with `Intervals.from_arrays` or `Intervals.from_dataframe`.
- `to_pynapple` of a list of `Trial` records: pass the `Intervals`.

### Your own speed and headings

**Added**

- `speed=` and `headings=` on the behavior functions that compute motion
  from positions: `heading_direction_labels`, `instantaneous_goal_alignment`,
  `goal_bias`, `compute_goal_directed_metrics`, `pre_decision_heading_stats`,
  `compute_pre_decision_metrics`, `compute_decision_analysis`,
  `head_sweep_from_positions`, `compute_vte_trial` and `compute_vte_session`;
  `speed=` on `segment_by_velocity` and `pre_decision_speed_stats`. Compute
  speed once (for example `compute_speed(times, positions, smooth_window=0)`
  for positions you already smoothed, or speed from another estimator) and
  pass it to every gate, as rate maps and decoding already allow, so
  "running" means the same samples in every analysis. `headings=` replaces
  the direction of movement, for example with head direction from a sensor;
  samples slower than `min_speed` still have none. Arrays you pass keep the
  time support: samples excluded by `max_gap`, `epochs` or `break_before`
  stay excluded, and pre-decision and VTE windows read them at the window's
  samples. Results without them are unchanged.

### One estimator for position and velocity

**Changed**

- Velocity, speed and direction of motion (`compute_speed`,
  `heading_from_velocity`, `segment_by_velocity` and every built-in
  `min_speed` gate, goal alignment, heading label, pre-decision statistic and
  head sweep) are now the slope of the Gaussian-weighted local line fit whose
  value is the smoothed position of `smooth_positions`, instead of a Gaussian
  mean of frame-to-frame velocities. `smooth_window` keeps its meaning and
  its 0.1 s default. In the middle of a run results change by less than
  3e-6 rad in heading; at the ends of a run, where the old mean was
  dominated by one noisy one-sided difference, the speed error with 0.5 cm
  of jitter drops from 3-6 cm/s to about 1 cm/s and the heading error from
  13 to 10 degrees RMS. On a clean curve the end heading lags slightly more
  (about 1.1 instead of 0.8 smoothing widths). A truly stopped animal now
  reads exactly 0 cm/s instead of picking up movement from either side.

### Warnings only for a result that is probably wrong

A warning now means a result is probably wrong or misleading and you can do
something about it. Facts about a result live on the result, documented
consequences of an input live in the docstring, and invalid input raises.
About 40 warnings moved out of the warning stream. Data that is dropped or
excluded still warns: NaN pairs in circular statistics, zero-duration
records in `to_pynapple`, constant neurons in reactivation measures, a
dimension left out of `decoding_correlation`, rows skipped by a capped
video export, and units outside the standard registry.

**Changed**

- Units with fewer spikes than their rate map has independent bins no
  longer warn. Their information bias is NaN, as before, and
  `label_cell_types()` and `summary_table()` now mark them "undetermined"
  rather than failing the information screen. The boolean predicates
  (`is_place_cell(criterion="threshold")` and its relatives) still return
  False for them, as their docstrings now say.
- Facts recorded on the result instead of a warning: an MRF-GAM penalty at
  its search bound (`reml_at_boundary`), shuffle draws with no finite score
  (`ShuffleTestResult.n_shuffles_used`), egocentric directions never
  sampled (`summary_table().attrs["unsampled_direction_arcs"]`), constant
  neurons left out of assembly detection
  (`AssemblyDetectionResult.excluded_unit_ids`, new), VTE trials that never
  reach the decision region (the session's `status`), and region overlaps
  (the returned `issues`; `validate_region_overlap(warn_overlap=)` is
  removed).
- Documented instead of warned: a single-event PSTH's NaN SEM, dense
  kernels on very many bins, empty NWB writes, colormap ranges estimated
  from sampled frames, an empty path between disconnected bins, and others
  listed in each function's docstring.
- The VTE "No variation across trials" warning needs at least two trials
  with metrics.

**Fixed** (errors that used to be warnings)

- `map_probabilities` refuses an environment with no bins instead of
  returning zeros (missing is not zero).
- `infer_active_bins` with no finite position, `fit_mrf_gam` with zero total
  occupancy, `field_shape_metrics` on a non-2-D environment and
  `plot_1d` on an environment that is not a track raise `ValueError`.
- `Environment.maze` raises when both `kind` and `track_graph` are given;
  `kind` is optional with `track_graph` and required with
  `node_positions`.
- `VideoOverlay(interp="linear")` raises `NotImplementedError` instead of
  drawing nearest frames; an unknown fastplotlib marker and an invalid
  initial track-graph edge raise `ValueError`.
- An argument of the wrong type raises `TypeError` (a wrong value still
  raises `ValueError`). Changed from `ValueError`: non-string template
  names in `decode_jointly`, wall names in `Arena`, composition keys,
  `Environment.combine` components that are not a mapping, `null_options`
  that is not a mapping, non-Axes `axes` in `plot_peri_event_response`,
  `BodypartData` masks that are not a dict, `ReactivationWindows(allow_shorter=)`,
  `AnnotationProject(video_path=)`, and record fields such as
  `AnnotationShape.metadata`.
- `ReplayMethod` refuses `null_options` for a null it does not run, or that
  is not a mapping of options, when it is created, as `replay_significance`
  would refuse them; such a method used to fail only when it first ran.
- Closing an annotation window shows every warning about the result,
  whatever your warning filters. With warnings turned into errors, a warning
  used to be treated as an unsavable draft, and with warnings ignored it was
  never shown.

**Development**

- Argument checks go through validators that return the checked value with
  its type (`validate_choice`, `validate_integer_at_least`,
  `validate_bool`, `validate_instance`, `validate_mapping`,
  `validate_callable`, plus `is_integer` and `is_real_number`), so a type
  checker accepts the runtime check; 89 of 92 `type: ignore` comments are
  gone, and the messages of those checks follow one form. The three left
  re-read state that can change while a generator is suspended or a read
  is awaited, or mark a dataclass field that accepts a wider input than it
  stores.
  A dead check (`shuffle_place_fields_circular_2d` testing a `grid_shape`
  that is never None) is gone.

### Dependencies, packaging and development tools

**Changed**

- Dependency floors follow Scientific Python SPEC 0 for the core scientific
  stack, keeping Python 3.10: `numpy>=2.2`, `scipy>=1.15.3`,
  `matplotlib>=3.10`, `pandas>=2.3`, `scikit-image>=0.25`,
  `scikit-learn>=1.6`, `networkx>=3.4`, `joblib>=1.2` and
  `typing_extensions>=4.4`. The old floors were never tested: about 800
  tests failed at them. A CI job now installs the lowest allowed version of
  each dependency and runs the suite. SciPy 1.15.0 to 1.15.2 take time
  quadratic in the number of variables after every `linprog` solve
  (scipy#22655), which the geodesic `compute_field_emd` uses.
- New core dependency `pot>=0.9.7` (Python Optimal Transport; MIT; needs
  only NumPy and SciPy). `compute_field_emd(metric="euclidean")` solves its
  transport problem by POT's network simplex instead of a dense linear
  program: 0.46 s instead of 163 s at 2,500 bins (0.6 GB instead of 7.7 GB
  peak), with the same values to the old solver's tolerance (2.5e-7
  relative). A solve that stops before the optimum raises instead of
  returning a suboptimal cost.
- `alphashape` is no longer a dependency (last release April 2021).
  `boundary_from_positions(method="alpha_shape")` builds the same alpha
  shape from SciPy's Delaunay triangulation and shapely: on 240 random,
  ring and two-cluster point sets the boundaries match the package's
  exactly, 15 times faster. `alpha` keeps its meaning, and the convex-hull
  fallback for a missing alphashape is gone.
- The version comes from the git tag. Pushing a `v*` tag runs the full test
  suite, builds and checks the sdist and wheel, installs and smoke-tests
  each, publishes to PyPI with trusted publishing and build attestations,
  and creates the GitHub release from that version's section of this file.
- The sdist ships source, tests and documentation only; it was 11.9 MB with
  agent, CI and coverage files, because the build settings were spelled
  `tool.hatchling` and so ignored.
- Development tools are dependency groups: `uv sync` installs them;
  `pip install -e . --group dev` with pip 25.1 or later. The `docs` and
  `notebooks` groups replace the extras of the same names
  (`uv sync --group docs`).
- Python 3.14 is tested and listed.

**Fixed**

- `Environment.from_file` closes a corrupt `.npz` archive instead of
  leaving it open.
- `circular_linear_correlation` and `circular_circular_correlation` refuse
  infinite values with an error saying to mark missing values as NaN; an
  infinity used to reach the computation and give a meaningless result.
  `circular_linear_correlation` also gives the same answer for very large
  linear values (near the float maximum) as for small ones, instead of
  overflowing its sums of squares.
- Summaries, PSTH baselines, decoding error and `plot_field` color limits
  no longer emit NumPy's "All-NaN slice" or "Mean of empty slice" warning
  when every value is missing; the result is NaN as before. Geodesic path
  lengths on an environment without connections no longer warn about an
  invalid division.

**Development**

- Tests turn every warning into an error unless the test expects it, name
  the message each `pytest.raises` and `pytest.warns` expects, and use one
  condition per assert. `pytest.ini` is merged into `pyproject.toml`; its
  settings used to hide the ones there.
- mypy runs in strict mode; ruff adds the rules the Scientific Python
  development guide recommends; pre-commit adds codespell, zizmor,
  validate-pyproject and workflow schema checks.
- GitHub Actions are pinned to commit SHAs and updated monthly by
  Dependabot, run with read-only permissions by default, and are checked by
  zizmor.

### Linear track positions name one place

**Fixed**

- On a branching track, an edge that does not start where the previous edge
  in `edge_order` ends (an arm starting at a junction after the previous arm
  ended at its well) no longer shares its first linear position with that
  well. With `edge_spacing=0.0` both places had the same linear position, so
  `linear_to_nd` returned the junction for the well. This moved built-in maze
  regions onto the wrong part of the track (the repeated Y maze's
  `food_box` sat next to the entrance; 92 rat HexMaze node regions moved, some
  by more than 3 m), and could misplace simulated replay positions and the bin
  edges drawn by `plot()` and `plot_1d()` at those boundaries. Bins were not
  affected.

**Changed**

- `Environment.from_graph`, `linear_track`, `maze` and the graph layout take
  `edge_spacing=None` by default: no gap where an edge starts at the node
  where the previous edge ends, and a 15-unit gap where it does not, the gap
  the track annotation tool already inserted. A fixed length keeps every place
  at the same linear position at every bin size. Linear positions on branching
  tracks built with the old default shift by 15 for each such boundary before
  them; a polyline track is unchanged.
- A zero gap between an edge and a next edge that does not start where it ends
  raises `ValueError`, from the factories and when a saved track is loaded;
  omit `edge_spacing` or give that boundary a positive gap.
- The built-in mazes use the automatic gaps.
- `simulate_session(coverage="uniform")` spaces place-field centers by
  distance along a track, so gaps between track segments no longer leave
  uneven spacing around them.

### Smoothing tracked positions

**Added**

- `smooth_positions(times, positions, *, smooth_window=0.1)` in
  `neurospatial.behavior`: smooths tracked positions in time with a
  Gaussian-weighted local linear fit within each run of continuous
  observation, never across a tracking loss (`max_gap`), a declared break or
  an epoch edge. Neurospatial uses positions as given; smooth raw tracking
  once with this function and pass the result to every analysis. Summing
  raw frame-to-frame steps counts jitter as running: with 0.5 cm of jitter,
  a 5 s stop on a 100 cm path reads as 274 cm at 30 Hz and 968 cm at 120 Hz,
  and about 100 cm after `smooth_positions`. Motion at constant velocity is
  unchanged; a 10 cm out-and-back over 0.4 s keeps about 60% of its length.
  Its documentation lists the one smoothing the package applies itself:
  speed, velocity and direction of motion, smoothed over 0.1 s wherever they
  are computed.

### Firing by distance from an event

**Added**

- `peri_event_distance_histogram(spike_times, event_times, times, positions,
  window, *, bin_size)` and `PeriEventDistanceResult`: firing rate (Hz) by
  path length travelled from each event, negative before it. Each distance
  bin's spikes are divided by the time spent there, pooled over events, so a
  slow and a fast pass give the same rate and a pause adds time at one
  distance. Positions are used as given: smooth raw tracking with
  `smooth_positions` first, since summing raw frame-to-frame steps turns
  0.5 cm of jitter during a 5 s stop into 130 cm (30 Hz) to 520 cm
  (120 Hz). `min_speed` keeps stops at one distance. Distance stops at tracking gaps and breaks; time outside
  `spike_window` is not counted; a bin no pass reached is NaN. The result has
  `to_dataframe`, `summary_table` (peak rate, peak distance, baseline rate
  before the event), `summary` and `plot`.

### Comparing routes along the environment

**Changed**

- `trajectory_similarity(method="hausdorff" | "dtw")` measures distances
  along the environment by default: the shortest path through its
  connectivity graph, around walls and along a maze's arms, scaled by the
  environment's geodesic diameter (computed once per environment). Runs up
  two neighboring arms of a U maze were similar in a straight line; along
  the maze they are far apart. `metric="euclidean"` keeps the straight-line
  score. Routes in parts of the environment that do not connect score 0.
  `metric` is refused with `method="jaccard"` or `"correlation"`, which
  compare bins.

### Earth mover's distance at real resolution

**Fixed**

- `compute_field_emd(..., metric="geodesic")` solves a minimum-cost flow along
  the environment's graph instead of a transport plan over every pair of
  bins. The result is the same (it is exact for shortest-path distances),
  and it scales: 0.5 s at 3,600 bins (a 1.5 m box at 2.5 cm), where the
  pairwise solve took 14 s and then failed, returning NaN for a valid pair
  of maps, and 3 s at 10,000 bins.
- `compute_field_emd(..., metric="euclidean")` (the default) no longer
  returns NaN on ordinary maps: its pairwise plan fixes every row and column
  sum, one of those constraints is implied by the rest, and with the two
  totals equal only to roundoff the solver called the problem infeasible
  (seen from 625 bins, a 1.5 m box at 6 cm). It still solves the pairwise
  plan, which grows with the square of the bin count (30 s at 1,444 bins);
  use `metric="geodesic"` for finely binned maps.

**Changed**

- `compute_field_emd` defaults to `metric="geodesic"`, as other distances in
  the package do: mass moves around walls, and the solve is fast at any
  resolution. On an open arena the result exceeds the straight-line value by
  at most the grid's path excess (about 8% with 8-connected neighbors); in a
  maze it measures distance for the animal. Pass `metric="euclidean"` for the
  straight-line distance.

### Shared helpers: one rule each, faster

**Changed**

- Repeated timestamps are refused everywhere: `env.occupancy`,
  `bin_sequence`/`transitions`, encoding, decoding, visibility, simulation
  and region visits now require strictly increasing times, as behavior
  functions already did. The error shows how to drop duplicate rows
  (`np.unique(times, return_index=True)`).
- Infinite positions, headings and signals are refused everywhere
  (`Environment.from_samples`, `open_field`, `environment_from_position`,
  `env.occupancy`, encoding, decoding, visibility, simulation); NaN still
  marks a missing sample. `from_samples` no longer turns inf into NaN.
- Samples outside the environment are excluded in behavior as in
  `env.occupancy`: `detect_region_visits`, `detect_trials`,
  `detect_goal_directed_runs`, `detect_region_crossings` and `detect_laps`
  no longer bridge a position outside the environment, and
  `compute_home_range` no longer bridges a sample at bin -1; a run it
  interrupts is reported as censored, and an interval touching it is not
  observed. `compute_home_range`'s time-weighted dwell is now exactly
  `env.occupancy`'s start-allocated occupancy (a run's last sample no longer
  gets the run's median interval). A NaN position is a missing sample,
  bridged like a deleted row.
- Spike times may be in any order and of any sign everywhere; each train is
  sorted once when read. Spatial rate functions and `add_modulation` no
  longer refuse unsorted or negative spike times. A 2-D padded spike matrix
  with a decreasing row is still refused (zero padding).
- `env.occupancy(speed=...)` without `min_speed` raises, as the rate maps
  do; every speed/`min_speed` pairing error shares one message.
- Environment query methods no longer translate calls written for earlier
  signatures; a value passed by position lists the keyword-only options.
- `Landmarks.near(tolerance=None)` and `tolerance=True` raise `ValueError`.
- Errors for an invalid choice (`angle_unit`, `op`, `method`, `cell_type`,
  `trajectory_method`, `coverage`, `closed`) name the call and list the
  options in a stable order.
- Shuffle significance tests name a unit with a non-finite spike by its
  label.

**Fixed**

- Warnings for occupancy and spatial, directional, view, egocentric and
  boundary-vector rates emptied by gaps across missing samples name those
  gaps instead of blaming coordinates; the warning now reads the same gates
  that built the mask.

**Performance**

- Video overlays read frames through one open capture: about 30x faster in
  order, and prefetching no longer decodes frames twice. Frames are
  unchanged.
- Indexing a unit of a population result copies its analysis settings once
  instead of four times (about 3x faster with long epoch lists).
- Observation support, interval masks, time validation, spike counting per
  time bin (about 2x) and warning attribution do less work; outputs are
  bit-identical.

### I/O: simpler, faster readers and writers

**Changed**

- Faster NWB and file I/O (40,000-bin environment, 20 bodyparts × 1e6
  samples):
  - `read_spatial_rates(env=...)` checks the environment by its stored
    fingerprint first: 2.3 s → 11 ms.
  - Encoding an environment reuses its cached cell faces: each save after the
    first takes about 1 ms instead of 0.7 s (`write_environment`,
    `write_spatial_rates`, `to_file`, `to_dict`).
  - `write_spatial_rates` builds the environment table only when the record is
    not reused.
  - `read_pose` checks a shared clock once: eager 95 → 45 ms, lazy 52 → 0.9 ms.
  - The length of a lazy spike train no longer reads the train.
  - `write_region_crossings` checks string arrays without Python loops (1e6
    crossings: 332 → 20 ms), and `to_pynapple` groups crossings by integer code.
- One overwrite rule for every NWB writer: an existing object raises
  "The <object> already exists. Pass overwrite=True to replace it."
- NWB environment records store the same `Environment-v4` version as saved
  files (they stored `4.0`, and those records are now refused with
  recreation instructions); environment and spatial-rates records are both
  identified by their `format` marker.
- `Environment.to_dict()` returns JSON-ready lists where it returned tuples
  (region coordinates, `dimension_ranges`).
- A missing NWB object (environment, spatial rates, units table, position,
  events) raises a `KeyError` whose message prints as written. A missing units
  table was a `ValueError`.
- A missing optional dependency (pynwb, ndx-pose, ndx-events, pynapple,
  xarray) is reported the same way, and a broken install of one of them is no
  longer reported as "not installed".
- `write_trials` refuses a region that is not a string instead of storing its
  text (for example `"None"`).
- Error messages from the events writers and pynapple conversions use the
  standard "Why:/Fix:" layout; non-finite values print as `nan`, not
  `np.float64(nan)`.

### Correctness fixes

**Fixed**

- An environment with a wall covering part of a shared cell face can be saved
  and loaded, subset, rebuilt with `from_bins`, transformed and combined.
  Before, all of these raised `grid faces.A does not match shared cell-face
  measures`. The binning now keeps the whole shared face and records the
  share no wall covers in `binning.connections.open_fraction`;
  `binning.build_faces()` multiplies the two, as smoothing and the other
  finite-volume operations always did. Saved environments store
  `open_fraction`, so files written by earlier versions must be rebuilt
  from their source geometry.
- `spatial_information_bias()` of an unpenalized GLM (`penalty=0`) whose
  basis has more modes than the animal visited bins no longer raises
  `LinAlgError` or returns a value set by roundoff. The modes no visited bin
  sees do not change the rate at a visited bin, so the bias counts only the
  visited modes: `(visited bins - 1)` instead of `rank - 1`, and 0 when the
  animal stayed in one bin.
- `compute_goal_directed_metrics(...).mean_approach_rate` averages over
  observed time, as its documentation says, instead of over samples: it is
  the change of goal distance over the usable intervals divided by their
  duration. A quick 10 cm step toward the goal followed by a slow step back
  now averages to 0 cm/s instead of -495 cm/s, and the value no longer
  depends on the sampling rate.
- `object_vector_score` is NaN for a map with one direction bin (for
  example `direction_bin_size=2 * np.pi`). One bin spanning the circle has a
  mean resultant length of 1 whatever the cell does, so the score reported
  full direction selectivity.
- `normalize_field` and decoding priors accept a field smoothed with
  `env.smooth` from non-negative values. Smoothing keeps heat-kernel modes
  down to a weight of 1e-6, so it can ring slightly below zero (about -7e-9
  for an impulse on a 100-bin track at bandwidth 8), and both used to refuse
  the field as negative. Negative entries no larger than 1e-5 of the field's
  largest value now count as 0; larger negative values are still refused.
  `env.smooth` itself is unchanged and stays exactly linear for signed
  fields.
- `decoding_error` (geodesic, the default) no longer measures a position in
  the gap between arms of a maze from the nearest arm. Any position inside
  the environment's bounding box was snapped to its nearest bin, so a
  posterior mean between two arm tips (half the mass on each) was reported
  as a 4 cm error on a U maze, from whichever arm was closer. Such positions
  are now NaN with a warning, like positions outside the environment;
  tracking jitter within about one bin spacing of the environment is still
  measured from its nearest bin. Use `map_position` for a decoded position
  that is always a bin.
- `median_decoding_error` counts a decoded position outside the environment
  as worse than any measured error, instead of leaving it out like a missing
  sample: leaving out failed decodes reported the remaining, better ones as
  the median. Time bins with a missing or out-of-environment actual position
  are still left out, and the warning gives both counts.
- `compute_shuffle_zscore` warns when it leaves undefined (NaN) null scores
  out, giving how many, as `compute_shuffle_pvalue` does; it used to drop
  them silently. `ShuffleTestResult.z_score` does not warn again.
- `plot_phase_precession` breaks the fitted line where it wraps instead of
  drawing a segment across the whole phase axis, draws it over the fit's own
  position range (one NaN position used to remove it), and takes
  `angle_unit="deg"` like `compute_phase_precession`; phases that look like
  degrees with the default `angle_unit="rad"` warn.
- `DirectionalRateResult` and `DirectionalRatesResult` built by hand refuse
  bins that do not tile the circle (consecutive centers `bin_size` apart and
  `n_bins * bin_size == 2 * pi`). Uneven bins or bins covering part of a
  turn were accepted, and the preferred direction, tuning width and tuning
  test were computed as if they covered the circle.
- `region_reward_field(decay="gaussian")` never exceeds `reward_value`. It
  was scaled to its maximum inside the region, and smoothing a ring makes its
  hole the brightest place, so the field reached 1.14 there for
  `reward_value=1`. It is now scaled to its maximum over the arena; convex
  regions are unchanged.
- `resample_field(method="diffuse")` no longer loses fields narrower than the
  destination bins. It read the field at the destination centers before
  smoothing, so coarsening 1 cm bins to 8 cm kept all of a narrow field at
  one position and none of it 3 cm away. It now smooths on the source and on
  the destination, by `bandwidth / sqrt(2)` each (`bandwidth` in all), and
  divides the smoothed values by the smoothed weight of observed bins once;
  the field's integral is kept wherever it lies. Resampling onto the same
  environment equals `env.smooth(field, bandwidth=bandwidth, mode="average")`.
  Use a `bandwidth` of at least the larger bin spacing. Infinite field values
  are refused, as with `method="nearest"`.
- The directional tuning test's heading correlation time no longer builds a
  time grid over breaks between recordings. Its grid spanned the whole
  elapsed time at the sampling step, so two sessions ten years apart in one
  call needed about 10^10 grid points; it now covers the analyzed time,
  cutting each break to a length that changes no lag the estimate reads,
  and gives the same value.
- `plot_circular_basis_tuning` accepts the 3x3 covariance of
  `[intercept, beta_sin, beta_cos]` (`model.cov_params()[:3, :3]`) and then
  draws the full pointwise interval of the rate. A 2x2 `[sin, cos]`
  covariance still draws the narrower band of the tuning's shape alone.
- `compute_home_range(position_bins, env, ...)` takes the environment and
  ranks bins by time per unit area (`env.bin_sizes`), the utilization
  density whose isopleth is the home range. Ranked by occupancy, a large bin
  used thinly entered before a small bin used intensively, which biased home
  ranges on hexagonal, mesh, track and clipped bins; on equal bins the result
  is unchanged. Bin indices beyond `env.n_bins` are refused.
- `TriangularMesh` layouts triangulate a triangular lattice of points instead
  of a square one, so interior triangles are equilateral. On the right
  triangles of the square lattice, the line between neighboring centers
  crossed the shared side about 27 degrees off the perpendicular, and
  `divergence(gradient(x))` inside a box was 1.1, 2.2 and 4.4 at spacings 1,
  0.5 and 0.25 instead of 0; it is now 0 to roundoff, and the smoothing
  kernel is isotropic. Lattice points closer than half a spacing to the
  outline are left out, so the boundary triangles stay well shaped. Meshes
  built with the same `point_spacing` have different bins than before.
- `divergence` and `env.get_divergence_operator()` give the skewed-mesh
  warning that smoothing gives, once per environment.

### Exporting decoding and behavior results to pynapple

**Added**

- `DecodingResult.time_support` and `DecodingSummary.time_support`: the
  half-open windows covered by the decoded time bins, read-only. Decoding over
  `epochs=[[0, 50], [70, 120]]` records those two windows, less tracking gaps,
  time outside `spike_window` and remainders shorter than one bin. The array
  decoders record the windows of the bins `[t - dt/2, t + dt/2)` around
  `times`; bins no more than `dt/2` apart join, so timestamp jitter does not
  split a window but a missing bin does. `summary()` reports the `decoded_duration` in seconds and
  `to_xarray()` attrs the windows.
- `to_pynapple(result, quantity=...)` exports the MAP track (default), the
  posterior mean (`"mean_position"`) or the posterior (`"posterior"`). The
  posterior is a `TsdFrame` with one column per environment bin holding
  probability mass, and the bin centers as column metadata
  (`bin_center_x`, ...).
- `to_pynapple` exports behavior records. Laps, trials, runs, region visits
  and region transitions become an `IntervalSet` with one interval per record
  and its fields as metadata columns; a `LabelEpochsResult` becomes an
  `IntervalSet` with a `label` column; region crossings become a `TsGroup`
  with one `Tsd` of bin indices per region and direction. Intervals end one
  float below each record's `end_time`, so `restrict` selects the samples
  `in_epochs` selects. Records without duration are dropped with a warning;
  overlapping records and empty lists are refused.

**Changed**

- `to_pynapple(result)` takes its time support from `result.time_support`
  instead of `result.spike_window`, so a decode over separate epochs no longer
  spans the gaps between them. A decoded track's columns are named for the
  environment's axes (`x`, `y`). The first argument is renamed `data`.
- `Animation.from_decoding` limits the posterior to `result.time_support`, so
  time between decoded epochs is blank rather than held from the last bin.
  A result without `time_support` is still limited to its `spike_window`.
- The `pynapple` extra requires pynapple 0.11.3 or later. Earlier releases
  round interval bounds to 1 ns, which moves each exported interval end back
  onto the half-open stop, so `restrict` kept a sample exactly at a window's
  stop that neurospatial excludes.

### Shared input checks and result objects: review fixes

**Fixed**

- Spike input that is really a raster or a zero-padded matrix is refused
  instead of turning into spikes at 0 s (and 1 s). A train whose values are
  all 0 or 1 and repeat is read as a raster (pass `times[raster]`); a row of
  a 2-D spike matrix that decreases names zero padding (pad with NaN or pass
  a list of arrays).
- A `unit_table` whose unnamed index (no `unit_id` column) lists the units
  in another order, as `sort_values` leaves it, raises instead of silently
  reordering rows so that each unit got another unit's metadata. Pass
  `unit_ids=df.index`, name the index `unit_id`, or `reset_index(drop=True)`.
- Speed smoothing (`smooth_window`) is a Gaussian in seconds, weighted by
  the actual time between samples. Measured in samples, it reached far
  across bridged tracking gaps, so a still animal next to a gap could pass
  the `min_speed` gate. At the ends of a run the window is renormalized
  instead of repeating the end sample. This affects `compute_speed`,
  `heading_from_velocity`, every `min_speed` gate, segmentation, VTE and
  goal metrics; away from gaps and run ends speeds change by under
  0.003 cm/s.
- Positions with no coordinate column, shape `(n, 0)`, are refused
  (`compute_speed` returned zeros).
- `sel(unit_id=...)` matches the label's kind as well as its value, as unit
  labels do everywhere else: `sel(unit_id=1.0)` and `sel(unit_id=True)` no
  longer return unit `1`, and `x[True]` raises instead of returning
  position 1.
- A peri-event histogram with no spikes (or all NaN) reports
  `peak_latency` NaN instead of the first bin's center.
- `to_xarray()` exports hand out writable coordinates (`bin_center_*`,
  `unit_id`, `bin`), and environments with more than three dimensions name
  their axes `dim_0, dim_1, ...` in every export.
- `PopulationPeriEventResult.unit_table` returns a copy, so editing it no
  longer desynchronizes it from `unit_ids`.
- `Environment.from_graph(graph, edge_order, 2.0)` suggests `bin_size=2.0`,
  the required option, instead of a call that sets `edge_spacing` and does
  not run.
- `neurospatial.testing.assert_environment_contract` keeps its checks under
  `python -O`, and malformed `points` or `expected_bins` raise with a
  message.
- A video frame that OpenCV cannot decode raises `OSError` naming the file
  and frame instead of being reported as out of range. Cached frames are
  read-only, and a malformed `crop` is refused with the `(x, y, width,
  height)` form.
- `Landmark` refuses a shapely shape of another kind (a line given as a
  polygon was closed into a triangle) and explains too few vertices.
  `Landmarks.positions([])` has shape `(0, n_dims)`.
- "Did you pass positions before times?" is suggested only when the inputs
  look swapped.
- `env.occupancy(time_allocation="linear")` no longer emits a NumPy warning
  for a missing row between repeated timestamps, and the "excluded ALL
  intervals" warning names missing samples, not `max_gap`, when nothing is
  observed.
- "xarray is not installed" is raised only when xarray itself is missing.
- `RegionNotFoundError` for an environment without regions leads with
  creating one instead of a placeholder name.

**Changed**

- Infinite positions and signals are refused with an error naming the row;
  they were silently treated as missing. NaN still marks a missing sample.
- `smooth_window` must be a number of seconds: `True`, `None` and text
  raise.
- A pandas Series of per-unit spike arrays
  (`units.to_dataframe()["spike_times"]`) is read as a spike group keyed by
  its index, and tuple unit ids (`{(shank, cluster): train}`) work.
- "μm" written with the Greek mu is recognized as micrometers.
- `neurospatial.environment`, `.binning`, `.extensions` and `.testing` are
  reachable as attributes of `neurospatial`.
- Typing: `SpikeTrainsLike` includes a dict of unit id to spike times; the
  unused `EnvironmentLike` protocol is removed.

**Documentation**

- The `max_gap` default's calibration is reproducible with
  `scripts/calibrate_max_gap.py`; its Notes report what the sweep shows
  (occupancy is near its best over 0.56–2.0 s; bout and traversal counts
  prefer longer gaps).
- Module docs for `arena`, `binning` and `extensions` explain them for
  scientists, the package docstring lists every export and domain, and
  several docstrings were corrected (`units_per_centimeter` factors, speed
  noise figures, bridged-time allocation).

### pynapple inputs keep their metadata and time support

**Changed**

- A pynapple `TsdFrame` or `Tsd` passed directly as `positions` or `headings`
  keeps its `time_support`: with `epochs=None`, every public function taking
  `epochs` and `positions` or `headings` uses it as the epochs; results with
  `analysis_settings` record the windows in `analysis_settings["epochs"]`. A tracking gap shorter than `max_gap` was
  counted as occupancy before (39.99 s instead of 39.49 s for a 0.5 s gap in
  40 s). An explicit `epochs=` is intersected with the time support;
  positions and headings with different supports are refused until you pass
  `epochs=`.
- `restrict_spike_trains` returns a `SpikeTrains` that keeps the input's unit
  labels and metadata. It returned a plain list, so a restricted `TsGroup`
  with units 5, 6, 7 was renumbered 0, 1, 2 by every later analysis.
- `SpikeTrains` accepts a `TsGroup` or a dict of unit id to train, taking
  labels (and a `TsGroup`'s metadata) from it.

**Fixed**

- A list of pynapple `Tsd` spike trains was read as their data values, not
  their spike times; every route (one train, a list, a spike group) now reads
  a pynapple train by its timestamps, and only pynapple objects are read by
  `.t`.
- A pair of pandas `Series` (or other 1-D arrays) as `epochs=` with two
  windows was read as two rows, merging `[[0, 5], [10, 15]]` into `[0, 15]`.
  Any pair of non-list 1-D arrays is now refused as ambiguous; pass
  `np.column_stack([starts, stops])` or an `(n, 2)` array. A `(2, n)` array
  gets the same hint.
- Warnings that replay and reactivation comparisons re-emit with context are
  no longer lost when the comparison then raises.
- Warnings point at the caller's line when neurospatial is imported through
  a symlinked path, instead of inside the library.
- A `TsGroup` passed to a population encoder or
  `population_peri_event_histogram` keeps its metadata as `unit_table`
  (pynapple's computed `rate` column is dropped). `SpikeTrains` metadata now
  also reaches `population_peri_event_histogram`.
- A `TsdFrame` with columns `["y", "x"]` passed directly as `positions`
  (or `true_positions`, `actual_positions`, `decoded_positions`) to a public
  function, including `Environment.from_samples` and `env.bin_at`, is
  refused, as `from_pynapple` already did, instead of silently swapping axes.
- A pynapple object passed as `times`, `frame_times`, `true_times`,
  `position_times`, `start_times` or `stop_times`, or one unit's `Ts`/`Tsd`
  passed as `spike_times`, is read as its timestamps (`.t`).
  `np.asarray(tsd)` gave its values, so a `Tsd` passed as `times` had its
  data read as seconds, and `compute_spatial_rate(env, nap.Tsd(t=spikes,
  d=3.0), ...)` put every spike at 3.0 s.
- Warnings from functions that read pynapple inputs point at the caller's
  line, not at the input wrapper.
- `epochs=tsd` (or a `Ts` / `TsdFrame`) says to pass `tsd.time_support`
  instead of failing with "shapes () and ()".
- `filter_by_intervals`, `intervals_to_events`, `mean_pairwise_bias` and the
  `interval=` of one-event replay functions accept a pynapple `IntervalSet`,
  keeping a point at its inclusive `end` inside. `pairwise_bias_matrix`
  labels its rows with a spike group's own unit ids.

**Documentation**

- `write_trials`, `write_laps`, `read_intervals`, `read_trials` and the
  interoperability guide state that `stop_time` is exclusive in neurospatial
  but inclusive when pynapple loads the table, and how to get identical
  selections on both routes.

### Shareable NWB layout for environments and spatial rates

**Changed**

- Saved environments no longer store the bin connectivity graph. Reading
  always rebuilt it from the binning, so the copy only made records larger
  (about 60% of each record). Other tools read bin adjacency from the
  `binning/connections/all_pairs`, `all_distances`, `is_open` and `closed_by`
  arrays. Dictionaries and files are now `Environment-v4`, NWB environment
  records schema `4.0`; earlier records are refused with recreation
  instructions.
- `write_environment` / `Environment.to_nwb` store the environment in the
  file's top-level `/analysis` group instead of `scratch`, which NWB reserves
  for data "not intended for sharing". Each array column is named by its key
  (`binning.connections.all_pairs` instead of `array_7`) and gzip-compressed:
  a 40,396-bin grid record shrinks from 15.7 MB to 1.3 MB, and a 2,601-bin
  record from 2.5 MB to 0.06 MB. Records declare
  `"format": "neurospatial.Environment"` in their description; the writer
  never replaces, and the reader never decodes, an `/analysis` object that
  is not one. `write_environment(..., overwrite=True)` and
  `Environment.to_nwb(..., overwrite=True)` refuse to replace a record that
  spatial rates use with a different environment, naming the rates.
- `write_spatial_rates` writes the rates, their occupancy and their
  environment to `/analysis` instead of the processing module `analysis`
  (processing modules are for intermediate data). Spatial-rates schema `3.0`;
  rates in the old module are refused with recreation instructions.

**Added**

- `write_spatial_rates(..., environment_name=...)` names the environment
  record the rates use (default `f"{name}_environment"`). Rates estimated on
  one environment share one record, and rates can link to an environment
  saved with `write_environment`. A record that holds exactly this
  environment is reused; a different environment under that name raises, and
  `overwrite=True` replaces an environment record only when no other rates
  use it. When replacement rates name another environment, the replaced
  rates' default `f"{name}_environment"` record is removed if nothing else
  uses it. `read_spatial_rates` follows the recorded name and refuses the
  rates if the record changed since they were written (the rates store a
  content fingerprint, `environment_sha256`).
- When the file has a units table and every `unit_id` is one of its ids,
  `write_spatial_rates` adds a `units` column linking each rate map to its
  unit's row, so NWB tools can join maps to spike times, electrodes and
  quality metrics. `units` is now a reserved `unit_table` column name.

### Richer NWB readers and DANDI streaming

**Added**

- `read_units` returns `NWBUnits.unit_table`, a DataFrame indexed by
  `unit_id` with every units-table column holding one value per unit (for
  example `location`, `cell_type`) and, when units link electrodes,
  `electrode_location` (brain region) and `electrode_group`. Pass it to
  `SpikeTrains(..., unit_table=...)` to select cells by region. Lazy reads
  keep spike times on disk.
- `NWBUnits.resolution`: the units table's spike-time precision in seconds,
  or `None` when the file does not state it.
- `read_position(..., columns=)`, `environment_from_position(..., columns=)`
  and `position_overlay_from_nwb(..., columns=)` select the spatial columns
  of a series that also stores non-spatial values, such as DANDI 000447's x, y and speed under the unit
  `"centimeters; centimeters/second"`.
- User guide: streaming a DANDI file with `fsspec`, `h5py` and `NWBHDF5IO`,
  selecting units by brain region, and checking results against pynapple.

**Changed**

- `read_position`, `environment_from_position` and
  `position_overlay_from_nwb` refuse a position series whose unit lists
  several units, or that has three or more columns under a unit that is not
  one length or pixel unit, instead of treating every column as space. The
  error quotes the series description; pass `columns=`.

### pynapple event times, empty NWB tables, pynwb 4

**Fixed**

- A pynapple `Tsd` passed as event times was read by its values, not its
  times: `time_to_nearest_event(times, nap.Tsd(t=reward_times, d=sizes))`
  measured offsets from the reward sizes. A `Ts` was refused. Event, reward
  and theta-peak times (`event_times=` in the events module and
  `assembly_event_response`, `distance_to_reward(reward_times=)`,
  `theta_peak_times=`, `EventOverlay(event_times=)`) now read the timestamps
  of a `Ts`, `Tsd` or `TsdFrame`, and refuse a `TsGroup` with a message that
  points to `tsgroup[unit_id]`.
- `typing_extensions` (`>=4.0.0`) and `joblib` (`>=1.1.1`) are declared
  dependencies; both were imported at runtime but only installed through other
  packages.

**Changed**

- `write_trials`, `write_laps`, `write_region_crossings` and `write_events`
  with zero records write no table (and create no processing module), and
  warn. NWB best practice is not to write empty tables: nwbinspector reports
  `check_empty_table`, and several of its checks crash on zero-row columns,
  which makes `dandi validate` exit with an error. Reading the table
  back raises `KeyError`; treat a missing table as zero records. With
  `overwrite=True`, zero records still remove the table they replace.
- `write_laps` leaves out the `overlap_score` column when every lap's score is
  NaN (laps from `detect_laps(..., method="region")`), which nwbinspector
  reports as `check_col_not_nan`.

**Documentation**

- With pynwb 4 or later, `EventsTable` is part of the NWB core schema; a file
  written with it cannot be read by pynwb 3. Documented in the
  interoperability guide and the `write_events` / `write_region_crossings`
  Notes. CI runs the NWB tests with both the locked and the newest pynwb.

### NWB I/O follow-ups

**Changed**

- `write_spatial_rates` stores occupancy as a table with one row per bin (an
  `occupancy` column in seconds) instead of a `TimeSeries` stamped at t = 0,
  which pynapple and other NWB tools read as a time series. Spatial-rates
  schema 2.6; `read_spatial_rates` refuses 2.5 records with recreation
  instructions.
- `write_region_crossings(nwbfile, crossings)` writes the output of
  `detect_region_crossings` directly, with `region`, `direction` and
  `bin_index` columns, like `write_laps` and `write_trials`. The array form is
  `times=`, `regions=`, `directions=`; directions must be `"entry"` or
  `"exit"`, and the column is named `direction` (was `event_type`).
- `write_trials(..., overwrite=True)` replaces the trials table of an
  `NWBFile` built in memory. A file read from disk is still refused, in every
  mode: pynwb cannot remove a written trials table, and an export would
  silently keep the old trials.

### Statistics: simpler shared helpers, faster spike-train nulls

**Changed**

- `circular_basis_metrics` returns a NaN p-value, not `None`, when no
  `cov_matrix` is given. `plot_circular_basis_tuning(show_ci=True)` checks
  `cov_matrix` like the Wald test does (2x2, finite, symmetric positive
  semi-definite) instead of clamping negative variances.
- The test direction is `alternative` everywhere, as in replay and scipy:
  `compute_shuffle_pvalue(..., alternative=)`,
  `ShuffleTestResult.from_null(..., alternative=)` and
  `ShuffleTestResult.alternative` (and its `summary()` key) replace `tail`.
- `ShuffleTestResult` takes `observed_score`, `null_scores`, `p_value`,
  `shuffle_type` and `alternative`; `z_score` and `n_shuffles` are derived
  from the null scores.
- `ShuffleTestResult.from_null` no longer takes `decimals`. Rank-order replay
  scores the event with the same Spearman formula as its shuffles, so a
  shuffle with the event's correlation ties with it exactly.
- The replay null generators (`shuffle_cell_identity`,
  `shuffle_place_fields_circular`, `shuffle_posterior_circular`,
  `shuffle_spike_counts_circular`, ...) refuse `n_shuffles` below 1 or not an
  integer, as the stats generators do, instead of yielding nothing.
- NaN-dropped warnings from the circular statistics point at the calling
  line, and weight errors name the `weights` argument.
- `DirectionalRatesResult.preferred_directions()` returns NaN for a unit
  without a mean direction (for example flat tuning), as
  `preferred_direction()` already did, instead of an arbitrary angle. One-unit
  and many-unit directional metrics now share one computation and agree
  exactly (they differed in the last bit).

**Performance**

- `shuffle_spike_times_circular` and `generate_jittered_spikes` sort each
  draw in linear time (about 3x faster for 9000 spikes); outputs are
  identical.

### File and NWB I/O: review fixes

**Fixed**

- `from_pynapple` dispatches on the pynapple class. A single spike train
  (`Ts`, e.g. `tsgroup[unit]`) returned its first and last spike as one
  interval; it now returns the spike times.
- `read_head_direction` accepts only radian or degree units. Degrees saved
  without a unit (pynwb's default is `"meters"`) were read as radians.
  `NWBHeadDirection.frame` carries the series `reference_frame`; headings are
  read as 0 = East, counterclockwise, so check it.
- Rate maps no longer share one `bin_centers` per file: a second environment's
  map pointed at the first environment's coordinates and units.
- `overwrite=True` builds and checks the replacement before deleting the
  original, so a bad replacement no longer destroys it. In a file opened with
  `"r+"` or `"a"`, where pynwb cannot delete written objects, overwrite raises
  `NotImplementedError` with the open-with-`"r"`-and-export recipe instead of
  failing later in `io.write`.
- Readers (`read_position`, `read_head_direction`, `read_pose`) raise and list
  the candidates when several containers match, instead of taking the first.
  `position_name`, `compass_name` and `pose_estimation_name` also accept a full
  path such as `"processing/behavior/Position/xy"`.
- `environment_from_position` keeps the series units and frame: a conflicting
  `units=` or `frame=` raises instead of relabelling coordinates, and a series
  with no declared unit needs `units=`.
- pynapple time support is kept. `from_pynapple` returns epochs for every type,
  `to_pynapple` uses a decoding result's `spike_window` (or `epochs=`), and a
  pynapple `IntervalSet`'s inclusive ends become half-open stops everywhere an
  `IntervalSet` is accepted, so a spike at an interval's end is kept.
- `from_pynapple` refuses a `TsdFrame` whose x/y/z columns are out of order,
  and copies arrays instead of sharing pynapple's buffers.
- `write_laps` stores laps as an NWB `TimeIntervals` table (read with
  `read_intervals`, loaded by pynapple as an `IntervalSet`) and accepts `Lap`
  objects or `start_times`/`stop_times`/`directions` with the `Lap.direction`
  vocabulary. Lap types were cast with `int()`, truncating 0.6 to 0.
- Empty trials, laps, crossings and event tables are written as empty tables
  instead of nothing. `write_trials` refuses region or outcome arrays passed
  together with `trials=`, and its `description` is now stored.
- `read_spatial_rates` and environment loading refuse records with missing
  entries instead of filling defaults (generated unit labels were read as
  explicit, a missing `spike_window` as full coverage, missing regions dropped,
  a missing `length_scale` guessed as 1.0).
- `NWBPosition`, `NWBHeadDirection` and `NWBUnits` check shapes, own read-only
  arrays and normalize units; `NWBUnits.spike_window` is derived from
  `obs_intervals`. `read_units` refuses repeated unit ids.

**Changed**

- `read_place_field` is now `read_spatial_rates`, the reader for
  `write_spatial_rates`. `write_place_field` and `write_occupancy` are removed;
  `write_spatial_rates` stores rate maps, occupancy and their environment.
- `read_pose` returns an `NWBPose` holder with `bodyparts`, `times`,
  `skeleton`, `units`, `frame` and ndx-pose `confidence` (not applied as a mask).
- `from_pynapple` returns `(spike_times, epochs)` for `Ts`,
  `(times, values, epochs)` for `Tsd`/`TsdFrame`, `(trains, unit_ids, epochs)`
  for `TsGroup`, and one `(n, 2)` array for `IntervalSet`.
- Environment records from schema version 2 (files and NWB) and spatial-rates
  records older than schema 2.5 are refused with recreation instructions.
- `bodypart_overlay_from_nwb` refuses skeleton nodes that are not bodypart
  series names when it is built.

### Statistics: correct small-sample p-values, undefined results are NaN

**Fixed**

- `rayleigh_test` returned p = 0.0 for tightly clustered small samples
  (n = 8 identical angles), and from n = 11 to 14 p could rise as clustering
  tightened. It now uses Zar's approximation, as CircStat does: p is positive,
  falls as R grows, and agrees with Monte Carlo tail probabilities within 15%
  for n >= 6.
- An unknown `angle_unit` (such as `"degrees"`) was read as radians, so
  degree values were analysed as radians. Every circular function now raises.
- Shuffle p-values dropped infinite null scores, which biased them toward
  significance: a null of 500 `+inf` and 500 ones gave p = 0.002 for an
  observed 10 instead of 0.50. Only undefined (NaN) null scores are left out
  now; infinite scores are ranked like any other. The z-score is NaN when a
  null score is infinite.
- `shuffle_trials` permuted single samples, scattering each trial across
  time, which makes the null anti-conservative for trial-level effects. It
  now permutes labels across trials (runs of consecutive samples with one
  label) and keeps each trial's samples together.
- `generate_jittered_spikes(window=...)` clipped spikes that jittered out of
  the window onto its edges, creating identical spike times across
  surrogates (17-23% of spikes in a 1 s window). The jitter is now a
  Gaussian truncated to the half-open window.
- `circular_mean`, `circular_variance` and `mean_resultant_length` returned
  NaN for a NaN angle without weights but dropped it with weights. Both now
  drop NaN angles with a warning.
- The `stats.circular` module docstring gave the GLM design-matrix columns
  as `[cos, sin]`; they are `[sin, cos]`. Its GLM example now fits per time
  bin with a `log(dt)` offset.
- `circular_circular_correlation` cited Fisher & Lee (1983); it computes the
  Jammalamadaka & Sarma (1988) coefficient.

**Changed**

- Undefined results are NaN instead of plausible numbers:
  `circular_linear_correlation`, `phase_position_correlation` and
  `circular_circular_correlation` return `(nan, nan)` with a warning for
  constant inputs instead of `(0.0, 1.0)`, and `circular_mean` is NaN when
  the mean direction is undefined (zero resultant, e.g. two opposite angles)
  or no angle carries weight.
- `circular_linear_correlation` is computed as the least-squares multiple
  correlation of the linear variable on cos and sin. Values are unchanged for
  ordinary data; when cos and sin are collinear (angles taking two values)
  it is now defined, with a one-degree-of-freedom p-value.
- `rayleigh_test` refuses weights that are not whole-number counts:
  occupancy or rate weights made its p-value depend on their units.
- `ShuffleTestResult` checks that its fields agree (1-D null, `n_shuffles`
  equal to its length, `p_value` in (0, 1] or NaN), records the test's
  `tail`, reports `n_shuffles_used`, has `summary()` and a short repr, and
  `is_significant` is now a method, `is_significant(alpha=0.05)`, as on
  `PhasePrecessionResult`. `ShuffleTestResult.from_null` warns when it leaves
  out undefined shuffles. Its `plot()` draws nulls containing infinite scores.
- `CircularBasisResult` stores only `angles`; `sin_component` and
  `cos_component` are derived properties. `circular_basis` refuses
  non-1-D or non-finite angles.
- `circular_basis_metrics` and `is_modulated` refuse non-finite coefficients
  and covariance matrices that are not symmetric positive semi-definite,
  instead of returning p = 1 or `False`.
- The shuffle and surrogate generators check their inputs when called:
  counts must be positive integers, `shuffle_spikes_isi` needs sorted finite
  spike times (and warns when there is at most one interval), Poisson
  surrogates need whole-number counts, and `generate_jittered_spikes` needs a
  positive `jitter_std` and a window that contains every spike.
  `shuffle_spike_times_circular` warns when no spike falls in the windows.
- Encoding cell-type significance computes its p-values and z-scores with
  the `stats.shuffle` functions instead of its own copies.

### Reactivation: less repeated work, shared cores

**Changed**

- Reactivation analyses share one implementation of each calculation:
  pairwise correlations, the one-control explained variance, partial and
  semipartial correlations, assembly activation comparisons and peri-event
  responses. Verdicts are unchanged on a fixed-seed battery of the
  reactivation guide and every public function; floating-point values move by
  at most 1.3e-11 relative to their scale.
  - `pairwise_correlations` and the explained-variance correlation matrices
    use the same z-score product as `compare_reactivation_methods`, so the
    two now agree exactly (they differed in the last bits).
  - `assembly_member_cofiring` no longer silences unrelated `UserWarning`s
    raised while it computes correlations.
- `compare_reactivation_methods` is faster on fragmented epochs: a period of
  1,000 epoch pieces is binned in one pass (`HARVEY_2023_ASSEMBLY`: 5.5 s to
  0.44 s per period). Pooling z-scores over all periods
  (`zscore_over="all_periods"`) no longer stacks the periods, halving peak
  memory (1.6 GB to 0.8 GB for 60 units, 1,200 s periods at 2 ms). The
  `ev_minus_rev` pair bootstrap peaks at 62 MB instead of 270 MB with 10,000
  resamples.
- `null_reactivation_data` rotates spikes in one vectorized pass: all three
  kinds on 1,000 epochs take 0.12 s instead of 0.39 s, with identical output.
- `compare_reactivation_methods` refuses NaN or `None` entries in a
  `unit_groups` array used by a pairs rule, as `explained_variance_reactivation`
  already did. Before, NaN groups were silently treated as different groups.
- A non-numeric `alpha` for `ReactivationMethod` raises `ValueError` with the
  usual message instead of a bare `TypeError`. `EventResponse` refuses `None`
  for `window` and `response_window`; only `baseline_window` may be `None`.
- Warnings from `detect_assemblies` (including the Marchenko-Pastur warning)
  point at the caller's line.

### Replay: faster shuffle tests, one method interface

**Changed**

- Replay shuffle tests do less repeated work. Seeded results are unchanged
  (bit-identical on fixed-seed batteries of the user guide and 35 published
  recipes; one guide z-score moves by 2.7e-15).
  - `dataset_values` builds an event's Radon line search once for all of its
    shuffles: 100 column-cycle data sets of 20 events with
    `DAVIDSON_2009` take 2.9 s instead of 64 s.
  - Nulls that decode again (`unit_identity`, `spike_train_circular`,
    `spike_time_uniform`) compute the rate terms once per event and decode
    the shuffles together, about 4x faster.
  - Segment and trajectory-metric tests reuse the bin graph's distances and
    no longer copy the environment's binning per shuffle: `IGATA_2021` is
    about 2x faster per event.
  - Rank-order verdicts skip the exact Spearman p-value they do not use (10
    verdicts of 9-cell events: 5 ms instead of 0.9 s), and the exact
    p-value itself is 4x faster and uses a quarter of the memory.
  - The sequence-bias shuffle test scores only the event's active units: 300
    units and 1,000 shuffles peak at 62 MB instead of 3 GB.
  - Radon line blocks are sized for the batch they score (316 MB to 132 MB
    peak at 100 bins), the moment tables of `dataset_values` are built in
    chunks (408 MB to 51 MB at 1,000 bins), `null_events` cuts windows by
    binary search, and `compare_replay_methods` checks a pseudo-event pool
    once.
- `fit_linear_trajectory(method="sample")` (`KARLSSON_FRANK_2009`,
  `JADHAV_2016`, `TANG_2017`, `SHIN_2019`) draws each time bin's samples as
  counts per position bin, one multinomial draw from the posterior row, and
  fits the count-weighted line. A sample is its bin's center, so this is the
  same distribution of lines as drawing samples one by one (two-sample KS
  tests over 4,000 resamples on five posteriors, all p > 0.05), but seeded
  results change: on 12 simulated events the verdicts and p-values are
  unchanged and R² moves by at most 0.005. One `KARLSSON_FRANK_2009` event
  with its 10,000 shuffles takes 0.5 s instead of 22 s.
- With several templates, `detect_rank_order_replay` and
  `detect_template_match_replay` draw each template's shuffles from a stream
  derived from `rng` and the template's name, as every other replay test
  does, so reordering `encoding_models` no longer changes the p-values.
  Single-template results are unchanged.
- `ReplayDetectionResult.error` says why a result has no verdict (score or
  null undefined, too few active template cells, too few time bins), and
  every `detect_*` function sets it with every criterion False. A
  template-match criterion no longer reads True when the score is NaN. The
  `error` column of `compare_replay_methods` comes from this field.
- `compare_replay_methods`: rows without a verdict have boolean `passes[...]`
  columns, and an arm-replay row too short to score leaves the arm checks
  NaN instead of False, because its arm labels depend on the event.
- Derived values are properties, not constructor arguments:
  `ReplaySignificanceResult.p_value`, `RankOrderSignificanceResult.p_value`,
  `PairwiseOrderSignificanceResult.p_value`, ten `TrajectoryMetrics`
  scalars (`n_time_bins`, `max_map_jump`, `max_mean_jump`, `mean_mean_jump`,
  `map_path_length`, `mean_spread`, `mean_peak_probability`,
  `empty_fraction`, `start_to_end_mean_distance`, `dispersion`) and
  `ReplaySegmentsResult.durations`, `time_bin_counts`, `longest` and
  `n_time_bins`.
- `ShuffleTestResult.from_null(observed, null, ...)` builds a shuffle test
  from its null scores.
- `ArmReplayMethod.alpha` is NaN: arm methods test no p-value.
- Thresholds of `replay_segments` count a value within round-off of the
  threshold as equal, like every other criterion (verdicts differ only for
  values 1 ulp outside the old band). Circular-track steps wrap to
  (-π, π], so a step just above π reads +π, not -π.
- Choice and count errors across `neurospatial.replay` use the package's
  shared messages; refusals of `compare_replay_methods` name the methods and
  the missing argument (`need spike_times=.`).

**Fixed**

- Rank-order, pairwise-order and template-match methods check templates the
  same way: an empty mapping of rate maps, `template=` with a single set of
  rate maps, an unknown template, or a template missing from a mapping of
  environments is refused.
- `pairwise_bias_matrix` refuses duplicate or missing unit labels.
- `ReplayMethod(template_choice="max_score")` refuses every null that needs
  the pseudo-event pool (`pseudo_event` and `column_cycle_weighted`) when
  the method is made, not when it is run.

### Decoding: faster, leaner decoders

**Changed**

- Every decoder (`decode_position`, `decode_position_summary`,
  `decode_session`, `decode_session_summary`, `BayesianDecoder.predict`,
  `predict_summary`, `score` and `decode_jointly`) runs one shared block
  loop. The rate terms of the Poisson likelihood are computed once per
  decode, not once per time block, and each block is normalized in place.
  Results are unchanged (bit-identical on a fixed-seed battery; joint
  template probabilities within 1.3e-15). On 20,000 time bins x 1,149
  spatial bins, the unchunked decode peaks at 2.05x the posterior instead
  of 3.1x (4.0x with a prior), `time_chunk=64` takes half the time, and
  `decode_jointly` is 3x faster and peaks at 3x the posterior instead of 8x.
- `BayesianDecoder.score` streams the posterior through `predict_summary`
  instead of building it.
- `credible_region` works in row blocks, and `confusion_matrix` counts
  without `np.add.at`.
- `decode_session` accepts `time_chunk=` and refuses an unknown keyword
  before fitting the rate maps.
- `BayesianDecoder(dtype=...)` accepts dtype names such as `"float32"`, like
  the other decoders.
- A non-positive `dt` now reports "dt must be finite and positive", and
  choice errors in `score`, `decoding_error`, `confusion_matrix` and
  `normalize_to_posterior` name the function and the allowed values.

### Replay calibration: review fixes

**Fixed**

- `matched_alpha` and `apply_alpha` refuse a `ReplayMethod` with
  `tested_quantities` and a segmentation with `choose="any"`, such as
  `WIDLOSKI_FOSTER_2025`. It reports the longest segment that is replay at
  its alpha, so at another alpha it can report another segment with another
  p-value, and rethresholding the table's p-value gave wrong verdicts. Rerun
  `compare_replay_methods` with `dataclasses.replace(method, alpha=...)`
  instead.
- `detect_trajectory_radon(wrap=True, zero_rows="line_median")`: a time
  bin without spikes no longer adds mass where its band crosses a loop's
  seam. Each whole lap a band covers held a constant mass of 1, the total
  of a decoded row, so a row without mass gained a full lap. A uniform
  posterior with an empty time bin scored 0.26 instead of its band share
  0.0625, and an event without spikes scored 1.0. Laps now hold the time
  bin's own total, and a posterior with no mass in any time bin is
  refused. Scores of fully decoded events are unchanged.

### Reactivation recipes: review fixes

**New**

- `ReactivationWindows(allow_shorter=True)` makes a period shorter than one
  window a single window of all of it. `HARVEY_2023_ASSEMBLY` and
  `LIU_2023_ASSEMBLY` use it, so a sleep period of less than an hour is used
  whole, as in the labs' code, instead of giving an error row.

**Changed**

- `OLIVA_2020_ASSEMBLY` z-scores the task and both rest periods together
  (`zscore_over="all_periods"`), following the paper's "binned in 20-ms
  intervals for the whole session and z-scored". Its values change.
- With `n_rate_subsamples`, a row reports the subsample whose statistic is
  the median (the lower middle one for an even count). EV, REV, the partial
  correlation, its p-value and the verdict come from that subsample and
  agree with each other; before, each was a separate median.
- With `detection_units` by region, a region that cannot be detected in (for
  example one with fewer than 3 units) is left out with a warning instead of
  removing every pattern of the method.

**Fixed**

- A control or match window with no event starting inside it is an error row
  of that method; before, it raised and lost every method's rows. An empty
  `(0, 2)` events array is accepted.
- An EV method on fewer than 3 pairs of units is an error row instead of
  raising.
- An `EventResponse` response or baseline window that holds no lag of the
  method's R(t) step is refused when the method is built, instead of giving
  NaN rows.
- `n_shuffles`, `n_rate_subsamples`, `min_events` and
  `ReactivationWindows.count` refuse floats such as `20.0`.
- A match window that cannot be analysed (for example one without events)
  is an error row of that window, with its `window`, `window_start`,
  `window_stop` and `window_duration`; the method's other windows keep their
  rows. Before, one failed window replaced all of the method's rows with a
  single error row without window identity.
- `compare_reactivation_methods` names pattern members by the IDs a spike
  group carries (a dict, `SpikeTrains` or `TsGroup`); before, they were
  renumbered by position. A `unit_ids` that differs from the group's IDs is
  refused.

### Reactivation assembly fixes

**Fixes**

- `detect_assemblies(n_shuffles=20.0)` raises the documented "positive
  integer" `ValueError` instead of a `TypeError` from inside the surrogate
  loop.
- `pairwise_activation` with `unit_ids=` and `template_unit_ids=` names the
  caller's column and its label in the constant-neuron warning, not its
  position in template order.
- `explained_variance_reactivation(control_correlations=[c],
  control_unit_ids=[labels])` accepts one control's labels in a one-item
  list, as it does for several controls.

**Documentation**

- The `tracy_widom` threshold is described as Peyrache et al.'s heuristic
  margin `n ** (-2/3)`, not the null spread of the largest eigenvalue,
  which also shrinks with the number of time bins (Johnstone 2001).
- `null_reactivation_data(kind="cell_identity")` permutes each unit's rate
  with its spikes, so it does not calibrate the rate confound.
- Four numbers in "Comparing reactivation methods" corrected from a rerun.

### Replay checks from Tingley & Peyrache (2020)

**New**

- `simulate_replay_event(..., drop_fraction=0.0, n_noise_spikes=0)`:
  degrade a simulated event as in Tingley & Peyrache's Fig. 4. A fraction
  of the rate-map spikes is removed, chosen without replacement from all
  cells together, then noise spikes are added to uniformly drawn cells at
  uniform times. Each draws from its own seeded stream, and the defaults
  leave the event unchanged bit for bit. `ReplayEventSimulation` records
  `drop_fraction`, `n_dropped_spikes` and `n_noise_spikes`, also in
  `summary()`.
- `pairwise_order_score`, `pairwise_order_significance` and
  `detect_pairwise_order_replay` take `unit_groups=`, one group (tetrode or
  shank) per cell: only pairs of spikes from cells in different groups are
  compared, the rule of `explained_variance_reactivation(unit_groups=)`, so
  a burst split across two clusters of one tetrode cannot score as a
  sequence. Each spike train keeps its group in both shuffles, and
  `n_pairs` counts only the compared pairs. A missing group (None, NaN or
  infinite) is refused, since NaN would compare unequal to every group.
- `rank_order_correlation` and `rank_order_significance` take
  `multi_field_cells="keep" | "exclude"` and `place_fields=`. Tingley &
  Peyrache note that cells with several place fields have no single place
  in the order and are typically excluded. `"exclude"` leaves out each cell
  with more than one field, found by `detect_place_fields` with the rate
  result's `bandwidth`, or given as `place_fields=` (required for rate maps
  given as an array). `RankOrderResult` records `multi_field_cells` and
  `excluded_units`, and `summary()` reports `n_excluded_cells`. The default
  `"keep"` leaves results unchanged.
- `score_agreement(table, *, groups=(), absolute=False)`: the Pearson
  correlation, across events, of every pair of methods' scores in a
  `compare_replay_methods` table (Tingley & Peyrache 2020, Fig. 3), per
  `groups` value. `absolute=True` correlates |score|: a signed score
  (weighted or rank-order correlation) and an unsigned one (line fit, R²)
  correlate near 0 when forward and reverse events are equally common,
  however well the methods agree.

**Changed**

- `rank_order_correlation` notes that Tingley & Peyrache's 5-12% false
  positives are for random 10-cell sequences in sets of 100 events and
  come from MATLAB's parametric p-value (about 5.4% per event at 10 cells,
  8.3% at 4-5, 33% at 3); a permutation test stays at or below 5%.
- `neurospatial.simulation.replay` no longer cites Tingley & Peyrache, or
  Takigawa et al. (2024), for stationary or scattered control events,
  which neither studied.

**Documentation**

- Corrected citations of Tingley & Peyrache (2020): R = 0.43 is the
  weighted correlation against the Radon slope; against the Radon integral
  (the line-fit score) it is 0.194, and against the rank-order score
  0.126. Their false-positive simulation varied only the number of cells
  (random orders, parametric p); the dependence on firing rates is argued,
  not simulated.
- `FOSTER_WILSON_2006` notes give the false-positive rate of its
  t-distribution p-value under random orders (1/3 with 3 cells, 1/12 with
  4 or 5, about 5.4% with 10) and the calibrated permutation and exact
  alternatives. The recipe still uses the paper's test.
- The "Comparing replay methods" guide gains
  executed sections: score agreement with and without signs; PRE and POST
  epochs tested against each epoch's own null rate, since excitability
  changes the false-positive rate; the same events decoded in 10, 20 and
  40 ms bins, with the supplement's two-cell example (the decode flips at
  ln(f1/f2) / (f1 - f2), 27.7 ms for 50 and 25 Hz) and how to pass an
  occupancy prior; and how the uniform-time and Poisson nulls measure the
  confound that faster cells fire first.

### Event-based reactivation recipes

Several labs count spikes per sharp-wave ripple (SWR) or theta cycle, or
follow assemblies around SWR onsets. The reactivation recipes now do too.

**New**

- `ReactivationMethod(template_bins="events", rest_bins="events")` counts the
  spikes of each event, from its start to its stop, as one bin: theta cycles
  in the task, SWRs in rest. `compare_reactivation_methods` takes the events
  as `template_events=`, `control_events=` and `match_events=` (`(start,
  stop)` rows; a period uses the events starting in its window; events may
  touch but not overlap, and events shorter than a bin are kept).
  `min_events=` refuses a window with fewer events (an `error` row), and
  `ReactivationMethod.needs_events` names the event arguments a recipe uses.
  Counts per event share a duration component that raises every pair
  correlation alike; the recipes' notes and the guide say so.
- `measure="member_cofiring"` and `assembly_member_cofiring(control_counts,
  match_counts, pattern)`: the Pearson correlation of every pair of a
  pattern's members in each period, their means over the pairs defined in
  both, and the difference (El-Gaby et al., 2021).
- `detect_assemblies(..., member_rule=, member_threshold=)` chooses the
  members: `"abs_z"` (the default, as before), `"positive_z"` (signed
  weights above mean + `member_threshold` SD, El-Gaby et al. 2021),
  `"otsu"` (Otsu's split of the absolute weights, Harvey et al. 2023) or
  `"inverse_sqrt_n"` (weights above 1/√N, Robinson et al. 2026).
  `z_threshold=` is renamed `member_threshold=`.
- `assembly_event_response(times, activation, event_times, window, *,
  response_window=, baseline_window=, reduce=)`: R(t) averaged around events,
  each event's mean over a response window, and a signed-rank test against a
  baseline window. Recipes take it as `event_response=EventResponse(...)`,
  with `zscore_over="control_and_match"` (or `"all_periods"`) to z-score rest
  before and after together, `activation_step=` for sliding bins or the
  sampling of smoothed spikes, statistics `"event_response_difference"` and
  `"event_response_ratio"`, `test="event_modulation"`, and the share of
  events whose response is z > `significant_z`.
- `ReactivationMethod(detection_units="each_region" |
  "each_region_and_cross_region")` detects patterns in each region's units,
  and across regions keeping patterns with members in at least two
  (`region` column).
- EV recipes take `statistic="partial_correlation"` (the correlation of the
  residuals of the task and post-task pair correlations regressed on the
  pre-task ones), `"semipartial_correlation"` (only the post-task side
  residualized; new `ExplainedVarianceResult.semipartial_correlation`) and
  `"ev_rev_contrast"`; `ev_rev_contrast(ev, rev)` returns (EV − REV) /
  (EV + REV) (Karaba et al. 2024; no Karaba recipe, its methods supplement
  was not read).
- `explained_variance_contributions(...)`: EV with every pair minus EV
  without each pair, and each unit's mean over its pairs (Oliva et al.
  2020). `assembly_similarity(patterns, reference_patterns)`: absolute
  cosine similarity and each pattern's best match (El-Gaby et al. 2021).
- Recipes, every value quoted in their `notes` with the choices the papers
  leave open: `OLIVA_2020_EV` (100 ms task bins, one bin per SWR, EV − REV),
  `OLIVA_2020_ASSEMBLY` (20 ms, Gaussian SD 10 ms), `EL_GABY_2021` (25 ms
  ICA, signed members above mean + 2 SD, member-pair correlations over
  SWRs, at least 200 SWRs), `HARVEY_2023_ASSEMBLY` (25 ms ICA, Otsu members,
  spikes smoothed by 25 / √12 ms every 2 ms, first NREM hour, peak of the
  SWR-triggered mean 0–50 ms), `LIU_2023_EV` and `LIU_2023_PAIRWISE` (theta
  cycles and SWRs as bins; EV and the semipartial correlation),
  `LIU_2023_ASSEMBLY` (25 ms, members above mean + 2 SD, last and first NREM
  hour, mean R(t) 0–100 ms after SWR onsets), `CHANG_2025_ASSEMBLY` (50 ms
  bins every 10 ms, members above mean + 3 SD, (POST − PRE) / PRE, signed-rank
  test against −500 to −100 ms), `ROBINSON_2026_PAIRWISE` (the partial
  correlation) and `ROBINSON_2026_ASSEMBLY` (per region and across regions,
  members above 1/√N, share of SWRs with z > 1.96). Robinson et al. was read
  from the bioRxiv preprint.
- `simulated_reactivation_session()` returns its rest bursts as
  `control_events` and `match_events`.

**Documentation**

- The "Comparing reactivation methods" guide
  compares the event-based recipes, shows how event lengths raise pair
  correlations, and shows that a rate change without co-firing raises the
  SWR responses of the assembly recipes more than reactivation does.

### Fernández-Ruiz-lab replay methods

Replay tests of Harvey et al. (2023), Soula et al. (2023), Liu et al. (2023)
and Chang et al. (2025) as recipes in `neurospatial.replay.methods`.

**New**

- `regression_line_score(env, posterior, times, *, band=None,
  wrap_band=False)`: the mean posterior mass within `band` of the
  least-squares line through each time bin's MAP position, over the time
  bins with posterior mass (a zeroed row is left out of the line and the
  mean); returns `RegressionLineScoreResult` (score, slope, intercept, R²).
  The default band is 10.5 cm, the papers' 21 cm read as the full width;
  `wrap_band=True` wraps it around the track ends as the authors' nelpy
  code does. `replay_significance` scores its shuffles in batches.
- `SOULA_2023` and `HARVEY_2023_LINE` (Harvey et al.'s "alternative
  approach"): that score against 1,000 column cycles, with at least 5
  active cells and at most half the time bins empty.
- `CHANG_2025`: the signed weighted correlation of each T-maze
  trajectory's posterior from a joint decode in 10 ms bins, two-sided (2.5th
  and 97.5th percentiles), keeping the trajectory with the smallest p-value.
  Each time bin is normalized to sum to 1 over the trajectory's bins, as
  the authors' code does where the paper is silent;
  `score_options={"row_normalization": "none"}` weighs each time bin by
  the trajectory's share of the joint posterior instead.
  The code's second line-fit test (p < 0.025), 20 ms windows stepped by 10
  ms and 500 shuffles are in its notes, with the nearest variant.
- `pairwise_bias_matrix(spike_times, interval, *, unit_ids=None)`,
  `mean_pairwise_bias(spike_times, intervals)`,
  `bias_similarity(template_bias, event_bias)` and
  `bias_similarity_significance(...)` (`PairwiseBiasResult`,
  `BiasSimilarityResult`): skew-bias matrices `S = 2 B - 1` of firing
  order (Roth 2016; Drieu et al. 2018), their mean over many events such
  as theta cycles, the cosine between two over the pairs both define, and
  its test against the event's spikes with permuted cell labels. Liu et
  al. print `2B - 2`; their stated range [-1, 1] and the lab's code give
  `2B - 1`.
- `BiasSequenceMethod`, `detect_bias_sequence_replay()` and
  `LIU_2023_BIAS` (100 label permutations, `|cosine|` at alpha 0.05):
  `compare_replay_methods(..., template_bias=...)` runs it with the other
  methods, and `matched_alpha`/`apply_alpha` take it.

**Changed**

- `HARVEY_2023`'s notes point to `HARVEY_2023_LINE` for the paper's
  alternative line score.

### Data-set-level replay tests

Several replay papers test a whole data set, not each event:
`neurospatial.replay.dataset` runs their tests.

**New**

- `dataset_values(env, events, *, replay_method, null=None, n_datasets=1,
  shared=False, quantities=(), ...)`: each event's score and criterion
  quantities (raw, such as `max_map_jump` in cm) for the real data set, or
  for `n_datasets` null data sets that shuffle every event once with a
  `replay_significance` null (or `"cell_order"` for a rank-order method),
  measured by the same method. `shared=True` draws one template shuffle
  (cell identities or shifted rate maps) per data set for every event.
  For the column-cycle, weighted column-cycle and time-bin nulls with a
  weighted correlation, per-event moment tables make each shuffle a gather:
  1,000 events x 5,000 data sets in about 2 s, equal to measuring each
  shuffle with `detect_replay` to 1e-12.
- `dataset_test(observed, null_table, *, criteria=None, statistic=None,
  alternative="greater")` with `CriterionGrid` thresholds: the share of
  events passing every criterion at each point of a grid against the null
  data sets, p = (1 + k) / (1 + K) at each point (Silva et al. 2015's
  significance matrix; `DatasetTestResult.plot()` draws it), and the
  `percentile` from which Farooq et al.'s and Liu et al.'s `1 - percentile
  / 100` follows.
- `distribution_test(observed, null_table, *, column, test="ks" | "rank_sum" |
  "levene", alternative)`: real events against pooled null events, the side
  stated in terms of the values (`"greater"` is scipy's `ks_2samp`
  `alternative="less"`).
- `shuffle_events()`: null data sets as decoded events, with spike counts
  permuted along with the rows, for controls analysed with their own
  per-event shuffles (Silva's time swap, Grosmark's surrogates).
- `relative_rank_template()` and `template_correlation_test()`: Liu et al.
  (2019)'s sleep template and its test against shuffled running templates.
- Recipes with every value and the papers' open choices:
  `SILVA_2015_MATRIX`, `SILVA_2015_RANK_ORDER`, `GROSMARK_2016_SURROGATES`,
  `FAROOQ_2019_TIME_BIN`, `FAROOQ_2019_POISSON`, `FAROOQ_2019_SPACE_BIN`,
  `FAROOQ_2019_WEIGHTED`, `LIU_2019_TEMPLATES`, `STELLA_2019_JITTER`,
  `XU_2019_ROTATION`; `paper_p_value()` applies a paper's own p rule.
- `NullSpikeData.copy_index`: which copy of its real event each null event
  is, so copy `k` of every event forms null data set `k`.
- `detection_rates(..., expected_rate=, alternative=)`: an exact binomial
  `p_value` of each rate against a chance rate (Grosmark & Buzsáki's share
  of p < 0.05 events against 5%).
- `compare_replay_methods` tables add `value[<criterion>]`, the value each
  criterion was compared on, and `z_score[<null>]`, the score's z-score
  against each null (rZ of Grosmark & Buzsáki with `use_absolute=True`);
  `ReplayDetectionResult.z_scores` holds them.
- `matched_alpha` and `apply_alpha` take `PairwiseOrderMethod`.
- `decode_intervals` bins disjoint intervals in one pass and decodes them
  together, about 70 times faster, with the same posteriors to round-off.

**Fixes**

- `dataset_values` refuses a method that counts spikes or active cells,
  such as `FAROOQ_2019` (`n_active_cells >= 5`), when `spike_counts` is not
  given. Null data sets measured on the moment tables used to fill
  `n_active_cells` with the MAP range instead. The `FAROOQ_2019_*` notes
  now pass `spike_counts`.
- `template_correlation_test` refuses a template or reference that is
  constant over the cells they share. Its correlation is undefined, and
  the NaN statistic used to be reported with the smallest p. A shuffle
  without a correlation (tied reference values on every shared cell) now
  counts as at least as extreme, so it can no longer shrink p.
- `dataset_test(statistic=...)` refuses a statistic that is not finite on
  a null data set. Such data sets counted neither as at least as extreme
  nor as less, which made p too small. `dataset_test` also refuses
  `null_table` rows without a `dataset`. They formed an extra null data
  set with `statistic=`, which could give p > 1, and a cryptic indexing
  error with `criteria=`.
- The moment-table path of `dataset_values` weighs every time bin alike,
  as the per-time-bin weighted correlation does. It used to weigh each row
  by its mass. With rows that sum to 1 only within `DecodingResult`'s
  tolerance, the score could then differ from `detect_replay`'s by about
  1e-7.
- `SILVA_2015_RANK_ORDER` pooled tests compare absolute correlations, as
  Silva et al.'s Online Methods state ("The absolute values of spike
  correlations ... were compared"): `columns=("abs_score",)`, where it held
  the signed `"score"`. A recipe column the library's tables do not hold
  (`abs_score`, Grosmark's `quality`, Stella's `step`) is now made by an
  `assign` given in that recipe's notes; `abs_score` is always `|score|`.
- `dataset_values` and `shuffle_events` draw the `"time_bin_permutation"`
  and `"pseudo_event"` nulls on any environment, such as a 2-D open field.
  They used to require a linearized track, which only the column-cycle
  nulls and a score along the track (a weighted correlation) need; those
  are still refused off a track.
- `dataset_values` and `shuffle_events` refuse an event decoded on an
  environment whose bins or connectivity differ from `env`, as
  `compare_replay_methods` does. They used to read its posterior on `env`'s
  bins: a decode on a 100 cm track passed with a 1,000 cm track of as many
  bins reported jumps ten times too long.

**Documentation**

- `FAROOQ_2019_POISSON` and `STELLA_2019_JITTER` notes make, decode and
  measure one surrogate data set at a time. `decode_intervals` holds every
  time bin's posterior and counts at once, and 500 copies of 38,820 frames
  in one call would need about 270 GB. The Farooq runtime now includes
  about 3 hours of `dataset_values`. The `decode_intervals` docstring and
  the replay guide state the memory.
- The `FAROOQ_2019_*` notes say to pass only frames with at least 5 active
  cells: `dataset_test` does not apply `FAROOQ_2019`'s `n_active_cells`
  criterion.
- `shuffle_events` and `ShuffledDataset` state that `"pseudo_event"` keeps
  each event's own counts next to rows drawn from the pool.

### Reactivation recipes

**New**

- `detect_assemblies(..., component_threshold=)` chooses the eigenvalue
  threshold that sets the number of assemblies. `"marchenko_pastur"` (the
  default, unchanged) is the analytical edge; `"tracy_widom"` adds
  `n ** (-2/3)`, the heuristic margin of Peyrache et al. (2010), which for
  typical recordings sits many null standard deviations above the edge;
  `"bin_shuffle"` and `"circular_shift"` take a
  percentile of the largest eigenvalue of surrogate matrices whose neurons
  are shuffled or rotated in time (Lopes-dos-Santos et al., 2013).
  Surrogate thresholds need `percentile=`, because the paper gives no single
  value (it used the 95th and the 99th), and take `n_shuffles=` (default
  1000, the authors' code) and `rng=`. Circular shifts keep each neuron's
  autocorrelation, so neurons whose rates drift slowly, which the
  Marchenko-Pastur edge calls assemblies, are not. The result records
  `component_threshold` and `surrogate_max_eigenvalues`.
- `ReactivationMethod` records a published reactivation analysis: the
  measure (explained variance or assembly patterns), the time bin, which
  pairs count, how the control and match periods are cut into windows
  (`ReactivationWindows`: length, step, from the start or end, and
  concatenated or clock time), the statistic and the within-session test.
  Unlike the replay recipes, the bin size is applied, because binning is part
  of the statistic. Every value is quoted from the paper in the recipe's
  `notes`, with the choices the paper leaves open.
- `compare_reactivation_methods(spike_times, template_epochs, match_epochs,
  control_epochs, *, reactivation_methods, unit_ids=, unit_groups=,
  pair_mask=, rng=)` applies several recipes to one session and returns one
  row per (method, match window, component): EV, REV, the partial
  correlation and its p-value for EV methods; mean activation strength
  before and after, the share of bins above the control's percentile or
  above each bin's cell-identity shuffles, and activation rates for
  assembly methods; `is_reactivated` for methods with a within-session test
  and `error` for a method that cannot be applied. Each method draws from
  its own random stream, and `table.attrs["rng_entropy"]` reproduces the
  table.
- Recipes in `PUBLISHED_REACTIVATION_METHODS`: `KUDRIMOTI_1999` (100 ms,
  pairs on different tetrodes, last 10 min of rest before, three 10-min
  blocks after, partial-correlation t test), `PENNARTZ_2004` (50 ms, all
  pairs, 10-min clock windows, EV - REV), `TATSUNO_2006` (250 ms, 15-min
  segments, EV averaged over every control segment), `LANSINK_2009` (50 ms,
  cross-region pairs, 20-min blocks of concatenated rest, 10,000 pair-triplet
  bootstrap: reactivated when the 2.5th percentile of EV - REV is above 0),
  `PEYRACHE_2010` (100 ms, PCA, mean R(t) after minus before, share of bins
  above the 99th percentile of rest before and of 1000 per-bin cell-identity
  shuffles), `VAN_DE_VEN_2016` (25 ms, ICA, R(t) on spike trains smoothed with
  a Gaussian of 25 ms / sqrt(12), activations above 5), `GIRI_2019` and
  `GIRI_2024` (250 ms, 15-min windows sliding by 5 min, EV averaged over the
  windows of rest before; pairs on different shanks, or chosen by
  `pair_mask=`). Tang et al. (2017) is not a recipe: its cross-regional PCA
  of a rectangular matrix is not specified.
- `null_reactivation_data(spike_times, match_epochs, *, kind, rng)` replaces
  the spikes of the match period: `"cell_identity"` gives each unit another
  unit's spikes (the period keeps its own co-firing), `"circular_shift"`
  rotates each unit's spikes within each epoch, and `"rate_poisson"` draws
  Poisson spikes at each unit's rate. The published methods call none of
  them reactivation in the tests.
- `simulated_reactivation_session(...)` simulates rest, a task and rest with
  assemblies that fire together during the task and, by `reactivation`,
  during rest after it; rest has population bursts. `rate_change` raises the
  members' rates after the task without any co-firing: the published EV
  methods call this reactivation in every simulated session, and assembly
  activation rises too, the rate confound of Tingley & Peyrache (2020).
- `reactivation_detection_rates(table, *, groups=, confidence=)` gives each
  method's share of rows called reactivated with a Clopper-Pearson interval,
  and the mean of its statistic for methods without a within-session test.

**Documentation**

- New guide, "Comparing reactivation methods":
  the published recipes on one simulated session, what each reports, their
  values on three kinds of null data and on a session without reactivation,
  the rate-change confound that every published method calls reactivation,
  the choice of assembly threshold, and how to run the recipes on your own
  recording.

### Reactivation checks from Tingley & Peyrache (2020)

**New**

- `equalize_firing_rates(control_counts, match_counts, *, rng=)` is the rate
  control of Giri et al. (2019): for each unit, the period in which it fires
  more per bin loses spikes chosen uniformly at random until both periods
  have its lower rate. With periods of equal length each unit's counts are
  equal exactly. Pair correlations grow with firing rate, so this separates
  more co-firing after the task from more firing (Tingley & Peyrache 2020).
- `ReactivationMethod(n_rate_subsamples=)` applies that control inside
  `compare_reactivation_methods`: each pair of control and match windows is
  subsampled this many times, and EV, REV, the partial correlation and its
  p-value are the medians over subsamples, as Giri et al. reported them. On
  a simulated session whose assembly members only fire more after the task,
  Kudrimoti's EV falls from 0.11-0.13 to the level of a session without the
  rate change; with real reactivation it stays above 0.7. `GIRI_2019` keeps
  its main analysis; its notes say where the paper applied the control
  (`dataclasses.replace(GIRI_2019, n_rate_subsamples=100)`).
- `pairwise_activation(spike_counts, template_correlations, *,
  z_score_input=, unit_ids=, template_unit_ids=)` is the reactivation
  strength of Tingley & Peyrache (2020) in its simplest case: each bin's
  z-scored population vector projected on the template's whole correlation
  matrix with a zero diagonal (the "cell-pair coherogram" of their
  supplement). Its mean over a period is the sum over neuron pairs of the
  products of the two periods' correlations, which the tests check against
  `np.corrcoef`; a rank-one template gives `assembly_activation`.

**Documentation**

- The "Comparing reactivation methods" guide
  applies both of Tingley & Peyrache's rate controls to sessions with and
  without reactivation and a rate change. Equal rates bring the rate-change
  EV to the null level and keep real reactivation. Bins of 5 s also stop
  the rate-change session being called reactivated, but only because 240
  bins estimate each correlation too poorly to see it; the member-pair
  excess is unchanged and real EV halves. The guide also compares EV and
  assembly differences at 50, 100 and 250 ms (the assembly rate confound
  grows with the bin) and follows reactivation in time with
  `pairwise_activation`.

### Reactivation measures

The pattern and pair-correlation reactivation measures now compute what the
papers define.

**Breaking**

- `reactivation_strength` is removed. It returned the mean activation
  strength R(t) in the match period divided by its mean in the template
  period, a ratio that neither Peyrache et al. (2009, 2010) nor any other
  paper uses. `assembly_reactivation(control_counts, match_counts, pattern,
  *, percentile=99.0, control_unit_ids=None, match_unit_ids=None)` returns
  an `AssemblyReactivationResult` with the published comparisons of rest
  after a task with rest before it: `mean_activation_difference`, the mean
  R(t) after minus before (the "reactivation strength" of van de Ven et al.
  2016; Peyrache et al. 2009, Fig. 2c), and
  `fraction_above_control_threshold`, the share of post-task bins above the
  99th percentile of the pre-task R(t) (Peyrache et al., 2010). Each period
  is z-scored on its own, so the period means equal `w @ C @ w - 1`. The
  name avoids "reactivation strength", which Peyrache et al. use for R(t)
  itself.
- `ExplainedVarianceResult` gains `p_value` and `n_controls`.

**New**

- `explained_variance_reactivation(..., unit_groups=)` uses only pairs of
  units from different groups: tetrodes, as Kudrimoti et al. (1999) and
  Tatsuno et al. (2006) did, or regions for cross-region pairs (Lansink et
  al., 2009). `pair_mask=` selects pairs by any other rule, such as waveform
  similarity (Giri et al., 2024). `n_pairs` counts the pairs used. A
  missing or NaN group is refused, since NaN compares unequal to every
  group and would pair those units as if on different tetrodes.
- `control_correlations=` takes a list of control periods and partials out
  all of them, as in Kudrimoti et al.'s second experiment. REV is NaN with
  several controls. Tatsuno et al. (2006) and Giri et al. (2019) instead
  averaged single-control EVs over control blocks; the docstring shows how.
- `p_value`: the two-sided t test of the partial correlation with
  `n_pairs - 2 - n_controls` degrees of freedom. Kudrimoti et al. report a
  per-session p-value without naming the test, so this test is inferred. It
  treats pairs that share cells as independent and is anticonservative.

**Documentation**

- REV is credited to Pennartz et al. (2004), who introduced it as a control
  for EV; Kudrimoti et al. (1999) have none.
- The EV docstring notes that Kudrimoti's split-half check (one half of
  running as the control for the other) is not 0 in expectation: with three
  equally noisy measurements of one correlation structure the partial
  correlation is rho / (1 + rho).
- The population-analysis and workflow guides use `assembly_reactivation`,
  show different-tetrode pairs and report the p-value with its caveat.

### Maboudi et al. (2018) replay recipe

- `MABOUDI_2018`: mean posterior mass within 3 cm of the best of 35,000
  random lines, against 5000 column-cycle shuffles at p < 0.01, with at
  least 4 time bins and 4 active cells. The notes list each difference
  from the authors' code (nelpy's `score_Davidson_final_bst_fast`) and how
  to reproduce the code as run.
- `detect_trajectory_radon(..., off_track="bin_median")` scores a time bin
  where the line leaves the track by the median of its single-bin masses,
  as Maboudi et al. did; the default, `"band_median"`, is Davidson et al.'s
  median over a band's mass and is unchanged.
- `detect_trajectory_radon(..., zero_rows="line_median")` accepts all-zero
  posterior rows (time bins without spikes, zeroed by
  `empty_time_bins="zero"`) and scores each by the median of the line's
  band mass over its on-track time bins with spikes, the paper's rule. The
  authors' code computes that median but never adds it, so its empty time
  bins score 0; dropping them reproduces it. The default, `"refuse"`,
  still refuses such rows.
- `detect_trajectory_radon(..., n_lines=35000)` searches lines drawn at
  random over every slope, as nelpy draws them (seeded by `line_seed`),
  instead of the dense grid. At a 3 cm band the dense grid is slow with
  empty time bins: a 200 ms event on a 200 cm track in 2 cm bins took 139 s
  for 5000 shuffles, against 3.5 s with 35,000 random lines. The sinogram
  then holds one score per line. When no drawn line is both within
  `min_speed` to `max_speed` and on the track, it raises a `ValueError`
  that counts the lines failing each condition, instead of an
  `IndexError`.
- The `column_cycle` null takes `null_options={"column_cycle":
  {"exclude_zero_shift": True}}`, and `shuffle_posterior_circular` takes
  `exclude_zero_shift=True`, to draw shifts of 1 to n_bins - 1 bins, as
  nelpy does. The default still draws every shift, 0 included.

### Template matching

Three published tests of whether cells fire in the order of their place
fields, scored from spikes without decoding, as recipes that
`compare_replay_methods` compares with the decoded and rank-order methods.

- `best_sequence_match()` scores an event as Lee & Wilson (2002) did: each
  template cell's burst (spikes < 50 ms apart) is a letter, and the word's
  best (x, y) match to the field order is tested against every ordering of
  its letters (exact up to 10 letters, then 100,000 random orderings). It
  reproduces the paper's example (325789A: a (6, 0) match, p = 13/5040).
  `burst_onset_times()` and `spike_words(spike_times, *, max_isi,
  word_gap)` cut spike trains into letters and words whose intervals can
  be scored as candidate events. The gap that ends a word is `word_gap`,
  not `max_gap`, which elsewhere names the calibrated interval-gap
  tolerance (default 1 s).
- `sequence_matching_index()` scores an event as Ji & Wilson (2007) did:
  one firing time per active cell (the peak of its spikes smoothed with a
  180 ms Gaussian) and the matching index of their order, with an exact
  p-value for every number of cells. It reproduces Supplementary Table 1,
  except that the paper's sampled 14-cell cutoff (30 opposite pairs) is
  p = 0.0505 exactly, so those frames are not replay here.
- `TemplateMatchMethod`, `detect_template_match_replay()` and the recipes
  `LEE_WILSON_2002` (p <= 1/24, inclusive) and `JI_WILSON_2007` (p < 0.05,
  the template with the larger index) in `PUBLISHED_METHODS`.
  `matched_alpha` and `apply_alpha` take them; their p-values are exact and
  discrete, so matched alphas move in steps.
- `template_match_dataset_test()` runs the papers' data-set tests: Lee &
  Wilson's binomial Z of pairs, triplets and low-probability words (their
  35 of 270 gives Z = 7.2) with 1000 template shuffles, and Ji & Wilson's
  chance and template-shuffle significance of the number of replaying
  frames, reassigning frames to templates on every shuffle. Letters at the
  same time are ordered against each shuffled template as against the real
  one, so a tie never helps a match in the shuffles either. Exact
  probabilities score each distinct word once and share a computation
  between a pattern and its mirror, so shuffles of ten-letter words with
  repeated cells take about a minute rather than hours (still exact).
- `recurring_spike_sequences()`, `recurring_sequences_significance()`,
  `surrogate_spike_trains()` and `RecurringSequenceMethod` with
  `NADASDY_1999`: the session-level search for recurring spike sequences of
  Nádasdy et al. (1999). The recipe compares with across-train surrogates,
  the paper's test in all five rats, so it runs on sleep without theta
  peaks; interval-shuffle, 0-50 ms jitter and theta-phase surrogates, the
  paper's one-rat check during running, can be added. Across-train
  surrogates give every cell the same rate, so add `"isi_shuffle"` when
  the cells' rates differ. The paper leaves the match
  tolerance, extra spikes and the smallest sequence unstated; the readings
  are in the recipe's notes. A cell's template spikes each need their own
  spike of that cell in a repeat, so one spike cannot match two of them. It has no per-event verdict and is not in
  `PUBLISHED_METHODS`; the paper's joint-probability-map comparison of
  sleep and running is not implemented.

### Walls thinner than a bin keep the bins beside them apart

A slit, hole or concave corner of the arena's outline that lay inside one
of two neighboring cells, rather than on the side they share, left the two
bins connected. A 0.5 cm wall in 2 cm bins gave a geodesic distance of 4 cm
between bins on either side instead of the ~54 cm path around its end, and
paths, smoothing and decoding passed through it. Environments whose
outline has no such feature are unchanged.

**Fixes**

- Each bin stands for the piece of its cell inside the arena that holds
  its center, and two neighboring bins stay connected only where their
  pieces meet along their shared side (or, for corner neighbors, at their
  shared corner). This applies to grids, hexagons, rebinned grids and
  rotated environments. Among the built-in mazes it closes one diagonal
  pair in the Hamlet maze at 2 cm bins (two at 4 cm) and one in the rat
  HexMaze, all corner cuts through a third bin; at 8 cm bins the Hampton
  Court maze no longer has 197 neighbor pairs across its partitions.
- A position computed onto a slanted outline that rounds a few units in the
  last place outside it is now inside (`Environment.contains`, `bin_at`
  and every lookup). Lookup, ray casts and the simulated walker share one
  on-boundary tolerance, so `simulate_trajectory_ou` no longer needs its
  own rule for a `start_position` on a wall.
- Lap trajectories between planar cells follow the shortest route inside
  the two bins' pieces. On the Hampton Court maze 12 of 771 diagonal steps
  along the outline lengthen by up to 0.09 cm, because they no longer cut
  through a third bin; other seeded laps move by at most 3e-6 cm.

**Removed**

- The Hampton Court and repeated T-maze factories no longer warn that
  `bin_size` is coarser than their thinnest wall: bins can no longer join
  through it.

### Faster simulations and validation

A cleanup of `neurospatial.simulation` shares work that does not depend on
the cell, and fixes two places where simulated cells ignored a wall.
Seeded sessions with uniform field coverage in 2-D get new field centers;
other seeded simulations give the same spikes as before.

- `generate_population_spikes` computes each population's gaze points
  (spatial-view cells), wall distances (border cells) and geodesic bin
  lookups (geodesic place and object-vector cells) once instead of once
  per cell. Four spatial-view cells at 10⁵ samples take 0.47 s instead of
  1.5 s.
- Boundary-vector rays are cast about 2.4 times faster in walled mazes,
  and spatial-view cells with `require_visibility=True` (and viewsheds)
  build their sight-line walls once instead of once per sample.
- `validate_simulation` and `plot_session_summary` estimate every cell's
  rate map in one `compute_spatial_rates` call; validating 50 cells is
  about 20 times faster. Importing `neurospatial.simulation` no longer
  loads `scipy.stats`.
- A boundary-vector cell's memory no longer grows with each cell: at
  3 × 10⁵ samples a cell needs 50 MB beyond the shared rays instead of
  870 MB.

**Fixes**

- Uniform field coverage in 2-D keeps centers clear of declared internal
  walls. The distance to a wall used to be measured to the edge of the
  bins only, straight through internal walls, so in a box split by a
  70 cm wall 6 of 40 field centers sat within 5 cm of it. Centers now
  keep the same clearance from internal walls as from the outline, and
  in mazes no center sits closer to a wall than before.
- A boundary-vector cell at a position exactly on a wall fired at its
  baseline: rays leaving the floor from there saw no wall. They now meet
  it at distance 0, as `compute_boundary_distances` measures, so the rate
  on the wall equals the rate just inside it.

**Breaking changes**

- `simulate_trajectory_sinusoidal` no longer takes `seed`, which never
  changed its output.
- The session and example functions refuse NaN durations, sizes and
  spacings, and counts that are not positive integers. A NaN
  `grid_spacing` used to build grid cells with NaN spacing.
- Head-direction and boundary-vector `ground_truth` report a preferred
  direction of exactly −π as +π, the package's (−π, π] convention.

### Pairwise-order replay test (Gupta et al. 2010)

Gupta et al. (2010) detected replay without decoding: every pair of spikes
less than 80 ms apart adds +1 when the two cells fire in the order of their
place fields along the lap and -1 against it. `neurospatial.replay` now
computes this score and applies the published test.

**New**

- `pairwise_order_score()`: the summed pair score of one event on one
  template, forward or backward, with the number of pairs compared, the
  active cells and the field each cell takes. Fields are runs of bins above
  5% of the highest rate of any cell, merged across one-bin gaps, placed at
  their rate-weighted center (or peak). A cell with several fields takes,
  for all its spikes, the field that makes the score largest, found
  exactly; an event whose multi-field cells give more than 65,536
  combinations is refused.
- `pairwise_order_significance()`: the score against 300 permutations of
  the scored spikes' times (each cell keeps its spikes' count) and 300
  permutations of the field sets among the cells with a field, active or
  not, each re-maximized; cells without a field stay unscored, so they
  change neither the score nor its shuffles. p = (k + 1) / (n + 1) per
  null, and the event must beat both.
- `PairwiseOrderMethod`, `detect_pairwise_order_replay()` and the recipe
  `GUPTA_2010`: every template (pass a mapping of rate maps, one per lap)
  is tested forward and backward, and the test with the smallest p-value
  is reported, without a correction, as in the paper; the score is negative
  for a backward sequence, and so are its `z_scores`, one per null (the
  `z_score[...]` columns of `compare_replay_methods`). At least 3 active
  cells. The recipe's notes list
  the readings taken where the paper is silent and the steps not applied
  (the session scan for events, the 80 cm detection limit, which the paper
  dropped for significance, and the merging of central-stem replays).
- `compare_replay_methods()` runs pairwise-order methods with the
  rank-order ones, from `spike_times`, `encoding_models` and `dt`; an event
  whose field search is too large gets an `error` row.

### Widloski & Foster (2025): trajectory quantities tested against shuffles

- `WIDLOSKI_FOSTER_2025`: the candidates of `WIDLOSKI_FOSTER_2022`, each
  decoded again 100 times with the rate maps permuted across all place
  cells (`"unit_identity"`). Its mean posterior spread and its mean
  center-of-mass jump must each have p = (k + 1) / 101 < 0.05 against the
  shuffles, as in the authors' per-event test. The notes say why leaving
  out zero jumps, as the code does, does not change the p-value, and that
  the bugs found in the deposited code are in the session-level chance
  script, not in this test.
- `ReplayMethod.tested_quantities` tests scalar `TrajectoryMetrics` of the
  tested rows against every null, in a stated tail, such as
  `{"mean_spread": "less", "mean_mean_jump": "less"}`. Each quantity's
  p-value is the largest over the nulls, and the event's `p_value` is the
  largest over the quantities and the score's test. Every test draws the
  same shuffles from one seed. A shuffle is the tested rows shuffled or
  decoded again; the segmentation is not run on it. With
  `choose="any"`, the segments that meet the segment criteria are tested
  from the longest down and the first significant one is reported.
  `empty_time_bins="zero"`, `template_choice="max_score"` and a score
  with `choose="any"` are refused.
- `ReplayDetectionResult.tested_values` and `tested_p_values`; `summary()`
  and `compare_replay_methods` add each quantity's value and
  `p_value[quantity]` columns.
- `TrajectoryMetrics.mean_spread` and `mean_mean_jump`: the mean posterior
  spread over time bins and the mean center-of-mass jump between
  consecutive time bins (NaN with one time bin). They are also criterion
  quantities.

### More published replay recipes

Twelve more recipes in `neurospatial.replay.methods`, each with the paper's
values, its decoding settings for reference, and notes on every value the
paper leaves open and the reading taken here:

- `WIKENHEISER_REDISH_2013`: `fit_circular_sequence` on a circular track
  against time-bin permutations (10,000, Karlsson & Frank's count; the
  paper gives none), time bins without spikes dropped, at least 3 active
  cells and 5 spikes.
- `OLAFSDOTTIR_2015`: line search with a 20 cm band at 2-50 m/s against
  1,000 cell-identity shuffles, p < 0.05, at least 7 active cells; time
  bins without spikes kept (not stated; the lab's later rule, dropping
  them, is one `dataclasses.replace` away).
- `OLAFSDOTTIR_2016`: `OLAFSDOTTIR_2017` with p < 0.2, kept empty time
  bins, at least 15% of the place cells active, and the running direction
  with the smaller p-value (`template_choice="smallest_p"`).
- `JADHAV_2016`, `TANG_2017`, `SHIN_2019`: Karlsson & Frank's sampled
  regression on the four W-track trajectories, keeping the trajectory with
  the smallest p-value; 500, 10,000 and 1,500 shuffles, at least 4, 5 and
  5 active cells.
- `YAMAMOTO_TONEGAWA_2017`: Davidson's line search against 2,000
  column-cycle shuffles at p < 0.05. The paper states little else; the
  notes list each value taken from Davidson et al.
- `FAROOQ_2019`: the signed weighted correlation against 500 time-bin
  permutations, two-sided at 0.05, at least 5 active cells.
- `MUESSIG_2019`: line search with a 12.5 cm half-width band (the paper's
  "25 cm wide"), speeds from 0 to 25 m/s, wrapping around a square track
  (`wrap=True`), the largest score over clockwise and counterclockwise
  decodes in the event and in each of 500 cell-identity shuffles
  (`template_choice="max_score"`).
- `BUSH_2022`: line search with a 15 cm half-width band (the paper's "30cm"
  width read as the full width; the notes give the 30 cm half-width
  reading) at 1-50 m/s on
  time bins with spikes, against 100 shuffles of the active cells'
  identities (`null_options={"unit_identity": {"active_only": True}}`), at
  least 5 active cells and 15% of the cells.
- `HARVEY_2023`: |weighted correlation| with empty time bins zeroed,
  against 1,000 column-cycle shuffles, at least 5 active cells and at most
  half the time bins empty (`"empty_fraction"`).
- `LIU_2023`: line search with a 22.5 cm band over lines that start and
  end on the track (`line_ends="on_track"`, as the authors' code), against
  500 column-cycle shuffles.
- `KARLSSON_FRANK_2009` notes that Carr et al. (2012) used it, and
  `WU_2017` that Mou et al. (2022) did.
- The user guide's replay page names the recipes that choose among
  templates and how to build a closed-loop track for the circular ones.

### New replay nulls

- The `unit_identity` null takes `null_options={"unit_identity":
  {"active_only": True}}` to permute only the cells active in the event
  (Bush et al. 2022: "shuffled the identity of active cells within each
  event"), and `shuffle_cell_identity(..., active_only=True)` does the
  same. The default still permutes every cell.

- `shuffle_posterior_weighted_circular(env, posterior, peak_weights,
  edge_exclusion=)` is now the weighted circular shift of Farooq et al.
  (2019): each time bin's peak is moved to a position drawn from
  `peak_weights` (the session's mean decoded posterior) and the whole row
  is rolled there; no peak lands within `edge_exclusion` (a distance along
  the track; Farooq used 10 cm) of either end. The old function drew its
  shifts uniformly, weighted nothing, and limited them only for peaks that
  started near an end; `edge_buffer` is gone.
- `shuffle_spike_counts_uniform(spike_counts)` spreads each cell's spikes in
  an event uniformly over its time bins, keeping the cell's count: the
  "spike jittering" of Stella et al. (2019) on equal time bins.
- `replay_significance(nulls="spike_time_uniform")` redraws each cell's
  spikes uniformly over the event and decodes the event again (Stella et
  al. 2019). It needs the decoding inputs, refuses time bins closer than
  `dt` (overlapping windows share spikes) or further apart (a gap is part
  of the event that could receive no spikes; `"spike_train_circular"`
  refuses gaps too, since a shift by one time bin would then not be one
  time step), and with `empty_time_bins="zero"` each shuffle zeroes its own
  empty time bins.
- `replay_significance(nulls="column_cycle_weighted")` runs Farooq et al.'s
  weighted circular shift, with peaks drawn from
  `pseudo_event_pool.mean(axis=0)`. Its edge exclusion is set with the new
  `null_options={"column_cycle_weighted": {"edge_exclusion": 10.0}}`.
  `ReplayMethod` has a matching `null_options` field, checked when the
  method is made (known nulls of the method, options they take) and
  forwarded by `detect_replay`; `compare_replay_methods` builds the pool
  for it as for the pseudo-event null.
- `ReplayMethod` refuses `empty_time_bins="drop"` with
  `"spike_train_circular"` or `"spike_time_uniform"`: after the drop they
  would spread spikes over the kept time bins only, and their shuffles have
  new empty time bins that cannot be dropped. Use `"zero"`. A method with a
  score also refuses them with a `segmentation`: the score is tested on the
  segment's rows, so they would move spikes within the segment only. A
  segment-detection test (`score=None`) still draws them over the event.
- `null_events(kind="poisson")` is renamed `kind="spike_time_uniform"`: it
  keeps each cell's count and redraws the spike times, Stella et al.'s
  spike jittering, not the papers' Poisson surrogate. The new
  `kind="rate_poisson"` is that surrogate: each cell's count in a null
  event is Poisson(rate x duration), with the cell's rate pooled over all
  `intervals` (as in nelpy), so it does not keep the event's own count.
  Grosmark & Buzsáki estimated rates per behavioral epoch and running
  direction: call `null_events` once per group.
- The `time_bin_permutation` docs say it is the "time swap" of Silva et al.
  (2015) and Maboudi et al. (2018) and the "time-bin shuffle" of Grosmark &
  Buzsáki (2016) and Farooq et al. (2019).

**Breaking changes**

- `shuffle_posterior_weighted_circular` takes a new positional
  `peak_weights` argument after `posterior` and no longer takes
  `edge_buffer`: pass the session's mean decoded posterior, and
  `edge_exclusion=` for the distance kept from the track's ends.
- `null_events(kind="poisson")` is now `kind="spike_time_uniform"` (see
  above); `kind="poisson"` is refused.

### Template choices

- `ReplayMethod(template_choice="smallest_p")` tests every template of an
  event, as `detect_replay(..., template=name)` would, with the method's
  score, nulls and criteria, and reports the template with the smallest
  p-value and its verdict (Jadhav et al. 2016; Tang et al. 2017; Shin et
  al. 2019: the replayed trajectory of the four W-track trajectories;
  Ólafsdóttir et al. 2016: the running direction with the lower p). As in
  those papers, the p-value is not corrected for the number of templates,
  so with `k` templates an event without replay is called replay up to
  `1 - (1 - alpha)**k` of the time. A tie goes to the first template in the
  decode's order. The event can be a joint decode or the templates decoded
  separately; the method needs nulls.
- `ReplayMethod(template_choice="max_score")` follows Muessig et al.
  (2019): for templates decoded separately (each with `decode_position` on
  its own rate maps), the event's score is the largest over the templates,
  and each shuffle's score is the largest over the templates' shuffles,
  each template shuffled independently, not yoked to the template that
  fits the event best (Silva et al. 2015). Comparing the event's largest
  score with one template's shuffles instead calls about `1 - (1 -
  alpha)**2` of random events replay with two templates; the maximum
  inside every shuffle keeps the rate at `alpha`. The method needs a score
  and nulls with `alternative="greater"`, and refuses a segmentation,
  template criteria and the pseudo-event null.
- Separately decoded templates are passed as a mapping of template name to
  posterior to `detect_replay` and `replay_significance`, or to
  `DecodingResult` in `compare_replay_methods`, with `encoding_models` (and
  optionally `prior` or `env`) keyed alike. `replay_significance` then tests
  the largest score over the templates, and its result's new `template`
  attribute names the template with the largest score.
- Each template tested by either choice draws from its own random stream,
  derived from `rng` and the template's name, so results are reproducible
  and do not depend on the order of the templates. `compare_replay_methods`
  records the chosen template in its `template` column.

### Line search options

- `detect_trajectory_radon(..., wrap=True)` searches lines on a closed-loop
  track, such as a circular or square track (Muessig et al. 2019): positions
  are read along the track modulo the loop's length, so a line and its band
  wrap across the seam where the end of the track meets its start, and a
  sweep across the seam scores as it would anywhere else on the loop. The
  track must be a loop built with `Environment.from_graph`, whose last
  segment in `edge_order` ends at the node where the first starts, with no
  `edge_spacing` (a gap would count as loop length at each corner but not
  at the seam); an open track, a loop with `edge_spacing`, a band of half
  the loop or more, and `line_ends="on_track"` are refused.
- `detect_trajectory_radon(..., line_ends="on_track")` searches only lines
  that are on the track at the event's first and last time bins (Liu et al.
  2023, after `FindReplayScore` of ayalab1/neurocode), so the speed is
  bounded by the track's length over the event's duration; `max_speed=None`
  then sets no further bound. Band beyond an end of the track holds the
  time bin's median posterior density, and each time bin's band mass is
  capped at 1. The default, `line_ends="any"`, is the search of Davidson et
  al. (2009) and is unchanged.
- `replay_significance` takes both options in `score_options` and scores
  shuffles with the same line family.

### Circular-track replay score

- `fit_circular_sequence(env, posterior, times)` scores a decoded event on a
  circular track as Wikenheiser & Redish (2013) did: the circular mean of
  each time bin's posterior, the steps between successive time bins taken
  the short way around the loop, and a line fit to their cumulative sum on
  time. A sequence that runs through the point where the loop's linear
  position starts again is scored whole; a line along the linear position
  breaks there. `CircularSequenceResult` holds the R² (the score), the
  replay speed around the loop in environment units per second (`slope`,
  whose sign is the direction relative to the track's `edge_order`), the
  slope in radians per second, and each time bin's decoded and cumulative
  angle. A decode that never moves has R² NaN.
- A circular track is a track whose `edge_order` runs once around a loop,
  head to tail, with no `edge_spacing`: `Environment.from_graph` on a cycle
  graph. Other environments are refused with how to build one.
- The paper leaves several choices unstated; the docstring lists the
  readings made here (steps wrapped to (−π, π], one fitted point per time
  bin starting at 0, regression on time rather than bin number, R² as the
  tested statistic).
- `replay_significance` scores `fit_circular_sequence` shuffles in batches,
  about 100 times faster than one call per shuffle (10,000 time-bin
  permutations of a 15-bin event in under 0.1 s).
- New `ReplayCriterion` quantity `"n_spikes"`: the event's total spike count
  over all cells, for the "at least 5 spikes" candidate rule of Wikenheiser
  & Redish. It accepts spike counts summed over cells.

### Replay scoring robustness

- Rank-order field peaks and centers ignore bins outside a rate result's
  `spatial_support`: a finite rate where the animal never went could place
  a field there and reverse the event's correlation.
- The exact Spearman bound `2 / n!` no longer overflows for 171 or more
  spike-time pairs (`FOSTER_WILSON_2006` with every spike).
- One template's share of a joint decode is scored as the posterior given
  the template (rows divided by their sums) for every score except the
  weighted correlation with `row_normalization="none"`, which uses the
  joint weights; `WU_2017` or a line search with `template=` refused the
  share's rows, which sum to the template's probability. Nulls that decode
  again condition each shuffle the same way.
- A sampled score of a method without shuffles draws from the method's
  seed, so `rng` and `table.attrs["rng_entropy"]` reproduce it.
- `compare_replay_methods` refuses an event decoded on an environment that
  differs from `env`; distances were read on the wrong bins.

- `detect_replay`, `compare_replay_methods` and `event_properties` compare
  environments with the same check as decoding: coordinate system, units,
  cells and connectivity. `event_properties` used to measure an event on
  the `env` it was given without comparing it to the decode's environment,
  and a track paired with a 2-D arena of as many bins failed with a
  broadcasting error.

- An event whose score is undefined, such as the R² of a decoded position
  that never changes, no longer stops `compare_replay_methods` for every
  event. When the method's verdict uses the score (through its nulls or a
  score criterion), `detect_replay` gives it no verdict (`is_replay` and
  every criterion False, score and p-value NaN), and the table row has the
  `error` "score undefined (e.g. the decoded position does not change)".
  Criteria that do not read the score still decide otherwise. An event
  whose score is defined but whose every shuffle of one null is undefined
  also gets no verdict, with the `error` "every shuffle of a null has an
  undefined score", instead of stopping the run.
- The weighted correlation treats a variance at round-off level as no
  variation. With all of the posterior mass in one time bin, it used to
  return 0 or NaN depending on the bin's time. A method that drops or zeroes
  time bins without spikes now gets the `error` "fewer than two time bins
  with spikes to score" for an event with fewer than two.
- Shuffles whose score is undefined are still left out of the p-value, and
  now also out of the z-score: one undefined shuffle no longer makes
  `compute_shuffle_zscore` NaN. `ReplaySignificanceResult.n_shuffles_used`
  gives the shuffles each null counts. `ReplayDetectionResult` and the
  `compare_replay_methods` table have `n_shuffles_used`, the smallest over the
  method's nulls (NaN without shuffles). The warning names the null, and from
  `compare_replay_methods` also the event and the method.
- Spike counts summed over cells, shape `(n_time_bins,)`, are refused by
  `event_properties` and by `detect_replay` methods that count active cells;
  they counted every event as one active cell.
- A prior with one row per time bin is cut with the time bins a method tests
  (its segment, or the time bins with spikes) before the shuffles decode
  again.
- In `compare_replay_methods`: rows with an `error` have every `passes[...]`
  of their method False instead of NaN; spike counts and `valid_time_bins`
  must have one row per time bin of their event, for every method;
  `table.attrs["rng_entropy"]` holds the seed of the run, so passing it as
  `rng` reproduces a run made with `rng=None`; and a pooled SSI method whose
  threshold lies beyond the SSI grid says so in `error`.
- `replay_significance` refuses a custom score whose signature cannot be
  read, instead of running it without the seeded `rng`.
  read, instead of running it without the seeded `rng`; `ReplayMethod`
  refuses it when the method is made.

### Replay recipe validation

- `ReplaySignificanceResult` can be pickled and deep-copied; its
  `shuffles` stay read-only. Its `summary()` works for a custom `score=`
  whose result has only a `score`.
- `ReplayMethod`, `ReplaySegmentation`, `ArmReplayMethod` and
  `ReplayDetectionResult` pickle every field by name, so no setting is
  reset when a copy is rebuilt.
- `ReplayCriterion` refuses a threshold that is not a finite number (NaN,
  a string, a bool) and an `absolute` that is not True or False.
- `ReplayMethod` refuses two criteria with the same label, such as
  thresholds 2.0 and 2.000001 on one quantity: results are keyed by label,
  so one criterion overwrote the other and the verdict depended on their
  order.
- `ReplayMethod` checks its settings when it is made rather than partway
  through `detect_replay`:
  - a method without nulls, criteria or a segmentation is refused, since
    it would call every event replay;
  - criteria must test a quantity of an event: `"score"`,
    `"n_active_cells"`, `"active_fraction"`, a `segment_*` or template
    quantity, or a scalar of `TrajectoryMetrics`. A typo, a per-time-bin
    array such as `"map_jumps"` or a method name is refused;
  - `score` must be callable, and `score_options` must be options it
    takes;
  - `n_shuffles` must be an integer (NumPy integers included), not 2.5 or
    `"99"`;
  - `nulls="column_cycle"` is one null, as in `replay_significance`, and a
    null named twice is refused.
- `ReplaySegmentation` ties each `relative_to` scale to the options it
  fits: `"track_length"` to the distances `max_jump`, `max_spread`,
  `merge_max_distance` and `min_dispersion`, and `"chance"` to
  `min_peak_probability`. `relative_to={"max_jump": "chance"}` gave a
  maximum jump of the distance over `n_bins`. Option values are checked
  as `replay_segments` checks them (a negative `max_jump`, an unknown
  `method`, a non-integer `min_time_bins`) when the segmentation is made.
- `WeightedCorrelationResult`, `LinearFitResult` and
  `RankOrderSignificanceResult` compare equal only to themselves, like
  every other replay result. Compare their fields to compare values.
- `ArmReplayMethod` refuses a bool or a string for its numeric settings;
  `peak_threshold=True` passed as 1.

### Published replay methods as comparable recipes

`neurospatial.replay.methods` holds published replay tests as explicit
recipes, `ReplayMethod`. Each records:

- the score and its options;
- the shuffles, number of shuffles, α and test side;
- how time bins without spikes are handled;
- the criteria thresholds;
- the paper's decoding settings, for reference;
- notes on choices the paper leaves open and on reference-code bugs not
  reproduced.

The recipes are `DAVIDSON_2009`, `KARLSSON_FRANK_2009`, `SILVA_2015`,
`WU_2017`, `MICHON_2019` and `TIROLE_2022`.

- `detect_replay(env, posterior, times, replay_method=...)` applies one
  method to one decoded event. It returns `ReplayDetectionResult`: the
  verdict, score, largest p-value and each criterion.
- `compare_replay_methods(env, events, replay_methods=...)` applies several
  methods to several decoded events and returns a table with one row per
  (event, method). The pseudo-event null draws from every candidate event, as
  Davidson et al. (2009) and Michon et al. (2019) did. Each (event, method)
  pair has its own random stream, so adding or reordering methods does not
  change the other results. An event with fewer than two time bins to score
  gets a row with an `error`, and `is_replay` is False.
- `replay_significance` and `detect_replay` test one template's share of a
  joint decode: pass the share, `decode_jointly(...).joint(name)`, every
  template's rate maps as `encoding_models` and `template=name`. Shuffled
  counts and rate maps are then decoded jointly too, as Tirole et al. (2022)
  normalized the posterior across both tracks.
- Methods are compared on the same decoded posterior, so differences come from
  the replay test alone. Decoding settings are recorded, not enforced.
- New `replay_significance(..., empty_time_bins="zero")` sets the posterior of
  time bins without spikes to zero in the event and in every shuffle, as the
  Bendor-lab analyses do. Each shuffle zeroes the time bins empty in its own
  counts. The Bendor-lab code zeroes the original event's empty time bins in
  shuffles that move them, which is not reproduced.

### Null data for replay false-positive rates

New functions in `neurospatial.replay` make events without replay, to
measure each method's false-positive rate on several kinds of null data:

- `null_events(spike_times, intervals, kind=, n_copies=, cells=)` copies
  real candidate events and breaks their order in one of four ways. Only
  the `cells` you select are randomized, for example the decoder's place
  cells; the rest keep their spikes:
  - `"cell_identity"`: spike trains reassigned to cells at random
    (Takigawa et al. 2024);
  - `"spike_shift"`: each cell's spikes shifted circularly within the
    event;
  - `"spike_time_uniform"`: each cell keeps its count, with spikes placed
    at random (Stella et al. 2019);
  - `"rate_poisson"`: each cell's count is drawn from its mean rate over
    all the intervals, with spikes placed at random (the Poisson surrogates
    of Silva et al. 2015, Grosmark & Buzsáki 2016 and Farooq et al. 2019);
    the event's own counts are not kept.

  Overlapping intervals are refused: their shared spikes would be copied
  into two null events.
- `simulated_null_events(env, encoding_models, n_events=, kind=)`
  simulates random or stationary events. Stationary events are placed at
  random along the track.
- The notes say what each kind keeps and breaks, and which methods' own
  shuffles each kind repeats. A null that repeats a method's own shuffle
  underestimates that method's false-positive rate (Takigawa et al. 2024).
  Score null events in their own `compare_replay_methods` call.
- Both return `NullSpikeData`: spike trains laid out like a session, one
  interval per null event. Decode them exactly as the real events, for
  example with the new `decode_intervals`.
- `decode_intervals(env, spike_times, intervals, encoding_models, dt=)`
  decodes each interval in non-overlapping time bins of width `dt`.

### User guide: Comparing replay methods

A new guide, `docs/user-guide/replay-methods.md`, applies five published
replay methods to the same decoded events (simulated sweeps, stationary
and random events). It then:

- measures each method's false-positive rate on cell-identity, spike-shift
  and uniform-spike-time copies of the events, broken down by active cells;
- compares the methods at a matched false-positive rate;
- shows how to run the same steps on your own recording.

The guide shows where methods fail differently. Davidson et al.'s line search
calls stationary and spike-shift events replay. Correlation and rank-order
tests call short, jumpy random events replay.

### Replay methods at a matched false-positive rate

Methods with the same nominal α call different shares of null events
replay. Takigawa et al. (2024) compared methods at the α that gives each
one the same false-positive rate. Two new functions in
`neurospatial.replay` do this. It is one option among several and is not
the default.

- `matched_alpha(null_table, replay_methods=, target=0.05)` finds, for each
  method, the largest α at which at most `target` of the null events are
  called replay. It also reports the method's rate at its own α. The α is
  computed exactly from the p-values, not read off a grid, so the rate never
  exceeds the target. `groups=` matches each kind of null data or each
  session separately. Warnings say when the matched α is the smallest
  p-value the shuffles can give, `1 / (n_shuffles + 1)` or twice that for
  a two-sided test (run more shuffles), when there are too
  few null events for the target, and when no α holds the rate: then α is
  NaN.
- `apply_alpha(table, alpha=, replay_methods=)` gives the table's verdicts
  at new α values from its p-values and criteria, without running the
  shuffles again. The verdicts are the same as running the method with
  `dataclasses.replace(method, alpha=...)` and the same `rng`.
- Only methods that test a p-value against α can be matched. Methods
  without shuffles, the arm methods and Chenani et al.'s pooled SSI test
  are refused, with their names. A rank-order method that chose among
  several templates (Diba & Buzsáki 2007 with both running directions) is
  matched: it picks the template by active cells and |rho|, not by α.
- Both functions refuse a table whose verdicts do not follow from the
  given methods' p-values, criteria and α.

### Calibrating replay methods on comparison tables

New `neurospatial.replay.calibration` summarizes the table of
`compare_replay_methods`:

- `event_properties(env, events, spike_counts=, template=, dt=)` measures
  each event:
  - time bins, duration, and with `dt` the window duration;
  - mean peak posterior;
  - mean posterior spread, which does not depend on bin size;
  - MAP path length;
  - `map_range_fraction`, the fraction of the track's length the MAP
    position spans;
  - active cells, spikes, spikes per active cell, and the fraction of empty
    time bins.

  A joint decode is summed over templates on one environment, or measured
  on one template's share with `template=`.
- `detection_rates(table, properties=, by=, groups=, errors=)` gives each
  method's share of events called replay, with an exact binomial interval.
  On null data this is the false-positive rate; on simulated replays, the
  sensitivity.
  - It can be split by bins of event properties (`by=`) and by table
    columns such as the kind of null data or the session (`groups=`).
    Every combination is reported. A missing `groups` value forms its own
    group, as in `matched_alpha` and `method_agreement`.
  - `properties=` joins on the `groups` and `event` when it has the
    `groups` columns. Several concatenated tables each number their events
    from 0, so their properties must have the `groups` columns; without
    them they are refused rather than joined to another table's events.
  - An event that falls in no bin is refused rather than dropped.
  - Events a method could not score count as not replay by default, so
    every method's rate covers the same events. `errors="exclude"` gives
    the rate among the events each method scored.
- `method_agreement(table, groups=, errors=)` counts, for every pair of
  methods, how often both, one or neither called an event replay, with raw
  agreement and Cohen's kappa.

### Berners-Lee et al. (2021) arm replay

`BERNERS_LEE_2021` follows the authors' code
(`make_singleandjointreplay_fromPosterior.m`).

- **Subregions.** Every run of an arm's smoothed peak posterior that stays
  above 4 × chance for at least 11 windows becomes a subregion; runs fewer
  than 11 steps apart merge.
- **Single-arm replays** need |weighted correlation| > 0.3 and a posterior
  mean covering more than half the arm.
- **Joint replays.** The strongest pair of single-arm replays with
  |weighted correlation| above 0.3 is reported. The paper's non-overlap
  condition is not checked, as in the code. Without a pair, the strongest
  single-arm replay is reported.
- **Fallback.** Without either, an arm that stayed above threshold is still
  an arm-replay, as the paper defines it. `criteria["sequence"]` is False
  for these, and in simulations they made up 40–70% of single-arm
  outcomes.
- **Checked against the code.** A port of the authors' code, with its
  merge corrected, gives the same outcome on all 24,000 simulated events.
- **Code quirks not reproduced:** the code drops the end of a chain of
  three or more merged runs, and pads each event by 20 ms on each side.
  Both are documented in the notes.

`ArmReplayMethod` gains the options this needs:

- `subregions="runs"` with `merge_max_gap` (inclusive);
- `coverage="mean_range"`;
- `joint="strongest_pair"`;
- `joint_same_sign`, which now works with either joint rule;
- `arm_fallback`.

### Single-arm and joint-arm replay on a maze: Wu & Foster (2014)

On a maze, a replay may run along one arm or cross the junction into
another.

- New `detect_arm_replay(env, posterior, times, arms=...,
  arm_replay_method=...)` classifies one decoded event. `arms` maps each arm
  to its bins, ordered from the junction outward; contiguity and
  orientation are checked. The result's `template`
  names the replayed arm (`"left"`), several arms (`"center,left"`), or a
  pair (`"center+left"`).
- `ArmReplayMethod` records the thresholds.
- `WU_FOSTER_2014` follows the paper:
  - Each arm's subregion lies around the largest peak of its peak
    posterior, smoothed with a 10 ms Gaussian, while that peak stays above
    5 × chance.
  - A single arm is a replay when its subregion lasts at least 50 ms,
    covers more than 50% of the arm, and has |weighted correlation| > 0.5.
  - A pair of arms is a joint replay when its subregion, along the path
    through the junction, has |weighted correlation| > 0.5, both arms meet
    the length and coverage rules, and both arms' correlations have the
    joint's sign along the path.
  - Exclusivity follows the paper: a joint replay is reported only when no
    other pair is one, and single-arm replays only when no pair is one.
- `compare_replay_methods(..., arms=)` includes arm methods in the
  comparison table.

### Ólafsdóttir et al. (2017) line-fit recipe; minimum speed in the line search

- `OLAFSDOTTIR_2017`: the replay line search with a 30 cm band, speeds of
  2–50 m/s in either direction, and time bins without spikes dropped. The
  event is tested against 100 rate-map rotations decoded again, at
  p < 0.025, with more than 5 and at least 15% of the place cells active.
  The notes give where this differs from the paper: zero shifts are kept,
  the 97.5th-percentile rule differs by one shuffle from p < 0.025, and
  off-track time bins take Davidson's median rather than 0.
- `detect_trajectory_radon(..., min_speed=)` leaves out trajectories slower
  than `min_speed`, in either direction. Their sinogram entries are NaN.
  Shuffle tests via `replay_significance` use the same search. A
  `min_speed` above every searched speed is refused.

### Weighted-correlation recipes: Ambrose 2016, Grosmark 2016, Berners-Lee 2022

Three more recipes score the posterior's weighted correlation:

- `AMBROSE_2016`: |weighted correlation| > 0.6. The paper's Monte Carlo
  test was a robustness check, not the definition; the notes describe it.
- `GROSMARK_2016`: |r| against 1,000 circular place-field shuffles, decoded
  again, with at least max(5, 10% of the cells) active. The paper gives no
  per-event α or test side; 0.05 on |r| is read from Fig. S5C.
- `BERNERS_LEE_2022`: |weighted correlation| > 0.6 and a maximum MAP jump
  below 0.4 of the track. Both are computed on the posterior summed over
  the two running directions of a joint decode. The paper's significance
  test is on event counts, not per event, and is not applied.

New `ReplayMethod(template_choice="sum")` tests the posterior summed over a
joint decode's templates. The templates must share one environment, and
nulls that decode again cannot be used.

New criterion quantity `active_fraction`: active cells over the columns of
`spike_counts`.

### Chenani et al. (2019): rank-order replay against the epoch's shuffles

`CHENANI_2019` follows the authors' MIT code (`testsession.m`,
`rankseq.m`, `checktempshuffle.m`) and the paper.

- **Score.** Each place cell's mean spike time is ranked against a template
  for each running direction, ordered by place-field centers. The score is
  the spatial similarity index of the cells the event and template share:
  rho divided by the standard deviation of rho over random orders,
  `rho * sqrt(n - 1)`.
- **Test.** The event is replay when its larger index over the two
  directions exceeds the 95% quantile of the larger indices of 100
  cell-order shuffles of every event in the epoch. The quantile is taken on
  the code's 0.01 grid.
- **Limits.** Negative indices are never significant. Bursts need at least
  5 active cells, and epochs with fewer than 20 such bursts are excluded.
- **Running it.** The threshold pools every event of an epoch, so the new
  `RankOrderMethod(test="pooled_ssi")` runs in `compare_replay_methods`,
  one epoch per call; `detect_rank_order_replay` refuses it.
- **Checked.**
  - On 150 epochs of random-order bursts (5,095 bursts), 4.4% ± 0.3% passed
    at α = 0.05.
  - A port of the authors' code agrees on every verdict for 1,018 simulated
    bursts. The port corrects `testsession.m`, which puts only each event's
    first shuffle into the null and so passes every burst.
- `compare_replay_methods` refuses duplicate method names.

### Rank-order replay recipes

New `RankOrderMethod` records a published rank-order test, and
`detect_rank_order_replay(env, spike_times, interval, encoding_models,
rank_order_method=...)` applies it to one event. Each method records:

- which spike times count, and how fields are ordered;
- which cells form the template, by peak rate (`min_peak_rate`);
- the fewest active template cells, as a count and as a fraction;
- the t-distribution test of rho, or a number of cell-order permutations,
  with the test's side and α;
- with one set of rate maps per running direction, how the tested template
  is chosen (`template_choice`).

The recipes are:

- `FOSTER_WILSON_2006`: every spike against its cell's field peak, with
  Numerical Recipes' t-distribution p below 0.05, and a third of the
  ≥ 5 Hz probe cells active. The paper does not say which spikes it used,
  and the notes give the alternatives.
- `DIBA_BUZSAKI_2007`: first spikes, 500 cell-order permutations, and a
  correlation more extreme than 95% of the shuffles in either direction (a
  two-sided p below 0.10). At least 5 and at least 30% of the ≥ 5 Hz
  template cells must be active. With both directions' templates, the event
  goes to the template on which it has enough active cells and the most of
  them, then the larger |rho|, significant there or not: the paper assigns
  an event "detected twice" to "the trajectory with the greater number of
  participating cells, or else, the template with the stronger correlation".

`compare_replay_methods(..., spike_times=)` puts rank-order and decoded
methods in one table. A rank-order method scores each event's spikes from
the first decoding window's start to the last window's end.

`rank_order_significance` now counts shuffles whose correlation ties the
event's as at least as extreme. The event's rho and the shuffles' rho are
computed by different formulas and could differ by rounding, so ties were
missed on events with few cells and p-values came out too small.

### Replay recipes on joint decodes; Mallory et al. (2025)

`MALLORY_2025` follows the authors' code (`filter_candidate_events.m`,
`load_replay_criterion.m`) and the bioRxiv methods.

- Each event is decoded jointly over the two running directions.
- The tested direction is the one holding the most posterior, with 20 cm
  left out at each track end.
- Its longest smooth segment is kept, then rejected if the other direction
  holds more posterior over it. The score and metrics use only the
  segment's trajectory time bins, as the code does.
- A Python port of the code agrees with the recipe on 288 of 300 simulated
  events. The 12 differences come from the code's handling of low-peak
  bins at run edges, documented in `replay_segments`.
- The event must then meet these criteria:
  - more than 66.5% of the posterior in the tested direction;
  - |weighted correlation| > 0.6;
  - maximum MAP jump < 40% of the track;
  - MAP range > 20% of the track;
  - at least 10 active cells.
- The code's halved merge distance is not reproduced.

Supporting changes:

- `detect_replay` and `compare_replay_methods` take an event's
  `JointDecodingResult` as the posterior. `template=` names the tested
  template, or the method's new `template_choice="most_posterior"` picks
  it, leaving out `exclude_end_distance` at each track end.
- `ReplayDetectionResult.template` records the tested template, and the
  comparison table has a `template` column.
- In `compare_replay_methods`, methods with a `template_choice` choose each
  event's template; `template=` applies to the other methods.
- `detect_replay` refuses an `env` that is not the environment the joint
  decode used.
- New `ReplaySegmentation(rows="trajectory")` scores and measures only the
  tested segment's trajectory time bins.
- `replay_segments` counts a lone time bin between merged pieces as
  trajectory only with `jump_rule="drop_earlier"` (the Widloski & Foster
  code); with `"between"`, as in the Mallory code, it is off the
  trajectory.
- New criterion quantities `template_fraction` and
  `segment_template_fraction` compare the templates over the event and over
  the tested segment's trajectory time bins.
- `n_active_cells` counts the cells active anywhere in the event, also for
  methods that test a segment.
- Options relative to chance count the bins of every template of a joint
  decode.

### Criteria-based replay recipes test a trajectory segment

Five more recipes follow criteria-based papers: `PFEIFFER_FOSTER_2013`,
`PFEIFFER_FOSTER_2015`, `CAREY_2019`, `IGATA_2021` and
`WIDLOSKI_FOSTER_2022`. Each cuts the event into trajectory segments with
`replay_segments` and tests one segment.

- New `ReplaySegmentation`, the `segmentation=` of a `ReplayMethod`, holds:
  - the `replay_segments` options, with options given relative to the track
    length or to chance (`1 / env.n_bins`);
  - which segment is tested: `choose="longest"` (Pfeiffer & Foster; Igata)
    or `choose="any"`, the longest segment that meets the criteria (Carey;
    Widloski & Foster);
  - Carey's active-cell rule, `min_active_cells_per_time_bin`.
- Options relative to chance count the bins of every template on one
  template's share of a joint decode.
- The score, the shuffles and the criteria apply to the tested segment.
  Without a segment, the event is not replay.
- With a segmentation, time bins without spikes are invalid rows under
  `empty_time_bins="drop"` or `"zero"`, so no jump is measured across them;
  "drop" then removes them from the tested segment.
- New criterion quantities describe the tested segment:
  `segment_duration`, `segment_time_bin_count`, `segment_dispersion`,
  `segment_start_to_end_distance` and `segment_path_length`.
- A segmentation method without a score can still be tested against
  shuffles: each shuffle scores 1 when it has a segment that meets the
  criteria, so p is the share of shuffles that have one (Igata et al.
  2021).
- `ReplayDetectionResult` has `segments` and `segment`, and its `summary()`
  and the `compare_replay_methods` table add `n_segments`,
  `segment_start_time` and `segment_end_time`.
- `detect_replay(..., valid_time_bins=)` and
  `compare_replay_methods(..., valid_time_bins=)` pass time bins that cannot
  be on a trajectory, such as Widloski & Foster's running bins, to the
  segmentation. Methods without a segmentation ignore them.
- `ReplayMethod(units=)` names the units of a recipe's distance thresholds;
  `detect_replay` refuses an environment in other units. The new recipes are
  in cm.
- `ReplayCriterion` treats a value within 1e-9 of its threshold as equal to
  it, as `replay_segments` does. A segment of 21 time bins on 5 ms steps
  therefore lasts 100 ms and fails a strict 100 ms test, whatever the
  floating-point rounding of its times.

### Cut a candidate event into replayed trajectories

`replay_segments(env, posterior, times, max_jump=...)` finds the part of a
decoded candidate event in which the decoded position moves in small steps,
the segment that criteria-based replay detection then scores. One function
covers the published rules through its parameters, so the rules can be
compared on the same events; the docstring lists each paper's settings.

- Split where the MAP or posterior-mean position jumps `max_jump` or more.
  `jump_rule="between"` loses no time bin (Pfeiffer & Foster 2013, 2015;
  Carey et al. 2019; the Mallory et al. 2025 code); `"drop_earlier"` also
  rejects the bin before the jump, as the Widloski & Foster (2022) code
  does.
- `max_gap_bins=1` lets a segment skip one time bin (Igata et al. 2021).
- Reject time bins by posterior spread (`max_spread`, Widloski & Foster
  2022) or peak probability (`min_peak_probability`, Igata et al. 2021 and
  the Mallory code), merge neighboring segments separated by less than
  `merge_max_time_gap` and `merge_max_distance` (Widloski & Foster 2022),
  and drop segments by `min_duration`, `min_time_bins` or `min_dispersion`.
- `valid_time_bins` marks rows that cannot be on a trajectory, such as bins
  with too few active cells (Carey et al. 2019) or at running speed
  (Widloski & Foster 2022). They split segments without a jump being
  measured across them, and merging can bridge them.
- A piece of one time bin has no step and is not a segment; as in the
  Widloski and Mallory code it is dropped before merging, so a lone outlier
  does not keep its neighbors apart.
- `method="expected"` uses the posterior mean, as `fit_isotonic_trajectory`
  and `confusion_matrix` name it.
- `ReplaySegmentsResult` holds each segment's rows, times, duration,
  dispersion, start-to-end distance and path length, the trajectory time
  bins, and the `longest` segment; `posterior[result.rows()]` selects it.
- The Mallory et al. (2025) code merges segments within half its intended
  distance, because it divides a threshold already in bins by the bin size
  again; the intended threshold is used. Pfeiffer & Foster's "10 steps" are
  11 time bins.
- Works on tracks, mazes and 2-D arenas, and on one template's share of a
  joint decode.

### Per-event metrics for criteria-based replay detection

`trajectory_metrics(env, posterior, times)` computes every per-event quantity
that published replay criteria threshold, each under its own name, so you can
apply a paper's criteria exactly or compare several. It works on 1-D tracks,
linearized tracks and mazes, and 2-D arenas. Distances between bins are
geodesic on tracks (through the junctions of a maze) and straight-line in an
arena, where paths along the bin grid are longer; `metric=` overrides this.

- Per time bin: MAP bin and position, the posterior mass in the MAP bin,
  posterior mean, `map_jumps` (Pfeiffer & Foster 2013; Silva et al. 2015;
  Igata et al. 2021), `mean_jumps` (Pfeiffer & Foster 2015; Widloski & Foster
  2022), and the posterior `spread`, the square root of its second central
  moment (Widloski & Foster 2022).
- Per event: largest jumps, MAP and mean range along the track (Mallory et
  al. 2025 code; Berners-Lee et al. 2021), start-to-end distance, MAP path
  length (Igata's "cumulative distance"), dispersion of the posterior means,
  mean peak probability (Stella et al. 2019 "decoding confidence"), duration,
  track length, and, with `spike_counts=`, the fraction of time bins without
  spikes (Harvey et al. 2023). `well_decoded_fraction(threshold=5)` is the
  coverage of Wu & Foster (2014). `summary()` returns the scalars.
- The posterior may be one template's share of a joint decode,
  `result.joint(name)`, whose rows sum to less than 1. Positions, jumps and
  spread use each row rescaled to 1; peak probability and coverage use the
  mass as given, so `well_decoded_fraction(chance_bins=2 * env.n_bins)`
  reproduces the Mallory et al. (2025) code's coverage.
- Widloski & Foster (2022) print a spread formula whose square root has units
  of area, which a threshold in cm cannot apply to, and their deposited code
  does not compute the posterior spread; the second central moment the paper
  describes in words is used.
- `dispersion` is the root-mean-square distance of the posterior means from
  their average, as in the Widloski & Foster (2022) code; the paper prints a
  mean of distances.
- Ranges and track length skip the spacing between track segments. Ranges
  are NaN on a branched maze, where positions along the track jump between
  arms, and track-only quantities are NaN in an arena.

`template_fractions(result)` gives the share of a jointly decoded event
(`decode_jointly`) in each template (Ambrose et al. 2016, eq. 1).
`exclude_end_distance=20.0` leaves out bins within 20 cm of either track end
first, as the Mallory et al. (2025) code does (10 bins of 2 cm); their |left − right| > 0.33
criterion is the larger fraction exceeding 0.665.

### Simulate replay events with a known path

`neurospatial.simulation.simulate_replay_event(env, rates, kind=..., speed=...)`
simulates a candidate event whose content is known, so replay methods can be
compared against the truth. A position moves along a track, and each cell
fires as an inhomogeneous Poisson process at its rate map there (times
`rate_gain`).

- `kind="sweep"`: constant speed.
- `kind="stationary"`: a fixed position, which fools Davidson et al.'s line
  search (`detect_trajectory_radon`) but not the weighted correlation (van der
  Meer et al. 2020) or the R² of `fit_linear_trajectory`.
- `kind="jump"`: two sweep fragments, `jump_distance` apart (default a quarter
  of the track).
- `kind="random"`: a new position every 20 ms, a null event.

The path never enters the gaps a linearized track leaves between segments.
The result holds each cell's spike times and the path, in track and
environment coordinates. The path and the spikes draw from separate seed
streams.

### Line and monotonic replay fits follow their papers

`fit_linear_trajectory` and `fit_isotonic_trajectory` now compute the
published scores, so their R² and scores can be compared with the papers
and with the other replay scores.

**`fit_linear_trajectory`**

- `method="sample"` (default) follows Karlsson & Frank (2009). It draws
  positions from each time bin's posterior and fits one least-squares line
  through all the sampled points. `r_squared` is the R² of that line, so a
  wide posterior lowers it. Before, a line was fit to each sampled sequence
  separately and R² was computed from the posterior mean positions.
- `n_samples` is now the total number of samples (default 10,000). Karlsson &
  Frank drew 10,000 per decoded time bin; pass
  `n_samples=10000 * n_decoded_time_bins` to match them.
- New `spike_counts=` leaves out time bins without spikes, which cannot be
  decoded (Karlsson & Frank 2009; Wu et al. 2017).
- New `allocation=` sets how the samples are split among the time bins
  sampled. `"equal"` (default) gives each the same number (Karlsson & Frank).
  `"spikes"` gives each a random share in proportion to its spike count, as
  the Jadhav-lab replay code does. The two weight time bins differently, so
  their R² differ. With many samples the R² approaches the square of
  `weighted_correlation` with those weights.
- In `replay_significance`, `spike_counts` in `score_options` is refused with
  nulls that move time bins (time-bin permutation, spike-train shift,
  pseudo-events), because the counts would stay with the original rows.
  Drop the spike-free time bins and their times before testing instead.
- New `n_resamples=` (default 1) repeats the sampled fit. Slope, intercept
  and R² are means over resamples, as in the Jadhav-lab code (500
  resamples). `slope_std` is the standard deviation of the slope over
  resamples, or None for a single resample. It shows how much the fit
  changes between random draws, not how uncertain the replay speed is.
- `method="map"` fits a line through the MAP positions (Wu et al. 2017).
  With `spike_counts`, time bins without spikes are left out.
- Fits that would have points at fewer than two times are refused, with
  the reason and a fix.

**`fit_isotonic_trajectory`**

- Follows Michon et al. (2019). It fits the MAP positions (now the default
  `method`) by isotonic regression, weighting each time bin by the posterior
  probability of its MAP bin.
- `score` is now Michon et al.'s score, the mean MAP probability times R²,
  instead of R². `IsotonicFitResult` gains `mean_map_probability`, and
  `summary()` reports both. Increasing and decreasing fits are both tried
  and the one with the higher score is kept.
- `r_squared` uses the same weights as the fit. Michon et al. do not say
  whether R² is weighted; this is a choice made here.
- `method="expected"` (posterior mean positions) is still available as a
  variant not in Michon et al., with the same weights.

### Spike-train, place-field and time-bin nulls

`replay_significance` gains three nulls, run when named in `nulls=`:

- `"spike_train_circular"`: each cell's spike counts are shifted circularly in
  time within the event and decoded again. This keeps each cell's spikes and
  breaks the order in which cells fire (Tirole et al. 2022; the "temporal
  shuffle" of Maboudi et al. 2018).
- `"place_field_circular"`: each rate map is shifted circularly along the track
  and the event decoded again (Grosmark & Buzsáki 2016; Tirole et al. 2022).
  Each map moves only over its supported bins, so bins without training data
  stay excluded.
- `"time_bin_permutation"`: the posterior's time bins are put in random order
  (Karlsson & Frank 2009; Takigawa et al. 2024).

Tirole et al. (2022) call an event significant when it beats
`nulls=["spike_train_circular", "place_field_circular", "column_cycle"]`.
With `nulls=None` the default is still the three nulls of Davidson et al.
(2009) whose inputs are given, so existing results do not change. Use the
nulls together. On events with no sequence, one null that decodes again, or
the column cycle, rejects more often than its nominal rate, because a
shuffled decode is flatter than the event's own posterior. Requiring all of
Tirole's three to reject brings the rate back to about nominal.

New `shuffle_spike_counts_circular(spike_counts)` yields the shifted counts
on their own. It and the place-field and column-cycle shuffles shift each
cell or time bin independently, by a shift drawn uniformly from all shifts.
The Bendor-lab code's `ceil(rand * n)` gives the same distribution.
`shuffle_place_fields_circular` now leaves bins where any cell's rate is NaN
in place and shifts each field over the other bins.

### Rank-order correlation of replay events

`rank_order_correlation(env, spike_times, (start, stop), rates)` is the
Spearman correlation between each active cell's place-field position and when
it fired in a candidate event (Foster & Wilson 2006; Diba & Buzsáki 2007). It
needs no decoding. `rank_order_significance(...)` tests it against cell-order
permutations, two-sided by default so forward and reverse sequences count
alike.

- `spike_statistic` chooses when each cell fired:
  - `"median"` (default; Tirole et al. 2022), which Takigawa et al. (2024)
    found holds the false-positive rate near 5%;
  - `"first"` (Diba & Buzsáki 2007);
  - `"mean"` (Chenani et al. 2019);
  - `"all_spikes"` (Silva et al. 2015). Takigawa et al. found a
    false-positive rate near 17% with it when significance came from the
    analytic p-value; the cell-order permutation test keeps a cell's spikes
    together and holds its rate.
- `field_order` places each field at its peak (default) or at the
  rate-weighted center of its rate map (Chenani et al. 2019).
- Cells without a field (no finite positive rate) or without a spike in the
  event are left out. With fewer than `min_active_cells` (default 5) the
  correlation is NaN.
- The result reports the analytic Spearman p-value. It is exact for up to 9
  pairs and uses the t-approximation of Foster & Wilson (2006) above that
  (MATLAB's `corr` also uses the exact distribution for small samples). The
  permutation test's z-score approximates the spatial similarity index of
  Chenani et al. (2019).
- Negative rates and a rate result computed on another environment are
  refused.
- The score is Spearman's rho computed on ranks. The `replay_RankOrder.m`
  function of the RnR_methods toolbox correlates sort indices instead, so its
  value depends on how cells are numbered; scores here will differ from it.

### Test any replay score against shuffles; weighted correlation

`replay_significance(env, posterior, times, score=..., nulls=...)` replaces
`replay_trajectory_significance`. It tests any replay score against
shuffle nulls, by default the column-cycle, unit-identity and pseudo-event
nulls of Davidson et al. (2009), rescoring every shuffle with the same score
and search. It reports each null's Monte Carlo p-value and
the largest, since an event is significant only when every null rejects it.

- `score` is the score function itself. The default is
  `detect_trajectory_radon` (Davidson et al. 2009).
  `weighted_correlation` (new), `fit_linear_trajectory`,
  `fit_isotonic_trajectory` and any function returning a result with a
  `score` also work. Options go in `score_options`, for example
  `{"band": 10.0}`.
- `nulls=` chooses the nulls. By default, the column-cycle, unit-identity
  and pseudo-event nulls are run, each when its inputs are given, as before.
- `alternative=` (`"greater"`, `"less"`, `"two-sided"`) and `use_absolute=`
  set what counts as extreme. By default the weighted correlation is tested
  as |r|, as Grosmark & Buzsáki (2016) and Tirole et al. (2022) do, so reverse
  replay counts; the other scores are tested as they are.
- Weighted correlations are rounded to 12 decimals, like the replay line
  score, so shuffles tied with the event count as ties.
- A score passed as `functools.partial(detect_trajectory_radon, band=10.0)`
  still takes the fast batched path. A score that takes `rng` (such as
  `fit_linear_trajectory`) gets a seed derived from `rng`, so seeded results
  repeat.
- The default `n_shuffles` is now 1000 (Tirole et al. 2022); pass 1500 for
  Davidson et al.'s count.
- `ReplaySignificanceResult.trajectory` is now `observed`, the score's own
  result. It also records `alternative` and `use_absolute`.
- New `weighted_correlation(env, posterior, times)`: the posterior-weighted
  correlation between time and position (Wu & Foster 2014). It is signed:
  positive for sweeps toward larger track positions. With
  `row_normalization="per_time_bin"` (default) every time bin weighs the same.
  With `"none"`, rows keep their mass, for one template's share of a
  `decode_jointly` posterior.
- `LinearFitResult` and `IsotonicFitResult` gain `score` (their R²), so every
  trajectory score reads the same way.

### Decode several sets of rate maps in one posterior

`decode_jointly(env, spike_counts, {"outbound": ..., "inbound": ...}, dt=dt)`
decodes several sets of rate maps together, such as each running direction or
each of two tracks. The posterior sums to 1 over the bins of every set, so
`JointDecodingResult.template_probability` gives, for each time bin, the
probability that each set generated the spikes. `conditional[name]` is the
usual posterior within one set, and `joint(name)` its share of the joint
posterior.

- This is the decode behind Ambrose et al. (2016) and Mallory et al. (2025),
  who concatenate the two running-direction maps, and Tirole et al. (2022),
  who normalize across two tracks.
- By default the prior is uniform over space across all sets, so each set's
  prior is proportional to the space its environment covers: equal for two
  directions on one track, and proportional to length for two tracks.
  Separate environments must then have units, the same units and the same
  measure (length or area); otherwise pass `prior=` weights on one scale.
- Each set's bins without training support, or with a NaN rate, are excluded
  from that set only. Their prior weight moves to the set's other bins, so a
  direction with less training coverage does not start with less prior
  probability.

### Replay and reactivation have their own subpackages

Replay scoring and reactivation are now separate from decoding:

- `neurospatial.replay` holds the replay trajectory scores, the replay test
  and the shuffles used to build their nulls.
- `neurospatial.reactivation` holds cell assemblies and pairwise
  reactivation.

`neurospatial.decoding` keeps decoding, position estimates and decoding
accuracy. The move itself changes no behavior; the entries above describe
changes to the scores and shuffles.

**Breaking changes**

| Old import | New import |
| --- | --- |
| `neurospatial.decoding.detect_trajectory_radon`, `fit_linear_trajectory`, `fit_isotonic_trajectory` and their results (`RadonDetectionResult`, `LinearFitResult`, `IsotonicFitResult`) | `neurospatial.replay` |
| `neurospatial.decoding.replay_trajectory_significance` | `neurospatial.replay.replay_significance`, returning `ReplaySignificanceResult` (see above) |
| `neurospatial.stats.shuffle_cell_identity`, `shuffle_place_fields_circular`, `shuffle_place_fields_circular_2d`, `shuffle_posterior_circular`, `shuffle_posterior_weighted_circular` | `neurospatial.replay` |
| `neurospatial.decoding.detect_assemblies`, `assembly_activation`, `reactivation_strength`, `marchenko_pastur_threshold`, `pairwise_correlations`, `explained_variance_reactivation` and their results (`AssemblyPattern`, `AssemblyDetectionResult`, `ExplainedVarianceResult`) | `neurospatial.reactivation` |

The modules moved too: `neurospatial.decoding.trajectory` is now
`neurospatial.replay.trajectory`, and `neurospatial.decoding.assemblies` is now
`neurospatial.reactivation.assemblies`.

### Simulations produce what they say and refuse what they cannot simulate

A review of `neurospatial.simulation` found sessions whose ground truth
did not match the spikes they produced:

- Sinusoidal sessions fed linear distance to 2-D place cells, so most cells
  stayed silent.
- `border_cell_session` put every place field on the wall, and every border
  cell in a session was the same cell.
- `validate_simulation` compared geodesic cells against a Euclidean field and
  crashed on mixed sessions.
- Laps on a track not aligned with x stood still.
- Negative rates became silence.
- `add_modulation` halved the rate at any depth and put spikes at the wrong
  phase.

These now behave as documented or raise with a message saying what to fix.
Every model shares one call signature and is immutable. Seeded simulations
give different numbers than before: OU headings, per-unit seeds and the
default lap route all changed.

**Breaking changes**

- Every neural model takes `firing_rate(times, positions, *, headings=None)`
  and has a `requires_headings` property. Head-direction cells used to take
  headings first, and spatial-view and object-vector cells took `positions`
  first. `generate_population_spikes` no longer special-cases model types.
  When a model needs headings and none are passed, it uses the movement
  direction, held through stops. A custom model written to the
  `NeuralModel` protocol can now receive headings.
- Models are frozen dataclasses with read-only arrays. Assigning `center`
  or `preferred_direction` after construction used to leave the rates
  unchanged while `ground_truth` reported the new value.
- A model's attributes are its constructor arguments, and a parameter left
  to its default reads None: `PlaceCellModel(env, seed=1).center` and
  `.width` are None. `ground_truth` holds the values the model fires with,
  such as the drawn center, the default width in `env.units` and a
  boundary-vector cell's default tolerance; read them there. So
  `dataclasses.replace` and pickling build exactly the model the
  constructor builds: `replace(model, seed=2)` draws again,
  `replace(model, env=env_in_metres, center=...)` expresses the default
  width in metres, and a boundary-vector cell's default
  `distance_tolerance` follows a replaced `preferred_distance`. These used
  to keep the first model's resolved values. `seed` is now an attribute.
  A model that draws a parameter with `seed=None` draws a seed from the
  operating system first and keeps it there, so `replace(model,
  max_rate=30)` and pickling keep the drawn center or direction instead of
  drawing again.
  `ground_truth` always includes `cell_type` and every parameter needed to
  rebuild the model (for example place `metric`).
- Object-vector cells: `distance_width` is now `distance_tolerance` and
  `direction_kappa` is now `direction_concentration`, the names used by
  boundary-vector and head-direction cells.
- `simulate_session` takes model parameter names (`grid_spacing`,
  `grid_orientation`, `distance_tolerance`, `preferred_distance`, ...)
  instead of `spacing`, `orientation`, `border_width` and `distance`. It
  refuses a parameter for a cell type the session does not simulate, which
  it used to drop silently. In `border_cell_session`, `border_width` is
  replaced by `distance_tolerance`.
- `validate_simulation` returns a `SimulationValidationResult` with
  `summary()`, `summary_table()`, `report()` and `plot(ax=None)`, instead of
  a dict; `show_plots` is removed.
- `SimulationSession` holds read-only arrays, tuples of spike trains and
  models, and read-only mappings. It refuses positions that do not match
  the environment's dimensions, times that do not increase, spike times
  outside the session and non-integer unit ids.
- Maze dimension names say what they measure:
  - `corridor_width` replaces `width` in the T, Y, plus, linear, repeated-T
    and repeated-Y mazes, and `arm_width` in the radial maze;
  - the W-maze's `width`/`height` are now `outer_arm_spacing`/`arm_length`;
  - Hampton Court's `width`/`height` are now `frame_width`/`frame_depth`.

  `port_type` names the reward hardware on every port. Sungod's
  home/center/arm labels moved to `location`, and its track end nodes are
  named after their ports (`arm_port_k`). `make_star_graph` is removed.

**Sessions and validation**

- Sinusoidal trajectories return positions in environment coordinates,
  shape `(n_time, env.n_dims)`. They pause exactly at the track ends for
  `pause_duration`; the old pauses began short of the ends and lasted
  2–5 s regardless of `pause_duration`.
- Each border cell fires along its own wall. Border cells are short-range
  boundary-vector cells with a preferred direction drawn per cell and a
  preferred distance of 0–8 cm. That range puts field centres at the
  8.8 cm mean that Høydal et al. (2019) report.
- Uniform field centres give every cell its own bin, spread over arenas of
  any shape. They are laid out by farthest-point sampling along the bins,
  over the bins that keep 40% of their local half-width from the walls: 20%
  of the side in a square arena, the middle of each corridor in a maze. A
  bin that touches a wall is never one of them, also on hexagonal and
  triangular-mesh layouts, whose corner bins have only wall bins as
  neighbors. Cells beyond those bins take bins nearer the walls one at a
  time, so adding a cell adds one center and moves none. The
  old layout snapped a grid over the bounding box to the nearest bins, so
  an L-shaped arena gave 50 cells 27 distinct centres and a plus maze gave
  20 cells 16, none in the outer part of any arm. It also left the last
  column empty, and mixed sessions put every place cell at low x. More
  cells than bins now raise instead of sharing centres.
  `linear_track_session` spreads fields over the whole track, not just
  40–160 cm of 200 cm.
- `grid_cell_session` draws the trajectory, the grid phases and the spikes
  from separate seed streams. It used one seed for all three, which
  correlated unit 0's spikes with the path.
- `validate_simulation` builds each cell's true field with the cell's own
  metric. A geodesic cell that was recovered correctly scored r = 0.79
  against a Euclidean field and failed. Units that are not place cells are
  listed as `excluded` and do not count toward the verdict, so a border or
  mixed session passes when its place cells are recovered; before, they
  raised. A place unit that cannot be evaluated still blocks a pass, and a
  selection with no evaluated place unit cannot pass.
- `SimulationValidationResult.max_center_error` holds a fixed center-error
  limit, so `report()` states it even for an empty selection, which used to
  raise `IndexError`.
- `validate_simulation` and `plot_session_summary` refuse a session on an
  egocentric polar environment up front, with `CartesianOnlyError` naming
  the function. The error used to come from `compute_spatial_rate` inside
  them, and only when a unit had spikes.
- `plot_session_summary` draws 1-D sessions, such as
  `linear_track_session`, as position against time with a rate curve per
  cell; it used to raise `IndexError`. Rate maps are drawn by
  `Environment.plot_field` in physical units, with unsupported bins shown as
  missing, where 2-D grids used to be labelled in bin indices. 3-D sessions
  raise `NotImplementedError` pointing to the fastplotlib 3-D field plot.
- `SimulationSession` compares and hashes by identity, like the models.
  `==` between two sessions used to raise, because it compared their arrays
  element by element.

**Cell models and spikes**

- Model parameters are validated when the model is built. NaN, negative
  rates, `baseline_rate > max_rate`, a field centre or width of the wrong
  dimension and unknown metrics are refused. `firing_rate` refuses
  positions whose width differs from the environment's.
  `generate_poisson_spikes` raises on negative rates; it used to clip them
  to 0.
- Spatial view cells give NaN, not baseline, where position or heading is
  missing or the animal is outside the walls. `fov=` now requires the
  preferred location to be inside the field of view, with or without
  `require_visibility`; before, it had no effect without
  `require_visibility`. Visibility with `boundary_source="analysis"` is
  about 70 times faster.
- `add_modulation` keeps a spike with probability
  `(1 + d cos(2πft − φ)) / (1 + d)`:
  - spikes concentrate at phase `modulation_phase`, where they used to sit
    at −`modulation_phase`;
  - the rate at the preferred phase equals the input rate;
  - the kept fraction, 1/(1+d), goes smoothly to 1 as the depth goes to 0.

  To keep the mean rate, modulate the rate before `generate_poisson_spikes`.
- Head-direction `mean_vector_length` includes the baseline rate (κ = 2,
  20 Hz peak, 5 Hz baseline: 0.335, not 0.698). `tuning_width` is NaN when
  the curve never falls to half its peak, instead of π.
- Grid cells refuse polar environments. Geodesic object-vector cells refuse
  an object outside the environment; it used to be moved silently to the
  nearest bin.
- Each unit draws its spikes from its own `SeedSequence` child. Runs with
  `seed=0` and `seed=1` used to share spike trains shifted by one unit.
- `generate_population_spikes` casts the rays of boundary-vector cells on
  the same walls once per population instead of once per cell. 30 cells
  over 5 min at 100 Hz in a circular arena take 9 s instead of 4.5 min,
  with identical rates and spikes.

**Trajectories**

- Default laps run between the two bins farthest apart, so a north–south
  track works, along the shortest route by distance. A route of fewest
  steps zigzagged across a circular arena: 133 cm against 108 cm across a
  100 cm diameter.
- Lap pause samples have `lap_id = -1` and `direction = "pause"`, and lap
  boundaries no longer repeat a sample.
- OU headings use the exact integral of the turning rate. At `dt = 0.1` s
  the old update overstated heading variance by 17%. In 3-D, each step
  turns the heading by a von Mises-Fisher angle, so its correlation is
  `exp(-t/τ)` at any `dt`. At lag τ the old Euler step gave 0.48 at
  `dt = τ`, not 0.37.
- Default speeds are 8 cm/s (OU) and 10 cm/s (sinusoidal), expressed in
  `env.units`.
- Sinusoidal trajectories on a circular track run once around the loop and
  back. A track with several joined loops or a loop with arms (Hamlet,
  crossword, honeycomb, Hampton Court, rat hexmaze) raises and points to
  `simulate_trajectory_laps(outbound_path=...)`; it used to cover a quarter
  of the track. A track in separate pieces raises too; it used to run back
  and forth on one piece only.
- Periodic OU walks wrap at the sides of the region the environment
  covers, inside both its arena and its bins. With 3 cm bins on a 100 cm
  box they wrapped at the grid's ±1 cm overhang and left 5% of samples
  outside the arena.
- Unknown `boundary_mode` values, `periodic` on an environment that is not a
  rectangular box, durations shorter than one sample and non-finite or
  non-integer lap settings raise.
- A fast walker no longer stalls in sharp wall corners.

**Mazes**

- Every maze's dimensions are checked when built: negative, NaN or
  overlapping sizes raise with the limit they break. Before, a negative
  side length built a normal box, and a short T-maze arm swapped the wells.
- `make_watermaze` refuses a platform that does not fit in the pool.
- The square maze's NE/NW/SE/SW regions are quadrants, as in the watermaze;
  they were single points.
- Mazes warn when the bin size splits the maze into pieces or leaves a
  reward region without a bin.
- `MazeEnvironments` is frozen.
- Estimated sizes are marked as estimates in the maze guide.
- Square-maze and watermaze quadrants give each bin to exactly one quadrant
  (see the next section). Before, the default square maze counted 256
  quadrant bins for 225 bins and the watermaze 4556 for 4405, and quadrant
  visit times from `detect_region_visits` summed to 688 s in a 600 s session.

### Regions that share an edge split its bins

- A bin center or position exactly on a region's edge belongs to the region
  when nudging it a hair north-east (37° from east, a fixed fraction of the
  region's coordinate size) would move it inside. Regions that share an
  edge, such as quadrants or maze arms cut along a line, now partition the
  bins and positions on it; before, an edge center was in every region it
  touched. A rectangle holds its south and west edges but not its north and
  east edges, like a bin `[a, b)`, so a box drawn through a row of bin
  centers covers as many bins as fit in its area. The rim of a point region's
  `point_radius` disc follows the same rule. Interior points are unchanged,
  and a region drawn as an environment's arena outline still holds every bin
  of an environment built from that outline.
- Where the nudge north-east would leave the space a point can occupy, the
  point is nudged south-west instead, so a position on an arena's wall is in
  the quadrant beside it. For bins that space is the environment, and a bin
  center's nudge never leaves it, so bins follow the north-east rule.
  `points_in_any_region` and `regions_containing_points` know no
  environment and use the union of the polygon regions passed (all of
  them, also those not named in `region_names`): a position on that union's
  outline is in a region, and a lone box holds its whole edge. Without
  this, tracking clipped to the square maze's walls lost its samples on the
  north and east walls from every quadrant.
- One rule decides membership everywhere: `bins_in_region`, `region_mask`,
  `region_membership`, `subset(region_names=...)`, `subset(polygon=...)`,
  `regions_to_mask`, `distance_to(region=...)`, `points_in_any_region`,
  `regions_containing_points`, and the behavior analyses built on them
  (`detect_region_visits`, `segment_trials`, `detect_runs_between_regions`,
  decision and VTE analyses). `detect_region_visits` accepts quadrants
  together instead of refusing them as overlapping.
- `include_boundary=` is removed from all of these. Passing it raises
  `TypeError`.
- `point_radius` must be positive; a disc of radius 0 holds no position.
- Seeded results can shift where bin centers lay on a region's north or
  east edge: in the segmentation snapshots, a run leaving a source box whose
  east edge passes through a column of bin centers now departs one sample
  earlier.

### Project vision

- Added a project vision page with the long-term goals and
  what is out of scope, linked from the README, the documentation home page
  and the contributor guide.

### Spatial information of very small rates

- Skaggs spatial information (`spatial_information`,
  `batch_spatial_information` and the rate results' information) is
  computed on each map divided by its peak rate, which it does not depend
  on. A map of subnormal rates (5e-324 Hz) fires everywhere but its mean
  rate underflowed to 0, so it was reported as silent (NaN); it now gets
  0 bits per spike for uniform firing and log2(n) for one active bin of n.
  The JAX backend flushes subnormal inputs to zero, so there such a map is
  silent.

### Decoding refuses missing data instead of decoding it, and follows the published methods

A review of `neurospatial.decoding` found several paths that returned
plausible but wrong numbers: missing rates pulled the posterior toward the
bins where they were missing, NaN posterior rows became track position 0 in
replay fits, a NaN spike count removed a neuron from assembly activation,
and polar summaries averaged angles across the seam. These now raise or
give NaN with a message saying what to fix. Assembly activation, replay
line detection and the MAP bin now follow the cited methods. Posterior
calibration is tested: across unequal-bin, polar, maze and holed-grid
environments, how often the true bin falls inside a credible region
matches the region's mass to within 0.0032.

**Posterior and decoders**

- A bin where any neuron's rate is NaN gets zero posterior probability, with a
  warning naming how many bins were excluded. Dropping the masked neuron's
  term gave that bin likelihood 1, so partially masked bins were favoured
  (10 flat neurons with 9 masked at one bin put all mass there).
- `log_poisson_likelihood` refuses NaN, infinite and negative rates; it
  passed NaN through, and `normalize_to_posterior` then made every row
  uniform. `normalize_to_posterior` raises on rows with NaN or +inf in every
  `handle_degenerate` mode (only all −inf rows are degenerate), and its `axis`
  parameter is removed.
- Prior shape, weights and mass are checked even with `validate=False`; a
  negative prior gave negative posterior mass.
- `decode_session_summary` and `BayesianDecoder.predict_summary` report polar
  `mean_position` in the animal's plane, like the full decode; they averaged
  raw (distance, angle).
- `BayesianDecoder.predict`, `predict_summary` and `score` raise when only one
  of the fitted models and the prediction spikes carries unit labels; they
  paired trains with models by position, which decoded with the wrong models
  when the order differed. Label spikes once (`SpikeTrains(..., unit_ids=...)`
  or a pynapple `TsGroup`) and pass the same object to both steps.
- A fitted `BayesianDecoder` refuses `dataclasses.replace(decoder, env=...)`
  with a different environment. `from_models` refuses negative rates, and
  NaN or infinite rates inside `spatial_support`.
- Session decoding raises when every spike lies before or after the decode
  bins, also with `warn_on_drop=False`. The drop warnings from decoding and
  encoding name a likely millisecond/second mix-up when the spike times span
  about 1000 times the span of `times`.
- `decode_position` and `decode_position_summary` take a rate array or a
  `SpatialRatesResult`; other objects raise `TypeError`.
- `bin_spikes_in_time` explains a `t_start` after the last spike instead of
  suggesting `dt <= 0`.
- The streamed session summary selects each block's spikes by binary search:
  0.38 s instead of 0.51 s for 100 units, 1 h at 25 ms and 101 bins.

**Decode results**

- `DecodingResult.map_estimate` is renamed `map_bin`, and the summary's
  `map_estimate` alias is removed. `posterior_mode(posterior)`, which ranked
  bins by mass, is replaced by `map_bin(env, posterior)`, which ranks by
  density like every other MAP.
- Undecodable (all-NaN) rows report `map_bin == -1` and NaN positions; they
  reported bin 0's centre. MAP ties within rounding go to the lowest bin, and
  NaN or infinite bins are never the MAP bin.
- `DecodingResult` and `DecodingSummary` refuse invalid posteriors (rows that
  are negative, non-finite or do not sum to 1, except all-NaN rows), unordered
  times, malformed spike windows, out-of-range MAP bins and peak
  probabilities. `DecodingResult`'s derived arrays are read-only, and results
  compare by identity (`==` raised).
- `DecodingSummary.map_position` is derived from `map_bin` and is no longer a
  constructor argument. `peak_prob` is renamed `peak_probability` (also the
  data-frame column, xarray variable and `mean_peak_probability` key).
- `summary()` on both results averages over decoded time bins and reports
  `n_undecodable`; one undecodable row made `mean_entropy` NaN, and an empty
  streamed summary reported 0 (a certain posterior). With nothing decoded
  the means are NaN.
- Exports on polar environments name columns `map_distance`, `map_angle`,
  `mean_distance` and `mean_angle`; they were labelled `x` and `y`.
- `posterior_entropy` is float64 on every path, and `credible_region` never
  includes zero-mass bins.

**Replay and decoding metrics**

- `fit_linear_trajectory`, `fit_isotonic_trajectory` and
  `detect_trajectory_radon` refuse posterior rows that are NaN, infinite,
  negative or do not sum to 1, and mismatched, non-finite or identical times.
  A NaN row was read as the track start: two NaN rows turned a forward sweep
  into a −46° (reverse) Radon line. `fit_linear_trajectory` requires
  `n_samples >= 2`.
- `method="map"` in the trajectory fits uses the highest-density bin; on
  unequal track bins it reported 120 cm/s for a stationary MAP.
- `detect_trajectory_radon(env, posterior, times, *, band=None,
  max_speed=None)` implements the replay line search of Davidson et al.
  (2009): it searches speeds and start positions and scores each trajectory
  by the mean over time bins of the posterior mass within `band` of it
  (15 cm by default, their value), with the median of that mass over the
  track for time bins where the trajectory leaves the track. It reports
  `speed` (env units per second), `start_position` at `times[0]`, the replay
  `score` (in [0, 1], equal for forward and reversed sweeps and independent
  of the decode's bin size) and the sinogram over `sinogram_speeds` and
  `sinogram_start_positions`. `theta_range`/`theta_step`, `angle_degrees`
  and the pixel `offset` are removed: the angle and offset depended on bin
  size, and the score was larger for one direction of the same event.
- New `replay_trajectory_significance` tests the replay score against
  Davidson et al.'s column-cycle, unit-identity and pseudo-event shuffles
  (1500 each by default), refitting the trajectory to every shuffle, and
  reports each p-value and the largest. Trajectories that enter the track
  during the event are searched as well as those that leave it, and scores
  equal up to rounding compare equal, so ties with the observed score count
  against it. A 0.5 s event on a 2 m track takes about 7 s with all three
  shuffles. Times that make the search implausibly large (for example times
  in milliseconds) are refused.
- A stationary decode has `r_squared = NaN` (it was 1, which passed replay
  screens) and an isotonic `direction` of `None`.
- `decoding_error(metric="euclidean")` on polar environments returns the
  distance in the animal's plane; it mixed cm and radians. Infinite positions
  raise. Geodesic positions more than one bin spacing outside the
  environment's bounding box give NaN with a warning instead of a snapped
  finite error; positions inside the box are measured from their nearest
  bin.
- `decoding_correlation(env, decoded, actual, weights=None)` takes `env`,
  correlates along-track position on tracks, leaves out (with a warning)
  dimensions that do not vary instead of returning NaN, refuses polar
  environments and refuses negative or non-finite weights.

**Assemblies and reactivation**

- Assembly analyses raise on NaN, infinite or negative spike counts, naming
  the neuron columns and the number of gap bins.
- `assembly_activation`, `AssemblyDetectionResult.activations` and
  `reactivation_strength` use the projector activation strength R(t) with
  the diagonal removed (Lopes-dos-Santos et al. 2013; Peyrache et al. 2010),
  so a burst of one member is not co-activation; the linear projection
  scored one member bursting alone above its own 2 SD cutoff.
  `reactivation_strength` is mean R(match) /
  mean R(template): about 0 without co-activation and 1 for identical
  periods. It is NaN when undefined, and neurons constant in a period are
  excluded with a warning.
- `AssemblyDetectionResult.activations` is time-first,
  `(n_time_bins, n_assemblies)`.
- `detect_assemblies(algorithm=)` is renamed `method=`. With
  `n_components="auto"`, it returns no patterns (with a warning) when no
  eigenvalue exceeds the Marchenko–Pastur bound; it returned one. Constant
  neurons are excluded for every method, components without variance are
  dropped, and patterns are unit length and sorted by explained variance.
  NMF `explained_variance_ratio` is the variance along the pattern,
  wᵀSw / tr(S).
- `pairwise_correlations` returns NaN for pairs with a constant neuron (they
  were 0, which lowered EV from 0.94 to 0.30 when one member was silent), and
  its `z_score_input` argument is removed. `explained_variance_reactivation`
  returns NaN statistics when undefined.
  `ExplainedVarianceResult.reversed_ev` is renamed
  `reversed_explained_variance` and is NaN without a control period.
- `AssemblyDetectionResult.patterns` is a tuple, and pattern and result
  fields are validated (member indices, explained-variance ratio, unit IDs).

### Regions cleanup and faster membership

Region membership and region bin masks test raw coordinates against a
prepared polygon instead of building one shapely point per position:
`regions_containing_points` on 1e6 positions and 22 regions takes 0.6 s
(was 3.6 s), with identical results. The LabelMe and CVAT readers share one
pixel-frame shift and one region builder; their output is unchanged except
LabelMe circle vertices, which can differ by float rounding (1e-15 px).

- `Animation(..., show_regions=...)` frames, rendered or exported with
  Matplotlib, leave a polygon region's holes unfilled; they were drawn
  filled, so a ring-shaped region looked like a solid square.
- The napari animation backend draws polygon regions with holes, like the
  notebook widget, fastplotlib and exported files; it refused them.
- neurospatial requires shapely 2.1 or newer (was 2.0). The fastplotlib
  renderer and napari's holed regions triangulate polygons with
  `shapely.constrained_delaunay_triangles`, which shapely 2.0 lacks.
- `plot_regions` refuses a `world_to_pixel` that changes the shape of its
  input or returns NaN, naming the region, instead of failing inside
  Matplotlib.
- `Regions.buffer` refuses NaN or infinite source coordinates as such; it
  said the buffer "leaves nothing".
- A transform passed to `points_in_any_region`, `regions_containing_points`
  or the annotation readers reports a bad output in one message: the
  transform's argument name, how many points failed and the first of them.

### Regions are validated, and annotation readers read what tools write

A `Region` is checked when it is built, so every analysis that uses regions
sees well-defined geometry. Readers for LabelMe, CVAT and masks now read each
shape as the tool defines it, or refuse it, instead of silently dropping or
reinterpreting shapes.

Breaking:

- `env.regions` is typed `Mapping[str, Region]`, so a type checker flags
  `env.regions.add(...)`; `with_regions`, the factories' `regions=` and every
  function that only reads regions accept any `Mapping[str, Region]`.
- `Region.area` and `Region.center` replace `Regions.area(name)` and
  `Regions.region_center(name)`. `Regions.list_names()` is removed (use
  `list(regions)`). `Regions.to_dataframe()` and `regions_to_dataframe()` are
  replaced by `regions_table(regions)`: one row per region, indexed by name,
  with `kind`, `n_dims`, `area`, `center` and `metadata`.
- `points_in_any_region` and `regions_containing_points` take `positions`
  (was `pts`), shape `(n_positions, 2)`; a bare `(2,)` point is refused. A
  point region is a disc of radius `point_radius=` (Euclidean), which must be
  given when a selected region is a point: the old unit-less ±1.0 square was
  1 cm, 1 px or 1 m depending on the data. `regions_containing_points` has
  typed overloads for `return_dataframe`.
- `plot_regions` returns the `Axes` and keeps axis limits the caller set.
- `mask_to_region(mask, *, region_name, pixel_to_world=None,
  simplify_tolerance=0.0)` replaces `mask_img=` and `approx_tol_px=`; it
  traces exact pixel cells (the old default simplified by about 1 px), keeps
  holes and no longer needs OpenCV.
- `load_cvat_xml` and `regions_from_cvat` take `image=` (name or id), required
  when the export annotates more than one image.
- `Region` is unhashable, `n_dims` is a property, and metadata errors are
  `ValueError`. Region and annotation-draft metadata must be standard JSON:
  string keys, finite Python numbers (NumPy scalars such as `np.float64`
  are refused; convert with `float(...)`); record a missing value as
  `None`.
- `update_region` keeps the region's position in the collection (it moved to
  the end), so `env.region_membership()` columns stay put, and accepts a
  metadata-only update.
- `regions_from_json` refuses a file without the `Regions-v1` format tag
  (it warned and loaded), and `regions_to_json` writes standard JSON.
- The unused NWB region JSON helpers and their legacy reader are removed.

Input that now raises (each was silently accepted):

- `Region` refuses an empty or non-string name, non-finite or empty point
  coordinates, and polygons that are empty, self-intersecting, zero-area,
  have NaN vertices or Z coordinates. A self-intersecting outline covered 55
  bins of a 10 cm grid while reporting area 0.
- `Regions` holds only `Region` values of one dimension (a line `Landmark`
  was published as a region). `Regions.buffer` refuses a result that is
  empty or split into several parts.
- `with_regions` refuses a region whose `metadata["coord_system"]` differs
  from the environment's `units`, such as pixel annotations on a centimeter
  environment. `with_metadata(units=...)` and a length-preserving
  `apply_transform(..., units=...)` refuse to label an environment in units
  other than a region's recorded ones, since neither converts the region.
- `points_in_any_region` and `regions_containing_points` refuse NaN or
  infinite positions, which were reported as outside every region, a
  transform output that is not finite `(n, 2)`, and repeated `region_names`.
- `load_labelme_json` dispatches on `shape_type`: rectangles, circles and
  points become regions (they were dropped), open lines are refused (they
  were closed into polygons), and malformed shapes, an empty file, duplicate
  labels (now `label_0`, `label_1`, ...) and a top-level list of shapes no
  longer warn-and-skip or crash.
- `load_cvat_xml` refuses video track exports and files with no shapes
  (both returned empty regions), and raises on malformed shapes instead of
  skipping them.
- `mask_to_region` refuses a mask with more than one connected area
  (pixels touching only at a corner are separate); it kept the largest
  contour and silently dropped the rest, such as specks in a thresholded or
  SAM mask. Select the component you want first. `plot_regions` refuses unknown `per_region_kwargs` names and
  point regions that are not 2-D.

Results that change:

- Regions from LabelMe and CVAT are in neurospatial's pixel frame, where
  pixel `(x, y)` is centred on `(x, y)`, as in video frames, `mask_to_region`
  and `VideoCalibration`. Both tools put pixel `(c, r)` on `[c, c + 1]`, so
  their shapes move half a pixel up and left; calibrated regions were half a
  pixel down and right.
- CVAT masks are decoded as CVAT writes them, run lengths over the mask's
  own bounding box placed at `left`/`top`; they were read as start/length
  pairs over the whole image and came out as slivers. Rotated CVAT boxes are
  rotated, and ellipses are read.
- `mask_to_region` covers whole pixel cells (pixel `(x, y)` spans
  `[x-0.5, x+0.5]`); it traced pixel centres, half a pixel inside the mask,
  and filled holes. Outlines keep only their corners.
- `plot_regions` draws polygon holes open whatever their winding, and
  `env.plot` widens its limits to show the regions it draws past the bins.
- `with_metadata(units=...)` relabels each region's recorded `coord_system`
  that matched the old units.

### Behavior follow-ups: geodesic corners, unreachable samples, undefined correlations

Results that change (each was plausible and wrong):

- `metric="geodesic"` distances from positions (`compute_step_lengths`,
  `traveled_path_length`, `shortest_path_length`, `compute_path_efficiency`,
  `approach_rate`, `distance_to_reward`, goal directions, pairwise
  `mean_square_displacement`) could cut across a missing cell or the end of
  a wall. Line of sight was decided between bin centres and then reused for
  the actual positions, so two positions whose bin centres see each other
  were joined by a straight line even when the line between the positions
  leaves the environment: on an L-shaped grid the distance read 1.41 where
  any path inside is at least 1.81. Every straight piece from a position is
  now checked, and a blocked piece routes through bin centres instead.
  Distances only grow; most are unchanged, and in a typical open-field
  session about 3% of distances to a goal grow, by at most 14%. Distances
  between bins (`distance_to_region`, `path_progress`, `cost_to_goal`, the
  reward fields) are unchanged.
- `detect_goal_directed_runs` keeps approaches that follow a sample in a
  part of the environment not connected to the goal. Such a sample made the
  summed path length infinite, so every later approach scored NaN and was
  dropped; it now splits the recording like a gap.
- `trajectory_similarity(method="correlation")` is NaN when the correlation
  is undefined: fewer than three aligned pairs with both samples inside the
  environment (two points always correlate ±1), or a trajectory that stays
  in one bin. With no usable pair it returned 1.0, a perfect match. NaN is
  not 0; skip such pairs with `np.nanmean` or `np.isfinite`.
- `metric="geodesic"` on triangular meshes no longer detours around mesh
  vertices. A straight line passing within about 0.01 probe spacings of a
  vertex where two triangles meet only at that point was treated as
  blocked, so distances on meshes were too long (on a convex 40×40 mesh,
  7% of bin-to-bin distances were longer than the straight line, by up to
  85%). Lines past or through an interior vertex are now checked around the
  fan of triangles at that vertex; a pinch, where the environment narrows to
  a single point, still blocks. Mesh distances mostly get shorter; a few
  change by about 1% either way where the path now bends at different bin
  centres. Grids and hexagonal layouts are unchanged.
- `mean_square_displacement` gives the same value at a lag whatever
  `max_tau` is; on the uniform-sampling fast path the values shifted by
  about 1e-13 with `max_tau`.
- Error messages for an invalid choice argument (`compare_spatial_rates`,
  `population_vector_correlation`, `detect_region_crossings`, and the
  `Run`, `Trial`, `Lap` and `Crossing` records) and for an invalid `valid=`
  sample mask read the same everywhere.

Faster (same results):

- `metric="geodesic"` on hexagonal layouts is about 4× faster and on
  triangular meshes about 2.5× faster. Rate-weighted geodesic costs on grids
  are up to 2× faster. On grid mazes, line-of-sight probes that land in a
  wall are recognized without the bin locator (Hampton Court 1.2×, the rat
  hexmaze 1.1×).

### Behavior cleanup and faster analyses

Behavior functions share one metric resolver, one `position_bins`
validator, one movement-heading rule and one attempt state machine for runs
and trials. Results for valid input are unchanged except where listed below
or at float rounding where noted.

Breaking:

- `running_direction_labels(successful_only=)` is renamed `success_only=`,
  matching `runs_to_direction_labels` and `Run.success`.
- `compute_turn_angles` and `compute_trajectory_curvature` are removed. Use
  `compute_planar_turn_angles(times, positions)` for the turn at each frame;
  its new `smooth_window=` (seconds, default 0) gives the smoothed turn the
  old curvature function returned, for example `smooth_window=0.2` for 30–60
  Hz video. Use `compute_planar_curvature` to compare path shape (1/cm)
  across frame rates and speeds, and `compute_movement_angular_velocity` for
  rad/s. The smoothing now weights neighbours by elapsed time, so a bridged
  gap no longer counts as one frame; pauses are NaN instead of taking the
  turn between the positions on either side. Unsigned 3-D turns are no
  longer offered; pass `positions[:, :2]` for horizontal-plane turns.
- `heading_direction_labels(times, positions, *, min_speed, ...)` takes a
  trajectory only. To label headings you already have, for example from
  `heading_from_body_orientation`, use the new
  `headings_to_direction_labels(headings, speeds, *, min_speed,
  n_directions=8)` instead of `speed=`/`heading=`. It refuses infinite
  headings and negative or infinite speeds, which were read as "not
  observed" or "stationary".
- `mean_square_displacement(max_tau=None)` measures lags up to a quarter of
  the recording, not half: past that, few independent displacements back
  each value, as its own error messages already advised. Values at the lags
  still reported are unchanged (FFT path: within 2e-13 relative). Pass
  `max_tau` to keep longer lags.

Input that now raises (each was silently accepted):

- `distance_to_reward` refuses an unknown `metric`; `"Euclidean"` or a typo
  ran the geodesic metric. It also refuses empty input, repeated timestamps
  and decreasing times when `reward_positions` is given, and checks `mode`
  first.
- `position_bins` outside `[-1, n_bins)` raise `BinIndexOutOfRangeError`, and
  float or boolean bins raise `TypeError`, in `detect_boundary_crossings`
  (float bins were truncated, 0.9 read as bin 0), `decision_region_entry_time`
  (out-of-range bins read as "never enters"), `detect_region_visits`
  (skipped as missing) and `distance_to_decision_boundary` (returned NaN).
- A NaN, infinite or negative `min_speed` raises in `heading_from_velocity`,
  `instantaneous_goal_alignment`, `goal_bias` and
  `compute_goal_directed_metrics`; `goal_bias(min_speed=nan)` returned NaN.
- `segment_by_velocity` refuses empty input (it returned a `(0, 2)` array)
  and checks all timestamps, so a repeated timestamp next to a NaN row
  raises.
- `time_to_goal` and `trials_to_region_arrays` refuse empty, unsorted,
  repeated or non-finite `times`.

Results that change:

- `distance_to_reward` with all-NaN positions and inferred rewards returns
  NaN with the unknown-reward warning; it raised numpy's "array of sample
  points is empty".
- `running_direction_labels` gives its excluded-interval warning once, not
  twice per end region.
- Behavior and event analyses warn "Interval filtering excluded ALL
  trajectory intervals" when every gap across missing samples is longer than
  `max_gap`, even though each sampling interval is shorter (10 Hz tracking
  with every other row NaN and `max_gap=0.15`). The check ran before missing
  samples were bridged, so these calls returned empty or NaN results
  silently. The warning names the longest gap and says to raise `max_gap`.
  All-NaN input warns too.
- The geodesic path engine returns NaN for a target outside the
  environment; it measured to the last bin's field. Public functions already
  refused such targets, so their results do not change.
- Error messages for a geodesic metric without `env`, an unknown metric,
  mismatched `position_bins`/`times`, and positions without x and y columns
  read the same in every behavior function.

Faster (same results):

- `mean_square_displacement` with the euclidean metric and uniform sampling
  uses FFT correlations per recording segment: 54k samples took 36 s and
  take 0.01 s. Values agree with the pair loop to about 1e-12 relative
  (below 1e-10 at 500k samples). Irregular sampling and `metric="geodesic"`
  keep the pair loop.
- `trajectory_similarity(method="dtw")` is about 100× faster.
- `segment_trials`, `detect_region_crossings`, `detect_runs_between_regions`
  and `running_direction_labels` compute region masks once per call instead
  of once per recording segment (`running_direction_labels` with 500 epochs:
  0.44 s → 0.02 s); direction labels, `time_to_goal` and
  `trials_to_region_arrays` slice sorted times per interval instead of
  building one full-length mask per trial (1.8M samples, 450 trials:
  ~1 s → 0.05 s).
- The 0.1 s position smoothing used by `angular_efficiency`,
  `compute_path_efficiency` and `subgoal_efficiency` is 3× faster at high
  sampling rates (rounding-level differences, below 1e-13).
- Geodesic `distance_to_reward` prepares all reward fields in one batch.
- Geodesic path lengths (`compute_step_lengths`, `traveled_path_length`,
  `compute_path_efficiency`) and other `metric="geodesic"` measures are
  7–10× faster on grid environments (a 54k-sample walk in a 10k-bin arena
  with a wall: 60 s → 6 s), with identical results: each distance field
  grows only as far as the farthest bin it is asked about, and line-of-sight
  checks skip stretches that lie in fully open, connected blocks of cells.
  Hexagonal and mesh layouts gain less. The cached distance fields stay
  within their memory budget, and
  geodesic `mean_square_displacement` pair tables use about half the
  memory.

### Behavior analyses measure what they say

Results that change (each was plausible and wrong):

- `metric="geodesic"` has one meaning across `neurospatial.behavior`: the
  length of the shortest path between two positions that stays inside the
  environment. It goes around declared walls, outline slits and missing
  cells, never leaves the environment, and on a track runs along the
  centreline whatever the track width or bin size; bin inputs are measured
  from bin centres. Path lengths summed bin-to-bin graph steps (a straight
  oblique run read 0.79–0.83 efficient, depending on bin size and sampling
  rate; it now reads 1.0), and `path_progress`, `distance_to_region`,
  `cost_to_goal`, `distance_to_reward`, `distance_to_boundary`,
  `mean_square_displacement`, the decision boundaries and Voronoi labels,
  the reward fields, `detect_goal_directed_runs` and the lap far-side test
  used bin-graph distances. `Environment.distance_between` and
  `ops.distance_field` still measure along the bin graph. Behavior geodesic
  functions refuse egocentric polar environments.
- `angular_efficiency` (and `compute_path_efficiency`, `subgoal_efficiency`)
  measures heading toward the goal. It ignored `goal` and only measured
  straightness, so a straight run away from the goal scored 1.0. Each step's
  angle to the goal direction counts in proportion to its length, measured
  on positions smoothed over 0.1 s, so tracking jitter during pauses weighs
  almost nothing; under `metric="geodesic"` the goal direction is where the
  in-environment shortest path leads. It now takes `(times, positions,
  goal)` plus `metric`, `env`, `max_gap`, `epochs` and `break_before`.
- `compute_decision_analysis().chosen_goal` is the first goal entered after
  the decision-region entry. It was the first goal in list order visited at
  any time, so swapping `goal_regions` changed the answer.
- `distance_to_decision_boundary` is `(d2 − d1) / 2`, the distance to the
  boundary; it returned twice that. The `DecisionBoundaryMetrics` field is
  renamed `distance_to_decision_boundary`.
- Bins equidistant from two goals are labelled `-1` (undecided) by
  `geodesic_voronoi_labels`; ties went to goal 0, so a symmetric T-maze
  recorded crossings for right turns only.
- `detect_laps` lap direction uses the closed, centred lap path; it depended
  on where the coordinate origin was. A region lap is a trip that leaves the
  start region on one side and returns on the other, so out-and-backs and
  boundary jitter are not laps, a recording that starts inside the region
  keeps its first lap, and a start region that does not cut a loop raises;
  region laps report `overlap_score=NaN`. Template laps close at passes
  through the start line and start after the last turn back, so laps run at
  different speeds are found with correct boundaries and aborted
  excursions are not merged into the next lap.
- `detect_runs_between_regions` ends a run when the animal re-enters the
  source (outcome `"returned"`); runs overlapped and were double-counted, and
  `running_direction_labels` marked walks back home as outbound.
- `segment_trials` reports a goal entry just past `max_duration` as a
  timeout; the trial was dropped.
- Region events (crossings, trials, runs, laps) at an epoch's stop sample are
  no longer counted inside that half-open epoch.
- `mean_square_displacement` reports the lags it measured (multiples of the
  sample interval); `linspace` labels were up to 16% off, biasing α.
- `compute_trajectory_curvature` is NaN where a turn is undefined (run ends,
  stationary samples) and smooths only defined turns; zeros there leaked
  into real turns. Turns with 3+ position columns are the 3-D angle (a 3-D
  turn of π/3 read π/4). A missing 1-D sample is NaN, not a reversal (π).
- `distance_to_boundary("edge")` uses `Environment.boundary_bins`; on a maze
  with a junction almost every bin counted as an edge. It and geodesic
  `distance_to_reward` measure from the position, not its bin centre.
- `cost_to_goal(cost_map=)` is a cost per unit length integrated along the
  cheapest in-environment path, so the result no longer depends on bin size;
  with no costs it equals the geodesic distance.
- `graph_turn_sequence` labels the corners of the simplified route; it gave
  different turns at 30 and 500 Hz and read bin −1 as the last bin.
- Geodesic `approach_rate` is continuous (it was mostly zeros with spikes at
  bin crossings); `distance_to_reward(metric="euclidean")` is exact, not
  bin centre to bin centre.
- `compute_goal_directed_metrics` measures its distances with `metric` and
  only inside `epochs`.
- Goal alignment is NaN at the goal itself (`arctan2(0, 0)` scored −1).
- `path_progress` is `d_start / (d_start + d_goal)`: 1 only at the goal, below
  1 in a wrong arm or past the goal (both read 1.0).
- `heading_direction_labels` centres sectors on the cardinal directions and
  labels them by centre (`"0°"`, `"90°"`, …); straight runs split between two
  labels.
- `region_reward_field(decay="linear")` gives unreachable bins 0; a
  disconnected component made the whole field flat.
- `compute_home_range` is an occupancy level set that includes every bin tied
  at the cutoff.
- `subgoal_efficiency` skips missing rows (one NaN made every segment NaN).

Breaking:

- `Trial` and between-region `Run` record `outcome` (`"reached"`,
  `"timeout"`, `"returned"`, `"censored"`); `success` is derived. A trial cut
  off by a tracking gap, an epoch edge or the recording end is censored, not
  failed. `Run` also names `source_region` and `target_region`;
  `write_trials` stores an `outcome` column (`outcomes=` replaces
  `successes=`).
- `segment_by_velocity` and `detect_goal_directed_runs` return `(n, 2)`
  `[start, stop)` epochs instead of `Run` objects.
  `detect_goal_directed_runs` scores each approach to the goal (departure to
  arrival) instead of each whole recording stretch, so repeated trips give
  one row each and rest is left out; `min_progress=None` defaults to 20 cm
  in the environment's units.
- `compute_vte_session` keeps one `VTETrialResult` per input trial, with a
  `status` field and NaN metrics for unmeasured trials; trials were dropped,
  so results did not line up with `trials`. `VTESessionResult` derives its
  counts and means and adds `trials_table()`. `classify_vte(NaN)` is `None`.
- `min_speed` result fields are `min_observed_speed`;
  `suggests_deliberation(max_mean_speed=)` replaces `min_speed=`.
- `GoalDirectedMetrics.time_to_goal` is `time_to_reach_goal`.
- `subgoal_efficiency(env, times, positions, subgoals, ...)` takes `times`.
- `graph_turn_sequence(tolerance=)` replaces `min_samples_per_edge=`.
- `distance_to_boundary(boundary_type="obstacle")` is removed (it could not
  work).
- `DecisionAnalysisResult.boundary` is `None` with one goal; crossing times
  and directions are read-only arrays.
- Derived result fields are no longer constructor arguments:
  `PathEfficiencyResult.efficiency`, `SubgoalEfficiencyResult` means,
  `LabelEpochsResult.epoch_labels`/`n_samples`, `cumulative_distance`.
  Behavior result types check their fields at construction.
- Threshold screens (`is_efficient`, `is_goal_directed`, `classify_vte`,
  `suggests_deliberation`) are inclusive (`>=`).

Refused instead of guessed: unsorted, NaN or duplicate times and float bins
in the segmentation detectors, `compute_home_range` and
`decision_region_entry_time`; `percentile=0.95`; `epochs` without `times`;
`min_overlap <= 0` (looped forever); negative or NaN costs in `cost_to_goal`
(hung); a misspelled `metric`; NaN `min_speed`; headings in degrees (warns);
reward times outside the recording (warns); non-positive `max_distance`,
`reference_speed`, `window_duration`, `max_tau`; `alpha` outside [0, 1].

Added: `MSDResult` is exported; `region_reward_field(max_distance=)`;
`DecisionAnalysisResult.goal_regions`/`chosen_goal_region`;
`Crossing.region`.

Docs: missing samples are described as bridged within `max_gap` (about 15
docstrings said they cut the computation); `restrict` defaults to
`closed="left"`; corrected MSD exponent classes and citations (IdPhi:
Papale et al. 2012, Cogn Affect Behav Neurosci); removed misattributed
citations and the user-guide "Replay Analysis" section.

### Event analyses refuse bad input instead of returning wrong numbers

Breaking:

- `time_to_nearest_event`, `event_count_in_window` and `event_indicator` name
  their first argument `times`, not `sample_times`, like every other
  per-sample function. `window` may be passed by position, in the canonical
  events order `f(times, event_times, window)`; `window=` still works.
- `events_to_intervals` raises when an interval stops before it starts; it
  warned and kept the negative-duration row, which also passed any
  `max_duration` filter. Sequential pairing (`match_by=None`) also raises
  unless the sorted starts and stops alternate, `start[k] <= stop[k] <=
  start[k+1]`: a missed exit plus an extra one kept the counts equal and
  silently paired every later event with the wrong partner, returning
  overlapping intervals. Pair by an id column with `match_by=` instead.
- `PeriEventResult` and `PopulationPeriEventResult` derive `bin_centers`,
  `firing_rate(s)`, `mean_firing_rate`, `n_units` and `mean_histogram`
  instead of taking or caching them, so they can no longer disagree with
  `window`, `bin_size` and `histograms` (a hand-built result with `n_units=7`
  and 3 rows reported 7 units). Drop those arguments when building a result
  by hand. Construction now checks every array's shape against the bins
  `window` and `bin_size` give, a finite positive `bin_size`, and integer
  event counts with `n_events >= 1`.
- `PopulationPeriEventResult` takes `mean_sem`, the standard error across
  events of the population-mean histogram, and `plot()` draws it as the
  band. The band was the mean of the per-unit SEMs, which is not the
  uncertainty of the plotted curve: two units firing on alternate events
  have an exactly flat population mean, and got a +/-0.17 count band.
- `peri_event_histogram` and `population_peri_event_histogram` refuse a NaN
  or infinite `bin_size` and one longer than the window, which returned an
  empty histogram and all-NaN summaries, and 2-D `event_times`, which were
  flattened into extra events.
- `ContinuousEventResult` derives `relative_times` from `window` and `dt`
  instead of taking it. Drop that argument when building a result by hand.
- `add_positions` refuses unsorted trajectory `times`, which it sorted, and
  NaN or infinite event timestamps, which it turned into NaN positions,
  like every other events function. Sort the trajectory and drop events
  without a time first.

Results that change:

- `add_positions` samples positions exactly as `align_continuous_to_events`
  samples a signal. An event exactly at a tracked sample gets that position
  even when the sample is isolated by gaps longer than `max_gap` (it was
  NaN), and a one-sample trajectory is valid input. A sample exactly at an
  epoch's stop is outside the half-open epoch, so an event there is NaN
  (it got the sample's position).
- `align_continuous_to_events` wraps sampled circular values to (−π, π],
  the convention of `wrap_angle` and of its own circular `means`; they were
  in [−π, π), so due West read −π in `values` and +π in `means`. An exact
  half-turn between two samples is now interpolated the positive way.
- The PSTH `baseline_rate` (in `summary()` and `summary_table()`) averages
  only bins that end at or before the event. A bin whose center was negative
  but which straddled the event counted as baseline: spikes only at +10 ms
  and +20 ms gave a 5 Hz baseline instead of 0.

- `event_count_in_window` and `event_indicator` count each event at exactly
  one sample when bin-centred windows tile time. Window edges computed twice
  with different float rounding (`s[k] + dt/2` and `s[k+1] - dt/2`) left gaps
  and overlaps: 11,999 events on a 20 Hz camera clock gave 12,462 counts in
  10 Hz bins, and events exactly at sample midpoints were lost about half the
  time. Edges that agree up to rounding are now one instant.
- `align_events` keeps column dtypes and the row labels of `events`. It
  copied each row through a float Series, so integer ids came back as floats
  and two ids above 2**53 could merge into one; the index was reset to
  0..n-1. An event in several windows repeats its label.

Added:

- `epochs=` on `time_to_nearest_event`, `event_count_in_window` and
  `event_indicator`: when events were recorded. A sample whose value depends
  on unrecorded time is NaN instead of counting the unseen stretch as "no
  event": a 5 s reward-history window at the first second of a recording
  reported 0 rewards. With `epochs`, counts and the indicator are float64
  (the indicator 1.0 / 0.0 / NaN); without it they keep their int64 and bool
  dtypes. A time to the nearest event is NaN when an unrecorded event could
  be nearer.
- `PeriEventResult.summary_table()`, with the same columns as the
  population result's. PSTH `summary_table()` and `to_dataframe()` record
  `window`, `bin_size`, `n_events` and `n_events_dropped` in `df.attrs`, and
  `to_dataframe()` has a `firing_rate_sem` column in Hz next to the
  count-unit `sem`. `PeriEventResult.firing_rate_sem` gives the same array.

Fixed:

- Every events function reports bad spike, sample or event times the same
  way: non-numeric input names the argument instead of raising NumPy's
  conversion error, and NaN or infinite times give their count and first
  index.
- `peri_event_histogram` and `population_peri_event_histogram` warn once,
  not once per unit plus once more, for a window longer than 60 s.
- `align_continuous_to_events` queries each event at exactly 0 s. The grid
  `start + dt * j` can land a few 1e-17 s before the event (window
  `(-0.33, 0.33)`, `dt=0.03`), so a categorical or `"previous"` feature
  read the sample before an event that lies on a sample: the zone at
  the event was the previous zone.
- With `epochs` or `spike_window`, an event window that ends exactly at an
  epoch's stop is kept. Its stop, computed as `event + window[1]`, can round
  one ulp past the epoch (`0.1 + 0.2` against `0.3`), which dropped the
  event from `peri_event_histogram`, marked it `outside_epochs` in
  `align_continuous_to_events` and gave NaN in `event_count_in_window`, so
  identical trials were kept or dropped by where they fell on the clock.
- `time_to_nearest_event(signed=True, max_time=..., epochs=...)` is NaN
  where an unrecorded event could be nearer than the true nearest event,
  not only nearer than `max_time`: the sign of a clipped value comes from
  the true nearest event, so a seen event 5 s back read as +`max_time`
  although an unseen one 2.6 s ahead was possible. Without any event,
  `signed=False` with `max_time` gives `max_time` (no event is nearer),
  checked against `epochs` like any other value, instead of all NaN; a
  session without rewards is a known covariate, as in
  `event_count_in_window`.
- `time_to_nearest_event` refuses `max_time=True`, which clipped every
  value to 1 s, and an infinite or non-numeric `max_time`; pass `None` for
  no clipping.
- `align_events` refuses a NaN or infinite event or reference time, which it
  dropped without a word, and a non-DataFrame input with a `TypeError`.
- `filter_by_intervals` refuses NaN event times (with `include=False` they
  were kept as "outside every artifact") and NaN or inverted intervals,
  which silently matched nothing. Membership is one binary search per event
  instead of an events x intervals array.
- `events_to_intervals` and `intervals_to_events` refuse NaN times, a NaN
  `match_by` key and a NaN or negative `max_duration` (NaN dropped every
  interval). `intervals_to_events(which="both")` lists a stop before a start
  at the same time, and an empty input gives a float `timestamp` column.
- `add_positions` refuses positions with more than 3 columns (the 4th and
  later were dropped) or none, repeated trajectory times (which of two
  positions at one instant won depended on sort order; `align_continuous_to_events`
  already refused them) and non-numeric timestamps, which it parsed.
- `event_count_in_window` and `event_indicator` refuse a NaN or infinite
  window bound (a NaN start gave negative counts) and 2-D time arrays.
  `time_to_nearest_event` refuses `max_time=nan`, which returned all NaN.
- `ContinuousEventResult` turns list and tuple fields into arrays and tuples
  before checking them: a list `event_status` passed the checks and then
  reported 0 retained events. Construction also checks `dt`, `window`,
  `max_gap`, `epochs`, interpolation per value kind, unique `feature_ids`, counts within the retained events,
  finite values wherever `support` is True, and the unit of circular
  features, and that `epochs` are sorted and separated as `as_intervals`
  returns them. `align_continuous_to_events` stores every radian spelling
  (`"radian"`, `"radians"`) as `"rad"`.

Faster:

- `peri_event_histogram` and `population_peri_event_histogram` count every
  event at once and keep one unit's counts in memory at a time. With 1e4
  events, one unit of 1e6 spikes takes 20 ms instead of 115 ms, and 100
  units of 1e5 spikes take 1.4 s instead of 5.6 s and peak at 25 MB instead
  of 965 MB. Counts are unchanged.
- `import neurospatial.events` no longer imports pandas.
- `in_epochs`, `restrict_spike_trains` and pose heading find each time's
  epoch with one binary search instead of comparing every time with every
  epoch: 1e6 times against 1000 epochs take 9 ms instead of 1.2 s, without
  the 1 GB times x epochs array. Masks are unchanged.

### Encoding cleanup and faster analyses

Single-unit and population rate maps now share one code path in every
family, and the shuffle tests bin the trajectory once instead of once per
shuffle. Rate maps, scores, p-values and labels for a given seed are
unchanged, except where listed under "Breaking" and "Results that change"
or at float rounding where noted.

Breaking:

- `fill_value` is removed from `compute_spatial_rate`,
  `compute_spatial_rates`, `has_place_field`, `is_place_cell` and
  `place_cell_significance`, and from `analysis_settings`. Rate maps always
  store bins without enough occupancy as NaN: missing, not 0 Hz. The option
  changed only the stored array; decoding, the predicates, the shuffle test
  and every result metric already treated filled bins as missing, so passing
  `fill_value=0.0` before `BayesianDecoder.from_rates` did nothing. For a tool
  that needs finite values, fill a copy with `np.nan_to_num(rates.firing_rates)`
  and keep `rates.spatial_support`; a zero-filled raw array still needs
  `prior=rates.spatial_support * env.bin_sizes` to decode.

Results that change:

- `DirectionalPlaceFields.correlation`, `rate_map_correlations` and
  `population_vector_correlation` call a correlation undefined by the rule
  `field_stability` and `compare_spatial_rates` use: at least three points,
  and a map is flat when its range is within 1e-12 of its largest rate. Two
  shared bins gave exactly +/-1 and now give NaN; a 5 Hz map with 1e-15
  rounding noise gave a finite r and now gives NaN.
  `population_vector_correlation` needs at least three units: with two it
  returned +/-1 at every location, and it now raises.
- `object_vector_score` refuses a map with negative or infinite rates, for
  example a baseline-subtracted or z-scored map. Random noise scored 1.0, and
  an infinite bin silently dropped its ring. NaN bins are still unvisited.
- The JAX backend turns on JAX float64 when it is chosen, not when one of
  its modules is first imported. The first JAX analysis in a process could
  run in float32 (directional rates and binned object-vector maps came back
  float32, with JAX truncation warnings); every JAX call now computes in
  float64. Choosing `backend="jax"` (or `"auto"` with JAX installed) sets
  `jax_enable_x64` for the process, as the first JAX computation did before.
- Binned smoothing on the JAX backend stays in JAX instead of round-tripping
  through NumPy, so its rates can differ from before at float rounding (up to
  2e-14 relative).
- `ViewRatesResult.peak_locations()` uses the occupancy support and returns
  NaN for a silent unit, matching `peak_location()` and `summary_table()`. It
  could report a rate in a never-viewed bin and returned the first bin for
  an all-zero map.

Faster:

- `place_cell_significance` and `spatial_cell_type_significance` bin the
  trajectory once for all shuffles instead of once per unit and shuffle:
  50 units with 100 shuffles took 2.0 s instead of 16 s at 2e5 samples and
  8.6 s instead of 79 s at 1e6 samples.
- `compute_spatial_rates` fills missing positions and bins the trajectory
  once for the population instead of once per unit (1e6 samples, 100 units:
  0.5 s instead of 1.8 s).
- `head_direction_cell_significance`, `spatial_view_cell_significance`,
  `object_vector_cell_significance` and
  `egocentric_object_vector_cell_significance` (and the predicates with
  `criterion="shuffle"`) reuse the observed binning, analyzed intervals and
  occupancy in every shuffle and only recount spikes: about 2x faster for
  head direction and object vectors, 1.4x for view cells.
- Calling `spatial_information_bias()` on each unit of a population reuses
  the population's estimate instead of recomputing it per unit (100 units,
  1600 bins: 0.05 s instead of 5.8 s).
- `population_coverage` diffuses all candidate field peaks in one batch
  (about 5x faster).
- `compute_field_emd` uses sparse transport constraints, and with
  `metric="geodesic"` computes shortest paths only from bins with mass:
  peak memory 634 MB to 15 MB for 214 active bins in a 10,000-bin arena, and
  geodesic runs 5-10x faster.
- `spatial_autocorrelation`, grid scores and their shuffles reuse the
  terms that depend only on the map's missing bins (about 1.7x faster for
  the autocorrelogram). Values change only at float rounding (relative
  differences up to about 1e-14).
- `compute_phase_precession` shuffles build their slope basis once (up to
  about 2x faster), and the default smoothing bandwidth for environments
  without metric units is found about 30x faster.
- `grid_score`, `batch_grid_scores`, `grid_properties` and the grid
  statistic of `spatial_cell_type_significance` build the five
  autocorrelogram rotations once per map shape (`batch_grid_scores` on 100
  maps: 100 ms instead of 180 ms; `spatial_cell_type_significance` for 50
  units with 200 shuffles in a 100 cm box: 16 s instead of 25 s on one core).
  Rotated autocorrelograms differ only at float rounding (up to 1.3e-14), and
  seeded p-values are unchanged.
- `import neurospatial.encoding` no longer imports matplotlib or
  `scipy.stats` (median 0.22 s instead of 0.43 s).

Messages that change:

- A bad spike train in a `*_significance` function names the unit, e.g.
  "place_cell_significance (neuron 1): spike_times must be ...".
- Timestamp errors read the same in every family: "times has N non-finite
  value(s), first at index I." and "times must be monotonically
  non-decreasing; it decreases at N place(s), first a -> b at index K.".
  Non-finite times no longer also report their ordering. Unsorted times say
  how to sort them (`order = np.argsort(times, kind="stable")`, applied to
  every per-sample array), and calls without positions are not told to pass
  position rows.
- `compute_object_vector_rate`, `compute_egocentric_rate` and
  `compute_view_rates` check `method` (and, for views, `gaze_model` and
  `view_distance`) before other settings, matching their single-unit or
  population counterparts. An invalid `method` with no environment or a
  unitless one used to report a misleading "needs a bandwidth" error.
- `spatial_view_cell_significance` reports wrong-length `gaze_offsets` and
  positions that do not match the environment with the same errors as
  `compute_view_rates` (it raised a NumPy broadcasting error), and warns
  once instead of twice about headings that look like degrees.
- `object_vector_cell_significance`,
  `egocentric_object_vector_cell_significance` and, without an environment,
  `compute_object_vector_rates` report positions with the wrong number of
  columns (for example `(n, 3)`) instead of raising a NumPy broadcasting
  error.
- `smooth_rate_maps_batch` refuses a negative, NaN or infinite
  `min_occupancy` on the JAX backend too, so the view and object-vector
  shuffle tests refuse it before shuffling. Every smoothing method compiles
  under `jax.jit` with traced counts, occupancy and threshold; tracing with
  JAX float64 off raises an error that says to enable `jax_enable_x64` first,
  instead of failing with a buffer-size mismatch.
- Single-unit `gaussian_kde` rate maps on the JAX backend can differ from
  before at float rounding (about 1e-15 relative).

### Unequal bins and bin numbering

Bins can differ in size (cells clipped by an outline or split by a wall,
hexagonal, mesh and track bins, `Environment.from_bins`), and their numbering
is arbitrary. Several metrics weighted every bin equally or read meaning into
the bin numbers. On equal bins numbered along the track, results are unchanged
except where noted.

Results that change:

- Field geometry weights each bin by its rate times its area (or length):
  `rate_map_centroid` (both methods), `field_shift_distance`,
  `field_shape_metrics` and `compute_field_emd`. A uniform field on a 10 cm
  square cut into strips 1, 1 and 8 cm wide had its centroid at x = 2.67
  instead of 5. `compute_field_emd(normalize=False)` now moves rate × area,
  so its value carries the bin measure's units.
- Coverage and overlap are fractions of space, not of bins:
  `spatial_coverage_single_cell`, population coverage and redundancy,
  `field_overlap` (a Jaccard index of areas), `compute_region_coverage` and
  `SpatialRateResult.region_coverage`. `in_out_field_ratio` averages rates
  over space.
- `compare_spatial_rates` reports `mean_rate_a` and `mean_rate_b` as firing
  over time (occupancy-weighted, spikes per second on the common bins)
  instead of an unweighted mean of bins: 28 spikes in 8 s now reads 3.5 Hz
  where it read 3.0 Hz when one bin was visited longer than another.
- Border score: a field's wall coverage is the fraction of the whole wall it
  covers, as in Solstad et al. (2008); unvisited wall counts as not covered.
  Before, unvisited wall was left out of the wall's length, so missing data
  raised the score: a field along 20% of one wall scored 0.23 with every wall
  visited, 0.39 with half of the other wall bins unvisited and 0.78 with
  only the field visited; it now scores 0.23 in all three. The distance term
  weights each field bin by its rate times its area. Fully visited maps on
  equal bins score as before; the share of untuned simulated units passing
  the 0.5 cutoff in the user guide's example fell from 46% to 8% because 3%
  of the wall was unvisited.
- Decoding: the default prior is uniform over space (mass proportional to
  bin size) instead of equal mass per bin, which pulled estimates toward
  small bins (untuned cells on a track with one long bin decoded to 66.7 cm
  instead of 50). MAP estimates (`map_estimate`, `map_position`,
  `confusion_matrix(method="map")`) and `credible_region` rank bins by
  density, mass divided by bin size; the credible region includes every bin
  tied with its boundary bin, so it no longer depends on bin numbering. An
  explicit `prior` is a mass per bin: pass `prior=rates.spatial_support *
  env.bin_sizes` for a uniform prior on supported bins. A time bin that no
  position can explain keeps the prior. An environment that combines
  lengths and areas (a corridor joined to an arena) refuses the default
  prior, MAP and credible region, since density has no common unit there;
  decode each component with `env.subset`, or pass a prior.
- Replay fits read each bin's position along the track instead of its
  index: `fit_linear_trajectory` and `fit_isotonic_trajectory` report slopes
  in environment units per second (not bins per second), and
  `detect_trajectory_radon` resamples unequal bins onto equal columns.
  Renumbering the bins changed a clean sweep's fit from slope 100 bins/s,
  r² = 1.00 to slope −19.4, r² = 0.04; it now fits 500 cm/s, r² = 1.00
  either way. Environments without a position along a track are refused.
- `spatial_autocorrelation_radial` counts each pair of bins in both orders
  around one mean per distance band. Pairs were ordered by bin number, so
  renumbering a five-bin path changed one band from +1 to −1; values also
  change for bins numbered in order (a linear ramp reads 0.67 at the first
  lag instead of 1).
- `trajectory_similarity`: `method="correlation"` correlates positions along
  the track, not bin numbers (renumbering changed one score from 0.00 to
  0.44), and refuses environments without a track coordinate;
  `method="jaccard"` is a Jaccard index of areas.
- `shuffle_place_fields_circular`, `shuffle_posterior_circular` and
  `shuffle_posterior_weighted_circular` shift along the track instead of
  rolling bin numbers, which broke fields into pieces on a masked 2-D grid,
  and refuse environments without a track order.

Breaking API changes:

- `env` is the first argument of `in_out_field_ratio`,
  `spatial_coverage_single_cell`, `field_overlap`, `detect_trajectory_radon`,
  `fit_isotonic_trajectory` (no longer an optional keyword),
  `shuffle_place_fields_circular`, `shuffle_posterior_circular` and
  `shuffle_posterior_weighted_circular`. `PopulationCoverageResult` has a
  `bin_sizes` field.

### Missing tracking and `max_gap`

Results that change:

- The head-direction tuning test measures its heading autocorrelation time
  and its spike-count windows in seconds on the observed time, not in rows.
  Missing headings given as NaN rows and the same rows deleted now give the
  same p-value (they gave 0.070 and 0.047 on one recording with 20% of
  frames lost, on either side of 0.05), and dropped frames no longer shorten
  the window. On regularly sampled recordings no calibration verdict changed.
- Animation overlays sample between the real observations on either side of
  a bridged gap instead of treating the filled-in row as an observation.
  With `interp="nearest"` the switch falls at the midpoint between the two
  observations (for samples at 0, 0.4 and 0.8 s with the middle one missing,
  a frame at 0.5 s showed the first position; it now shows the last, as
  with the row deleted), and head-direction arrows follow the real
  observations. Trails and track paths join the two observed rows. A sample
  a custom adapter rejects without giving `interval_valid` is crossed like
  a deleted row.
- `simulate_trajectory_ou` keeps a walk that starts on a wall inside. An
  outward first step from the outline was not reflected, so a walk started
  on the west wall of a 100 cm box left the arena in 99 of 100 samples.
  Steps from an internal wall may leave to either side; walks that start
  away from walls are unchanged.
- `simulate_trajectory_ou` refuses a `start_position` outside the
  environment, or one without `env.n_dims` coordinates, instead of
  simulating a walk the walls keep outside. A start on the outline,
  including one that rounds just past a slanted wall, is accepted.

- A missing tracking sample (a NaN row, for example a low-confidence
  DeepLabCut frame) is treated exactly like a deleted row. A gap is the time
  between consecutive valid samples; a gap no longer than `max_gap` is
  bridged (its time goes to the last valid position and spikes in it count),
  and a longer gap is excluded. Before, one NaN frame always excluded both
  neighboring intervals and split the run, whatever `max_gap` said: on
  simulated 30 Hz tracking with dropped frames and NaN bursts, occupancy
  differed from the same recording with the rows deleted by 7.0 of 60 s, one
  bin's rate by 4.2 Hz, and 21 running bouts were found instead of 19. This
  applies to occupancy and rate maps of every cell family, environment
  occupancy, `bin_sequence` and transitions, speed and kinematics (which use
  the real time between valid samples across a bridged gap), behavior
  segmentation, region visits, trials, path efficiency (which starts and
  ends at the first and last observed samples), continuous alignment,
  decoding ground truth, decode time bins, the all-units-silent warning,
  visibility and animation overlays. `decode_session` and
  `decode_session_summary` tile decode bins on the tracked clock, so a
  tracking loss longer than `max_gap` is not decoded, as when its rows are
  deleted; to decode spans without tracking, predict with a fitted
  `BayesianDecoder` on `times=np.arange(t0, t1, dt)`. `bin_sequence` drops NaN samples
  instead of reporting −1, so −1 means only "outside the environment", and
  functions that take `position_bins` bridge bin −1 like a missing sample.
- `max_gap` defaults to 1.0 s (was 0.5 s) in every function that takes it,
  from one shared constant. The value is calibrated by simulation: on 15
  minutes of linear-track running tracked at 30, 60 and 120 Hz with 1–5%
  dropped frames, DeepLabCut-style bursts of 1–15 low-confidence frames,
  2–5 s tracking losses and a 10 s pickup, occupancy, rate maps, bout counts
  and complete runs were all near their best for `max_gap` between 0.55 and
  2.0 s; 1.0 s is the middle of that range. At 0.5 s the longest routine
  bursts (15 frames at 30 Hz) split running bouts. Choose another value
  when your tracking differs: longer than routine dropped or low-confidence
  stretches, shorter than real tracking losses or pickups.
- A NaN that means "undefined" rather than "not tracked" (for example
  `heading_from_velocity` while the animal is still) is bridged like
  missing tracking when it is shorter than `max_gap`. Pass a smaller
  `max_gap` where that would invent values, as the behavior-around-events
  guide shows.

### Encoding review (`neurospatial.encoding`)

#### Grid score

Results that change:

- `spatial_autocorrelation` returns the Pearson correlation at every lag over
  the bins visited in both copies of the map, full size `(2N - 1, 2N - 1)`.
  It was a circular FFT of N×N lags, so shifts wrapped across the arena and
  unvisited bins counted as zero firing. A lag is defined only when at least
  a quarter of the visited bins (and at least 20) overlap; others are NaN, so
  no correlation rests on a strip of bins along two walls. Grids with many
  inactive bins, and arenas that fill only part of their bounding box, are no
  longer refused.
- `grid_score` sweeps the annulus outward from the central peak and keeps the
  best mean over three consecutive radii (the BNT/opexebo gridness score). The
  fixed ring at 0.2–0.5 of the half-width missed the first ring of fields once
  the spacing was a sizeable part of the arena: ideal 40–60 cm grids in a
  100 cm box scored as low as −0.18 and were labeled "place". They now score
  +1.33 to +1.41 and are labeled "grid". 1–8% of circularly time-shifted
  shuffles reach 0.4, so the docs call 0.4 a screening convention and point
  to `spatial_cell_type_significance` for a verdict.
- `grid_scale` and `grid_properties` report a spacing, orientation and
  orientation spread only from one hexagon's first ring: at least 3
  autocorrelogram peaks within 1.5 times the nearest one, whose directions
  agree within 15° modulo 60°, and whose neighbors are all defined lags.
  Otherwise, or when the grid score is NaN, they are NaN. Second-ring and
  edge peaks gave wrong spacings (66 cm for a 50 cm grid, 71 cm for an 85 cm
  grid), and every time-shifted shuffle got a spacing (now 20%). Peaks are
  separated by the central-peak radius instead of 5 pixels, so they follow
  field size, not bin size.
  `threshold_rel` is relative to the zero-lag correlation.
- On layouts without a rectangular grid (hexagonal, track, mesh),
  `SpatialRateResult.grid_score()` and `SpatialRatesResult.grid_scores()`
  raise `NotImplementedError`, as `spatial_autocorrelation` does, instead of
  returning NaN; NaN now means an all-NaN or constant map. `summary_table()`
  records the refusal in `df.attrs["unavailable_metrics"]`, and a tuned cell
  is labeled "undetermined" instead of "place".

Breaking API changes:

- `grid_score` loses `inner_radius_fraction` and `outer_radius_fraction`.
  `grid_scale` and `grid_properties` lose `min_distance` and take
  `pixel_size=` (the side of an autocorrelogram pixel,
  `autocorrelation_pixel_size(env)`) instead of `bin_size=`; `n_peaks` must
  be at least 3.
- `GridProperties` is frozen with read-only arrays. `peak_coords` are offsets
  in the environment's units (they were autocorrelogram pixels) and
  `n_peaks` is derived from them.
- `periodicity_score` is removed. A hexagonal lattice's radial
  autocorrelation peaks at unevenly spaced distances by construction, so the
  score penalized true grids, and no threshold separated grids from shuffled
  maps. `spatial_autocorrelation_radial` stays.

#### Border score

Results that change:

- `border_score` is the Solstad et al. (2008) score: coverage is the largest
  fraction of one wall covered by one field, and distance is the
  firing-rate-weighted mean distance of field bins to the nearest wall over
  the radius of the largest inscribed circle. Fields are connected bins at or
  above `threshold` (0.3) of the peak and at least `min_area`. On
  rectangular arenas it equals an independent implementation of Solstad's
  score exactly; the docstring lists where BNT and opexebo differ (they
  count distance in whole bins, which lowers their scores slightly). Before,
  coverage was contact over the whole perimeter and distance an unweighted
  mean over the arena diameter: in a 100 cm box a field on one wall scored
  0.07 instead of 0.29 and a broad central field 0.62 instead of 0.12.
- `min_area` defaults to 200 cm² (Solstad et al., 2008) converted to
  `env.units`. Without metric length units (the default for `from_samples`
  and `from_polygon`), a field needs at least 9 bins (the BNT/opexebo
  default) instead of the score being unavailable. `summary_table()` records
  the rule in `df.attrs["border_field_minimum"]`.
- Walls come from the arena geometry in physical units. An outline splits
  into walls at corners, judged against the bin resolution: an octagon has 8
  walls (a cell along one side scores 0.90, was 0.53), a box with rounded
  corners or a jittered hand trace 4, and a pixel-mask hexagon 6 like its
  polygon. Named internal walls are separate walls, and walls declared on the
  outline (`OpenArena(walls=...)`) replace that piece of it. A round arena
  offers each field its best half-ring (Høydal et al., 2018): a 90° arc cell
  scores 0.82 (was 0.66) and a place field near the wall 0.04 (was −0.30).
- Unvisited wall bins are missing, not uncovered: coverage is the covered
  fraction of each wall's observed length, and the score is NaN only when no
  wall is observed. One unvisited wall bin no longer makes the physical score
  unavailable for every unit of a realistic session.
- Wall pieces owned by no bin raise a geometry error that says how much wall,
  where and how to fix it. A geodesic failure of the environment raises once
  for a population instead of marking every unit as failed.

Added:

- `observed_wall_fraction(env, firing_rate)` (how much wall a map observes)
  and `untuned_border_score(env)` (the score of a map firing everywhere:
  0.5 in a convex arena, the baseline to compare against).
  `summary_table()` records both in `df.attrs["border_observed_wall_fraction"]`
  and `df.attrs["border_score_untuned"]`.

#### Head direction

Results that change:

- The head-direction screen tests tuning with occupancy as exposure. The
  count-weighted Rayleigh test measured where the animal faced, not the
  cell: a constant-rate cell's spike headings follow heading occupancy. The
  new test is the score test of a Poisson cosine-tuning model with occupancy
  as exposure, corrected for spike-count dispersion (bursts, slow rate drift)
  estimated from each unit's counts in time windows. Flat-tuned cells with
  headings sampled unevenly within ±60° of East passed
  `is_head_direction_cell(criterion="threshold")` 20/20 times and now 2/20,
  while real head-direction cells still pass 20/20. The test gave p < 0.05
  for 13–69% of untuned bursting cells, now 4–6%. The p-value is NaN
  below 50 spikes in visited bins (was 3) and on a hand-built result without
  `spike_count_dispersion` (pass 1.0 to assume Poisson spiking).
  `classify()`, `summary_table()` and `interpretation()` use the same test.
- Mean vector length uses only visited heading bins, so `classify()`,
  `is_head_direction_cell()`, `summary_table()` and `interpretation()` warn
  when more than 90° of heading was never sampled and point to the shuffle.
- `bin_size` defaults to `None`, meaning 6° in either `angle_unit`, in
  `compute_directional_rate(s)`, `is_head_direction_cell` and
  `head_direction_cell_significance`. The old default `np.pi / 30` was read
  in `angle_unit`, so with `angle_unit="deg"` it gave 0.105° bins (3438
  bins). Degree and radian inputs now give identical maps and statistics.
- Headings are wrapped to [−π, π) and bins tile that range, so
  `peak_location()`, `preferred_direction()`, `to_dataframe()` and the plots
  agree (one curve read 4.24 and −2.0). Any finite radians are still
  accepted. Results record `direction_frame="allocentric"`.
- `tuning_width()`, `tuning_width_deg()` and `tuning_widths()` return NaN for
  a unit whose heading bins were never visited instead of raising.
- `bandwidth` must be `None` or a finite number > 0; `bandwidth=0` raised
  `ZeroDivisionError` in radians and silently skipped smoothing in degrees.
- Headings read as radians that look like degrees (finite magnitudes above
  2π, all within ±360, with a step between samples larger than π) warn and
  name `np.radians` or `angle_unit="deg"`: a head-direction cell with mean
  vector length 0.806 read as 0.015. Unwrapped radians do not warn. The check
  covers directional, egocentric, view and boundary-vector maps and
  phase-precession phases. All-NaN headings now say to check the headings,
  not the positions.
- `head_direction_cell_significance` runs about 3 times faster with
  bit-identical seeded p-values.
- The docs warn that on tracks and mazes heading is locked to position, so a
  one-direction place cell passes both the screen and the shuffle, and name
  controls that hold position fixed.

Breaking API changes:

- `rayleigh_pvalue()` is removed; use `DirectionalRateResult.tuning_pvalue()`
  or `DirectionalRatesResult.tuning_pvalues()`. `summary_table()` gains
  `tuning_pvalue` and `spike_count_dispersion` columns.

Added:

- Directional results gain keyword-only `spike_count_dispersion` and
  `dispersion_dof` fields, `analysis_settings["dispersion_window"]`, and
  `largest_unvisited_arc()` (radians; also in `summary_table().attrs`).

#### Spatial information, sparsity, cell-type labels and shuffle significance

Results that change:

- Information screens subtract the information an untuned cell has by
  chance. Plug-in Skaggs information is positive for a cell that fires at the
  same rate everywhere, so in short recordings untuned Poisson cells passed:
  14/20 at 2 minutes for the place screen, 20/20 up to 10 minutes for the
  object-vector screens and 20/20 at 2 minutes for the view screen. After the
  correction none passed at 20–600 spikes. `is_place_cell(criterion=
  "threshold")`, `classify()`, `label_cell_types()`, `summary_table()`,
  `is_object_vector_cell` and `is_spatial_view_cell` compare
  `spatial_information() - spatial_information_bias()` with their cutoff;
  `spatial_information()` still returns the plug-in value. A unit with fewer
  spikes than the map has effectively independent bins gets a NaN bias and
  fails the screen with a warning.
- Spatial information and sparsity are NaN, not 0, for a silent cell, an
  all-NaN map or zero total occupancy, in both backends and in `summary()`
  and `summary_table()` alike. Sparsity divides by the peak rate first, so
  very small or large rates no longer underflow to NaN.
- Every metric method on spatial rate results reads rates masked to NaN
  outside the occupancy support, so metrics are identical with
  `fill_value=None` and `fill_value=0.0`. Filling raised an untuned cell
  from 0.092 to 0.175 bits/spike.
- Each spatial cell-type label is judged by its own statistic.
  `label_cell_types()` and `summary_table()` return "grid", "border",
  "grid+border" or "place" (tuned and neither). Grid and border cells were
  gated on the place-cell information cutoff, so every simulated grid cell
  with 1 Hz background was "unclassified" while 11% of place cells were
  labeled "grid". On a 1-D track grid and border do not apply and a tuned cell
  is "place". When a score is unavailable, `label_cell_types()` labels the
  cell "undetermined" and warns instead of raising.
- A shuffle p-value is NaN when no null score is finite (it was 1.0, which
  reads as tested and not significant), and a warning names the units whose
  non-finite null scores were left out.
- `place_cell_significance` bins the trajectory once for every shuffle; null
  scores are bit-identical and a 4-unit, 50-shuffle run takes 0.05 s instead
  of 0.22 s.
- A "grid" label needs a hexagonal first ring of autocorrelogram peaks (a
  finite `grid_properties` spacing), on the fixed-cutoff screen and the
  shuffle labels alike. A smoothed-noise map scored 0.50 with shuffle
  p = 0.025 and no ring, and both called it a grid cell; it now falls through
  to its other labels.
- A shuffle verdict of place, view or object-vector cell needs both a
  significant information test and bias-corrected information at the
  screen's cutoff: `CellTypeSignificanceResult.label_cell_types()` (keyword
  `min_spatial_info`) and `criterion="shuffle"` on `is_place_cell`,
  `is_spatial_view_cell`, `is_object_vector_cell` and
  `is_egocentric_object_vector_cell` (keyword `min_info`, which no longer
  raises with the shuffle). Untuned units that passed by chance in 2-minute
  recordings (p = 0.01–0.04, 0.04–0.17 bits/spike beyond their bias) are no
  longer called cells. Units with too few spikes for a bias estimate are
  refused with a warning; the significance functions still return their
  p-values and their docstrings say a p-value alone is not a verdict.
- A shuffle test whose p-value cannot fall below `alpha` because too few
  null scores are finite (`1 / (1 + n_finite) >= alpha`) is "undetermined",
  not "unclassified". p-values are `(1 + k) / (1 + n)` over the `n` finite
  null scores, as the docs now state, and `summary_table()` reports
  `<statistic>_n_finite_null`.
- The 0.5 and 0.3 bits/spike cutoffs are described everywhere as a common
  screening convention; no source derives or calibrates them.

Breaking API changes:

- `count_place_cells(rates, *, min_info=None)` takes the
  `SpatialRatesResult` and counts `rates.classify(min_info=...)`, so it
  applies the bias correction. Passing an information array raises.
- `is_place_cell` names its information screen `criterion="threshold"`, like
  every other cell family (was `"spatial_info"`).
- `place_cell_significance` loses `n_jobs`.

Added:

- `spatial_cell_type_significance(env, spike_times, times, positions)`
  circularly shifts each unit's spikes and recomputes spatial information,
  grid score and border score from the same shifted trains, returning a
  `CellTypeSignificanceResult` with observed and null scores, p-values and a
  `summary_table()` of null percentiles and per-test labels. On 100 untuned
  simulated units, 6%, 1% and 3% had p < 0.05 for information, grid and
  border score; the fixed 0.5 border cutoff flagged 46%. Scores that cannot
  be computed get NaN p-values and a recorded reason.
- `spatial_information_bias()` on spatial, view and object-vector rate
  results, and a `spatial_information_bias` column after
  `spatial_information` in their summary tables, so a unit that fails a
  screen despite high information shows why. `summary_table()` of spatial
  results adds nullable `passes_spatial_information`, `passes_grid_score` and
  `passes_border_score` columns.
- `CellTypeSignificanceResult.label_cell_types()` and `summary_table()` take
  `correction="holm"` (Holm–Bonferroni across each unit's applicable tests:
  the chance that an untuned unit gets any label stays at `alpha`) or
  `correction="fdr_bh"` (Benjamini–Hochberg across every unit and test: the
  expected fraction of false labels in the population stays at `alpha`); the
  default `None` tests each statistic at `alpha`. On 345 untuned simulated
  units 6.7%, 2.3% and 1.0% got some label with no correction, Holm and
  BH; all 30 place and 15 grid cells kept their labels. With a correction the
  table adds `<statistic>_p_adjusted` columns, and a warning says how many
  shuffles are needed when p-values at the shuffle floor cannot pass it
  (with 200 shuffles BH labeled no unit at all).

#### Place fields

Results that change:

- `detect_place_fields` stops searching at a peak-rate floor. Each field was
  cut at 0.2 of its own peak and the search continued below ever smaller
  peaks, so a 20 Hz field plus one isolated 5 Hz bin gave 22 fields; it now
  gives 1. A candidate must peak at `min_peak_rate` (1 Hz, as in FMAToolbox
  MapStats and opexebo), and a candidate whose peak bin rises toward a
  neighbor is the flank of an assigned field. `min_secondary_peak_fraction`
  (default 0.0) keeps neurocode's 60% rule available; at 0.6 it missed every
  secondary field at 20–50% of the main peak.
- The smallest field follows the map's smoothing instead of a fixed 9 bins
  (45 cm on a track with 5 cm bins, which rejected every realistic field): a
  field must be larger than one noisy bin becomes after the smoothing, about
  18 cm on a track or 253 cm² in an open field at a 5 cm bandwidth.
- Coalescent fields split by FMAToolbox's MapStats rule, so subfields are
  sized like single fields. Untuned 1 Hz track maps give one whole-track
  region instead of 2–4 fragments; the docs state that the detector segments
  maps and point to `place_cell_significance` for a verdict.
- Coverage counts only observed bins. `spatial_coverage_single_cell` and
  `population_coverage` divided by every bin, so a cell firing over all of
  the visited half of an arena had coverage 0.5. Region coverage of a silent
  map or of a region with no bins, and undefined population ratios, are NaN.
- `field_shape_metrics` reports orientation as an axial angle in
  [−π/2, π/2) (it could read −3.1), and `area` is physical area, not a bin
  count.
- `compute_field_emd` compares only bins finite in both maps, without the
  warning that fired on every default rate map. Geodesic mass moves only
  along paths; maps with different mass in disconnected parts give `inf`
  instead of jumping walls. The value is in the environment's units.
- `field_shift_distance(metric="geodesic")` raises
  `IncompatibleEnvironmentError` unless both environments have the same bins
  and connectivity, instead of silently returning a Euclidean distance.
- `DirectionalPlaceFields.directionality_index` is the signed index of
  Navratilova et al. (2012), (Σr_a − Σr_b) / (Σr_a + Σr_b) over bins observed
  in both directions. It averaged |a − b| / (a + b) per bin, so noisy
  out-of-field bins dominated: identical bidirectional maps scored 0.30–0.35
  (now −0.03 to 0.05) and an outbound-only cell 0.54–0.70 (now 0.90–0.91).
- `compute_directional_place_fields` keys results by label value in natural
  order (laps 1, 2, 10, not "1", "10", "2"), and every label that occurs gets
  an entry; a label with no analyzable time has an all-NaN map.
- The docs give the effect of not gating by speed (rest firing raised
  information and added fields at track ends) and how to choose `min_speed`,
  and say `gaussian_kde` leaks across thin walls (21–60% of the peak in a
  simulated maze); use `diffusion_kde` or `binned` in walled mazes.

Breaking API changes:

- `detect_place_fields` and `population_coverage` take a required keyword
  `bandwidth` (the map's smoothing; 0 for an unsmoothed map) and lose
  `min_size`. `has_place_field` passes the map's own bandwidth.
- `PopulationCoverageResult` stores only `place_fields`, `is_observed` and
  `bin_centers`; counts, bin sets and `coverage_fraction` are properties.
  `PlaceFieldsResult.n_excluded` is derived from `excluded_reason`.
- `DirectionalPlaceFields` loses its `labels` argument (labels come from the
  `firing_rates` keys) and checks its maps against the environment when
  built.

#### Phase precession

Results that change:

- `compute_phase_precession` rescales positions to [0, 1] over
  `position_range` (default: the spike extent), and `slope_bounds` are
  radians across that range (default ±2π: one theta cycle per field). The old
  bounds were radians per raw position unit, up to 40 cycles across a 40 cm
  field, and noisy spikes aliased onto steep slopes. Slope recovery on
  simulated cells rises from 38–75% to 80–95%.
- `has_phase_precession` decides on the shuffle p-value alone. The
  `min_correlation` cutoff meant a different error rate at every spike count
  and rejected a quarter of weakly precessing cells with p < 0.05.
- A slope at a `slope_bounds` edge (two fields fit as one, or both running
  directions pooled) warns and is flagged by `slope_at_bound`.
  `has_phase_precession` warns only for a significant fit.
- `interpretation()` names precession or recession only for a significant
  fit and prints the correlation and fit quality as numbers, not
  strong/weak bands.
- `has_phase_precession` raises on configuration errors (a bad `n_shuffles`,
  `slope_bounds` or `position_range`) instead of returning False; only too
  few spikes or constant positions return False. An unknown `angle_unit`
  raises.
- The docs say positions must increase along the direction of travel (one
  field and one running direction at a time), state where `theta_phase` puts
  phase 0 (the theta peak; π is the trough), and add a linear-track recipe.

Breaking API changes:

- `PhasePrecessionResult` is frozen; `pval` is renamed `p_value`;
  `slope_units` is removed; `slope` is in radians per position unit,
  `normalized_slope` is radians across `position_range`, and `offset` is the
  phase at `position_range[0]`. It gains a required `slope_at_bound` field.
- `has_phase_precession` loses `min_correlation` and gains `slope_bounds`,
  `position_range` and `min_spikes`.

#### Object-vector, view and boundary-vector cells

Results that change:

- Object-vector maps cover every distance inside the environment by default
  (the bounding-box diagonal for Euclidean distance, the farthest reachable
  bin for geodesic distance), following Høydal et al. (2019). The 0–50 cm
  default cut off a cell tuned 60 cm from an object in a 150 cm box, which
  reported a preferred distance of 2.5 cm; it now reports 57.5 cm.
  `analysis_settings` records `time_beyond_distance_range` and
  `fraction_of_time_in_distance_range`, and a peak in the outermost ring of a
  range that cut time off warns.
- `object_vector_score` scores the distance and direction profiles. Distance
  tuning is the normalized sparsity of the per-ring mean rate (0 when flat, 1
  when all firing is in one ring), and both profiles use only rings sampled
  in every direction, so unvisited bins are not read as silence. A map tuned
  to direction alone scored 0.943 and now scores 0; simulated object-vector
  cells score 0.41 against 0.02 for ring cells and 0.00 for untuned cells.
  The score is NaN with no complete ring or a silent map.
- Object-vector and egocentric maps drop samples outside the environment, as
  place maps do; a sample tracked 1000 cm outside counted as "far from the
  object".
- Object-vector maps and their shuffle test warn when some directions to the
  object were never sampled (an object outside the arena or in another
  frame), which skewed the preferred direction and the score silently.
- `preferred_distance()` and `preferred_direction()` of object-vector results
  are NaN for a unit with no rate instead of raising.
- Object-vector, egocentric, boundary-vector and view maps refuse an
  environment that is not 2-D with a message naming its dimension, and
  object-vector maps refuse a polar environment.
- Boundary-vector maps keep the 0–50 cm default range of Hinman et al.
  (2019) on purpose: an arena-wide range ties firing at one wall to the
  opposite wall and put 45% of simulated preferred directions more than 45°
  off. They record `time_beyond_distance_range` and
  `fraction_of_time_in_distance_range` (ray time).
- View maps cast the gaze to the first wall by default
  (`gaze_model="ray_cast"`). Fixed-distance gaze passed through walls: in a
  U-maze all 100 s of view occupancy landed in the arm behind the divider.
  `gaze_model="fixed_distance"` now stops at the first wall.
  `ops.compute_viewed_location` also defaults to `method="ray_cast"`.
- The docs say that head-direction cells carry view information (the
  heading fixes which wall is in view) and that a place field passes the
  object-vector screen with one fixed object, and name the controls: view
  fields stable across arena halves, and vector maps that correlate across
  object positions.

Breaking API changes:

- Object-vector, egocentric and boundary-vector maps take
  `distance_bin_size` (default 5 cm in `env.units`) and `direction_bin_size`
  (radians, default π/6) instead of `n_distance_bins` and
  `n_direction_bins`, and `distance_range` defaults to `None`. Defaults in cm
  need known length units: with `env=None` pass `distance_range`, and without
  `env.units` pass `distance_bin_size` (and, for kernel methods, `bandwidth`,
  default 5 cm) in the positions' units.
- `object_vector_score` loses `max_distance_selectivity` and takes the
  `ObjectVectorRateResult` or its `(n_distance_bins, n_direction_bins)` map; a
  1-D array raises with the reshape to use.
- Boundary-vector results replace `spatial_information()` with
  `distance_information()`: Skaggs information about wall distance along the
  peak's direction. The whole-map value was not a Skaggs information, since a
  sample's time goes to every ray.
- With `gaze_model="fixed_distance"` (and `compute_viewed_location(method=
  "fixed_distance")`) `view_distance` is required; it is refused with
  `"ray_cast"`. The 10-unit default had no source.
- Polar results read `distance_range`, `n_distance_bins` and
  `n_direction_bins` from `env`; they are no longer constructor fields.
  Object-vector and boundary-vector results gain `method` and `bandwidth`.

#### Rate maps and result classes

Results that change:

- Kernel rate maps (`diffusion_kde`, `gaussian_kde`, `binned`; both backends)
  are NaN outside `spatial_support` (occupied bins at or above
  `min_occupancy`). Smoothed rates in never-visited bins are extrapolations:
  with the animal confined to half an arena, `peak_location()` fell in
  unvisited space for 54/100 units; now 0/100. Smoothed directional tuning
  curves mask unvisited headings the same way.
- `peak_location()` and `peak_firing_rate()` use only the occupancy
  support. A map without a positive rate has a NaN peak location (it was the
  first bin's center).
- With `time_allocation="start"` each spike counts in its interval's start
  bin, where that interval's time goes. Spikes at their interpolated position
  disagreed with the occupancy along the direction of travel: an untuned cell
  on a track had a rate CV of 0.229 around its true rate, now 0.036.
- `min_occupancy` must be finite seconds ≥ 0; NaN masked every bin without a
  warning and negative values skipped masking. Every rate result has a typed
  `min_occupancy` field that defines `spatial_support`.
- `rate_map_coherence` returns the Fisher z (arctanh r) of Muller & Kubie
  (1989) and BNT, not r, and loses `method` (the Spearman option has no
  counterpart in the cited method).
- Every rate result checks its arrays, estimator and bandwidth when built
  (a directional result with 10 rates, 7 occupancy values and 3 bin centers
  was accepted).
- Each metric has one name across families: the `summary_table()` column
  `peak_rate` is `peak_firing_rate`, `spatial_info` and `view_spatial_info`
  are `spatial_information`, and `ViewRateResult.view_spatial_information()`
  is `spatial_information()`.
- `unit_table` is copied on every read, so editing it cannot misalign units,
  and every population family keeps the `unit_table` of `SpikeTrains` input
  and records whether its unit labels were generated.

Added:

- Every rate result counts each unit's spikes outside the analyzed intervals
  (before or after tracking, in gaps, outside epochs or `spike_window`) as
  `n_spikes_outside_intervals`, also a `summary_table()` column.
- Every family records `method` (and `bandwidth`) in `summary()`,
  `to_dataframe()` and `summary_table().attrs`.
- NWB spatial-rate tables (schema 2.5) store `min_occupancy` and
  `n_spikes_outside_intervals`; files without `min_occupancy` are refused,
  since their support threshold is unknown.

#### Walls, transparent walls and drop edges

Results that change:

- A physical boundary has a kind that says what it blocks: `"wall"` blocks
  movement and gaze, `"transparent_wall"` and `"drop"` (the edge of an
  elevated track or platform) block movement only. Climbing a wall or
  leaning over a drop is not modeled. Gaze (ray-cast viewed locations,
  viewsheds, line of sight, view maps, `SpatialViewCellModel`) stops only at
  walls; a ray that leaves the floor views nothing (NaN). Border scores,
  boundary-vector maps, boundary distances, `BorderCellModel` and
  `BoundaryVectorCellModel` use every kind, so elevated mazes are analyzed
  instead of refused: a border cell on an elevated square platform scores
  exactly as in the walled box, as boundary-vector cells respond to drops
  (Lever et al., 2009) and most border cells keep firing when the walls are
  removed (van Wijngaarden et al., 2020). Inferred domains (`from_samples`,
  masks) have no physical outline, and wall-based analyses still refuse them
  with a message naming `outline="drop"`.
- `wall_fit="split"` keeps a bin for every position in the arena. A grid
  drops the cells whose centers lie outside a slanted or curved outline and
  gives a position in the arena part of such a cell to the nearest
  neighboring bin; the split cells left that arena out, so those positions
  had no bin (1.8% of the area of a non-convex arena with slanted edges on
  3 cm bins, about 2,500 of 140,000 uniform points). The split cells now
  take that arena, so every position falls in a piece of the bin the grid
  gives it and the cells' areas add up to the arena's. Bins along such an
  outline grow and their centers move toward the outline.
- `Environment.clip` keeps the same arena: a clip that reaches a slanted or
  curved outline lost the positions a grid gives to a bin from a dropped
  neighboring cell (2,179 of 105,942 uniform points in a box clip of the
  same arena). Every position inside the clip polygon that the parent
  gives a bin now falls in a piece of that bin, and the clipped cells'
  areas add up to the clipped arena's. `bin_mapping_from` paired 30 of
  those bins with their parent bin although the clipped bin had lost
  positions; a bin that takes such arena is a different cell, so it is now
  reported unmapped (its values are not carried) instead.

Breaking API changes:

- `physical_footprint_known` is removed from every arena. `OpenArena(polygon,
  *, outline="wall", walls=..., wall_kinds="wall")` takes the outline's kind
  (None for a non-physical outline) and one kind per named wall (a single
  kind, a mapping by wall name, or one per segment); a named wall lying on
  the outline overrides that stretch of it. `MaskArena(outline=)` replaces
  its flag, and arenas expose `outline` and `wall_kinds`.
  `neurospatial.arena.BoundaryKind` names the kinds. The geometry helpers
  `boundary_geometry`, `physical_walls`, `boundary_view` and
  `physical_ray_hits` take a required `blocking="movement" | "gaze"`. The
  arena codec (version 3) and `STATE_FORMAT` (7) record the kinds and refuse
  older records; save them again from rebuilt environments. The
  `elevated_arena` maze helper is removed.

#### Simulation and mazes

Results that change:

- `simulate_trajectory_ou` varies speed (gamma-distributed with an OU time
  course) instead of holding it at `speed_mean`, mirrors steps off walls
  instead of reversing them, and never crosses internal walls (53 divider
  crossings in 15 minutes before). Ten minutes at 30 Hz take 0.07 s instead
  of 1.1 s.
- `SpatialViewCellModel` gets the viewed location the way the view analysis
  does, by ray casting to the first wall by default; simulated gaze passed
  through walls in 24% of samples in a box and 83% in the Hampton Court maze.
- `tmaze_alternation_session` runs to both arms (the right arm had no bins),
  and uniform field coverage on a track spaces field centers along the
  track.
- Each maze declares its edges as its published apparatus has them. Drop
  edges: linear track, radial arm, Barnes, honeycomb, crossword, cheeseboard,
  W and plus maze. Opaque walls: hamlet, Hampton Court, repeated T and Y,
  rat HexMaze, small hex, square maze, watermaze, and the T and Y mazes
  (Wijnen et al., 2024 describe walls; they were elevated before). Sungod
  has an opaque outline with 14 transparent stretches between its arms
  (`arm_k_wall_facing_arm_j`), so simulated and analyzed gaze crosses
  between arms: 52% of random gaze rays now land farther away (median
  4.1 → 41.6 cm). Where a source does not say, the docstring states it and
  the maze uses the common open build.
- Simulated cells default to published values, converted from cm to the
  environment's units. Place cells: width 11.1 cm and peak 12.4 Hz from the
  median CA1 open-field field in Mizuseki et al. (2012); on the linear-track
  and T-maze sessions 17.5 cm and 14.5 Hz from the same paper's track data.
  Head direction: peak 35 Hz and concentration 9.1 (a 22.5° half-width) from
  Taube, Muller & Ranck (1990). Grid spacing 41 cm, the dorsal-most cells of
  Hafting et al. (2005). Border-cell distance tolerance 9.8 cm and
  object-vector distance 21.2 cm from Høydal et al. (2019), and
  object-vector cells fire at the same vector from every object
  (`object_selectivity="any"`, as Høydal et al. found with 2–6 objects).
  Values no source supports (baseline rates, the remaining peak rates) are
  marked illustrative in each docstring. The place width no longer scales
  with `bin_size`, so simulated ground truth does not change with the
  analysis binning; an environment without length units needs an explicit
  `width`.
- Place fields stay Gaussian beyond five widths (the rate sat on a
  7.5e-05 Hz floor there), and object-vector cells with very sharp direction
  tuning return their peak rate at the preferred direction instead of NaN.
- `validate_simulation` compares each cell's center error with 1.5 times its
  true field width and requires a field correlation of 0.9 (was a 2-bin
  center error and 0.5). Calibrated on 180 s and 600 s open-field sessions
  with 6–17.5 cm fields: 94% of correctly simulated cells pass, 96% of cells
  whose ground-truth center is moved by one width fail and every cell whose
  ground-truth width is tripled fails. The old default failed 71% of correct
  cells and passed 93% of moved ones. Short sessions with small fields (180 s,
  6 cm) pass only 69%; the docstring gives the numbers. The per-cell limits
  are returned as `max_center_errors`.
- `from_polygon` gives a grid cell centered exactly on the outline to its
  neighboring bin. Positions there were dropped from occupancy, and wall
  pieces and ray-cast hits there had no bin, so border scores and view maps
  raised on the T, W and crossword mazes and on curved or slanted arenas.
  The small hex maze no longer has zero-width slits between wall hexes.

Breaking API changes:

- `BoundaryCellModel` is replaced by `BoundaryVectorCellModel` (Barry et
  al., 2006: every visible piece of wall contributes) and `BorderCellModel`
  (firing by distance to the nearest wall), measured against the declared
  walls. Both default their tuning (see above); `BoundaryVectorCellModel`
  draws a random preferred direction from a new `seed`.
  `boundary_cell_session` becomes `border_cell_session` (`n_boundary_cells`
  becomes `n_border_cells`), and `simulate_session`'s
  `cell_type="boundary"` becomes `"border"`.
- `grid_cell_session(grid_spacing=)` defaults to 41.0 (was 50.0), and
  `linear_track_session` passes extra keyword arguments to its place cells.

### Operations review (`neurospatial.ops`)

Results that change:

- A NaN bandwidth, wavelet scale, `max_distance_factor`, scale-bar length,
  `max_distance`, distance `cutoff` or `neighbors_within` radius is refused.
  A sign check alone (`value <= 0`) let NaN through, so a NaN bandwidth made
  every basis function NaN and a NaN `max_distance` marked no point outside.
  Infinite bandwidths, scales, factors and lengths are refused too; an
  infinite cutoff, radius or `max_distance` still means no limit.
- `env.nearest_bin` breaks ties with the same rule as `env.bin_at` on
  nearest-center layouts (tracks): centers equally near within rounding at
  the coordinates' magnitude, lowest bin index. The former fixed 1e-10
  tolerance missed ties far from the origin, so a point midway between two
  bins of a track at 3.7 km, or of a grid in millimeters at 1 km, could take
  the higher bin.
- `resample_field` reads the source field with `env.interpolate(mode="nearest")`
  instead of its own copy of that lookup, so it refuses a field with an
  infinite value, for both methods, as `interpolate` does. Finite fields
  resample to identical values.
- New `Environment.bin_spacing`: the typical distance between neighboring
  bins, in the environment's units, computed once over every bin and cached.
  On a linearized track it is the median bin length along the track; on an
  egocentric polar environment it is measured between places in the animal's
  plane. Every default scaled by "a bin spacing" now reads it:
  `nearest_bin(max_distance_factor=)`, `map_probabilities`' default limit,
  the heat-kernel wavelet basis, simulated place-field widths and
  `validate_simulation`'s `max_center_error`. On a polar environment
  `validate_simulation`, the track-animation warning and fastplotlib point
  sizes measured (distance, angle) rows, so the angle bin in radians (0.39
  for a pi/8 bin) stood in for a length; on a track `max_distance_factor`
  and the wavelet basis used straight-line neighbors, which can lie on
  another arm.
- `stats.wrap_angle` returns its documented (-π, π]: a half-turn either way
  is now +π, not -π. Egocentric bearings use the same function, so the
  value just above π, which rounded to -π, now also stays at +π.
- Viewsheds are exact. `compute_viewshed`, `compute_view_field`,
  `compute_viewshed_trajectory` and `visibility_occupancy` sampled each of 360
  rays at 100 points, so bins smaller than the sample spacing were skipped:
  in an open 200 cm box with 1 cm bins, 22–66% of the bins counted as
  visible, and `visibility_occupancy` gave 0 s to most of the box. A bin is
  now visible when the direction to its center is in the field of view and
  the straight line to its center crosses no wall. `n_rays` is removed.
  `visibility_occupancy` over 1000 frames runs in 0.6 s instead of 9–39 s.
- `ViewshedResult.occlusion_map` counted ray samples per bin (high near the
  observer), not visibility. It is replaced by `visibility_map`: 1 visible,
  0 hidden, NaN for a missing observation. `visible_bins`, `n_visible_bins`
  and `visibility_fraction` derive from it, and the constructor checks that
  its fields agree.
- Linear occupancy (`time_allocation="linear"`) on 1-D grids and on grids of
  three or more dimensions now counts an interval that crosses the edge of the
  environment like 2-D layouts do. An interval entering from outside added
  nothing; it now adds the time its path spends inside. With
  `return_seconds=False`, an interval leaving the environment added a whole
  count; it now adds the inside fraction. 2-D layouts are unchanged.
- `resample_field` filled destination bins up to 10 source bins beyond the
  source with the source's edge value. A destination bin outside the source
  environment is now NaN. A source track built without `track_width` is
  refused, since its extent is unknown.
- `resample_field(method="diffuse")` treats missing (NaN) source values the
  way `env.smooth(mode="average")` does. It averaged over the observed bins
  without the support floor, so far from every observed bin it divided
  truncation noise by noise: one observation of 5 on a 100-bin line gave 19
  negative bins down to -53,000. Those bins are now NaN.
- `graph_convolve(normalize=False)` read NaN as 0 (an all-NaN field became
  zeros). A bin whose kernel puts weight on a NaN bin is now NaN.
- `spatial_basis` in 3-D sized its bandwidths by the square root of the
  extents' product, about 11 times too broad for a 120 cm cube; it now uses
  their geometric mean.
- `chebyshev_filter_basis` weighted neighbors by edge length, so diagonal
  neighbors coupled more strongly than face neighbors and bins touching only
  at a corner coupled most. It now uses the same finite-volume operator as
  smoothing; values change and layouts without cell faces are refused.
- `estimate_transform` returned a singular transform for collinear landmarks
  and an identity rotation for coincident ones; both now raise, as do
  non-finite landmarks (naming the row). The similarity scale is the
  least-squares estimate, which changes fits on noisy landmarks slightly.
- The distance functions indexed their matrices by graph insertion order but
  read them by node id, so a graph built out of order gave wrong distances.
  They now refuse a graph whose nodes are not `0 .. n_bins - 1`, and refuse
  a `weight` attribute that some edge lacks (a misspelt name counted hops).
- The `geodesic_rbf_basis` design-matrix recipe used `env.bin_sequence`,
  which drops repeated bins, so rows no longer matched time bins. The
  examples now use `env.bin_at(positions)` and drop outside samples.

Breaking API changes:

- `Affine2D` is removed; the 2-D factories return `AffineND`. `AffineND`
  refuses a matrix that is not finite, homogeneous and invertible, stores it
  read-only, compares with `==` by value, and refuses points whose last axis
  does not match (an `(x, y, likelihood)` array was silently reshaped).
- `VideoCalibration` is frozen, computes its inverse when built, and requires
  a positive integer frame size.
- `convert_to_cm` and `convert_to_pixels` require `cm_per_px` (it defaulted to
  1, labelling pixels as cm). `from_rotation_matrix` refuses matrices that
  are not rotations.
- `map_probabilities` takes the source alignment as one `AffineND`,
  `source_transform=`, instead of `source_scale`, `source_rotation_matrix`
  and `source_translation_vector`, so `estimate_transform(source_landmarks,
  target_landmarks)` passes straight in. `get_2d_rotation_matrix` and
  `apply_similarity_transform` are removed; the new `rotate_2d(angle, *,
  center=None)` builds a rotation in radians, about `center` when given, so
  turning an arena about its center no longer needs `c - s * R @ c`.
- `map_probabilities` refuses to map when more than `max_outside_fraction`
  (new, default 1e-6) of the probability lies outside the target: on source
  bins whose centers are in no target bin and farther than `max_distance`
  (default `target_env.bin_spacing`) from every target bin center. One rule
  covers both limits, so an explicit `max_distance` also keeps centers that
  lie inside a coarser target bin. A smaller share, such as a posterior's far
  tail, goes to its nearest bin; raise `max_outside_fraction` to accept a
  known mismatch, and `max_distance=math.inf` keeps the old nearest-bin
  assignment. It also refuses non-finite probabilities and `eps <= 0`.
  `ProbabilityMappingParams` is removed.
- `compute_diffusion_kernels` and `geodesic_rbf_basis` take `bandwidth=`
  instead of `sigma=`.
- `geodesic_distance_matrix` loses `n_states`. `distance_field`,
  `neighbors_within` (both metrics) and the basis functions refuse `-1`,
  out-of-range and non-integer bins instead of dropping them, truncating them
  or reading `-1` as the last bin.
- `FieldOfView` loses `blind_spot_behind` (the presets already encode it
  through `left_angle`/`right_angle`) and refuses non-finite or crossed
  bounds. `compute_viewed_location` defaults to `max_distance=None` (reach
  every wall; the 100-unit default returned NaN in larger arenas) and loses
  `method="boundary"`, which ran the same code as `"ray_cast"`; the view
  encoders and `SpatialViewCellModel` lose `gaze_model="boundary"`.
- `EgocentricFrame` is removed; use `allocentric_to_egocentric` and
  `egocentric_to_allocentric`. Geodesic `compute_egocentric_distance`
  refuses a target outside every bin instead of returning a NaN column, and `allocentric_to_egocentric` refuses a `points` time axis that
  differs from `positions`.
- `TieBreakStrategy` is a string `Literal`; the enum is removed.
- `normalize_field` refuses arrays that are not 1-D (a `(n_time, n_bins)`
  array was normalized as one distribution) and loses its unused `eps`.
  `apply_kernel` refuses NaN fields, pointing to `env.smooth`, and refuses
  `bin_sizes` with `mode="forward"`. `select_basis_centers` loses
  `method="grid"`, which always raised.
- Visibility, egocentric and alignment functions check that positions,
  headings and points have matching lengths and shapes.

### Spike, interval and result inputs

- Spike times must be finite everywhere. Decoding (`bin_spikes_in_time`,
  `decode_session`, `BayesianDecoder.predict`) silently dropped NaN spike
  times, biasing counts low, while encoding and peri-event analyses refused
  them. Now every entry point, including `SpikeTrains`, refuses NaN or
  infinite spike times and names the unit by its label.
- A `(n_spikes, 1)` column of spike times (the default `scipy.io.loadmat`
  shape) was read as n_spikes units of one spike each; it now raises and
  suggests `spike_times[:, 0]`. A 2-D array whose columns, not rows, are the
  units now raises and suggests `spike_times.T`, and NaN before a spike in a
  row is refused instead of being dropped as padding.
- A pynapple `Ts` or pandas `Series` of spike times is one unit. Before, it was
  taken for a group of units, with one unit per spike or a cryptic error. A
  dict of unit id to spike train is a labelled group, and a DataFrame is
  refused with how to convert it.

- `max_gap` is checked wherever it is used. Encoding accepted `max_gap=-1`,
  NaN or infinity, excluded every interval and recorded the bad value in
  `analysis_settings`; every analysis now refuses a `max_gap` that is not a
  positive finite number of seconds (or `None`), including strings and
  booleans. A speed gate (`min_speed`) without `speed` now raises instead of
  being skipped.
- With `max_gap` equal to the sampling interval, float rounding of the
  timestamps makes a quarter to a half of the intervals count as gaps. The
  mask is unchanged, but the warning now names this case and suggests a
  `max_gap` above the sampling interval, instead of saying (at 1 kHz) that
  `times` are probably not in seconds or (at 30 Hz) saying nothing.
- Decoding warns when whole `dt` bins leave more than 10% of the observed
  time undecoded. Each recording run keeps only whole bins, so with frequent
  tracking dropouts a large `dt` silently dropped the end of every run and its
  spikes (27% of the observed time in one example at `dt=0.5`). The warning
  names `dt` and `max_gap`; `warn_on_drop=False` silences it.
- Unit labels are checked the same way everywhere. `unit_ids` refuses a
  single string (which split `"ab"` into units `a` and `b`), a scalar, and
  missing (`None` or NaN) labels, which `sel(unit_id=...)` could never find.
  `unit_ids` that equal a spike group's own labels only in value (`1.0` for
  `1`, `True` for `1`) now raise, since results key shuffle seeds by the label.
  `RateComparisonResult` refuses duplicate `unit_ids`, and a `unit_table` that
  is not a DataFrame is named as such instead of reported as a length mismatch.
- `detect_region_visits`, `DecodingResult.error_against` and the
  true-position overlay of `DecodingResult.plot` now give the shared
  excluded-interval warning. With `times` in milliseconds, visits split at
  every sample and the decoding error was all NaN, with no warning.
- Result and record classes that hold arrays compare by identity. Comparing
  two equal-valued copies with `==` raised "truth value of an array is
  ambiguous"; it now returns `False`, and compare their arrays to test values.
- Results without a `to_dataframe()` or `plot()` no longer inherit a stub
  that raises `NotImplementedError`; the method is absent
  (`AttributeError`), as the API contract says for results such as
  `ResampledPathResult` and `ContinuousEventResult`. A result's repr names an
  error raised by its `summary()` instead of showing `ClassName(...)`, and
  rounds NumPy `float32` metrics like other floats.
- A `missing_label` that matches no label but differs from one only in case or
  spaces (`"Rest"` for `"rest"`) warns, since that label would otherwise be
  kept as a real condition or direction.
- Every error message built from what/why/fix now labels its reason
  `Why:`; 80+ messages printed the reason as a bare sentence.

### Layout review

- Track arms that meet at a junction are now all adjacent to one another.
  Before, the arm ends at a node were chained in `edge_order` order, so on
  T, Y, plus and W mazes one arm reached another only through a third:
  geodesic distance, smoothing and decoder transitions across the junction
  were too long for some arm pairs, and which pairs depended on `edge_order`.
  `env.edge_pairs` gains the missing junction pairs. For diffusion, the faces
  across a junction share the node's conductance (the node eliminated from
  the star of arm ends), so smoothing across a junction of three or more
  arms is not faster than along a track.
- A track edge between two segments now has the along-track length through
  the junction node as its `distance`, not the straight chord between the
  bin centers that cuts the corner. Graph distances across a bend or
  junction now match the track faces used for smoothing; at a 90° bend with
  5 cm bins the edge grows from 3.54 to 5.0 cm.
- `close_gaps=True` no longer drops the visited bins on the grid's outer
  ring. The closing step treated space past the grid as empty and eroded the
  border, so on an open field with 10 cm bins 40 of 121 bins and 19% of
  samples were lost along the walls. Closing now only adds bins.
- Every layout refuses a build that leaves no active bins, with a message
  that says why and how to fix it. Before, `from_polygon` on a polygon that
  holds no cell center and `from_grid_mask` with an all-False mask built an
  environment with zero bins, on which `occupancy` returned an empty array,
  and hexagonal layouts failed with a NumPy reduction error.
- Triangular meshes over a polygon with holes now tile the arena exactly.
  Only the outer outline was sampled, so triangles spanned each hole's edge:
  in a 10 x 10 arena with a 4 x 4 hole, 6% of in-arena positions (a ring
  0.5 wide around the hole) got bin -1 and their samples were dropped.
  Every ring of the polygon is now a chain of triangle sides, so a hole or
  notch narrower than `point_spacing` is followed too: a 0.2-wide hole in a
  10 x 10 square was bridged by triangles that covered 97 of its 98.8 area.
  Meshes are triangulated near the origin (the polygon's lower-left bound),
  so they no longer depend on where the polygon lies; a mesh away from the
  origin may pick the other, equally valid diagonal in lattice cells.
- Bins that meet only outside the arena's outline are no longer neighbors,
  in every environment with a known outline (`from_polygon`,
  `from_samples(arena=...)`, `rebin`, `from_bins`). Their centers can both
  be inside while the corner or side they share lies in a slit or past a
  concave corner, such as the inner corner of a Y-maze junction, so
  geodesic distance and smoothing passed through the wall. `rebin` no
  longer warns about such pairs across a barrier in the outline: they are
  now closed.
- Grid cells are exactly `bin_size` wide. Before, the bin count was rounded
  up and the cells were shrunk to fit the extent, so `bin_size=3` on 0-100 cm
  gave 2.94 cm cells, `bin_size=7` gave 6.68 x 6.69 cm cells that were not
  square, and `layout_parameters["bin_size"]` named a size no cell had; `rebin`
  already made exact cells. Now an extent that is not a whole number of cells
  is widened equally past both ends, so every cell center stays inside it.
  This applies to `from_samples`, `from_polygon` and `RegularGridLayout`,
  with or without an arena: arena bounds that are a whole number of cells
  still put cell edges on the arena's edge. Rebinning by a whole factor of the
  bin size now nests the cells. A NaN or infinite `dimension_ranges` entry is
  refused instead of silently building one cell. A grid no longer depends on
  where its range lies: a 1-unit range at 1e6 with `bin_size=0.1` was read
  as a single point (a relative `np.isclose` tolerance of about 10) and got
  11 cells instead of 10.
- Every layout checks its cell size (`bin_size`, `hexagon_width`,
  `point_spacing`, `pixel_size`) the same way, with an `[E1002]` what/why/fix
  message. A NumPy scalar such as `np.float32(2.0)` now works; before,
  `from_samples` raised `TypeError: object of type 'numpy.float32' has no
  len()` and `np.int64(2)` gave "length must be 2, got 2.0". NaN or infinite
  hexagon widths, mesh spacings and pixel sizes, which failed later with
  unrelated NumPy or locator errors, are refused up front, and a string or
  boolean size is a `TypeError` instead of being read as a number.
  `neurospatial.layout.validation` now holds this one check,
  `validate_cell_size`; its unused `validate_bin_size` and
  `validate_dimension_ranges` are removed.
- Hexagonal field plots draw unvisited (NaN) bins in `nan_color`, as grid,
  mesh and polygon plots do. They were drawn transparent, so with the default
  light gray they looked like space outside the arena.
- `GraphLayout.linear_point_to_bin_ind` maps the exact end of the track (a
  reward well at the last node) to the last bin instead of -1, as `bin_at`
  does. A position counts as on a bin edge only to within the edge's float
  rounding: the gap-start check used a tolerance relative to the linear
  coordinate, so 1e6 along a track a position up to 10 units into a gap was
  given the bin before it.
- A built layout engine owns read-only copies of its arrays (`bin_centers`,
  `active_mask`, `grid_edges`, and a track's linear centers). `MaskedGridLayout`
  kept the caller's mask itself, so editing it after `build()` left the
  engine with more bins than grid cells and `from_layout` refused it with an
  unexplained mismatch. A `build()` that raises now leaves the engine unbuilt
  (`binning()` raises `LayoutNotBuiltError`) instead of mixing the old bins
  with the new grid.
- A negative or fractional `bin_count_threshold` is refused with a message
  naming the value. Grid and hexagonal layouts used to accept it silently, as
  if it were 0.
- Track plots (`env.plot()` on a track, `GraphLayout.plot`) show their title
  and honor `figsize`. They silently ignored every keyword argument, including
  the `node_kwargs`, `bin_edge_kwargs` and `show_bin_edges` options
  `GraphLayout.plot` documented; an option a track plot does not take is now
  a `TypeError`. Every layout engine's `plot()` draws the same picture as
  `Environment.plot`, through one shared method.
- `create_layout` is typed to return the built-in engine it builds, so type
  checkers accept the documented members (`bin_centers`, `layout_type`,
  `connectivity`, `bin_sizes()`, `plot()`) on its result. Before, its return
  type was the bare `LayoutEngine` protocol, which has only `build()` and
  `binning()`.
- `create_layout` with a keyword its engine does not take raises
  `TypeError`, as Python does for an unexpected keyword, with a message that
  lists the options the engine's `build()` takes. It raised a bare
  `ValueError` naming only the unexpected keyword.
- `get_layout_parameters` marks each build option `'required'`: True or
  False. A required option and one that defaults to None both reported
  `'default': None`, so the two could not be told apart.
- A built-in layout engine's `layout_type` is typed `ClassVar[str]`, so
  type checkers flag `layout.layout_type = ...` on an instance. Assigning it
  relabeled that one engine, and the environment built from it reported the
  wrong layout and rebuild hints; a custom label belongs on a subclass.
- `str(LayoutType.REGULAR_GRID)` and f-strings give the label
  (`'RegularGrid'`) on every supported Python version. On Python 3.11 and
  later they gave `'LayoutType.REGULAR_GRID'`, so messages and file names
  built from a `LayoutType` differed from those built on 3.10.
- `ScaleBarConfig` refuses invalid options when it is made, with a message
  that names the option and the allowed values: a zero, negative or
  non-finite `length`, a `position` or `box_style` outside the listed
  choices, a `background_alpha` outside [0, 1] and a non-positive
  `font_size`. Before, all of these were accepted; an unknown position was
  silently drawn at the lower right. Scale-bar labels print at most six
  significant digits, so `length=0.1 + 0.2` reads "0.3 cm", not
  "0.30000000000000004 cm". Its docstring now says which options napari
  ignores and that the fastplotlib backend cannot draw a scale bar; it
  claimed several options worked on all backends.
- Calling an unbuilt layout engine raises `LayoutNotBuiltError` naming the
  method that was called, such as `TriangularMeshLayout.binning` or
  `HexagonalLayout.bin_sizes`. Messages named private state
  (`_full_delaunay_tri`, `hex_radius_`, "hexagonal geometry") or an
  attribute the method read, and `ShapelyPolygonLayout.outline()` raised a
  bare `RuntimeError`.
- `ImageMaskLayout.build` requires `pixel_size`, as
  `Environment.from_pixel_mask` already did. Without it the layout silently
  used 1.0 per pixel, so positions in cm were binned as if each pixel were
  1 cm wide, and `layout_parameters["pixel_size"]` recorded None instead of
  the size used.
- A reversed `(max, min)` dimension range is refused, with the pair and
  axis named, by `create_layout`, every layout engine that takes ranges and
  `get_n_bins`, as `Environment.from_samples` already refused it. The
  layouts silently reordered it, so a swapped pair (often the wrong column
  or sign) built a grid without a word, and `get_n_bins` returned a negative
  count. `get_n_bins` also ignores positions rows with a NaN or infinite
  coordinate, and refuses a range that is not finite.
- The large-grid memory warning points at your own call, not at a line inside
  neurospatial, and no longer suggests `infer_active_bins=True`, which cannot
  shrink the full grid the estimate counts.
- Layout engines built directly (`create_layout`, `RegularGridLayout`,
  `HexagonalLayout`) treat a position row with an infinite coordinate as a
  missing sample, as `Environment.from_samples` does. Before, a regular grid
  refused it with a message about a non-finite range and a hexagonal layout
  raised `OverflowError`.
- `ShapelyPolygonLayout` refuses an empty or flat polygon by name; it failed
  with a message about a `(nan, nan)` dimension range.
- A layout engine's `build()` called without a required option (for
  example `create_layout("RegularGrid", positions=...)` without `bin_size`)
  names the engine and the missing option, with a fix, instead of Python's
  bare "missing a required argument".
- A track `edge_order` entry whose two nodes no edge of the graph joins is
  refused with a message naming it; the build failed later with a bare
  `KeyError`.
- A misspelled layout option, passed to `create_layout` or directly to an
  engine's `build()`, is named in one message pointing to
  `get_layout_parameters()`. Before, `create_layout` named it, while a direct
  `build()` reported a missing required option instead of the misspelling.
- `HexagonalLayout` refuses a non-finite `dimension_ranges` end with the
  same message as the grid layouts; it raised "cannot convert float NaN to
  integer".
- Building an environment from a triangular mesh is about twice as fast:
  face normals are computed for all neighbor pairs at once (0.40 s to
  0.02 s for a 64k-triangle disk, computed twice per build), with identical
  results. Hexagonal `plot_field` draws one collection instead of a patch
  per hexagon (about 5x faster at 13k hexagons; the collection is now a
  `PolyCollection`), and connections are drawn from the neighbor pairs.
- `plot_field(nan_color=None)` leaves NaN bins undrawn on grids and meshes
  too, as documented, instead of using a custom colormap's bad color; a
  `nan_color` with its own alpha keeps it there as on hexagons and polygons.
- `ImageMaskLayout` cell centers use the edge-midpoint rule of the other grid
  engines, which can move them by a few ULPs.
- A track edge between two nodes at the same position is refused by name
  (`Track edge 1-2 joins coincident nodes: ...`) in `Environment.maze`,
  `linear_track`, `from_graph` and `GraphLayout`. Only an all-coincident track
  was refused clearly; one repeated position failed later with
  "segments must have positive representable lengths" or "TrackLinearization
  edges[0] must be finite and strictly increasing", and a maze first warned
  about an invalid divide.
- A negative, infinite, NaN, boolean or text `edge_spacing` is refused by the
  track layout before binning, with the gap count it needs. It was refused
  after binning by `TrackLinearization`, which the caller never named; a
  string raised a bare `IndexError` and an infinite gap warned first.
- `Environment.plot` draws the arena outline with its holes, so an arena
  with an obstacle no longer looks solid, and draws it for every layout that
  has one: a rotated or clipped polygon environment drew no outline.
- One check of grid edges, by the regular, polygon and masked grids. A grid
  far from the origin is refused only when float rounding actually makes its
  cell widths differ by more than 1 part in 10^4, with a fix to subtract an
  origin offset. Exact edges, such as unit cells at 1e12, are accepted by
  `from_grid_mask` and `rebin(bin_size=...)`, which refused them. Cells of
  0.3 at 1e12, whose widths are up to 4e-4 uneven, are refused by
  `create_layout` and `from_samples` as by `from_grid_mask`; they were built
  with wrong cell volumes.
- Hexagonal environments recorded away from the origin keep their cells
  after `apply_transform` moves them, for example to center the arena at
  (0, 0). The cells (used by `plot_field`, boundary bins, physical-border
  scores, clipping and combining) were refused with "Canonical hexagon
  centers disagree with published bin centers": a second center check
  scaled its rounding allowance by the new, small coordinates. The
  publication check, which carries rounding through each transform, is the
  only one now.

### Spatial geometry review

- Walls that end on a slanted or curved arena outline now separate the bins
  on either side. Before, the default `wall_fit="snap"` left pairs across the
  wall connected wherever the outline cut the shared bin edge, so geodesic
  distance, connectivity and smoothing passed through the wall. Points beyond
  a sharp wall bend (under 90°) are now sided by the bend's bisecting normal,
  which closes the gaps V-shaped walls left. `wall_fit="split"` now works on
  slanted and curved outlines: bins that stick out past the outline are
  clipped to it. `from_bins` refuses a wall that divides the part of a bin
  inside the arena, and snap refuses a wall that cuts off an outline corner
  with no bin center behind it. Every pair a wall closes, including pairs
  meeting at a corner, records that wall in `closed_by`.
- Rotating, reflecting or subsetting a grid no longer drops positions in the
  partial cells along a curved or slanted wall; before, a mirrored circular
  arena lost 3% of in-arena samples near its wall. A point on a face shared by
  two bins now goes to the same bin before and after any affine map, for
  grid, hexagon, mesh, polygon and track bins, and in combined environments
  whatever order the components are listed in. A track position tied between
  two legs goes to the first leg in `edge_order`, in `bin_at` and `to_linear`.
- Triangular-mesh positions exactly on the polygon outline now get a bin,
  instead of -1.
- `Environment.boundary_bins` is computed from cell geometry (grid, hexagon,
  triangle and polygon cells, and each component of a combined environment,
  also after subsets and affine maps).
  It was empty or nearly empty on triangular meshes and wrong on point bins,
  so `border_score` was NaN or wrong there. Area bins without cell geometry
  now raise `NotImplementedError`; track chain ends are found for any length.
- Nearest-bin lookup without a distance limit is now an explicit choice. A
  `NearestBinLocator` with `max_distance=None` on bins with no known domain
  refuses position lookup, also as a component of a combined environment;
  pass `max_distance=` in length units, or `math.inf` to accept any distance. `max_distance` is validated. A failed
  KD-tree query now raises instead of warning and reporting every point as
  outside. One-dimensional tracks map positions past their ends to -1 and
  keep their ends after affine maps.
- `Environment.linear_to_nd` returns NaN rows for linear positions before the
  start, past the end or inside a gap between segments, instead of clamping
  them onto track nodes.
- Missing observations stay missing in visibility. `visible_cues` and
  `compute_view_field` refuse non-finite positions, headings or cue
  positions; `compute_viewshed` and `compute_viewshed_trajectory` mark a
  missing frame's occlusion map and `visibility_fraction` NaN instead of
  "saw nothing".
- Distances between polar bins are straight-line chords, so Gaussian
  smoothing weights on egocentric polar environments now use physical
  distance. On an open (partial) angle window, bins on opposite sides of the
  cut are joined through the animal's position, not across the cut.
- Polygon regions on egocentric polar environments compare angles modulo a
  full turn, as positions and point regions do, so a wedge across the ±π seam
  is one polygon. Before, it silently covered only one side.
- Derived environments keep their extent and logical grid: subsets and saved
  copies of combined environments keep `dimension_ranges`, and translated,
  rotated or subset hexagon and mesh environments report their lattice
  `grid_shape` and `active_mask`. Rotated rectangular grids stay flat, since
  their source axes are not world-aligned.
- An out-and-back track whose bins revisit the same places can be rotated.
  A reflected `MaskArena` with a declared physical footprint keeps
  `wall_hit_bins(..., "physical")` working.
- Geometry records check their own invariants when built: `Binning` refuses
  pairs naming missing bins, inconsistent faces or face normals, and stores
  one `grid` (`RectilinearGrid`, `FramedGrid` or None) in place of the
  `rectilinear` and `grid_frame` arguments, which remain read-only
  properties. `RectilinearGrid`, `RectilinearLocator`, `TrackLinearization`,
  `HexLocator`, `HexagonShapes`, `TriangleShapes` and `GridIndex` validate
  their arrays; `EgocentricSurround(circular=True)` requires a full turn, and
  saved polar environments must store seam pairs exactly when the angle
  wraps. Native face recipes build on their binning's own pairs
  (`Binning.build_faces()`; `KnownFaces.build` and `MissingFaces.build` take
  `bins` and `connections`), and a transformed locator's grid frame lives
  only on its binning.
- Breaking record changes: `RectilinearLocator(edges, shape, active_mask)`
  requires the mask and no longer takes `flat_to_active`;
  `TransformedLocator(base, forward)` stores the forward map (`inverse` is
  computed). Saved environments use Binning codec 6, rectilinear and
  transformed locator codec 2, nearest locator codec 2 and pickle state
  format 6; older records are refused, so rebuild them from their source
  data.
- A physical wall closer to a bin clipped after a transform than that bin's
  rounding bound is refused whichever way the transform rounds. Before, the
  same wall was refused or silently counted inside the bin depending on the
  last bits of the map. Transformed bins, arenas and rotated grids now map
  points back through one shared inverse with one rounding bound.
- Coordinates too far from the origin to resolve the bins now always get the
  "recenter or rescale coordinates" advice. A decoder's own `TypeError` is no
  longer reported as a corrupt file. Hexagon lookup treats infinite
  coordinates as missing and refuses a non-positive radius.
- `Environment.combine` validates each published component once; combining
  two 10,000-bin grids takes about half the time it did, and nested
  combinations less than a quarter.

### Animation workflows

- Render uniform 3-D fastplotlib animation fields as native volumes, with
  `field_rendering="mip"`, `"iso"`, `"slice"` and explicit `"points"` fallback.
  Preserve affine environment coordinates, fixed scales and missing voxels;
  thresholds use field units and slice planes use world XYZ coordinates.
  Keep volume thresholding and maximum selection independent of colormap
  saturation, so clipped colors cannot erase a surface or change its depth.
  Correct translated isosurface depth in the affected pygfx shader without
  changing other applications' materials.
- Keep overlay marker diameters in logical screen pixels across napari,
  fastplotlib, HTML and Matplotlib exports, independent of coordinate units and
  zoom. This corrects oversized napari 3-D markers and inconsistent HTML radii.
- Prepare napari scene reads off the GUI thread with a bounded pending request,
  elapsed-time playback, held-row and overlapping-window caches, and persistent
  scientific-panel artists. Serialize shared reader access across native views,
  view preparation and scene exports; drain workers before closing readers.
- Snapshot sampled rows and decoded frames before retaining them or handing
  them to a renderer, so lazy readers that reuse scratch buffers cannot change
  already-sampled observations.
- Reduce redundant field copies and statistics scans, reuse prepared event
  clocks during rendering, and export notebook RGB frames without decoding
  their display PNGs. Share field-support, event-alignment and heading-color
  rules across consumers.
- Isolate native compatibility hooks, use napari's current canvas/scene APIs,
  and carry physical units on owned layers. Check fastplotlib's supported widget
  capabilities before allocation. Add a reproducible real-backend benchmark
  separating GUI playback responsiveness from synchronous GPU capture latency.
- Preserve NWB position reference frames in eager and lazy reads. Position and
  pose overlay adapters share validation that prevents keyword overrides from
  erasing or relabeling declared coordinate units and frames.
- Correct export timing roundoff against prepared overlay clocks as well as
  field clocks, retaining isolated observations beside recording gaps in scene
  exports and native-view capture.
- Preserve event-table dtypes, categorical levels, nested metadata and original
  IDs when taking independent snapshots. JSON export verifies that IDs survive
  pandas' table-format round trip before creating or replacing a file; composite
  IDs remain supported for in-memory inspection and CSV export.
- Validate every NWB pose bodypart's clock and spatial metadata before sharing
  a time axis. Pose overlays retain declared units and reference frames and
  reject mismatches with the environment without silently relabeling coordinates.
- Normalize custom overlay support during preparation so invalid observations
  remain missing in markers, trails and track panels. Partial bodypart mask
  dictionaries now follow the same rules during sampling and realignment.
- Share heading geometry across renderers: zero vectors, including interpolated
  opposite directions, no longer produce an arbitrary eastward arrow.
- Unit spellings are matched and converted through one table, so `"um"`,
  `"µm"` and `"micrometers"` match each other in overlay, track and NWB
  metadata checks as they already did in centimeter-based defaults.
- A `HeadDirectionOverlay` with more than one `PositionOverlay` now raises
  `ValueError` in every backend. Its arrow was previously drawn at the arena
  center, because no single position identifies where it starts. Pass the one
  tracked point whose heading you measured.
- Apply observation masks and gap rules to overlays that inherit `frame_times`,
  including fastplotlib sampling between frames. Preserve NaNs when normalizing
  constant signals and share finite, bounded object-vector rate opacity across
  scene renderers without changing its scale for selected windows.
- Close scene-owned views, playback and inspection controls before releasing
  video readers, while retaining caller ownership of borrowed resources.
  Native window closure also unregisters its scene view and runs close callbacks,
  allowing a reusable scene to release closed viewers.
- Correct the internal coordinate guide to distinguish prepared environment
  units, pixel centers and each backend's display transform.
- Preserve decoding recording windows through `Animation.from_decoding` and
  expose half-open `AnimationField(epochs=...)` support. Unsupported exact
  samples and intervals remain missing in spatial and track views.
- Preserve mixed raster unit identifiers, custom video frame mappings and
  frozen overlay adapters. Prepare adapters once and snapshot their internal
  data while retaining explicit video-reader ownership.
- Convert centimeter video calibrations into environment metric units,
  including cropped and downsampled video. Landmark calibration accepts
  environment units; calibrated video rejects unknown units and pixel units.
- Share scene sampling and scientific-panel preparation independently of
  Matplotlib canvases. Napari consumes the same prepared data directly.
  One-dimensional scene views draw positions, pose and object vectors on the
  spatial axis and reject headings and video before rendering.
- Preserve each field's native clock and declared gaps in fastplotlib track
  panels and exports, including when the scene uses a coarser output clock.
  Track projection now rejects incompatible units or coordinate frames.
- Apply the shared observation-support rules to trajectory-based event
  locations. Events inside tracking gaps retain their timestamps with unknown
  positions; `max_gap=None` explicitly permits sparse continuous tracking.
- Freeze field metadata while retaining lazy, caller-owned values. Scene
  overlay conversions borrow prepared video readers, and failed preparation
  closes acquired readers deterministically.
- Use a typed viewer adapter and check scene capabilities before allocating
  a viewer, including dimensions, overlay combinations and requested options.
- `Animation` and named `AnimationField` streams retain physical clocks,
  lazy sources and fixed color scales across notebook viewing and MP4/GIF
  export. `Animation.from_decoding` retains the result's environment and times.
  `AnimationView` adds recording-time seeking, interval selection and export,
  with native viewers available through `native`. A view exports the whole
  recording through its last time until `select_time(start, stop)` selects a
  half-open window, even one spanning the whole recording.
- Extend scenes to 3-D and napari, preserving independent field clocks and
  scales. Napari combines native layers with synchronized signal, raster,
  epoch and projected-track panels; fastplotlib now supports a separate
  colormap, range and label for each field.
- `AnimationView.export()` captures the current native view, including camera
  edits and custom graphics, and restores time and playback after success or
  failure. Use `render="scene"` for the standard scene layout. Both paths use
  the same half-open export clock and publish output files only after encoding
  succeeds.
- Move shared video reading out of animation so annotation can load frames
  without importing rendering modules. Extract styling and track geometry into
  lightweight shared helpers.
- `EventInspector` preserves overlapping event IDs and analysis metadata during
  filtering, selection and annotation, and exports selected event clips and
  typed review tables. Scene exports include multiple fields, spike rasters,
  epochs, signals, object vectors and calibrated video.
- Observed animation overlays now preserve missing NaN samples and do not
  interpolate across gaps over 0.5 seconds or `break_before` boundaries.
  Pass `max_gap=None` explicitly for continuous observations sampled more
  sparsely. Native GPU views use the same interpolation and support rules.
  Position metadata and NWB units are validated against the environment;
  raster rate-result adapters align maps by unit identity.
- Fix cropped/downsampled video calibration and napari physical-scale video
  placement, missing-value colors, grouped trace limits and duplicate labels.
  Capability checks name any overlay a view cannot draw before it opens.
- Every view draws overlays and panels from one preparation layer, so they
  follow the same rules. Colorbars mark an end with a triangle when sampled
  values lie beyond it, for computed, shared and explicit limits and for
  projected track panels. Over a video below the field, opacity rises from
  `vmin` to the field's typical peak (scene and napari used to fade from 0,
  hiding negative values). Trails fade with each segment's age; track paths
  break where the position changes maze segment; skeletons use their
  `edge_color` and `edge_width`; body parts take their given color, then the
  skeleton's node color, then red; signal panels use rounded limits, so a
  near-zero floor reads as 0; events of one type draw in time order. In
  fastplotlib, time series draw every sample in the window (no 100,000-point
  cap) and a signal with no values draws an empty panel instead of being
  skipped.
- Faster views and exports: the field along a track is one mesh (a 1-D
  track frame went from 196 ms to 17 ms), trails are vectorized (2.9 ms to
  9 µs at a million frames), poses are sampled in one pass, napari prepares
  overlay layers on its worker thread, and fastplotlib reads each lazy field
  row once instead of 6 to 10 times during slow playback. Event tables copy
  in 14 ms instead of 230 ms for 10,000 events.
- `Animation.export` writes `.mp4`, `.webm`, `.mov`, `.avi`, `.gif` and
  self-contained `.html` players. Video takes `codec` (`"h264"`, `"h265"`,
  `"vp9"`, `"mpeg4"`), `crf` (default 18), `preset` and `bitrate`; HTML takes
  `image_format`, `max_html_frames`, `embed` and `frames_dir`. An option the
  chosen file type does not use raises `TypeError`. Without imageio-ffmpeg
  (the `video` extra), a video export raises `ImportError` saying what to
  install before anything is rendered. Exports to filesystems
  without hard links (exFAT, FAT32, some network drives) still refuse to
  replace a file created during encoding, and files get the usual permissions.
- `Animation.export(n_workers=...)` renders frames in worker processes, with
  output identical to one process; `None` uses every CPU. Workers render the
  observations the scene prepared, so changing an overlay's arrays or an
  adapter's source afterward changes neither serial nor parallel output, and
  adapters need not be picklable. A field or prepared overlay that cannot be
  sent to a worker raises before rendering and names it.
  File-backed memory maps are reopened in each worker rather than copied.
  Scripts using workers need an `if __name__ == "__main__":` guard on macOS
  and Windows.
- Napari scene views draw every overlay and region in each field's panel of a
  `layout="horizontal"`, `"vertical"` or `"grid"` view, in 2-D and 3-D, and
  view capture includes all panels. With a layout, overlay layer names carry
  their field's name (`"cellA: Position 1"`).
- Export and render frames faster: each event type is drawn as one marker
  collection (a frame with 10,000 persistent events went from 8.6 s to
  86 ms), in-memory video is downsampled as frames are read rather than
  copied on every conversion, and views share the scene's prepared overlay
  arrays instead of copying them. Arrays returned by `Animation.overlay_data()`
  are read-only.

### Breaking

- `Environment.animate_fields` now builds an `Animation` and returns an
  `AnimationView` (napari, widget, fastplotlib; the viewer is `view.native`)
  or the written `Path` (video, HTML), instead of a napari `Viewer`,
  `FastplotlibAnimation` or `None`. Closing the view releases the readers it
  opened. Every backend draws every overlay type and several fields side by
  side (a mapping of name to field, or a list named by `layer_names`).
  Fields are shown on their recording clock: each row is held until the next
  for at most `max_gap` (new, default 0.5 s; `None` holds every row), and
  longer gaps show as missing instead of a stale field. The frame rate is the
  sampling rate of `frame_times` times `speed`, capped at `max_playback_fps`;
  a capped file keeps `speed` and skips rows, with a warning, instead of
  playing slower than requested. An export of the whole recording ends on
  its last row; selected `time_range` windows are half-open. Fields shown side
  by side share one cmap, colorbar label and, without `vmin`/`vmax`, one
  robust color scale from up to 100 rows of each, so a color means the same
  value in every panel; build an `Animation` with separate `AnimationField`s
  for independent scales. Lazy sources that are not arrays (h5py datasets)
  are read by row, and an iterator of rows raises `TypeError`. HTML players
  label each frame with its recording time (`"t = 12.345 s"`).
  `trail_length` spans that many animation frames in every view, drawing
  every tracked sample in that time with older segments fading, and no trail
  is drawn while the current position is missing. `TimeSeriesOverlay`'s
  `show_cursor` and `cursor_color` apply in every view.
- `FastplotlibAnimation` is the fastplotlib view's `view.native`; build it
  through `Animation.show(backend="fastplotlib")` or `animate_fields`.
  `Animation.show(backend="fastplotlib")` no longer takes `cmap`, `vmin`,
  `vmax`, `colorbar_label`, `title`, `show_regions`, `region_alpha`,
  `window_seconds` or `track`: set them on the `Animation` or its
  `AnimationField`s, which every view reads. `animate_fields` still takes them.
- Custom overlay adapters: `OverlayProtocol` needs only `convert_to_data`,
  which is called once with the scene clock; sampled data must carry its
  `times`, and its support masks and shapes are checked when it is built.
  Readers an adapter returns stay the adapter's to close
  (`VideoData._owns_reader` is removed). `Animation.overlay_data()` has no
  `own_samples` argument and returns sampled overlays with `times` set to the
  requested clock.
- Requests no view can draw are refused when the `Animation` is built, for
  built-in overlays and custom adapters alike: angle-only headings in 3-D,
  headings or video in 1-D, and misspelled `show_regions` names. `speed`,
  `max_playback_fps` and napari's `fps` are checked before any viewer opens.
  `animate_fields(speed="fast")` raises `ValueError`, and
  `SpikeRasterOverlay` rates on a different environment raise
  `IncompatibleEnvironmentError`.
- `TimeSeriesOverlay` no longer takes `window_seconds`, `interp`,
  `update_mode`, `playback_throttle_hz` or `scrub_throttle_hz`: every signal
  panel spans the scene's `window_seconds`, and no view throttled or paused
  its panels by them.
- Removed animation options: napari `cache_size`, `chunk_size` and
  `max_chunks`, widget `initial_cache_size`, `cache_limit`, `image_format`
  and `return_container`, `dry_run`, and `frame_labels` outside fastplotlib.
  `large_session_napari_config` is removed: napari scene views read on a
  worker thread with bounded caches. The legacy napari, video, HTML and widget
  backend modules, `neurospatial.animation.transforms` and the
  `neurospatial.animation._video_io` import path are removed.
- `annotation.TrackGraphResult` has a trailing `units` field. Existing manual
  constructors still work because it defaults to `None`, but positional tuple
  unpacking must now include this ninth item. Prefer named attributes such as
  `result.node_positions` and `result.units`.
- `heading_direction_labels`, `instantaneous_goal_alignment`, `goal_bias` and
  `compute_goal_directed_metrics` use the movement rule of
  `heading_from_velocity`: a direction exists only where the smoothed speed
  is above zero and at least `min_speed`. A missing position (NaN row) is a
  gap that ends a run instead of an error. `heading_direction_labels` labels
  an observed animal that is not moving `"stationary"` and a sample with no
  observed movement (missing position, no usable interval) `None`, which
  `labels_to_epochs` leaves out; with precomputed `speed` and `heading`, a
  NaN `speed` now gives `None` (was a direction label or `"stationary"`) and
  a moving sample with a NaN `heading` gives `None` (was `"stationary"`). A
  still animal at `min_speed=0` was labeled `"0–45°"` (East). `goal_bias` of an animal that never moves is `nan`; it
  was `1.0` when the goal lay East. `compute_goal_directed_metrics` warns
  once when every interval is excluded (was twice) and reports distances
  over observed samples. Empty input raises in trajectory mode.

  ```python
  import numpy as np
  from neurospatial.behavior import goal_bias, heading_direction_labels

  times, still = np.arange(10) / 10, np.zeros((10, 2))
  goal = np.array([100.0, 0.0])
  heading_direction_labels(times, still, min_speed=0.0)
  # before: ['0–45°', ...]; after: ['stationary', ...]
  goal_bias(times, still, goal, min_speed=0.0)  # before: 1.0; after: nan
  positions = np.column_stack([2.0 * np.arange(10), np.zeros(10)])  # 20 cm/s East
  positions[5] = np.nan
  goal_bias(times, positions, goal, min_speed=5.0)  # before: ValueError; after: 1.0
  ```

- `heading_from_body_orientation(times, nose, tail, *, max_gap=0.5,
  epochs=None, break_before=None)` takes timestamps and fills a missing
  keypoint only inside one recording, when the gap lasts at most `max_gap`
  seconds; the fill is linear in time along the shorter arc. Longer gaps,
  samples before the first or after the last keypoint, and samples outside
  `epochs` are NaN. Frames whose nose and tail coincide count as missing
  frames: they are filled if the gap is short. Before, every missing frame was filled by sample index
  across any gap, including a recording break, the ends took the nearest
  heading, and coincident keypoints read as East.

  ```python
  heading_from_body_orientation(nose, tail)                      # before
  heading_from_body_orientation(times, nose, tail)               # after
  heading_from_body_orientation(times, nose, tail, break_before=new_recording)
  ```

- Options of public free functions are keyword-only, as `Environment`
  method options already were; data stays positional, and a test rejects any
  new positional option. This covers defaulted options (levels, kinds,
  calibration scales, NWB names and descriptions, seeds, plot settings) and
  required ones (bin widths `dt` and `bin_size`, sampling rates, durations,
  thresholds such as `min_speed`, counts, radii and NWB table names). An NWB
  reader or writer given a former positional option raises a `TypeError`
  that shows the corrected call.

  ```python
  # before
  decode_position(env, counts, models, 0.025)
  bin_spikes_in_time(spike_times, 0.025)
  segment_by_velocity(times, positions, 5.0)
  credible_region(env, posterior, 0.9)
  read_position(nwbfile, "behavior", "xy")
  open_field_session(60.0)
  # after
  decode_position(env, counts, models, dt=0.025)
  bin_spikes_in_time(spike_times, dt=0.025)
  segment_by_velocity(times, positions, min_speed=5.0)
  credible_region(env, posterior, level=0.9)
  read_position(nwbfile, processing_module="behavior", position_name="xy")
  open_field_session(duration=60.0)
  ```

- Every time window is half-open, `[start, stop)`, the convention analysis
  `epochs=` and `labels_to_epochs` already used, so adjacent windows never
  share a spike or event:
  - `in_epochs`, `restrict` and `restrict_spike_trains` default to
    `closed="left"` (was `"both"`); pass `closed="both"` to match pynapple's
    inclusive `restrict`.
  - `align_spikes_to_events` and `align_events` leave out a spike or event
    exactly at `event + stop`, so the raster agrees with the peri-event
    histogram, which already did. `event_count_in_window`, `event_indicator`
    and `filter_by_intervals` do the same at the window or interval stop.
  - A window with `stop <= start` is refused, since it holds no time.
    `event_indicator` therefore needs an explicit `window=` (its default
    `(0.0, 0.0)` matched only exact float equality); `window=(-bin_size / 2,
    bin_size / 2)` marks each event at exactly one sample.
  - `laps_to_direction_labels`, `runs_to_direction_labels`,
    `running_direction_labels` and `goal_pair_direction_labels` label
    `[start_time, end_time)`: a lap's last sample starts the interval that
    leaves the lap, so it is now `None`, and `labels_to_epochs` gives
    windows that match the laps exactly.

  ```python
  # before: a spike at t = 1.0 was in both halves
  first, second = restrict(spikes, epochs=(0, 1)), restrict(spikes, epochs=(1, 2))
  # after: it is in `second` only; for the old behavior pass closed="both"
  event_indicator(times, rewards)                       # before
  event_indicator(times, rewards, window=(-dt / 2, dt / 2))  # after
  ```

- Direction-label functions mark samples outside every lap, run or trial
  with `None` instead of `"other"`, and `"other"` is an ordinary label
  everywhere. `laps_to_direction_labels` no longer takes `unknown_label`:
  laps whose direction is unknown are `None`. `compute_directional_place_fields`
  leaves out `None`, `NaN` and a new `missing_label=` value, like
  `labels_to_epochs`.

  ```python
  labels = laps_to_direction_labels(laps, times)       # None outside laps (was "other")
  conditions = labels_to_epochs(times, labels)         # was: missing_label="other"
  compute_directional_place_fields(env, spikes, times, positions, my_labels,
                                   missing_label="other")  # if your labels use "other"
  ```

- `ops.visibility_occupancy` counts viewing time only over usable sampling
  intervals. It takes `max_gap` (default 0.5 s), `epochs` and
  `break_before`, so a tracking pause or the join between two recordings no
  longer counts as viewing time. An interval adds time only when both its
  samples have a finite position and heading; NaN positions or headings mark
  missing samples instead of raising. The last sample used to repeat the
  previous interval's duration and now adds no time: for gap-free data each
  bin visible from the last sample loses exactly `times[-1] - times[-2]`.
  `fov`, `n_rays` and `boundary_source` are checked even when no interval is
  usable, a non-integer `n_rays` raises `ValueError` (was `TypeError`), and
  headings need one entry per timestamp.
- `behavior.distance_to_reward` takes `max_gap` (default 0.5 s), `epochs` and
  `break_before`. NaN positions give NaN distance instead of raising. Without
  `reward_positions`, a reward location is read from the sample at the reward
  time or interpolated only within an observed interval that passes
  `max_gap` and `break_before`; epochs do not restrict this, because rewards
  often come while the animal is still. A reward in a gap, across a break,
  next to a missing sample or outside the recording now has an unknown
  location, so samples that select it get NaN with a warning; before, it was
  interpolated across the gap or clipped to the session edge. With
  `break_before`, a sample selects only rewards from its own recording, and
  samples outside `epochs` are NaN. Gap-free tracking with rewards inside the
  recording gives identical results.

- Per-sample behavioral covariates have one home, `neurospatial.behavior`.
  `heading_from_velocity` and `heading_from_body_orientation` move from
  `neurospatial.ops` next to `compute_speed`, and `distance_to_reward` and
  `distance_to_boundary` move from `neurospatial.events` next to
  `distance_to_region`. There are no aliases, so the old imports raise
  `ImportError`. Both heading functions also change in this release (see the
  `heading_from_velocity` and `heading_from_body_orientation` entries).
  `ops` keeps the egocentric frame conversions, and `events` keeps the
  time-based regressors
  (`time_to_nearest_event`, `event_count_in_window`, `event_indicator`) and
  its event-table utilities.

  ```python
  # before
  from neurospatial.ops import heading_from_body_orientation, heading_from_velocity
  from neurospatial.events import distance_to_boundary, distance_to_reward
  # after
  from neurospatial.behavior import (
      distance_to_boundary,
      distance_to_reward,
      heading_from_body_orientation,
      heading_from_velocity,
  )
  ```

- The simulated mazes in `neurospatial.simulation.mazes` now match the real
  apparatus. Their layouts follow Figure 1 of Wijnen et al. 2024 and their
  sizes come from the papers that describe each maze, cited in each factory's
  docstring; sizes no paper gives are marked as estimates there. Positions,
  bins, regions and track graphs of the default mazes all change.
  - Rebuilt layouts. The rat HexMaze is four 24-node HexMaze modules joined by
    five bridges (96 junctions, about 9 x 5 m); it was three open hexagonal
    fields. The small hex maze is the Berke-lab 49-hex triangle with 1.30 m
    sides and a valid set of 9 barriers. The crossword maze has the 8 tracks,
    14 crossings, 5 reward arms and 4 start boxes of McNamara et al. 2014.
    The honeycomb's 37 platforms are tiled side to side (1 cm gaps) and no
    longer fill the gaps around them. The Hamlet maze is a pentagonal ring
    whose five alleys split toward the five houses, with no spokes to the
    centre. Hampton Court follows Small's 1901 plan (8 x 6 ft, 4 in
    galleries) and the repeated T-maze Tolman & Nyswander's six-unit maze.
  - New sizes: W-maze 76 x 76 cm with 7 cm track (Frank lab); Barnes 122 cm
    with 9.5 cm holes; cheeseboard 120 cm with 177 wells 7.5 cm apart;
    radial arm maze with a 35.5 cm centre and 76 x 9 cm arms; watermaze
    platform 15 cm across, halfway between the pool centre and the wall;
    repeated Y-maze 10.16 cm corridors.
  - Tracks stay on the floor: the Hampton Court and Sungod tracks crossed
    walls, and the W-maze track had two dead-end stubs at its base. Arm-end,
    well and reward regions sit inside their corridors instead of on the
    wall, and the Y-maze's single arm points down.
  - Changed dimension fields: `RatHexmazeDims(node_spacing, corridor_width,
    bridge_length, n_modules)`; `SmallHexDims(hex_side, barriers)`;
    `HoneycombDims(platform_side, gap, n_rings)`; `HamletDims(ring_radius,
    split_radius, house_radius, corridor_width, house_size, n_arms)`;
    `HamptonCourtDims(width, height, corridor_width)`;
    `RepeatedTDims(width, arm_length, long_arm_length, wall_thickness,
    start_stem_length, start_box_width, start_box_depth)`; new
    `BarnesDims.hole_inset` and `CheeseboardDims.rim_margin`. The small hex
    maze's wells are now `port_A`, `port_B` and `port_C`, and an invalid
    barrier set raises `ValueError` naming the cut-off hexes.
  - Reward ports, holes, platforms and start and goal boxes are now
    landmarks (`env.landmarks`), so encoding functions take them by name as
    object positions. Each landmark's `metadata["role"]` is one of
    `MAZE_LANDMARK_ROLES`, and a region of the same name gives its real
    extent where the source publishes one (Barnes holes, watermaze platform,
    radial-arm food cups, crossword and Hamlet boxes); otherwise the region
    stays a point. The watermaze quadrants are quarter-disc regions. Mazes
    whose source fixes no port or box (Y, plus, honeycomb, rat HexMaze)
    declare none and say why. Renamed regions and track nodes:

    | Maze | Before | Now |
    | --- | --- | --- |
    | linear track | `reward_left`, `reward_right` | `well_left`, `well_right` |
    | W-maze (track nodes) | `well_1_top`..`well_3_top` | `well_1`..`well_3` |
    | T-maze | `left_end`, `right_end` | `well_left`, `well_right` (food wells) |
    | radial arm | `arm_0`..`arm_7` | `food_cup_0`..`food_cup_7` |
    | Barnes | `hole_k` and `escape_hole` at the same hole | `escape_hole` only; new `start_box` |
    | cheeseboard | `reward_i_j` | `well_i_j` |
    | Sungod | `reward_well_0`..`10`, `center` | `home_port`, `center_port_left`/`_right`, `arm_port_1`..`8`, `box` |
    | crossword | `box_*`, `reward_*` | `start_box_*`, `cap_*` |
    | Hamlet | `house_0`..`4` | `hide_house`, `run_house`, `interact_house`, `eat_house`, `drink_house`; new `agora` |
    | Hampton Court | `start`, `goal` | `entrance`, `central_enclosure` |
    | repeated T | `start`, `goal` | `start_box`, `food_box` |
    | repeated Y | `start`, `goal` | `entrance_box`, `food_box` |

  ```python
  # before
  make_rat_hexmaze(RatHexmazeDims(module_width=90.0, n_modules=3))
  # after: n_modules=1 is the mouse HexMaze of Alonso et al. 2021
  make_rat_hexmaze(RatHexmazeDims(n_modules=1, node_spacing=36.3))
  ```

- `population_vector_correlation` is now `rate_map_correlations`. It always
  returned the correlation between every pair of rate maps (rows), not the
  per-location population-vector correlation of remapping studies. The
  argument is `firing_rates`, and a map with constant rates now has a NaN
  diagonal entry (before, 1.0), because its correlation is undefined. A map
  with a NaN bin likewise gets a NaN row, column and diagonal entry (its
  diagonal used to be forced to 1.0), and input with no bins returns all
  NaN. A map counts as constant when all its rates are exactly equal; equal
  rates such as 0.1 everywhere, whose standard deviation rounds to about
  1e-17, used to give a meaningless correlation near 0 instead of NaN.

  ```python
  # before
  corr = population_vector_correlation(population_matrix)
  # after
  corr = rate_map_correlations(firing_rates)  # same (n_maps, n_maps) matrix
  ```

  `population_vector_correlation` now returns one correlation per location
  between two conditions; the old matrix is `rate_map_correlations`. A call
  with one argument raises a `TypeError`.
- `field_overlap` returns NaN, not 0.0, when neither field has a bin: with
  no field in either condition there is nothing to compare, which is not the
  same as fields that do not overlap. One empty field still gives 0.0.

  ```python
  # before
  field_overlap(np.array([], dtype=int), np.array([], dtype=int))  # 0.0
  # after
  field_overlap(np.array([], dtype=int), np.array([], dtype=int))  # nan
  ```

- `field_stability` returns NaN when fewer than 3 bins are finite in both maps
  (the correlation is undefined, not "uncorrelated"): fewer than 2 paired bins
  was `0.0` and exactly 2 was always `+-1`; both are now `nan`. Use `np.nanmean` or
  `np.isfinite` when averaging across cells. It is also `nan` when either map
  is flat up to rounding (highest and lowest rates within `1e-12` of its
  largest rate), the rule `compare_spatial_rates` uses. Before, only an exactly
  constant map gave `nan`, so a flat map from a smoothing estimator, which
  differs from constant by rounding, was correlated with the other map.

- `SpatialRateResult` and `SpatialRatesResult` raise `ValueError` when built
  with firing rates or occupancy that do not have one value per bin of `env`
  (`env.n_bins`). Before, a result built by hand with the wrong environment
  was accepted, and each rate was then plotted, exported and decoded at the
  wrong place. Results from `compute_spatial_rate(s)` and `read_place_field`
  are unaffected.

  ```python
  # before: accepted, and rate j was labeled with bin j of other_env
  SpatialRatesResult(firing_rates=rates, occupancy=occupancy, env=other_env, ...)
  # after: pass the environment the rates were estimated on
  SpatialRatesResult(firing_rates=rates, occupancy=occupancy, env=env, ...)
  ```

- `read_place_field(nwbfile, env=env)` checks `env` against the environment
  saved with the rates, as the decoder checks rates from another environment
  (see Fixed), and raises `IncompatibleEnvironmentError` naming what differs:
  units or coordinate frame, bin coordinates or order, bin measures, cell
  shapes (including polygon cells and which bin owns each boundary),
  connectivity, smoothing conductances between neighboring bins, or the arena
  and its walls. Before, it checked only the number of bins, so a same-size
  environment in other units or with bins in other places silently relabeled
  the maps. Omit `env=` to use the saved environment. A file whose rates have
  no saved environment cannot verify `env=` and raises `ValueError`; rewrite
  it with `write_spatial_rates`.

- `AnnotationResult` from `annotate_video` has four fields,
  `(environment, regions, walls, landmarks)`; unpack it as
  `env, regions, walls, landmarks = result` or use the attributes.
  `RegionType` adds `"wall"` and `"landmark"`.

- `count_place_cells` counts a cell at exactly `threshold` and takes `threshold`
  by keyword, matching the inclusive `>=` cutoff of `classify()` and the other
  threshold screens. Before, a cell had to exceed the threshold, and
  `threshold` could be passed positionally: `count_place_cells(info, 0.5)`
  becomes `count_place_cells(info, threshold=0.5)`.

- `traveled_path_length` takes `times` first and counts only observed
  travel: `traveled_path_length(times, positions, *, metric="euclidean",
  env=None, max_gap=0.5, epochs=None, break_before=None)`.

  ```python
  # before
  traveled_path_length(positions)
  # after
  traveled_path_length(times, positions)
  traveled_path_length(times, positions, break_before=new_recording)  # joined recordings
  ```

  Distance is no longer counted across a time gap longer than `max_gap`
  (0.5 s by default; pass `max_gap=None` for tracking slower than 2 Hz), a
  frame marked in `break_before`, or an interval outside `epochs`, and a `NaN`
  row splits the path instead of making the total `NaN`. With
  `metric="geodesic"`, an interval with an endpoint outside the environment
  is now left out of the total; it used to make the total `NaN`. With no
  observed travel, including a single sample, it returns `nan` instead of
  `0.0`; `0.0` now means observed and stationary. `times` must be strictly
  increasing, and a 1-D `positions` is one coordinate, such as a linearized
  track.

- `compute_path_efficiency` follows the same observation rule as
  `traveled_path_length`, and takes `break_before` for joined recordings.

  ```python
  # before (v0.6.0): distance summed across pauses and joins; a lost frame made it NaN
  result = compute_path_efficiency(env, positions, times, goal)
  # after
  result = compute_path_efficiency(env, times, positions, goal, break_before=new_recording)
  ```

  `traveled_length` counts only usable intervals (as `traveled_path_length`
  does) and is `nan` with no observed travel; a single sample used to give
  `0.0`. `efficiency` and `angular_efficiency` are `nan` unless the whole path
  was observed; a single sample used to give `angular_efficiency = 1.0`.
  `times` must be strictly increasing, and empty input raises.

- `extract_pre_decision_window` returns `(times, positions)`, times first like
  every other behavior function.

  ```python
  # before
  window_positions, window_times = extract_pre_decision_window(times, positions, entry, 1.0)
  # after
  window_times, window_positions = extract_pre_decision_window(times, positions, entry, 1.0)
  ```

  A 1-D `positions` now comes back as a column: `window_positions` has
  shape `(n_window, 1)`, not `(n_window,)`.

  The decision analyses (`extract_pre_decision_window`,
  `pre_decision_speed_stats`, `pre_decision_heading_stats`,
  `compute_pre_decision_metrics`, `detect_boundary_crossings` and
  `compute_decision_analysis`) now follow the same observation rule as
  `traveled_path_length` and take `break_before` for joined recordings: the
  pre-decision window never reaches back across a declared break, and no
  speed, heading or boundary crossing spans one. A `NaN` row is a missing
  sample: it stays in the pre-decision window as a missing row instead of
  cutting the window short, and the statistics use only the observed samples.
  `pre_decision_heading_stats` and `compute_pre_decision_metrics` no longer
  raise on a `NaN` row. `PreDecisionMetrics.n_samples` counts the observed
  samples in the window, and `window_duration` runs from the first to the
  last of them. Repeated timestamps and empty input raise in all six
  functions. Recordings without missing rows give the same values as before.

- VTE metrics are `NaN`, not `0.0`, when nothing was observed, and a trial
  without an observed heading is unclassified instead of "no head sweep".

  ```python
  # before: a pause with no movement heading scored IdPhi = 0.0 and was
  # z-scored and classified like a straight run
  result = compute_vte_session(env, times, positions, decision_region="center", trials=trials)
  result.trial_results[k].head_sweep_magnitude  # 0.0
  result.trial_results[k].is_vte                 # True or False
  # after
  result.trial_results[k].head_sweep_magnitude  # nan
  result.trial_results[k].is_vte                 # None ("unclassified")
  ```

  `head_sweep_magnitude` returns `nan` with fewer than two finite headings,
  and `head_sweep_from_positions` returns `nan` when the animal never moved
  faster than `min_speed` (a still animal, a single sample), without the
  all-`NaN` heading warning. `compute_vte_trial` reports `mean_speed` and
  `min_speed` as `nan` when the window has no observed interval (fewer than
  two samples); a measured stop is still `0.0`. `normalize_vte_scores` takes
  the mean and std over the finite entries and gives a missing entry a `nan`
  z-score. In `compute_vte_session`, a trial with a `nan` z-score has a `nan`
  `vte_index` and `is_vte=None`; `n_vte_trials` counts `is_vte is True`,
  `vte_fraction` is over the classified trials only, the session means and
  stds use the trials where each quantity was observed, and a session
  without any analyzed trial reports `nan` statistics and `vte_fraction`
  (they used to be `0.0`). A `NaN` row is a missing sample: no heading or
  speed spans it, and a trial is skipped when its window has fewer than
  three observed samples. `head_sweep_from_positions`, `compute_vte_trial`
  and `compute_vte_session` take `break_before` for joined recordings, and
  repeated timestamps and empty input raise. Recordings without missing rows
  give the same values as before wherever something was observed.

  `head_sweep_from_positions`, `compute_vte_trial`, `compute_vte_session`,
  `pre_decision_heading_stats`, `compute_pre_decision_metrics` and
  `compute_decision_analysis` raise on `positions` with fewer than two
  columns, whatever the number of samples, because a heading needs both x
  and y. A 1-D input of one sample used to return `0.0` (head sweep and
  trial speeds) or `nan` (heading statistics), and a 1-D session whose
  trials were all skipped used to return an empty result.

  `VTESessionResult` has `n_classified`, the number of trials with a VTE
  verdict, and `summary()` reports it next to `n_trials`. `str(result)` reads
  `VTE session: 1/3 classified trials VTE (33.3%), 1 unclassified`, or
  `VTE session: no trial could be classified`; it used to read
  `VTE session: 1/4 VTE trials (25.0%)`, counting every analyzed trial.

- `heading_direction_labels` takes `times` before `positions`, like every
  other behavior function. The old order raises an error that names the swap.

  ```python
  # before
  heading_direction_labels(positions, times, min_speed=5.0)
  # after
  heading_direction_labels(times, positions, min_speed=5.0)
  ```

  Calls that pass `positions=` and `times=` by keyword, or precomputed
  `speed=` and `heading=`, are unchanged.

- `approach_rate` follows the same observation rule as
  `traveled_path_length`, and takes `break_before` for joined recordings.

  ```python
  # before: a join on one continuous clock read as a fast approach
  rates = approach_rate(times, positions, goal)
  # after
  rates = approach_rate(times, positions, goal, break_before=new_recording)
  ```

  The rate at the first frame of a new recording is `nan`. Empty input now
  raises instead of returning an empty array; a single sample gives `[nan]`.

- `compute_trajectory_curvature` takes `times` first, and `times` is required:
  `compute_trajectory_curvature(times, positions, *, smooth_window=0.2,
  max_gap=0.5, epochs=None, break_before=None)`.

  ```python
  # before
  compute_trajectory_curvature(positions)              # no times: no smoothing
  compute_trajectory_curvature(positions, times)
  # after
  compute_trajectory_curvature(times, positions, smooth_window=None)
  compute_trajectory_curvature(times, positions, break_before=new_recording)
  ```

  A `NaN` row splits the path instead of turning nearby values `NaN`: the
  missing sample is `NaN`, and the turns on each side are computed and
  smoothed as two separate runs. Before, one lost frame in a 20-sample run
  made 19 of the 20 values `NaN`. `break_before` keeps joined recordings
  from being turned or smoothed across the join, and repeated timestamps
  raise. Recordings without gaps give the same values as before.

- `mean_square_displacement` follows the same observation rule and takes
  `epochs` and `break_before`:
  `mean_square_displacement(times, positions, *, metric="euclidean", env=None,
  max_tau=None, epochs=None, break_before=None)`.

  ```python
  # before: displacement pairs spanned the join between recordings
  msd = mean_square_displacement(times, positions, max_tau=10.0)
  # after
  msd = mean_square_displacement(times, positions, max_tau=10.0, break_before=new_recording)
  ```

  No displacement pair spans a declared break or an interval outside
  `epochs`. There is no `max_gap`: MSD compares two observed positions a lag
  apart and does not integrate along the path, so samples missing between them
  do not change it. Repeated timestamps and empty input raise (a repeated
  timestamp used to be accepted), and a 1-D `positions` is one coordinate. A
  single sample returns an empty result. Recordings without breaks give the
  same values as before.

- `heading_from_velocity` no longer invents a heading where it has no
  velocity direction. Movement heading is the direction of the velocity
  vector, so it is not observed below `min_speed`, or where speed is exactly
  zero (where it used to return 0, East). Those samples are now `NaN`; they
  used to be filled by circular interpolation between the headings around
  them, which could give a direction the animal never faced, such as North
  while it stood at a port between arriving heading East and leaving heading
  West. The velocity is smoothed, so at the default `min_speed=0` most of a
  short stop still has a heading: set `min_speed` (for example 2 cm/s) to
  mark stops.

  ```python
  # before: slow samples filled by circular interpolation; a NaN row raised
  heading = heading_from_velocity(times, positions, min_speed=2.0)
  observed = compute_speed(times, positions) >= 2.0  # mask needed to undo the fill
  # after: NaN where the animal is slower than min_speed, still, or not tracked
  heading = heading_from_velocity(times, positions, min_speed=2.0)
  observed = np.isfinite(heading)  # no separate compute_speed mask needed
  ```

  A `NaN` row (a lost frame) is now a missing sample with `NaN` heading, and
  no velocity is computed across it; it used to raise. A single sample gives
  `[nan]` instead of raising, and empty input or a repeated timestamp raises.
  A perfectly still recording now raises unless `allow_all_nan=True`; it
  used to return 0 (East) everywhere. For a heading while the animal is
  still, use `heading_from_body_orientation` with pose keypoints. For the
  same reason `head_sweep_from_positions(..., min_speed=0)` on a window where
  the animal never moves returns `nan`, not 0.0: no heading was observed.

  Headings computed with `min_speed > 0` contain `NaN` at slow samples, and a
  simulated cell given them has `NaN` rates that `generate_poisson_spikes`
  refuses: simulate firing from an unthresholded heading, or let the
  simulator derive it. `generate_population_spikes` with a
  `HeadDirectionCellModel` and no `headings` now holds the last direction of
  movement through stops (samples before the first movement take the first
  direction), and raises `ValueError` asking for `headings=` when the
  trajectory never moves; it used to fire as if the animal faced East
  wherever it stood exactly still.

These `Environment` changes come with before-and-after code on the environment
architecture [migration
page](https://edeno.github.io/neurospatial/migration/environment-architecture/).

- A binning keeps its bins and their neighbor pairs in separate records.
  `SpatialBins` holds centers, measures and `measure_dim`; the new
  `BinConnections` holds the neighbor pairs, their navigation distances,
  `is_open`, and `closed_by` (the index in `arena.walls` of the wall closing
  each closed pair, recorded when walls are applied), and `Binning` takes it
  after the bins:
  `Binning(kind, bins, connections, locator, faces)`. Replace
  `SpatialBins.from_arrays(centers, sizes, dim, pairs, distances)` with
  `SpatialBins.from_arrays(centers, sizes, dim)` and
  `BinConnections.from_arrays(pairs, distances)`, and read
  `binning.connections.pairs` where you read `binning.bins.pairs`. Walls now
  close the pairs across them instead of deleting them, so an environment with
  a wall on bin edges lists the same pairs, in the same order, as one without
  it;
  `connections.pairs` and `env.edge_pairs` are still the open pairs, and every
  analysis gives the same numbers as before. Environments saved by earlier
  versions (Binning codec versions 1 to 3) no longer load; rebuild them from
  their recording and save them again.

- Each bin records its own measure dimension. `SpatialBins.measure_dims` has
  one entry per bin (an integer passed to `SpatialBins.from_arrays` applies to
  all), and `SpatialBins.measure_dim` is the shared value, or None when bins
  mix lengths and areas. `Environment.bin_sizes` raises on such an environment,
  since a sum or density over lengths and areas has no unit; the error says how
  to analyze one component at a time.

- `Environment.rebin` keeps a subset's or clip's selection. A new bin is
  kept only where it covers the environment's own bins (and lies in the
  arena); before, rebinning re-covered the whole arena, so an 8-bin subset
  became 16 bins after `rebin(factor=1)`. Environments that were never
  subset or clipped rebin exactly as before.

- `Environment.bin_center_tree()` returns an independent copy of the cached
  KD-tree (about a millisecond for 200,000 bins), so `tree1 is tree2` is now
  False, and it refuses polar environments: a tree over `(distance, angle)`
  rows adds centimeters to radians and treats angles a turn apart as far
  apart, disagreeing with `nearest_bin`. Use `env.nearest_bin` there.
  `heat_kernel_wavelet_basis` on a polar environment now measures bin spacing
  physically instead of in those rows. Before, it returned the cached tree itself, and changing its
  `indices` or reshaping its `data` in place changed the environment's own
  lookups and bin centers.

- `Binning` no longer has a `clip_mapping` field. The clipped locator already
  holds the mapping, and the stored copy had to agree with it, so
  `Environment.clip_mapping` now reads it from the locator. Drop
  `clip_mapping=` when building a `Binning` for `from_bins`.

- `Environment.from_samples` (and `open_field`) tile the arena's bounds when
  given an `arena=` with a known outline and no `dimension_ranges`, so cell
  edges start at the arena's edge. Walls on that lattice now fall on cell
  faces: a 100 cm box with a wall at x = 50 cm and 5 cm bins builds and blocks
  paths across the wall. Before, the grid followed the samples' extent, put
  the wall through the middle of cells, and refused to build unless you set
  `dimension_ranges` by hand.

- A wall that runs through bins no longer stops an environment from being
  built. `from_samples`, `open_field`, `from_polygon`, `from_grid_mask`,
  `from_pixel_mask`, `from_layout` and `io.nwb.environment_from_position`
  take `wall_fit=`. The default `"snap"` keeps every bin and moves the wall
  onto the bin edges between the bins it divides, warning how far it moved
  (at most about half a bin), so every analysis works as on any grid.
  `"split"` keeps the measured wall and cuts each bin it crosses into one
  exact polygon bin per side; smoothing refuses the bins next to a wall's end
  or a diagonal wall, so use it with binned rates or wall-distance measures.
  A wall that covers part of a bin edge now leaves the open part connected
  with a proportionally smaller conductance, instead of raising. `from_bins`,
  `rebin` and saved environments still refuse a wall through a bin, with an
  error that names the wall and the bin.

- `Environment.apply_transform` takes `units=`, and requires it when the
  transform scales or shears lengths and the environment has units. Before,
  the units were always kept, so a pixel environment calibrated to
  centimeters with `apply_transform(scale_2d(0.1))` still said `"px"` while
  its bin areas shrank 100-fold. Pass the new unit (`units="cm"`), or
  `units=env.units` for an arena stretched in the same units. Translations,
  rotations and reflections keep the units as before.

- `Environment.smooth`, `Environment.diffuse` and `Environment.compute_kernel`
  require `mode=`. `smooth` defaulted to `mode="average"` and the other two to
  `mode="density"`, so the same call gave different numbers on the same field
  depending on the method. Pass `mode="average"` for a rate map or other value
  per bin, `mode="transition"` for counts, occupancy or probability mass, and
  `mode="density"` to turn counts into a density. Leaving `mode` out raises a
  `TypeError` that lists the three choices.

- `Environment.maze(kind=..., node_positions=...)` refuses a layout whose
  track segments cross or run along each other, naming the two segments and
  the node order the kind expects. The order of `node_positions` sets which
  nodes are joined, so a W maze listed as base/arm pairs used to build arms on
  top of each other (25 duplicate bin centers in one example) without an
  error. When `node_positions` holds bare numbers, the error now suggests a
  valid layout for the kind instead of points along one line, which no W,
  plus or T maze can be.

- `ops.geodesic_distance_between_points` and `ops.pairwise_distances` raise
  `networkx.NodeNotFound` for a bin that is not a node of the graph, such as
  the outside marker `-1`. Before, they returned `inf` (or `default`), the
  value they also return for two bins with no path between them, so a
  missing sample looked like an unreachable place. `default` now applies only
  when no path exists. Drop `-1` samples before calling (`bins[bins >= 0]`).

- `Environment.occupancy` (with the default `time_allocation="start"`) now
  counts an interval only when both of its samples are inside the
  environment, the rule `compute_spatial_rate` already used for its spike
  counts and occupancy. Before, an interval that ended at a tracking dropout
  (NaN) or outside the environment kept its time in its start bin, so spike
  counts divided by `env.occupancy` used a different denominator than the
  rate maps. Fill short dropouts during tracking preprocessing to keep that
  time.

- `Environment.animate_fields` raises `TypeError` for an option that no
  backend accepts, naming the closest option, instead of ignoring it: a
  misspelled `frame_label=` used to change nothing. `fps=` raises too (use
  `speed=`). The unused `contrast_limits`, `show_colorbar` and
  `colorbar_label` options are removed.

- `Environment.from_polar_egocentric` refuses an `angle_range` wider than one
  turn (2π) with a `ValueError` that shows a one-turn range. Angles a whole
  turn apart name one direction, so after angle wrapping the bins past the
  first turn would never hold a sample; such a range used to be accepted.

- A track built without `track_width` (`Environment.linear_track`,
  `Environment.maze`, `Environment.from_graph`) no longer assigns 2-D positions
  to bins. `bin_at`, `contains`, `occupancy`, `bin_sequence`,
  `bin_sequence_with_runs`, `transitions(times=..., positions=...)`, `points=`
  queries, point regions, and every analysis that maps positions with them
  (rate maps, decoding, behavior metrics) raise `NotImplementedError`.
  Before, a position any distance from the track, such as a reflection 5 m
  away, was put in its nearest bin and counted as occupancy and spikes there;
  `distance_to(points=[[500, 500]])` measured from the nearest bin. Pass the
  measured full width when you build the track, for example
  `Environment.linear_track(endpoints=[(0, 0), (200, 0)], bin_size=2.0,
  track_width=10.0)`; positions farther than half the width from the
  centerline then get bin `-1` and add no occupancy. A track you already
  have, including one saved by an earlier version and read with
  `Environment.from_file`, `from_dict` or `from_nwb`, takes its width with the
  new `env.with_track_width(10.0)`, which keeps its bins; the error message
  shows that call. `linear_to_nd` and
  graph queries on bin indices do not need the width. `to_linear` does not
  either, because it projects every position onto the nearest point of the
  centerline, however far off the track: drop off-track samples (bin `-1`
  from `bin_at` on a track with a width) before using linear positions. The
  simulated mazes in `neurospatial.simulation.mazes` with a corridor width
  (linear track, T, Y, W, plus, radial arm, repeated T and Y, crossword,
  Hamlet, Hampton Court and rat hexmaze) now pass it to their track, and
  `tmaze_alternation_session` builds 10 cm corridors. The Sungod, honeycomb
  and small hex mazes have no single corridor width; their tracks take the
  widest one (the widest arm, one platform, the widest corridor between
  barriers), so a sample within half that width of the centerline counts as
  on the track and a narrower corridor can admit a few samples just outside
  its walls.

- Pickle files of an `Environment` written by an earlier version can no longer
  be loaded. Pickle still works for passing an environment between processes
  of the same version (for example with `multiprocessing`), but it is not a
  storage format. An environment state from another version raises a
  `TypeError` that says to use files instead.
  Save with `env.to_file(...)` or NWB export and reload with
  `Environment.from_file(...)`.

- Old import paths are removed. The compatibility modules
  `neurospatial.environment.transforms`, `._coordinates`, `._metadata`,
  `._ownership` and `._from_bins`, the former private geometry modules under
  `neurospatial.layout`, the private names re-exported by `neurospatial.arena`
  and `neurospatial.environment._HAS_SHAPELY` are gone (shapely is a required
  dependency). The modules that implement `Environment` methods are private:
  `neurospatial.environment.fields`, `.queries`, `.metrics`, `.trajectory`,
  `.regions`, `.visualization`, `.polar`, `.cartesian` and `.factories` are
  now `_fields`, `_queries` and so on, and
  `neurospatial.environment.serialization` is removed. Call the `Environment`
  methods (for example `env.smooth`, `env.occupancy`, `env.to_file`) instead,
  and import `BinSequenceWithRuns` from `neurospatial.environment`. The public
  arena classes in `neurospatial.arena` are unchanged.

- `neurospatial.ops.binning` is renamed `neurospatial.ops.mapping`, so it is
  no longer confused with `neurospatial.binning`, which holds the `Binning`
  records. It maps points to bins, regions to bin masks and fields between
  environments. Import `regions_to_mask`, `resample_field` and
  `TieBreakStrategy` from `neurospatial.ops` or `neurospatial.ops.mapping`.

- `Environment` is an immutable value. Two environments are equal only when
  they are the same object. `env == "name"` used to compare the environment's
  name; it now returns `False` without an error, so a check such as
  `if env == "session1":` silently takes the other branch. Write
  `env.name == "session1"` instead. Environments can be used in sets and as
  dictionary keys. `Environment.copy()` is removed because an environment
  cannot change after it is built; `copy.copy(env)` and `copy.deepcopy(env)`
  return the same object. Use `with_metadata`, `with_regions`, `subset` or
  `rebin` to get a changed environment.

- `EnvironmentNotFittedError` (error code E1004), the `check_fitted`
  decorator and the `neurospatial.environment.decorators` module are removed.
  An environment always has its bins and connectivity; calling
  `Environment()` directly still raises E1006. Passing something that is not
  an environment to an analysis function raises `TypeError` naming the
  corrected call.

- `Environment.clear_cache()` takes no arguments and releases every cached
  analysis (KD-tree, smoothing kernels, eigenbases, operators, boundary bins
  and attribute tables), including the search structures behind `bin_at` on
  tracks, triangular meshes and clipped environments. On a track, `bin_at`
  and `nearest_bin` share one KD-tree. The `kdtree=`, `kernels=` and
  `cached_properties=` options and
  `neurospatial.ops.binning.clear_kdtree_cache` are removed; call
  `env.clear_cache()` instead.

- `Environment.to_linear()` and `Environment.linear_to_nd()` raise `TypeError`
  instead of `AttributeError` when the environment is not a linearized track.
  The message is unchanged.

- Egocentric polar environments (`Environment.from_polar_egocentric`) report
  `env.layout_type == "Polar"` instead of `"MaskedGrid"`, and their printed
  summary says `Polar`. Their bins are distance-by-angle sectors, not
  Cartesian grid cells. Files saved before this change load as `"Polar"` too.
  To detect a polar environment, test
  `env.coordinate_kind == "polar"` instead of the layout name.

- A polar environment takes the choice of whether its angle wraps around only
  from its stored `EgocentricSurround` arena. Old files (`Environment-v2`
  files and NWB environment schema 2.0) stored no arena, so a polar
  environment in one of them is refused with a message to re-save it.
  Cartesian environments in those files still load.

- Custom layout engines must implement `binning()`, which returns the
  `Binning` the environment keeps: the bins, their neighbor pairs, point
  lookup, the faces between cells (or why they are missing), any grid, track,
  shape and outline records and, when the cells do not show it, the
  `dimension_ranges` the bins cover. An engine needs only `build(...)` and
  `binning()`: the environment derives its connectivity graph, `grid_edges`,
  `grid_shape`, `active_mask` and `dimension_ranges` from the `Binning` and
  no longer reads an engine's `connectivity`, `dimension_ranges` or grid
  attributes, so attributes an engine adds to its own graph do not reach
  `env.connectivity`. Lookup and faces come only from `binning()`, so to
  change them, change what `binning()` returns. Two labels
  are read when an engine has them: its `layout_type` label, and the
  build arguments recorded with `neurospatial.layout.base.capture_build_params`
  (`env.layout_parameters`). All built-in engines implement `binning()`, a
  subclass of a built-in engine inherits a working one, and `LayoutEngine`
  lists the method. Objects without `binning()` still need an installed
  snapshot adapter. The private `neurospatial.layout._capabilities` module
  (`RectilinearGridProvider`) is removed; read `layout.binning().rectilinear`.

- `env.connectivity` is rebuilt from the bins every time an environment is
  built, derived or read back, so it holds only the standard node and edge
  attributes, as numbers and tuples, and `env.connectivity.graph` is an empty
  read-only mapping. Reading an attribute returns the stored value without a
  copy; editing any of them is refused. `env.to_networkx()` and
  `env.connectivity.copy()` return independent, editable graphs. A file, dict
  or NWB record still stores the graph for other tools, but loading rebuilds
  it from the bins: attributes added to a saved graph are not read back.

- Derived environments keep the labels of the environment they came from.
  `subset()` and `clip()` keep the named regions (they used to drop them), and
  `subset()` keeps the name. `rebin()` keeps the name (no `_rebinned` suffix).
  `apply_transform()` keeps the name (no `_transformed` suffix) and no longer
  invents a frame: the new frame is the `frame=` you pass, or `None`.

- `env.layout_parameters` (and the `layout_parameters` record in files, dicts
  and NWB) holds only the scalar build choices, such as `bin_size`,
  `connect_diagonal_neighbors` or `circular_angle`. Input data is no longer
  kept: the positions given to `from_samples`, the masks of `from_grid_mask`,
  `from_pixel_mask` and polar environments, polygons, the track graph and
  edge order of `from_graph`, and nested values such as `dimension_ranges`
  (read `env.dimension_ranges`). A saved environment no longer grows with the
  length of the trajectory it was built from (a 100,000-sample `from_samples`
  file went from 7.5 MB to 0.46 MB, the same size as a 10-sample one). The
  track graph is still owned by the environment: read it from
  `env.binning.linearization.graph` (and `.edge_order`).

- Factories take their data positionally and every option by keyword:
  - `Environment.from_samples(positions, bin_size=2.0)` and
    `Environment.open_field(positions, bin_size=2.0)`, not
    `from_samples(positions, 2.0)`. Their signatures list every option, so a
    misspelled option raises `TypeError` instead of reaching the layout
    engine.
  - `Environment.from_graph(graph, edge_order, bin_size=2.0)`. `edge_spacing`
    was a required positional argument before `bin_size`; it is now a keyword
    that defaults to `0.0` (edges end to end), as in `linear_track` and
    `maze`.
  - `Environment.maze(kind="plus", node_positions=..., bin_size=...)`.
  - `Environment.from_polygon(polygon, bin_size=2.0)` and
    `Environment.from_pixel_mask(mask, pixel_size=0.5)`.
  - `Environment.from_polar_egocentric(distance_range=(0, 50),
    angle_range=(-np.pi, np.pi), distance_bin_size=5.0,
    angle_bin_size=np.pi / 8)`. Four positional numbers were easy to swap.

  An option passed by position raises a `TypeError` that names the keyword
  and shows the corrected call: `Environment.from_samples(positions, 4.0)`
  says to pass `bin_size=4.0` by keyword, and
  `Environment.from_graph(graph, edge_order, 0.0, 2.0)` says to pass
  `edge_spacing=0.0, bin_size=2.0`. Other argument errors, such as a
  misspelled option, keep Python's own message.

- `Environment.from_samples`, `Environment.open_field` and
  `neurospatial.io.nwb.environment_from_position` refuse option values that
  the call would ignore, instead of ignoring them without a word. A
  regular-grid-only option (`dilate`, `fill_holes`, `close_gaps`,
  `add_boundary_bins`, `connect_diagonal_neighbors`) set to anything but its
  default raises `ValueError` with `layout="Hexagonal"`. With
  `infer_active_bins=False` every bin in the extent is active, so changing
  `bin_count_threshold`, `dilate`, `fill_holes` or `close_gaps` from its
  default raises `ValueError`. The defaults are accepted with any layout, and
  the signatures show them (`dilate: bool = False`,
  `bin_count_threshold: int = 0`, `connect_diagonal_neighbors: bool = True`;
  `fill_holes` defaults to `True` in `open_field`). `open_field` also accepts
  `fill_holes=False` with `layout="Hexagonal"` or `infer_active_bins=False`,
  because neither fills holes. A `layout=` other than `"RegularGrid"` or
  `"Hexagonal"` raises `ValueError` listing the supported
  layouts and the factory to use instead; it used to raise
  `NotImplementedError`. Errors from `environment_from_position` name that
  function.

- `Environment.from_layout` takes a built layout engine instead of a layout
  name and a dictionary of build parameters:
  `Environment.from_layout(create_layout("TriangularMesh",
  boundary_polygon=arena, point_spacing=2.5))`. A layout name or an engine
  class raises `TypeError` with the corrected call. `layout_type` and
  `layout_parameters` come from the engine's own record, which includes the
  defaults it resolved but never its input data: a built-in engine's
  positions, masks, polygons, graphs and boundary coordinates are left out,
  whether or not they were given. Grids, polygons, masks and tracks keep
  their dedicated factories.

- `Environment.from_nwb` only loads an environment saved in the file:
  `Environment.from_nwb(nwbfile, name="linear_track")`. The record name is
  `name=` (it was `scratch_name=`), matching `env.to_nwb(nwbfile, name)` and
  `read_environment`, and defaults to `"spatial_environment"`. To build an
  environment from the file's Position data, call
  `neurospatial.io.nwb.environment_from_position(nwbfile, bin_size=...)`
  instead of `from_nwb(nwbfile, bin_size=...)`. It takes `bin_size` as a
  keyword and lists every `from_samples` option (`name=`, `regions=`,
  `arena=`, `layout=`, `fill_holes=` and so on) instead of forwarding
  `**kwargs`. `from_nwb(nwbfile, bin_size=...)` raises a `TypeError` that
  shows that call. When the file has no saved environment of that name,
  `from_nwb` and `read_environment` raise a `KeyError` that lists the saved
  environments and, if the file has Position data, names it and points to
  `environment_from_position`.

- Every region query now uses one rule for which bins a region covers. A
  point region covers the bin that contains the point. A polygon region covers
  the bins whose centers lie inside it or on its edge; pass
  `include_boundary=False` to count only centers strictly inside. The rule is
  shared by `bins_in_region`, `region_mask`, `region_membership`,
  `distance_to` with a region name, `subset(region_names=...)`,
  `subset(polygon=...)` and `neurospatial.ops.mapping.regions_to_mask`, so
  they agree on every layout. Before, they disagreed:
  - `region_membership()` and `regions_to_mask()` gave a point region no bins
    (`regions_to_mask` also warned). They now give the bin that contains the
    point. Time spent at a point region, and visits, crossings and laps found
    through `regions_to_mask`, now count that bin.
  - `bins_in_region()`, `subset(region_names=...)` and `subset(polygon=...)`
    left out bins whose centers lie exactly on a polygon's edge, while
    `region_mask` included them. All of them now include those bins.
    `bins_in_region` and `subset` take `include_boundary=False` for the old
    interior-only selection (`subset` refuses it together with `mask=`).
    Analyses built on `bins_in_region` can change when a polygon
    edge passes through bin centers: the decision-region entry time in
    `decision_region_entry_time`, `compute_decision_analysis` and
    `compute_vte_session`, the goal bins and decision boundary of
    `compute_decision_analysis`, the start and goal bins of
    `trials_to_region_arrays`, and the region boundary of
    `neurospatial.events.distance_to_boundary(region_name=...)`.
  - `subset(region_names=[...])` keeps the bin that contains a point region
    instead of raising `ValueError`.
  - `distance_to("reward")` with a point region measures the distance to the
    bin that contains the point. It used to warn that the region had no bins
    and then raise. A region that covers no bin, such as a point outside the
    environment, raises a `ValueError` that says so.
  - On egocentric polar environments a point region is read in the same
    (distance, angle) coordinates as `bin_centers`; `bins_in_region` and
    `region_mask` used to refuse point regions there.
  - A polygon region on an environment whose bins are not 2-D raises
    `ValueError` with a fix in `region_membership` and `regions_to_mask`; it
    used to raise `NotImplementedError`.

- Graph and distance queries take their target by keyword: `bins=` for bin
  indices, `points=` for coordinates and, for `distance_to`, `region=` for a
  region name. Exactly one is required. A bin index and a coordinate look the
  same as numbers, and the old positional argument guessed between them:
  `env.distance_to([50.7, 12.3])` measured the distance to bins 50 and 12,
  and `env.neighbors([0, 1])` treated bins 0 and 1 as the point (0, 1).
  - `env.distance_to(targets)` is `env.distance_to(bins=...)`,
    `env.distance_to(points=...)` or `env.distance_to(region="reward")`.
  - `env.neighbors(i)`, `env.reachable_from(i, ...)` and
    `env.rings(center_bin=i, ...)` take `bins=i` or one point,
    `points=[[x, y]]`.
  - `env.path_between(a, b)` is `env.path_between(bins=[a, b])` or
    `env.path_between(points=[[x0, y0], [x1, y1]])`.
  - `env.distance_between(p1, p2)` is
    `env.distance_between(points=[p1, p2])` or
    `env.distance_between(bins=[a, b])`; `edge_weight=` is keyword-only.

  `bins=` takes an int or an integer array. Floats and booleans raise
  `TypeError` and point to `points=`; `env.bin_center_of` refuses them too and
  points to `env.bin_at`, with `(distance, angle)` rows on polar environments.
  `BinIndexOutOfRangeError` names the same lookup. `bin_center_of` also refuses a 2-D
  array of indices, for which it used to return an array of shape
  `(a, b, n_dims)`; pass a 1-D array. `points=` has shape `(n_points, n_dims)`, one row per
  point, in the same coordinates as `bin_centers` (distance and angle on a
  polar environment). Points with NaN or inf coordinates, or outside the
  environment, raise `ValueError` that names the first such row.
  `distance_between` used to return `inf` for a point outside the
  environment; it now raises. It also works on egocentric polar environments,
  where it used to raise `CartesianOnlyError`: the path length follows the
  graph, and points are (distance, angle). A target passed by position or
  under its old name (`targets=`, `bin_index=`, `center_bin=`, ...) raises a
  `TypeError` that says which keyword applies and shows the corrected call:
  `env.neighbors(5)` suggests `env.neighbors(bins=5)`, and
  `env.distance_to("reward")` suggests `env.distance_to(region="reward")`.

- Behavior functions that take bin targets check them the way the queries
  check `bins=`: `distance_to_region(target_bins=)`, `cost_to_goal(goal_bins=)`,
  `path_progress(start_bins=, goal_bins=)`, `geodesic_voronoi_labels`,
  `distance_to_decision_boundary` and `goal_reward_field`. Floats and
  booleans raise `TypeError` instead of being
  truncated to bin indices, and out-of-range bins raise
  `BinIndexOutOfRangeError` (a `ValueError`). `-1`, the value `bin_at` gives
  a position outside the environment, is never accepted as a single target,
  whether it is an int or a one-element array such as
  `env.bin_at([[x, y]])`: `target_bins=-1` and `goal_bins=-1` used to return
  all-NaN distances and now raise. Only an array with one entry per sample
  (shape `(len(position_bins),)`, as built by `trials_to_region_arrays`) is
  per sample, and there `-1` still marks a sample with no target and gives
  NaN; an array of any other length raises `ValueError`. `path_progress`
  also accepts one start and one goal bin for every sample.
  `approach_rate(..., metric="geodesic")` raises for a goal outside the
  environment; it used to return all-NaN rates. `shortest_path_length(...,
  metric="geodesic")` measures with `env.distance_between`: a start outside
  the environment used to return the distance from the last bin without a
  warning, and a goal outside raised an unrelated graph error; both now raise
  `ValueError` naming the point. So `compute_path_efficiency` and
  `subgoal_efficiency` with `metric="geodesic"` raise that `ValueError` when
  the trajectory starts outside the environment. `geodesic_voronoi_labels`
  and `distance_to_decision_boundary` raise `ValueError` for an empty goal
  list; `distance_to_decision_boundary` used to return `inf` for every sample.

- `Environment.subset(bins=mask)` is now `env.subset(mask=mask)`, so `bins=`
  means integer bin indices everywhere. `mask=` is still a boolean array with
  one entry per bin. Integer values in `mask=` raise `ValueError` that shows how
  to build a mask from bin indices.

- Cartesian-only methods stay visible on egocentric polar environments and
  refuse when called. `hasattr(polar_env, "subset")` is now `True` and
  `dir(polar_env)` lists `subset`, `rebin`, `interpolate` and the other
  Cartesian-only methods; calling one raises `CartesianOnlyError`.
  `CartesianOnlyError` is now a `TypeError` (the operation does not apply to
  this kind of environment) and no longer an `AttributeError` or
  `NotImplementedError`; import it as `neurospatial.CartesianOnlyError`.
  Replace `hasattr` checks with `env.coordinate_kind == "polar"`, and
  `except (AttributeError, NotImplementedError)` with
  `except CartesianOnlyError`. Every Cartesian-only refusal now raises this
  error with one message layout: what was refused, why it needs Cartesian
  positions, and what works on a polar environment. That includes the
  Cartesian modes of shared methods (`distance_to(metric="euclidean")`,
  `occupancy(time_allocation="linear")`), analysis functions such as
  `spatial_autocorrelation` and `field_shape_metrics`,
  `compute_egocentric_distance(metric="geodesic")` (it reported
  `Environment.bin_at()`), and `Environment.combine` (it raised a plain
  `TypeError`). A function that takes two environments names the polar one,
  for example `resample_field(dst_env=...)`. Where a polar environment has an
  equivalent, the message ends with the code to run instead, also available as
  `error.example`. The suggested code keeps containment: rows outside the
  environment get bin `-1` (or NaN from `interpolate`), never the nearest
  edge bin.

- `bin_at`, `contains`, `occupancy`, `bin_sequence`, `bin_sequence_with_runs`
  and `transitions(times=..., positions=...)` work on egocentric polar
  environments, where they used to raise `CartesianOnlyError`. Each row is
  `(distance, angle)` and gets the bin whose cell holds it, or `-1` outside
  the distance and angle ranges, the same lookup the `points=` queries use.
  `occupancy` gives each interval to the bin of its first sample, as on any
  environment, so egocentric occupancy (seconds with the object at each
  distance and direction) comes straight from per-sample `(distance, angle)`
  rows; `time_allocation="linear"` still refuses polar environments.
  `CARTESIAN_OPERATIONS` no longer lists these methods. Analysis functions
  that read positions as the animal's allocentric positions and relied on
  `bin_at` to refuse polar environments now refuse them with their own name:
  `compute_spatial_rate`, `compute_spatial_rates`, `place_cell_significance`,
  `compute_directional_place_fields`, the view-rate functions,
  `compute_decision_analysis`, `compute_vte_session`, the geodesic modes of
  `compute_step_lengths`, `mean_square_displacement` and `decoding_error`,
  the `distance_to_reward` and `distance_to_boundary` event regressors,
  `simulate_trajectory_ou` (and so `simulate_session`), and the boundary,
  object-vector, spatial-view and geodesic place-cell models.

- Three `neurospatial.ops` functions that only renamed an `Environment`
  method are removed; call the method instead.
  `map_points_to_bins(env, points, ...)` is `env.nearest_bin(points, ...)`,
  `compute_differential_operator(env)` is `env.get_differential_operator()`,
  and `apply_transform_to_environment(env, transform, ...)` is
  `env.apply_transform(transform, ...)`. The arguments and results are the
  same, with one difference: `map_points_to_bins` refused polar environments,
  and `env.nearest_bin` accepts them.

- `neurospatial.layout.validation.validate_environment` is removed. Every
  environment is checked when it is built, so a built environment always
  passes it. Set units and frame when you build the environment, for example
  `Environment.from_samples(positions, bin_size=2.0, units="cm", frame="room")`,
  or later with `env.with_metadata(units=..., frame=...)`.

- The built-in layout engines no longer have `point_to_bin_index`,
  `finite_volume_geometry` or `is_grid_compatible`, and the `LayoutEngine`
  protocol no longer lists the first and last. An environment never used
  them: it locates points and builds cell faces from the engine's
  `binning()`. Use `env.bin_at(points)`, or
  `engine.binning().locator.locate(points)` on a built engine;
  `engine.binning().faces.build()` for the cell faces; and
  `binning.rectilinear is not None` to ask whether the bins form a
  rectangular grid.

- A custom layout engine that records its build arguments with
  `neurospatial.layout.base.capture_build_params` declares its input-data
  arguments in the decorator: `@capture_build_params(data=("positions",))`.
  They are left out of `env.layout_parameters`. Any other argument that is not
  a scalar or a flat sequence of scalars now raises a `TypeError` naming it
  when the engine is built; it used to be dropped without notice. The
  built-in engines declare their data the same way, replacing their
  `_data_parameters` attribute, and their recorded choices are unchanged.
  When a saved environment's `layout_parameters` hold input data, as files
  from earlier versions do, the data is dropped on reading and the scalar
  choices are kept; the bins are stored in the file.

- One layout label. `LayoutType` (now also with `POLAR` and `COMBINED`) is
  the only vocabulary: a built-in engine's `layout_type` is its `LayoutType`
  value (`RegularGridLayout().layout_type == "RegularGrid"`, it was the
  category `"grid"`), `env.binning.kind` holds the same label, and
  `env.layout_type` reports it. Engine categories such as `"grid"` or
  `"mask"`, the private `_layout_type_tag` and the `layout_category` field of
  saved files are gone. User spellings are reported canonically:
  `from_samples(..., layout="regular-grid")` gives
  `env.layout_type == "RegularGrid"` (it gave `"regular-grid"`), and
  `create_layout` also accepts `"grid"`, `"polygon"` and `"mesh"`. The new
  `neurospatial.layout.find_layout_type(name)` returns the `LayoutType` a
  spelling names, or `None`. `from_bins` spells a `Binning.kind` that names
  a layout canonically. It refuses `"Polar"`, which is reserved for
  `from_polar_egocentric`, and `"Combined"` on bins that are not joined
  components of `combine`. Derived
  environments keep their parent's label instead of `"MaskedGrid"` or
  `"subset"` (subset), `"PolygonCells"` (clip), `"RegularGrid"` (rebin of
  any grid) or `"<label>_transformed"` (apply_transform); `combine` reports
  `"Combined"` (it was `"combined"`). The new `env.derivations` lists the
  derivations applied, oldest first, for example `("subset", "rebin")`.
  `layout_parameters` keeps the parent's build choices through `subset`,
  `clip` and `apply_transform` (they used to be replaced by
  `{"source": ..., "original_n_bins": ...}` or gain `"transformed": True`),
  and `rebin(bin_size=...)` records `bin_size` and
  `connect_diagonal_neighbors` as `rebin(factor)` does. Files from earlier
  versions load with the canonical label and their derivation markers as
  `derivations`. A subclass of a built-in engine that sets its own
  `layout_type` reports it everywhere; it used to report the parent's
  label as `env.layout_type`.

- Assigning or deleting a public attribute of an `Environment` raises an
  `AttributeError` that says what to call instead. That includes new names:
  `env.session_id = "s1"` used to attach a value silently and now says to keep
  your own labels next to the environment, for example in a dict keyed by
  `env.name`.

- Building from any layout engine, including a custom one, and `rebin` now
  check that each bin center is located in its own bin, as `from_bins`,
  `subset` and the readers already did. The built-in engines pass; a custom
  engine whose binning fails the check is refused with a `ValueError`.

- `GridCellModel(grid_orientation=θ)` (and `simulate_session(...,
  orientation=θ)`) now means the angle of the field lattice: the direction
  from a firing field to its neighbors, in radians from +x counterclockwise,
  modulo π/3. This is the orientation `grid_properties` reports, so
  simulating at θ and analysing the rate map returns θ. It used to set the
  angle of the first of the three plane waves, which puts the lattice π/6
  (30°) further counterclockwise, so simulated rate maps and spikes for a
  given `grid_orientation` are rotated by π/6. To reproduce an earlier
  simulation, pass `grid_orientation=old + np.pi / 6`.

- Grid orientation values change units and frame.
  `grid_properties().orientation` (and `SpatialRateResult.grid_properties()`)
  read the autocorrelogram as an
  image, with its first axis as y, but `spatial_autocorrelation` puts the
  environment's x on the first axis, so the reported angle was the lattice
  angle reflected about 45°. It was also in degrees. Orientation is now the
  angle of the field lattice in the environment's frame, in radians from +x
  (East) counterclockwise toward +y (North), in [0, π/3): a hexagonal
  lattice repeats every π/3. `orientation_std` is in radians too.
  `peak_coords` columns are now offsets along x then y, as documented; they
  used to come out y first, so code that read `peak_coords[:, 0]` as the x
  offset was reading y. Convert old orientation values with
  `np.radians((90 - old) % 60)`; this is approximate, because old values
  also averaged in a spare peak that could lie on the second ring of fields
  (see Fixed), so they were off by up to about 5°. The migration page has
  before-and-after values. A grid cell simulated with
  `GridCellModel(grid_orientation=θ)` is reported with orientation θ.

- `Environment` method options are keyword-only, as factory options already
  were. `bandwidth` is keyword-only in `smooth`, `diffuse`, `compute_kernel`,
  `compute_gaussian_kernel` and `diffusion_accuracy`: write
  `env.smooth(rate, bandwidth=5.0)`, not `env.smooth(rate, 5.0)`. In
  `plot`, `plot_1d` and `plot_field`, everything after the field and `ax` is
  keyword-only (`env.plot_field(rate, ax, cmap="magma")`), and `to_nwb` takes
  `name=` by keyword, as `from_nwb` does. A positional call raises a
  `TypeError` that names the keyword and shows the corrected call, as the
  factories do: `env.smooth(rate, 5.0)` suggests
  `env.smooth(field, bandwidth=5.0)`. `env.subset(bins=mask)` says to pass
  `mask=`. The migration page has before-and-after calls.

- `env.animate_fields(overlay_trajectory=...)` is removed. No backend drew it
  (napari dropped it and the others ignored it), although the animation guide
  said napari showed it as a track. Pass
  `overlays=[PositionOverlay(positions=..., times=..., trail_length=...)]`
  instead.

- The coordinate argument of `bin_at`, `contains`, `nearest_bin`,
  `to_linear` and `interpolate` is named `positions`, the name analysis
  functions use (it was `points_nd`, `points` or `nd_position`). Only a call
  that passed it by keyword changes: `env.bin_at(points_nd=xy)` becomes
  `env.bin_at(xy)` or `env.bin_at(positions=xy)`. The `points=` query
  target of `distance_to`, `neighbors` and the other graph queries is
  unchanged.

- A nonzero `edge_spacing` on a track with one edge (for example
  `Environment.linear_track(endpoints=..., edge_spacing=5.0)`) raises
  `ValueError`. A gap goes between consecutive edges, so the value used to be
  recorded in `layout_parameters` and ignored. Remove it, or use
  `node_positions` with more than two points for a track with segments.

- A misspelled region name in `animate_fields(show_regions=[...])` (every
  backend), `regions_containing_points(region_names=...)` or
  `plot_regions(region_names=...)` raises `RegionNotFoundError` with the
  closest name, before anything is drawn. These names used to be skipped,
  `plot_regions` with a warning, so a region silently went missing from the
  animation, the table or the plot. Fix the name. A single string, such as
  `show_regions="goal"`, now means that one region; it used to be read
  letter by letter.

- `graph_turn_sequence(env, position_bins)` no longer takes `start_bin` and
  `end_bin`. They were documented as orienting the path but were never used:
  the order of `position_bins` already sets the direction of travel, and the
  result did not depend on them. Drop the two arguments from the call.

- A built-in layout engine's `connectivity` graph (for example
  `create_layout("RegularGrid", ...).connectivity`) is now made from the
  engine's `binning()` when you first read it, so it is the same graph as
  `env.connectivity`. It can no longer be assigned, and editing it no longer
  changes the engine's bins or an environment built from it; return other
  neighbor pairs from your own engine's `binning()` instead. Reading it
  before `build()` raises `LayoutNotBuiltError` instead of returning `None`.
  Its attributes now match `env.connectivity`: on a track, edge `vector`
  and `angle_2d` point from the lower to the higher bin (along a segment
  they pointed the other way), `source_grid_flat_index` counts the gap cells
  of a track with `edge_spacing > 0`, a 3-D track has no `angle_2d`, the
  angular-seam edges of a polar grid number their `edge_id` by pair row,
  and values are Python numbers instead of NumPy scalars. Neighbor pairs,
  their order and their distances are unchanged.

- `neurospatial.GraphValidationError` and
  `neurospatial.layout.validation.validate_connectivity_graph` are removed.
  Layout engines no longer build graphs, and an environment's graph is made
  from bins that are checked when they are created: a non-finite or negative
  pair distance, a bin paired with itself or a repeated pair raises
  `ValueError`. Code that caught `GraphValidationError` can catch
  `ValueError`, its parent class.

- Decoding error is measured along the environment by default.
  `DecodingResult.error_against`, `decoding_error`, `median_decoding_error`
  and `BayesianDecoder.score` default to `metric="geodesic"` (`distance=` for
  `score`): the shortest path between the decoded and actual bins on the
  environment's connectivity graph, so a decode in the wrong arm of a maze
  counts the path between the arms. Before, the default was the straight
  line: on a simulated W-track the mean error read 39 cm instead of 59 cm
  along the track. Pass `metric="euclidean"` for the straight-line error.
  `decoding_error` and `median_decoding_error` now take the environment
  first, like `confusion_matrix`:

  ```python
  # before
  decoding_error(decoded, actual)  # straight line
  # after
  decoding_error(env, decoded, actual)  # along the environment
  decoding_error(env, decoded, actual, metric="euclidean")  # straight line
  ```

  A geodesic position outside every bin, such as a posterior mean between two
  arms, is measured from its nearest bin instead of falling back to the
  straight line. Distances come from shortest paths run from the decoded bins
  in blocks instead of a dense all-pairs matrix: on a 10,000-bin arena the
  peak memory of 72,000 errors drops from 808 MB to 327 MB, at the same speed
  and with identical values.

- Speed thresholds no longer assume centimeters. `min_speed` is in position
  units per second, so its 5 cm/s default was 5 m/s for positions in meters
  (every sample excluded; `goal_bias` returned NaN). The seven behavior
  functions that take no environment (`goal_bias`,
  `instantaneous_goal_alignment`, `heading_direction_labels`,
  `head_sweep_from_positions`, `pre_decision_heading_stats`,
  `compute_pre_decision_metrics`, `compute_vte_trial`) now require
  `min_speed`; pass `min_speed=5.0` for the old behavior with positions in cm.
  `compute_decision_analysis`, `compute_goal_directed_metrics` and
  `compute_vte_session` take `min_speed=None`, meaning 5 cm/s in `env.units`
  (0.05 for meters, 50 for millimeters), and ask for an explicit value when
  the environment's units are not a metric length.

- `Environment.nearest_bin` returns the nearest bin for every finite point,
  however far away, unless you pass `max_distance` or `max_distance_factor`.
  Before, a point more than 10 typical bin spacings from every center got
  `-1` with no limit given; code that fed that `-1` back as an index read the
  last bin (geodesic decoding error did), and nearest interpolation dropped
  points deep inside a long cell. Use `bin_at()` or `contains()` to ask
  whether a point is inside the environment, or pass
  `max_distance_factor=10.0` for the old cutoff. `resample_field` keeps its
  outside-the-source rule by passing that factor itself.

- A position inside a known arena outline that falls in no bin -- a sliver
  of a curved or diagonal wall, whose grid cell was dropped because its center
  lies outside the outline -- belongs to the neighboring bin whose center lies
  inside, less than one cell away. Before, `bin_at` gave `-1` and occupancy and
  spike counts dropped it. For an animal running along the wall of a 50 cm
  circular arena (mean 4 cm from it) with a border cell, 4 cm bins dropped 10%
  of the time and 17% of the spikes (14% of the time within 5 cm of the wall);
  now none, with rate maps and border scores nearly unchanged. Cells removed by
  `subset()`, holes and positions beyond the grid stay outside. Applies to
  rectangular grids (`from_polygon`, and `from_samples`/`open_field` with an
  `arena=`); `time_allocation="linear"` still splits paths by the exact cells.
  `rebin` therefore no longer reports fine bins in perimeter coarse cells as
  lost.

- `simulate_trajectory_laps` and `simulate_session(trajectory_method="laps")`
  refuse four inputs they used to accept (see Fixed): a custom
  `outbound_path` or `inbound_path` whose consecutive bins are not neighbors
  in `env.connectivity`; the default `speed_mean` on an environment whose
  units are unset or not a metric length (`simulate_trajectory_laps` only;
  pass `speed_mean=`); an environment whose bins at the smallest and
  largest x are not connected, where there is no default path (pass
  `outbound_path=`); and a path that steps between neighboring bins whose
  cells do not touch inside the environment, such as across a bridge between
  two rooms of an `Environment.combine()` environment with no bins between
  them, where every route would leave the environment.

  ```python
  # before: jumped straight from bin 0 to bin 2
  simulate_trajectory_laps(env, n_laps=2, outbound_path=[0, 2])
  # after: ValueError; pass a chain of neighboring bins
  simulate_trajectory_laps(env, n_laps=2, outbound_path=[0, 1, 2])
  ```

### Changed

- Assisted outlines now start with **1.4 px** polygon simplification; set
  **Polygon detail** to **0** to restore exact mask boundaries. Setup
  instructions and launcher help describe the SAM 2.1 Large checkpoint and
  current prompt controls. The guide and source comments credit CVAT's interaction
  design and link to pinned upstream references for the workflow and defaults.

- Assisted annotation previews now show the exact polygons that **Accept outline**
  commits. **Polygon detail** adjusts pixel tolerance and reports vertex count
  without rerunning inference; holes and components survive simplification,
  painting, undo/redo, and project saves.
- **Mark points** supports left-click inside, right-click outside, Alt-click
  removal, **Undo last point**, and **Delete selected**. Native selection and
  painting tools remain available.
- An optional **Region of interest** crops inference inputs and maps masks back
  to original image coordinates. Editing the crop resets SAM refinement and
  rejects stale predictions; prompts outside it require correction.

- SAM 2 assisted annotation now refines new clicks using the last displayed
  prediction's raw logits. Moving/removing prompts or clearing/discarding an
  outline resets refinement; stale background results cannot seed later requests.
  Painted previews remain separate from model state, and accepted annotations
  record the number of refinement steps.

- Assisted annotation now removes unprompted disconnected fragments from the
  preview by default. **Remove stray fragments** can be turned off to compare
  the original prediction without another model call. Cleanup preserves holes
  and every region containing an inside click, and records removed fragments
  in accepted annotation metadata.

- Assisted annotation previews update automatically as inside/outside points or
  CPU color tolerance change. Outlines keep the point tool active, stale results
  cannot be accepted, and paint/erase correction remains available explicitly.
  Optional calibration and output settings start collapsed above the outlining
  controls, with a one-line summary of the units and bin size.

- Polygon annotation uses **Done** to validate and return the result;
  `Escape` keeps napari's normal finish/cancel behavior. **Save Project** and
  `Ctrl`/`Cmd`+`S` save editable work separately, while Undo and Redo include
  accepted assisted outlines and calibration changes.

- More results own their arrays as read-only copies that survive pickle and
  `copy.deepcopy`, like the other analysis results: `ShuffleTestResult`
  (its `null_scores` became writable again after copying),
  `CircularBasisResult` (which kept the caller's `angles` array, so editing
  it changed the stored angles but not the sine and cosine; it is now also
  frozen), `ViewshedResult`, `PlaceFieldsResult` and
  `PopulationCoverageResult`. `PlaceFieldsResult.fields` and
  `PopulationCoverageResult.place_fields` are now tuples, so fields cannot be
  appended to or replaced; copy with `list(...)` to edit.

- `compute_directional_place_fields` leaves out frames labeled `None`, `NaN`
  or `missing_label`, and records `missing_label` on the result and in
  `summary()`. Before, `None` and `NaN` labels raised `TypeError`.
- `animate_fields` color limits default to robust ones in every backend: the
  1st percentile of the frames' minima and the 99th of their maxima, instead
  of the minimum and maximum over all frames. One extreme frame no longer
  dims the whole animation; about 1% of frames reach past each limit and show
  its color, and a bottom below a thousandth of the top is zero. Pass `vmin`
  and `vmax` to keep the old range or to compare animations on one scale.
  `estimate_colormap_range_from_subset` uses the same rule on its sample of
  frames (its `percentile` is now of the frames' minima and maxima, not of
  all values, which put a sharp posterior's peak past the top in every
  frame). The unused `rendering.compute_global_colormap_range` is removed.
- `env.plot()` draws everything the environment holds by default: declared
  walls (labeled with their names), landmarks (labeled, with the axes widened
  to show any outside the arena) and regions. `show_regions` now defaults to
  True; `show_walls=False` and `show_landmarks=False` hide the new layers.
- `env.plot()` fills active grid cells with one light color whether or not
  some bins are inactive (it was white on a full grid and dark gray
  otherwise), leaves inactive cells unfilled, and outlines a polygon grid's
  polygon instead of shading over the bins.
- The `animation` extra allows napari 0.5 through 0.9 (`napari[all]>=0.5,<0.10`);
  it was capped below 0.6. The napari tests pass on 0.9.2. The floor rises from
  0.4.18 to 0.5, whose `border_color` names the animation and annotation code
  already uses.

- Speed is one definition everywhere: the velocity vector smoothed with a
  0.1 s Gaussian (spyglass's default, as in non_local_detector's
  `get_velocity`), then its magnitude. New `neurospatial.behavior.compute_speed`
  returns it. It takes `break_before` to declare recording joins on one clock,
  never smooths across a declared break, a lost frame, a gap longer than
  `max_gap` or an `epochs` edge, and needs strictly increasing, non-empty
  `times`. Every `min_speed` gate uses it: rate maps and their significance
  tests, `decode_session`, `segment_by_velocity`, `heading_from_velocity`,
  `heading_direction_labels`, and the decision, VTE and goal metrics. Before,
  speed came from differencing raw positions, so tracking jitter read as
  running: an animal sitting still with 0.5 cm of jitter passed a 4 cm/s
  `min_speed` 98-100% of the time at 30-500 Hz (now under 1%), and a 20 cm/s
  run read 210 cm/s at 500 Hz. `segment_by_velocity` had averaged the speed's
  magnitude, which does not cancel jitter. Speed-filtered results change, most
  near movement onsets and stops, which the smoothing widens by about 0.1 s.
  `heading_from_velocity(bandwidth=)` (Gaussian sigma in samples, default 0)
  is replaced by `smooth_window=` (seconds, default 0.1), and
  `segment_by_velocity(smooth_window=)` is now that Gaussian's standard
  deviation (default 0.1 s) instead of a 0.2 s moving-average width. Velocity
  is now the centered difference, so a run's first sample has a heading from
  its forward difference instead of being undefined.

- A position exactly on the outline of a grid environment's bins -- the
  arena's edge, the rim of a hole or the tip of an arm -- now belongs to the
  bin it bounds, as the last bin of `np.histogram` includes its right edge.
  Before, bins were half-open on every face, so `bin_at` gave `-1` there and
  occupancy, spike counts and point regions dropped it: every reward well at
  an arm tip of the built-in W, plus, T and radial-arm mazes covered no bin,
  and an animal sitting against the wall was not counted. A face shared by two
  bins still has one owner, `time_allocation="linear"` follows the same rule,
  and in `Environment.combine` a face shared by two components keeps its
  half-open owner.

- `segment_trials` starts a trial when the animal leaves the start region, at
  the last sample inside it, instead of when it enters. Waiting at the start
  well no longer counts toward the trial, so tracking jitter across the well's
  edge after a wait is no longer recorded as an aborted (failed) trial. On a
  simulated W-track with 1 cm jitter, 4 of 16 trials came out as false
  failures before this change. A real return to the start region is still a
  failed trial when it lasts at least `min_duration`. Samples outside every
  bin (`-1`, such as lost tracking at a well) keep the last located region,
  so a dropout is neither a departure nor a return. `Trial.start_time` and
  trial durations change accordingly.

- The `neurospatial.layout.LayoutEngine` protocol lists only `build()` and
  `binning()`, the two methods an environment uses. A custom engine needs
  nothing else, and type checkers no longer ask it for `bin_centers`,
  `grid_edges`, `plot()` and the other members that the built-in engines
  offer for working with an engine directly.

- `to_linear()`, `linear_to_nd()` and `with_track_width()` on a polar
  environment now say what is actually wrong: it is not a track (for example
  "to_linear() needs a linearized track ..., but this is a Polar environment,
  which has no track"), with the same advice every other non-track
  environment gets, such as `env.bin_at(positions)` instead of `to_linear`.
  They used to answer with the Cartesian-coordinates refusal. The error is
  still a `TypeError`, but no longer a `CartesianOnlyError`, and these
  three are no longer listed among the Cartesian-only members.

- Positions or points with the wrong number of columns get the same error from
  every operation that maps them to bins (`bin_at`, `contains`, `occupancy`,
  `bin_sequence`, `bin_sequence_with_runs`, `transitions`, `interpolate`,
  `points=` queries such as `distance_to`, geodesic
  `compute_egocentric_distance`). It names the operation, the shape given and
  the shape needed, for example `Environment.occupancy got positions with
  shape (500, 3), but this environment's bins are 2-D, so positions needs
  shape (n_positions, 2).`, and says how to fix it, such as reshaping a 1-D
  array on a 1-D environment or using the original coordinates instead of
  linearized ones. Rate maps and other encoding functions that report several
  input problems together describe this one in the same words. It is still a
  `ValueError`; only the wording changed.

- `Environment.from_bins(binning)` is annotated as taking a `Binning`. An
  object from another package that an installed snapshot adapter converts
  still works at runtime, but a static type checker now flags the call; wrap
  it as `typing.cast(Binning, obj)` there.

- `nearest_bin` on an egocentric polar environment measures physical
  distance. It places the bin centers and the `(distance, angle)` rows in the
  animal's plane, `(distance * cos(angle), distance * sin(angle))`, before
  comparing them, so its distances, `max_distance` and the default
  far-point limit are in the environment's length units and angles a whole
  turn apart name one direction. It used to compare the stored columns as if
  centimeters and radians were one unit, and could return a bin on the other
  side of the animal. Results change for polar environments only.
  `bin_center_tree()` is still the tree over the stored columns.

- Every `Environment` method that returns bin indices returns `np.intp`, the
  dtype NumPy uses for indexing, as `bin_at` already did. `bin_sequence`,
  `bin_sequence_with_runs(...).bins`, `components` and `rings` returned
  `int32`, and `nearest_bin` was declared `int64`; all are now `np.intp`
  (64-bit on 64-bit systems). The values are unchanged. `neighbors` and
  `path_between` still return lists of Python ints.

- `env.smooth` takes the same field layout as `env.diffuse`: one field of
  shape `(n_bins,)` or a batch of shape `(n_bins, n_fields)`, one column per
  field. It used to refuse any 2-D array. An array with its bins on the
  second axis, such as population rates `(n_units, n_bins)`, is refused by
  both with `Fix: pass field.T` (or `fields.T`) instead of a bare shape
  error, and passing a `SpatialRateResult` or `SpatialRatesResult` raises
  `TypeError` naming the array to smooth:
  `env.smooth(result.firing_rates.T, bandwidth=...).T`.

- Common construction mistakes now say what failed, why and how to fix it,
  instead of surfacing an internal error:
  - a transposed `positions` array of shape `(n_dims, n_samples)` in
    `from_samples` or `open_field` raised `Exceeds the limit (4300 digits) for
    integer string conversion`; it now says the grid would need too many bins
    and to pass `positions.T`;
  - non-numeric positions name the conversion to apply
    (`df[['x', 'y']].to_numpy(dtype=float)`);
  - a shapely polygon passed as `arena=` asked to install an adapter package;
    it now says to pass `arena=OpenArena(polygon)`;
  - `Environment.from_bins(env.binning)` shows the two lines that build the
    faces first;
  - `env.rebin(1.5)` raised `TypeError: 'float' object is not iterable`; a
    factor that is not a whole number now raises `ValueError` suggesting
    `rebin(2)` or `rebin(bin_size=...)` with the matching size;
  - `env.apply_transform(np.eye(3))` raised `AttributeError`; a matrix now
    raises `TypeError` saying to wrap it, `AffineND(matrix)`;
  - `linear_track(endpoints=[0, 200])` raised `'int' object is not
    iterable`; it now shows the (x, y) points to pass;
  - a track graph whose nodes lack `pos` (`from_graph`, `maze(track_graph=)`)
    raised `KeyError: 'pos'`; it now names the node and how to set `pos`;
  - a `bin_size` sequence whose length differs from the number of position
    columns, or any sequence with `layout="Hexagonal"`, names the expected
    length instead of an internal argument;
  - `dimension_ranges` that is not one finite `(min, max)` pair per position
    column raises `ValueError` naming the rule it breaks (the number of
    pairs, a value that is not finite, or a minimum that is not below its
    maximum) and showing the pairs for your positions. A reversed pair such
    as `(100, 0)`, a zero-width pair such as `(50, 50)` or a non-finite pair
    used to build a grid silently;
  - `rebin` on bins that are not a rectangular grid gives a call that
    rebuilds those bins at the new size: `from_samples(..., layout="Hexagonal")`
    for hexagons, `from_graph(env.binning.linearization.graph, ...)` for a
    track, `from_layout(create_layout("TriangularMesh", ...))` for a mesh,
    `env.rebin(bin_size=...)` for a clipped grid, or `env.smooth(field,
    bandwidth=...)` for a coarser scale. A grid with unequal cells says so;
  - `rebin` factors that are not integers (including `2.0`), are 0 or larger
    than the grid, or have the wrong length; a 3-D transform passed to
    `apply_transform` on 2-D bins; three `endpoints` for `linear_track`
    (use `node_positions`); bare numbers in `maze(node_positions=...)`;
    an `edge_spacing` sequence with the wrong number of gaps; `bin_size` as
    text; a list of points passed to `from_polygon`; `grid_edges` that do not
    fit the `from_grid_mask` mask; and a list of names passed to
    `region_membership` all name the call that works. The suggested code in
    every refusal is run by the test suite on the input that was refused.

- An infinite coordinate in the positions given to `from_samples`,
  `open_field` or `environment_from_position` is treated as a missing sample,
  like NaN, which these factories already leave out. It used to raise
  `Requested binning overflows` (grids) or `OverflowError` (hexagons).

- Every lookup of a region by name raises `RegionNotFoundError` with the
  closest existing name, for example `Fix: pass region_name='reward'` for
  `env.bins_in_region("rewrd")`. This covers `env.regions[name]`,
  `bins_in_region`, `subset(region_names=...)`, the `Regions` editing methods
  (`remove`, `update_region`, `region_center`), `region_reward_field`,
  `compute_region_coverage`, `decision_region_entry_time` and
  `compute_decision_analysis`, which used to raise a bare `KeyError` or a
  `ValueError` without a suggestion. `RegionNotFoundError` is both a
  `KeyError` and a `ValueError`, so existing `except` blocks still catch it.

- `spatial_autocorrelation` raises `NotImplementedError` instead of
  `ValueError` on tracks, meshes, 3-D grids and grids with fewer than half of
  their cells active, the type used for every environment whose geometry
  cannot run an analysis. Code that caught `ValueError` around it should
  catch `NotImplementedError`; see the migration page. Rate-map
  `grid_score()` and `summary_table()` still report NaN there.

- `env.occupancy(..., time_allocation="linear")` on bins without cell shapes
  (bins passed to `Environment.from_bins` with only centers and sizes) raises
  `NotImplementedError` instead of a `ValueError` about locators, and its
  message, like the one for tracks, says why linear allocation needs each
  bin's outline and points to `time_allocation="start"`.

- On a track, `bin_at` and `nearest_bin(tie_break="closest_center")` search
  one KD-tree, so a position exactly equidistant from two or more bin centers
  goes to the same bin in both. `bin_at` used a tree of its own and could pick
  another of the equidistant bins; for such positions its answer can differ
  from earlier versions. Every other position gets the same bin as before.

- A track graph attribute that cannot be saved at all, such as a function or
  a lock, is refused when the track environment is built, with a `TypeError`
  naming the node or edge and the attribute. It used to fail later, when the
  environment was pickled or written. Attributes that pickle can store but
  JSON cannot (sets, dates, NaN) still build; `to_file`, `to_dict` and NWB
  export refuse them with a `ValueError` that now names the attribute.

- On a polar environment, wall geometry (`border_score`, view-cell rates with
  walls, `boundary_source=...`) and `time_allocation="linear"` rate maps raise
  `CartesianOnlyError` instead of `NotImplementedError`, like every other
  operation that reads polar bins as Cartesian positions. Wall geometry on a
  3-D environment still raises `NotImplementedError`. The error reference
  page lists the two error types for environments that cannot run an
  analysis.

- The linear track of `simulation.mazes.make_plus_maze` numbers its arms in
  the order they are laid out along the linear position, clockwise from
  north (north 0, east 1, south 2, west 3), as `Environment.maze(kind="plus")`
  does. East and south used to have each other's number in the
  `source_edge_id` of each bin and the `edge_id` of the track graph. Bin
  positions, linear positions and every analysis are unchanged. The
  simulated T and plus mazes are now built with `Environment.maze`.

- `env.plot()` names the axes of a 2-D environment by what the coordinates
  mean, as `env.plot_field()` does: "X Position (cm)" and "Y Position (cm)"
  on a Cartesian environment, and "Distance (cm)" and "Angle (rad)" with a
  free aspect ratio on a polar one. It used to label every environment
  "Dimension 0" and "Dimension 1" (or "X coordinate" and "Y coordinate").

- On an egocentric polar environment, `env.component_keys`, `env.bin_sources`
  and `env.get_bridge_attributes()` give the answers of any environment that
  was not combined: an empty tuple, `None` and an empty table. They used to
  raise `CartesianOnlyError`, although they read only the records that
  `Environment.combine` keeps and never the coordinates.

- `env.occupancy`, `env.bin_sequence`, `env.bin_sequence_with_runs` and
  `env.transitions(times=..., positions=...)` warn when the `max_gap` gate
  and the other interval gates exclude every interval, and when the median
  sampling interval is longer than `max_gap`, which usually means `times` are
  not in seconds (milliseconds turn every frame into a recording gap).
  `occupancy` also warns when no interval keeps any time because every sample
  is NaN or outside, with either `time_allocation`. They used to return an
  empty or mostly empty result silently. The same warning
  comes from `compute_spatial_rate(s)` and the behavior analyses that share
  the gate, which now also warn about a median interval longer than
  `max_gap` when some intervals survive.

- `env.smooth` and `env.diffuse` with `mode="average"` treat NaN bins as
  missing observations instead of zeros. They smooth the field with NaN read
  as 0 and the observed mask with the same operator, then divide, so holes
  are filled from their observed neighbors and a constant field with holes
  stays constant. A bin stays NaN when the share of its smoothing weight on
  observed bins is at most 0.1% of the largest share in its connected part of
  the environment, which includes every bin of a part with no observed bin.
  Binned rate maps and `resample_field(method="diffuse")` use the same
  masked-average code, each with its own far-field floor (a
  bandwidth-dependent one for binned maps, none for resampling), so their
  NaN bins far from observations can differ from `smooth`'s. `mode="transition"` and
  `mode="density"` refuse a field with NaN, because missing bins have no
  defensible mass under a conserving operator: fill them explicitly, or use
  `mode="average"` for an intensive field. `diffuse(backend="jax")` refuses
  a concrete field with NaN and points to `backend="numpy"`. Before, `smooth`
  refused any NaN and `diffuse` silently turned every bin NaN. Fields without
  NaN give exactly the same values as before.

- `compute_decision_analysis` represents each goal region by the region bin
  nearest the centroid of the region's bins, the same bin
  `trials_to_region_arrays` uses. It used the lowest-index bin, which depends
  on how bins are numbered and sits at the region's corner; the new choice
  depends on numbering only for ties, where the lowest index among the
  equally near bins is chosen. The goal labels
  and `distance_to_boundary` change for goal regions that cover more than one
  bin.

- `env.connectivity` is built from the environment's bins for every layout,
  so it carries the same node and edge attributes everywhere (`pos`,
  `source_grid_flat_index`, `original_grid_nd_index`; `distance`, `vector`,
  `edge_id` and, in 2-D, `angle_2d`), plus `pos_1D` and `source_edge_id` on
  tracks. Graph, node and edge attributes that a layout engine adds to its
  own graph are no longer published; keep such values in your own arrays
  indexed by bin ID, or annotate the graph returned by `env.to_networkx()`.

- `Environment.from_bins` on a binning with a triangular-mesh locator numbers
  each node's `source_grid_flat_index` and `original_grid_nd_index` by its
  triangle, as built mesh environments do and as `env.grid_shape` and
  `env.active_mask` describe; it used to give the bin ID. On a binning with a
  track linearization, `from_bins` now adds each node's `pos_1D` (linear
  position) and `source_edge_id` (track-graph edge), as track factories do.

- `env.with_metadata(...)` and `env.with_regions(...)` share their parent's
  analysis cache instead of starting with an empty one, because the bins are
  the same, so renaming an environment keeps the kernels and eigenbases
  already computed. Clearing the cache of one clears it for all of them.
  Derived environments (`subset`, `clip`, `rebin`, `apply_transform`,
  `combine`) and environments loaded from files, dicts, NWB or pickles start
  with their own empty cache. Each cached analysis is computed once even when
  several threads request it at the same time. `smooth`, `diffuse` and
  `get_mrf_basis` calls on one environment and its relabelled copies run one
  at a time, because each holds a lock on the shared cache for the whole call; use
  worker processes for parallel smoothing.

- A factory given an `arena=` that leaves out some bins (for example
  `from_grid_mask(..., arena=OpenArena(polygon))`) selects the bins before
  building the environment, instead of building it, subsetting it and
  building it again. The bins, graph and ranges are unchanged, but
  `layout_type` and `layout_parameters` now describe the factory's layout (for
  example `"MaskedGrid"` with `connect_diagonal_neighbors`) whether or not the
  arena dropped a bin; they used to switch to a subset record.

- `dimension_ranges` is the extent of the bins' cells for every layout, and
  `Environment.subset()` reports the extent of the cells it keeps, with no
  added margin, so a subset never reports a larger range than its parent.
  Hexagonal environments report their hexagons' extent, corners included,
  instead of the range the tiling was asked to cover (a tiling requested over
  `(0, 30)` with 4 cm hexagons reports `(-2, 36)`); triangular meshes report
  their boundary's bounds instead of the bounds of the triangle centroids;
  tracks report the centerline their bins cover, end to end, instead of the
  bin-center bounds (a 200 cm linear track reports `(0, 200)`, not
  `(1, 199)`). Subsets of hexagonal, triangular-mesh and clipped polygon-cell
  environments (`env.clip(...)`) used to add 5% on each side; a mesh subset
  now bounds only its kept triangles, so a subset of one corner of a mesh no
  longer reports the extent of the whole mesh, and a track subset bounds the
  centerline its kept bins cover. `apply_transform` reports the extent of the
  transformed cells rather than the box around the transformed ranges, which
  was wider after a rotation. Grids report the extent of their active cells:
  a grid subset reports the cells it keeps rather than the whole lattice it
  keeps in `grid_edges`, and a grid whose border rows or columns are all
  inactive reports its active cells. Napari draws a grid field over the full
  lattice, so its overlay and scale-bar mapping now read `grid_edges` and
  `grid_shape`, with each pixel centered on its cell (overlays used to be
  stretched by up to half a pixel). Readers of `dimension_ranges` change
  with it on hexagonal, mesh, track and grid-subset environments: plot limits
  (a hexagonal `env.plot()` is framed by its cells' extent, the same limits as
  `env.plot_field()`, with no extra margin), `env.info()`, the automatic scale of `ops.spatial_basis`, the "bandwidth
  spans the environment" warning, the uniform field placement of
  `simulate_session`, and the extent animation overlays and an uncalibrated
  video are drawn over. The same
  applies to the bins an `arena=` removes in `Environment.from_layout`,
  `from_grid_mask` and `from_pixel_mask`. For `Environment.from_bins`, the
  ranges of triangular-mesh bins bound the triangles' vertices rather than
  every stored mesh point. The migration page has a table for each layout.

- A `CartesianOnlyError` from a Cartesian-only method or property, such as
  `subset`, `rebin` or `interpolate`, names the class of the environment that
  refused the call. On a subclass of `Environment`,
  `polar_env.interpolate(field, points)` reports
  `MyEnvironment.interpolate() does not work on a polar environment.`, for the
  bound call and for `Environment.interpolate(polar_env, field, points)` alike.

- Derived environments no longer repeat the warning about unrecognized units.

- **Breaking:** Cartesian and egocentric polar factories now return one public
  `Environment` class. Use `env.coordinate_kind` for coordinate meaning and
  `Environment.from_polar_egocentric(...)` instead of the removed
  `EgocentricPolarEnvironment.create(...)`. Radius remains in length units and
  angle in radians; polar Cartesian-only calls still refuse, including unbound
  calls. Factory-inferred static types preserve those restrictions. Supported
  dictionary, file and NWB records retain their coordinate semantics.

- Points in discarded subset bins map to `-1` rather than a nearby retained bin.
  Non-uniform scaling of hexagonal or mesh environments and general affine maps
  disable finite-volume smoothing with an explanation. Tracks refuse
  non-similarity transforms; rebuild them from transformed graph nodes instead.

- Environment files and dictionaries now use `Environment-v3`; NWB environment
  records use schema `3.0`. They preserve Arena, walls, exact cells and clip
  mappings without rebuilding layouts. Version 2/`2.0` remains readable with an
  explicitly unknown Arena. Version 1/`1.x` must be recreated with a factory.
- Polygon-aware lookup excludes points outside the declared domain and in its
  holes. Linear occupancy subdivides entry, exit and re-entry intervals on
  exact polygon support, and refuses unresolved physical-wall crossings.
  Default encoding and occupancy retain their existing interval-allocation
  conventions.
- Rebinning preserves the original arena and selects coarse bins by center,
  including inferred mask holes. Physical walls remain closed; coarse cells
  that cannot represent them are refused.

- Point lookup consistently rejects incorrect coordinate widths, including
  hexagonal inputs with extra columns and empty or non-finite grid queries.

- `Environment.bin_sizes` now returns an owned, read-only array, like
  `bin_centers`.

- Rewrite all nine tutorials around spatial neuroscience questions, using
  simple technical English, explanations of analysis choices, figure
  interpretation, and instructions for using recorded data. Update the shared
  catalog and keep example-data setup separate from the main analysis.

- Consolidate the 27 feature-oriented notebooks into nine standalone task
  tutorials covering environments, rate maps, behavior, real data, simulation,
  held-out decoding, events, visualization and NWB. Combine the J16 neural and
  maze analyses, add executable specialized recipes in the user guide, and
  update catalog, links, mirrored outputs and full-collection CI.

- **Breaking:** `env.smooth` now defaults to `mode="average"`, preserving the
  units and level of a rate map. Pass `mode="density"` explicitly to retain
  the previous count-to-density default; kernel constructors are unchanged.
- **Breaking:** field detection and population coverage now default to no
  map-mean exclusion (`max_mean_rate=np.inf`). Pass `max_mean_rate=10.0` to
  retain the previous filter. Its unweighted spatial-bin mean is not a
  recording-time mean or a cell-type verdict. Coverage displays report maps
  with segmented fields rather than asserting cell identity.

- Review all 27 tutorials for coherent workflows, current APIs, valid geometry,
  observed support, independent simulation randomness and calibrated scientific
  language. Correct rate-map and direction labels, add held-out decoding,
  preserve real-data transition endpoints/gaps, and make desktop viewers and
  long video exports opt-in. Refresh worked outputs and align prerequisite links.

- Directional place fields, decode summaries, batch scores, behavior metrics
  and run bins, assembly results and trajectory-fit results now own read-only
  copies of their array fields, including after pickle/deepcopy. Directional
  mappings also prevent replacing entries. **Behavior change:** copy arrays
  before editing values. Decode-summary xarray exports remain editable copies.
- Rate and peri-event results store read-only copies of their arrays. This
  covers spatial, directional, view and object-vector results (single-unit
  and population) and both peri-event results. Editing an array a result was
  built from no longer changes it, and editing a result's arrays in place, for
  example `rates.firing_rates /= peak`, raises instead of silently changing
  what the result reports. **Breaking:** copy before modifying values:
  `normalized = np.array(rates.firing_rates) / peak`. `to_xarray()` and
  `to_dataframe()` return editable copies; editing a `to_xarray()` Dataset
  used to edit the result.
- `interpolate(mode="linear")` and `occupancy(time_allocation="linear")` work
  on environments built with `from_polygon`, `from_grid_mask` and
  `from_pixel_mask`, and on grid environments read from NWB. They previously
  required a `RegularGrid` layout. Inactive cells behave as on masked
  `from_samples` environments.
- Polar environments no longer define the twelve Cartesian methods. Accessing
  one raises `CartesianOnlyError`, both a `NotImplementedError` and an
  `AttributeError`, with the same message. `hasattr` reports them as absent and
  type checkers flag the call. Refusals inside shared methods name the call
  that was made.
- **Behavior change:** an environment's geometry is read-only once built:
  its geometry attributes cannot be reassigned, `bin_centers`, `active_mask`
  and `grid_edges` reject writes, and `connectivity` is frozen. Cached kernels and operators cannot see in-place
  edits, so such edits used to return stale results silently. Build a new
  environment (a factory, `subset`, `rebin` or `apply_transform`) instead.
  Factories copy array inputs, so the caller's own arrays stay writable and
  later edits to them do not reach the environment.
- Layout setup synchronizes restored geometry and invalidates all environment
  caches. The polar layout builds physical distances and circular seams before
  environment initialization, and records its `circular_angle` build option.
- Layout engines, including a polar layout with annular-sector cells, supply
  their own finite-volume cell faces. Dense kernels, spectral diffusion,
  smoothness bases, gradients and divergence all use that one capability, and
  the diffusion consumers share one validated operator snapshot. Numerical
  schemes are unchanged.
- **Behavior change:** `compute_diffusion_kernels` rejects directed graphs and
  multigraphs, whose reciprocal or parallel edges were summed into doubled
  conductances. Collapse them first with `nx.Graph(graph)`.

- Extend rate-result `analysis_settings` and `spatial_support` to directional,
  view and object-vector analyses, preserving exact retained intervals and
  family settings through indexing, tables and NetCDF-compatible xarray exports.
  Shared binning preparation keeps counts, occupancy and provenance aligned.
- **Behavior change:** view and smoothed object-vector encoders now use the same
  unit-aware physical bandwidth default as spatial encoding. Polar results
  inherit the supplied environment's distance units; angular smoothing retains
  its existing units and defaults.

- **Behavior change:** spatial encoding defaults to a 5 cm smoothing bandwidth
  in declared metric units (0.05 m / 50 mm), or 2.5 median graph-edge lengths
  for unspecified/custom units. Explicit bandwidths retain their coordinate
  units; bandwidths spanning the environment warn about lost spatial tuning.
- Align unit-indexed metadata by identity in spike containers and population
  results. Reject missing, duplicate or conflicting metadata identities; an
  unnamed default RangeIndex retains positional interpretation.

- **Breaking:** video and HTML animation exports default to `overwrite=False`, refusing existing outputs before rendering or dry-run estimates. HTML checks its default filename and nonempty frames directory before creating directories; ffmpeg uses `-n` unless overwrite is explicit. Environment saves share the same paired-target check and corrected-call wording.

- **Breaking:** rate summary tables lead with rate/information, place classification last, and carry estimator, physical units, direction frame and resolved classification thresholds in `DataFrame.attrs`. Singular/population columns match; constant `method` is no longer a summary column, and labels are documented as heuristic screens.

- **Breaking:** population rate summaries name `n_units` and `max_peak_firing_rate` explicitly. Shared occupancy remains seconds observed once; singular summaries add cheap family metrics and stay safe for all-NaN maps without computing grid/border scores.

- **Breaking:** NWB position, head-direction and units readers return frozen, non-iterable `NWBPosition`, `NWBHeadDirection` and `NWBUnits` holders. Position holders expose normalized declared physical units without a second scaling step or an assumed unit; eager/lazy reads retain their existing conversion and lifetime contracts.

- **Breaking:** simulation validation and summary plotting each take a required `SimulationSession` with keyword-only `unit_ids` selection by label. The raw keyword validation form and row-index selection keywords are removed; unknown labels explain the available labels and corrected call.

- **Breaking:** align `SimulationSession` attributes with analysis inputs: `spike_times`, integer `unit_ids`, and ground truth keyed by unit label. The frozen holder checks that spikes, labels and models align one-to-one; seeded trajectory, spike and duration behavior is unchanged.

- **Breaking:** require tracking positions in spatial rate computation, decoder `fit`/`score`, and `decode_session(_summary)`. Session decoding always encodes tracking and no longer accepts `encoding_models=`; estimator predictions take only spikes and array timestamps and reuse the extracted gap-aware full/streamed model decoders.

- **Breaking:** standardize required trajectory pairs as `(times, positions)` in `approach_rate`, `compute_decision_analysis`, `compute_goal_directed_metrics`, `compute_path_efficiency`, `compute_pre_decision_metrics`, `compute_vte_session`, `compute_vte_trial`, `extract_pre_decision_window`, `goal_bias`, `head_sweep_from_positions`, `instantaneous_goal_alignment`, `mean_square_displacement`, `pre_decision_heading_stats`, `pre_decision_speed_stats`, `segment_by_velocity`, `time_efficiency`, `heading_from_velocity`, `visibility_occupancy` and `generate_population_spikes`. Place `env` first in `compute_region_coverage`, `field_shape_metrics`, `rate_map_coherence`, `map_points_to_bins`, `shuffle_place_fields_circular_2d` and `calibrate_video`. Rename the spike parameters on `bin_spikes_in_time`, `population_peri_event_histogram`, `restrict_spike_trains` and `validate_simulation` to `spike_times`. Analysis entry points take explicit arrays rather than a `PositionLike` adapter.

- **Breaking:** rename the phase-precession callable to `compute_phase_precession`, preserving the sibling `encoding.phase_precession` module for normal imports.

- **Breaking:** rename place-field detection to `has_place_field`; `is_place_cell` now requires a classification criterion. Align free predicates, result methods and batch screens on read-only threshold defaults and inclusive cutoffs, make method thresholds keyword-only, rename spatial `classify(min_spatial_info=)` to `min_info`, and propagate invalid-input errors.

- **Breaking:** default `ObjectVectorCellModel` to allocentric direction tuning without headings, which changes simulated spikes, without an error, for code that relied on heading-relative tuning. Set `direction_frame="egocentric"` to retain heading-relative behavior; model ground truth records the frame and missing-heading errors explain both choices.

- Plot object-vector tuning in its recorded frame: allocentric zero points East and positive angles turn toward North; the corrected egocentric ahead/left orientation is retained. Frame-specific literature and direction conventions are explicit.

- Rename object-vector results to `ObjectVectorRateResult` and `ObjectVectorRatesResult`, and their information accessor to `spatial_information()`. Removed names have no aliases; indexed population results preserve their frame.

- `Environment.combine`, and `subset` and loading of a combined environment,
  check component overlap only for cells whose bounding boxes intersect instead
  of every pair of cells. Combining two 1 m square arenas at 2 cm bins takes
  about 2 s instead of 21 s; the overlap check for two 1 m arenas at 1 cm bins
  takes 0.9 s instead of 141 s. The same overlaps, contacts and error messages
  are reported.

### Added

- `examples/try_annotation.py` launches CPU or optional SAM 2 assisted
  annotation on a sample arena, image, or video frame. A `--check` mode runs
  sample inference without opening a viewer.

- Resumable polygon annotation projects: `AnnotationProject` and
  `AnnotationShape` save editable pixel geometry, calibration, output settings
  and the RGB reference frame in one portable file. Shapes compare by value,
  and undo history shares unchanged shapes between steps. `annotate_video` accepts
  `project_path=` and `autosave_interval=` (30 seconds by default, `None` to
  disable); `annotate_project` resumes without the original video.
  `AnnotationResult.calibration` returns the calibration the outputs use,
  including one applied in the editor, to map pixel tracking into the
  environment. Both entry
  points and `AnnotationProject.save` refuse to replace an existing file other
  than the one being resumed unless `overwrite=True`, and refuse a
  `project_path` whose folder does not exist. `annotate_video` checks
  the calibration and settings against the video frame before the editor
  opens. If the final draft save fails, the validated result is still
  returned with a warning. Draft saves
  retain unfinished geometry, including shapes copied and pasted in napari;
  **Done** validates the exported result.
- The annotation dock can calibrate a known distance from two marked endpoints,
  converting a pixel output bin size and export simplification so the grid
  keeps its size in the image (replacing a calibration keeps centimeter
  values), and propose outlines from foreground/background clicks or a box
  drawn around the area (with SAM 2 a box alone is enough; region growing
  stays within the pixels the box overlaps). The default
  `RegionGrowProvider` uses CPU color segmentation, and its preview can be
  painted or erased before acceptance; while painting, Ctrl/Cmd+Z undoes
  brush strokes. `SegmentationPrompt`,
  `SegmentationProposal`, `SegmentationProvider` and `mask_to_polygons` also work
  without a viewer, preserving disconnected areas and holes. Optional
  `SegmentAnythingProvider.from_sam2(checkpoint_path)` loads separately
  installed Meta SAM 2.1 Large, the only supported size because smaller models
  flood dark arenas, on a CUDA GPU, then Apple silicon, then the CPU. Its
  errors give the install command, the checkpoint link, and the arm64 check for
  an Intel Mac Python; model libraries and weights are not bundled or
  downloaded automatically.
  The editor computes SAM 2's image features as soon as it opens, and asks for
  candidate masks only for a single click, as Meta recommends.
- The annotation editor opens with the whole video frame in view. Its
  assistance panel shows **Accept as** (the role and name an outline will
  get, mirroring Annotation Controls), puts **Units and bin size** first with a
  live estimate of the environment's bin count, offers **Left-click adds:
  Inside / Outside** for mice and trackpads without a right button, and draws
  outside points as an orange × rather than a red dot. Warnings about a
  result, such as a region outside the environment, appear in a **Check
  Annotations** dialog before the editor closes, with **Keep Editing** or
  **Return Results**.

- `neurospatial.encoding.population_vector_correlation(firing_rates_1,
  firing_rates_2, *, spatial_support, unit_selection, bin_mapping, topology)`
  returns the population-vector correlation at each location between two
  conditions, the remapping measure of Leutgeb et al. (2005): one value per
  bin, the Pearson correlation across cells of the rates at that bin. Pass
  the two `SpatialRatesResult`: units are paired by `unit_ids`
  (`unit_selection="intersection"` or `"exact"`, as in
  `compare_spatial_rates`), generated row-position ids are refused, bins are
  paired by place (different environments need `bin_mapping=`, and
  `topology=` is checked), and only bins observed in both conditions are
  compared. It warns, like `compare_spatial_rates`, when the conditions were
  estimated with different `method`, `bandwidth` or `min_occupancy`. Plain
  `(n_units, n_bins)` arrays are also accepted; then the rows must be the same
  units in the same order, and `spatial_support` must be passed, because
  smoothed maps have finite rates in bins the animal never visited. A
  location is NaN, never 0, when a rate is NaN in either map, the bin is not
  supported, or every cell has exactly the same rate there. Summarize with
  the median over defined locations and report how many were undefined.

  ```python
  pv = population_vector_correlation(before, after)  # two SpatialRatesResult
  defined = np.isfinite(pv)
  print(np.median(pv[defined]), (~defined).sum())
  ```

- `break_before` (True at the first sample of each later recording) is
  accepted wherever `max_gap` is: rate maps (`compute_spatial_rate(s)`,
  `compute_directional_rate(s)`, `compute_view_rate(s)`,
  `compute_object_vector_rate(s)`, `compute_egocentric_rate(s)`,
  `compute_boundary_vector_rate(s)`, `compute_directional_place_fields`),
  `has_place_field`, the `is_*_cell` predicates and `*_cell_significance`
  tests, `decode_session`, `decode_session_summary`,
  `BayesianDecoder.fit`/`predict`/`predict_summary`/`score`,
  `DecodingResult.error_against`/`plot`, the behavior segmentation, visit and
  goal functions (`detect_region_crossings`, `detect_region_visits`,
  `detect_runs_between_regions`, `detect_laps`, `segment_trials`,
  `segment_by_velocity`, `running_direction_labels`,
  `heading_direction_labels`, `detect_goal_directed_runs`, `goal_bias`,
  `instantaneous_goal_alignment`, `compute_goal_directed_metrics`,
  `compute_home_range`), `Environment.occupancy`, `bin_sequence`,
  `bin_sequence_with_runs` and `transitions`,
  `neurospatial.events.add_positions` and
  `neurospatial.simulation.generate_population_spikes`. A declared break is
  treated exactly like a gap longer than `max_gap`, even when the clock does
  not pause: the interval across it adds no occupancy or spikes, speed and
  heading are not smoothed across it, shuffle nulls respect it, no trial,
  run, lap, visit, transition or decode bin spans it, and positions are not
  interpolated across it. Recordings joined on one clock no longer need to be
  converted to `epochs` by hand (touching windows merge, so that never worked
  anyway). Rate results and fitted decoders record the break times in
  `analysis_settings["break_times"]` (`None` when not given). A
  head-direction cell's held direction does not carry over a break: each
  recording starts with its own first direction of movement.

  ```python
  new_recording = np.diff(recording_ids, prepend=recording_ids[0]) != 0
  rates = compute_spatial_rates(
      env, spike_times, times, positions, break_before=new_recording
  )
  ```

- `detect_assemblies(..., unit_ids=)` stores unit labels on the result and on
  each `AssemblyPattern`, and `pattern.member_unit_ids` names the core
  members. `assembly_activation(..., unit_ids=)` and
  `reactivation_strength(..., template_unit_ids=, match_unit_ids=)` match the
  columns of new spike counts to the pattern by label, so each period may list
  its units in its own order.
  `explained_variance_reactivation(..., template_unit_ids=, match_unit_ids=,
  control_unit_ids=)` takes the column labels of the counts each period's
  `pairwise_correlations` came from, and compares the correlations of the
  same two cells in every period. A label missing on either side raises and
  is named, and labels given for only some periods raise. Without labels,
  pairing stays positional, as before.
- `Environment.bin_mapping_from(parent)` returns a `BinMapping`
  (`neurospatial.environment`) of exact bin pairs between an environment and
  the one it was derived from: identical cells (subsets, cells a clip did not
  cut, identical rebuilds) and whole fine cells inside coarser cells on the
  same lattice (`rebin`). Cut cells, and grid cells whose boundary points the
  coarser grid gives to another cell, are reported as split instead of paired,
  and the child bins they touch get NaN in transfers;
  refinements, offset or rotated lattices and different units or frames are
  refused. `sum` carries counts, occupancy and probability mass with NaN kept
  as missing, `rates` pools rates from summed counts and occupancy (rates are
  never averaged), and `category` keeps a label only where all merged bins
  share it. `mapping.pairs` is the `bin_mapping=` that
  `compare_spatial_rates` and `population_vector_correlation` take. These
  functions and `bin_mapping_from` now share one definition of the same cell:
  polygon cells (for example the cells a clip kept whole) are the same cell
  when their polygons are equal and their centers and areas agree to
  rounding. Before, clip cells whose centroids differed in the last digits
  were refused as different places; this also applies wherever two
  environments are checked for the same bins, such as decoding with rates
  estimated on another environment and reading fields from NWB.

  ```python
  part = env.subset(mask=in_center)
  mapping = part.bin_mapping_from(env)
  compare_spatial_rates(full_rates, part_rates, bin_mapping=mapping.pairs)

  coarse = env.rebin(2)
  coarse_counts = coarse.bin_mapping_from(env).sum(fine_counts)
  ```

- `neurospatial.behavior.labels_to_epochs(times, labels, *, valid, break_before,
  max_gap, epochs, missing_label)` turns one label per frame (running
  direction, trial type, task phase, door state) into half-open
  `[start, stop)` windows for each label, returned as a `LabelEpochsResult`
  mapping each label to its windows. Pass `conditions[label]` as `epochs=` to
  a rate map or decoder together with the original arrays. The time between
  two frames takes the label of the frame at its start and is kept only when
  both frames are `valid`, no more than `max_gap` apart, inside one `epochs`
  window and not across a `break_before`; a dropout or gap ends an epoch, so
  the same label afterwards starts a new one. `None`, `NaN` and
  `missing_label` mark unlabeled frames. `durations` gives the time per label
  and `epochs_table()` one row per epoch; `input_epochs` records the
  `epochs=` windows that were applied.
- `neurospatial.encoding.compare_spatial_rates(rates_a, rates_b, *, method,
  unit_selection, bin_mapping, bins, topology, min_common_bins)` correlates
  each unit's rate map between two conditions and returns a
  `RateComparisonResult`. Units are paired by `unit_ids`, never by row order;
  population maps computed without `unit_ids=` are refused. Each unit is scored only over
  its own common support: bins occupied for at least each map's
  `min_occupancy` in both conditions where both rates are finite, so a
  smoothed rate in an unvisited bin never counts. A unit with fewer than
  `min_common_bins` (default 3) such bins, or a map that is flat over them,
  gets `NaN` and a `status` saying why, never `0.0`. Maps estimated on
  different environments raise `IncompatibleEnvironmentError`; equal bin
  counts are not enough. A `bin_mapping` must pair bins one to one at the
  same places, since rates cannot be averaged onto coarser bins, and a change
  in connectivity or walls on the same bins (a door or barrier) needs
  `topology="may_differ"`, which the result records. Different estimator
  settings between the maps raise a warning. The result gives `correlation`,
  `n_common_bins`, `status`, `rate_difference` (B - A, Hz, NaN outside common
  support), `summary_table()`, `to_dataframe()`, `to_xarray()`, `summary()`
  and `plot()`; it gives no p-values or remapping verdicts.
  `RateComparisonResult.plot()` draws the difference map of a single-unit
  comparison and a correlation scatter of several units; `plot(unit_id=...)`
  maps one unit, including a unit labeled `None`. The new
  [outbound and inbound runs](https://edeno.github.io/neurospatial/user-guide/workflows/#place-fields-on-outbound-and-inbound-runs)
  workflow goes from direction labels to per-direction maps, a cell-by-cell
  comparison and decoding on held-out laps.
- `neurospatial.events.align_continuous_to_events(times, signals,
  event_times, window, *, dt, ...)` samples per-frame signals such as speed,
  heading or the occupied zone at fixed times around each event and returns a
  `ContinuousEventResult`. A value is taken only where the signal was
  observed: never across a gap longer than `max_gap`, a frame marked in
  `break_before`, an `epochs` edge or an invalid sample, and never beyond the
  recording. Each feature is declared `"linear"`, `"circular"` (radians,
  averaged as unit vectors with a resultant length, so headings near ±π
  average to West rather than East) or `"categorical"` (integer codes with
  labels, counted per category; integer codes beyond ±2**53, which float64
  cannot hold exactly, are refused). `window_coverage="complete"` (the default)
  keeps only events whose whole window was observed for every feature;
  `"partial"` keeps partly observed events and reports the number of events
  behind every mean. Every input event gets a status, `"retained"` or the
  reason it was excluded (`"outside_recording"`, `"outside_epochs"`,
  `"incomplete_support"`, `"no_support"`), and an `overlapping` flag.
  `retain_aligned=False` keeps only the summaries, computed in bounded
  memory. The result exports `events_table()`, `aligned_table()`,
  `time_course_table()` and `category_counts_table()`, plus `summary()` and
  `plot()`; it gives no confidence intervals or significance tests. The new
  [Behavior Around Events](https://edeno.github.io/neurospatial/user-guide/behavior-around-events/)
  guide asks what speed, heading and distance to a wall do around reward.
- `neurospatial.ops.sample_spatial_features(env, fields, positions)` reads
  bin-valued maps (floor texture, zones, heights; `fields` is
  `(n_features, n_bins)`) at the animal's positions, and
  `sample_egocentric_features(env, fields, positions, headings, ego_points)`
  reads them at points fixed in the animal's frame (x ahead, y left). Both
  return a `SpatialFeatureResult` with `values`, per-sample `support` and the
  containing `bins`. Lookup is by containment only: a position outside the
  environment, a NaN position or heading, or a NaN map value gives NaN with
  `support` False, and nothing is smoothed or interpolated. Environments
  whose layout cannot tell whether a position is inside a bin (a track built
  without `track_width`, a linearized 1-D track) raise `NotImplementedError`
  instead of assigning the nearest bin.
- `heading_from_velocity` takes `break_before`, like `compute_speed`: for
  recordings joined on one clock, mark the first frame of each later
  recording, and no velocity or smoothing spans the join, so a
  jump in position between recordings is not read as running. Touching
  `epochs` rows merge into one window and do not separate recordings.
- `compute_cumulative_distance(times, positions, *, max_gap, epochs,
  break_before)` returns a `CumulativeDistanceResult`: the distance at every
  frame since the start of its run of continuous observation
  (`run_distance`) and since the first frame (`cumulative_distance`, which
  adds across runs but never across a break), each run's length and time
  bounds, and `total_distance`, which is `NaN` when nothing was observed.
  Lost frames (`NaN` rows), time gaps longer than `max_gap`, intervals
  outside `epochs` and frames marked in `break_before` (for example the first
  frame of each joined recording) end a run.
- `resample_by_distance(times, positions, *, spacing, include_endpoint,
  max_gap, epochs, break_before)` places samples every `spacing` along each
  run, so routes from sessions with different running speeds and frame rates
  can be compared sample by sample. The `ResampledPathResult` keeps each
  sample's time on the original clock and the two original frames around it
  (`source_left`, `source_right`, `weights`); `interpolate_signal(values)`
  carries a continuous per-frame signal such as speed onto the samples,
  `samples_table()` gives one row per sample, and `break_before` marks run
  starts for passing the resampled path on with `max_gap=None`. The trajectory
  guide compares two sessions filmed at 30 and 120 Hz.
- `compute_planar_turn_angles`, `compute_planar_curvature` and
  `compute_movement_angular_velocity`, each `(times, positions, *, max_gap,
  epochs, break_before)`, return one value per frame in the x-y plane,
  positive for left (counterclockwise) turns and `NaN` next to a lost frame,
  time gap or break and where the animal did not move. The turn angle is in
  radians per frame; the curvature is in inverse position units (1/r on a
  circle of radius r) and does not depend on frame rate for a path of
  constant curvature; the angular velocity of the movement direction is in
  rad/s and is not head angular velocity.

- `backend="fastplotlib"` for `env.plot`, `env.plot_field` and
  `env.animate_fields` draws on the GPU (`pip install
  "neurospatial[fastplotlib]"`, Python 3.11 or newer). Each bin is drawn as
  its own cell (grid, hexagon, triangle or clipped polygon) or, for tracks
  and 3-D environments, a point the size of a bin; 3-D fields fade low values
  so the high ones show through the volume. Missing bins keep their own color
  rather than the colormap's top color. Inside Jupyter the figure renders on
  the machine running the kernel and streams to the browser, so it works on a
  remote GPU server through an SSH tunnel. Animations draw position, pose,
  head direction, events, regions, walls and landmarks and update a frame in
  about 5 ms. `animate_fields` returns a `FastplotlibAnimation`, a
  fastplotlib `NDWidget` with a time slider in seconds and play, step and
  loop controls; hovering over a bin shows its position and value.
  Time-series overlays are drawn beside the field on the same clock, every
  sample in their window at their own sampling rate, with event times marked.
  Video overlays are placed in the environment through their calibration
  (rotation and mirroring included), above or below the field, with walls,
  landmarks and the moving overlays on top. Object vectors are drawn as lines
  from the animal to each object, fading with the firing rate. On a track
  (`linear_track`, `from_graph` or a 1-D environment) the fields are also
  drawn as position along the track against time, over `window_seconds`
  around the current time, with position overlays as lines: the usual view of
  a decoded posterior; on a maze, lines mark where segments meet and each
  is named by its nodes. `SpikeRasterOverlay` draws many units' spikes as a
  raster beside the field on the same clock, rows in a chosen order (by
  place-field peak, say); hovering a row names its unit, and with `rates=`,
  clicking a unit's row or pressing Up and Down shows its rate map and
  stripes its row. Other backends skip it with a warning. Position,
  pose, head-direction, object-vector and video overlays with their own
  `times` move at their own sampling rate, so slow fields (a rate map per
  lap) do not freeze the animal or the camera between frames.
  `EpochOverlay` marks intervals such as ripples on every time panel and
  names the current one in a line above the panels, with the time.
  Keyboard: Space plays, the arrows step
  one frame, N and Shift+N jump between epochs and events, and `[` and `]`
  halve or double the shared time window: every panel drawn against time
  shows the animation's `window_seconds`, so they line up. Several fields can be shown side by side
  on one color scale (`layout=`, `layer_names=`), as with napari. The panels
  drawn against time share one time axis, at the bottom; a 1-D environment
  is drawn as position against time without a field panel; the colorbar
  marks clipped ends and the missing-value color (`colorbar_label=` names
  it). Opacities (`alpha`, `region_alpha`, trails, events, epochs) look as
  in Matplotlib and napari, though pygfx blends in linear light; walls,
  the track cursor and segment joints carry an edge that keeps them
  visible on any colormap color, labels are outlined, and regions are
  drawn sky blue, apart from orange landmarks in color-blind vision. A video
  drawn below the field (`z_order="below"`) shows through where the field's
  values are low, so a 2-D decoded posterior sits over the camera's view,
  and `track=` (a linearized track of the same maze) also draws a 2-D
  posterior against position along the maze and time. The
  decoding recipe draws true position magenta and decoded position green,
  only where the posterior is not nearly flat.
  Frame times
  with long gaps or very uneven spacing are warned about, since playback
  moves by a fixed time.
  `plot` and `plot_field` keep Matplotlib as the default and return an
  `Axes` for it; with `backend="fastplotlib"` they return the fastplotlib
  figure, and Matplotlib-only options raise a `TypeError`.

- `annotate_video` draws walls and landmarks as well as the boundary, holes
  and regions. Press M to reach wall mode, which switches to the path tool
  (magenta), and landmark mode (orange), where the shape sets the kind: an
  ellipse marks a point at its center (a reward port or a cue), a path a line
  (a monitor), a polygon or rectangle an area (an object). The returned
  environment holds the named walls, clipped to the boundary, and the
  landmarks; `result.walls` and `result.landmarks` hold them too.

- Landmarks: named cues, monitors, objects and reward ports, stored with the
  environment. `env.with_landmarks(Landmarks([Landmark("monitor", "line",
  [(10, 100), (90, 100)]), ...]))` attaches them; each is a point, a line or a
  polygon in the environment's coordinates, may lie outside the arena, and
  keeps its name across sessions. `env.landmarks.nearest_points(positions)`
  gives each landmark's nearest point at every sample and
  `env.landmarks.near(gaze, "monitor", tolerance=2)` tells whether projected
  gaze lands on it. `subset`, `clip` and `rebin` keep them, `apply_transform`
  moves them, `combine` prefixes their names, and `to_dict`, `to_file` and
  NWB save them. The object-vector and egocentric encoding functions accept
  landmark names as `object_positions` (and per-sample positions,
  `(n_time, n_objects, 2)`): a monitor is measured from its nearest edge
  rather than its center, and results record the names in
  `analysis_settings["objects"]`.

- `Environment.combine` joins components whose bins measure different things,
  such as a corridor built with `linear_track` and the arena it leads into.
  Each bin keeps its own measure; occupancy, rate maps, smoothing within each
  component, decoding and storage work on the combined environment, and a
  transform scales each bin by its own dimension. Bridges between bins of
  different measure are navigation-only: a `bridge_conductances` entry for one,
  or a positive face between such bins passed to `from_bins`, is refused,
  because diffusion between a density per length and one per area would
  depend on the units.

- `Environment.from_bins(env.binning, arena=env.arena)` rebuilds an
  equivalent environment directly: `from_bins` builds the lazy face recipe
  that `env.binning` carries and checks it against the bins, instead of
  refusing it.

- `Environment.get_blocked_edges()` lists the neighbor pairs that walls close,
  with each pair's navigation distance and the name of the wall that closes
  it, to check that a wall separates the bins you meant.

- Walls have names. `OpenArena(outline, walls={"divider": line})` names each
  wall; walls given as a sequence are named `"wall_0"`, `"wall_1"`, ... (or
  pass `wall_names=`). `arena.wall_names` lists them, snapped walls keep their
  wall's name, files store them (saved arenas now require them), and the errors and warnings about a wall
  through a bin or a snapped wall name it.

- `compute_boundary_vector_rate` and `compute_boundary_vector_rates` estimate
  firing by distance and direction to the walls, for boundary-vector cells
  (`direction_frame="allocentric"`) and egocentric boundary cells
  (`direction_frame="egocentric"` with `headings`). One ray per direction bin
  finds the nearest wall from each sample, following Hinman et al. (2019);
  each interval and spike counts toward the bin of every ray. Walls are the
  arena's declared walls by default, so unvisited space is not a wall. The
  results, `BoundaryVectorRateResult` and `BoundaryVectorRatesResult`, have
  `preferred_distance(s)`, `preferred_direction(s)`, `spatial_information`,
  `plot` and the shared `summary_table`, `to_dataframe` and `to_xarray`
  exports. They share their polar-map code with the object-vector results.

- `ops.compute_boundary_distances(env, positions[, headings], direction_frame=...)`
  casts rays in evenly spaced directions from each sample and returns the
  distance to the first wall along each, in the allocentric frame for
  boundary-vector cells or the egocentric frame for egocentric boundary
  cells. `ops.nearest_boundary(env, positions)` returns the distance and
  allocentric direction to the closest wall point. Both measure to the
  arena's declared walls by default (`boundary_source="physical"`), so an
  unvisited corner is not a wall, and mark a missing sample NaN.
  `ops.boundary_directions(n)` gives the ray directions.

- `env.coordinate_system` says what it is: `kind` is `"cartesian"` or
  `"polar"`, `circular` says whether the angle axis wraps around (always
  `False` for Cartesian coordinates), and `periodic_axes` lists the axes whose
  two ends are neighbors (`(1,)` for a full-circle polar environment, otherwise
  empty). A custom analysis can ask the descriptor directly instead of
  checking its class. A polar environment's wrap is recorded once, by its
  `EgocentricSurround` arena (`env.arena.circular`), and the descriptor is
  derived from it, so the two can never disagree.

- `Environment.with_track_width(width)` gives a track its measured full width
  and keeps its bins, linear coordinates, name, units, frame and regions. Use
  it on a track built without `track_width`, such as one saved by an earlier
  version, which refuses to look up 2-D positions: after
  `Environment.from_file(path).with_track_width(10.0)`, positions more than
  5 cm from the centerline get bin `-1` and rate maps, occupancy and decoding
  work again. It adds `"with_track_width"` to `env.derivations` and refuses an
  environment that is not a track.

- The cell-shape records in `neurospatial.binning` (`HexagonShapes`,
  `TriangleShapes`, `PolygonCells`) have `extent()`, the `(low, high)` bounds
  of their cells per axis, and `subset(keep)`, the cells selected by a boolean
  mask of one entry per bin, in their original order. These are the same
  rules `env.dimension_ranges` and `env.subset()` use, so explicit bins built
  for `Environment.from_bins()` can be bounded and subset the same way.

- `neurospatial.ops.KernelMode` names the values `mode=` accepts in
  `Environment.compute_kernel`, `smooth` and `diffuse`
  (`"transition"`, `"density"`, `"average"`), for type annotations in your
  own analysis code.

- `neurospatial.layout.ScaleBarConfig` is the scale-bar settings class that
  `Environment.plot(scale_bar=...)` accepts. It is the same class as
  `neurospatial.animation.ScaleBarConfig`, now importable without the
  animation package.

- `neurospatial.encoding.autocorrelation_pixel_size(env)` gives the side, in
  the environment's units, of the square pixels of `spatial_autocorrelation`.
  Pass it as `bin_size` to `grid_scale` and `grid_properties`.

- `Environment.bin_center_tree()` returns the KD-tree over `bin_centers`
  that `nearest_bin` searches, built once and kept in the analysis cache.
  Use it for the `k` nearest bins with their distances.
  `map_probabilities`, `select_basis_centers(method="kmeans")`,
  `heat_kernel_wavelet_basis` and the simulated place cells now search this
  tree instead of building their own, with identical results; repeated
  `map_probabilities` calls onto a 160,000-bin grid take 28 ms instead of
  38 ms.

- `neurospatial.environment.BinSequenceWithRuns`, the result type of
  `Environment.bin_sequence_with_runs()`, is importable from a public path for
  type annotations and `isinstance` checks.

- `Environment.from_layout` accepts your own layout engine after its
  `build(...)`, with no registration. The engine can be a plain class with
  only `build(...)` and `binning()`. Subclasses of built-in engines, which
  used to be refused, now build environments normally.

- `Binning` has a `dimension_ranges` field: the `(low, high)` extent of each
  axis the bins' cells cover. `env.binning.dimension_ranges` equals
  `env.dimension_ranges`, so `Environment.from_bins(env.binning)` keeps the
  ranges. An environment computes the ranges from the cells (grid, outline,
  cell shapes or a track's centerline); only bins without cells, such as
  point bins, use the value set on the `Binning`.

- `subset()` and `rebin()` accept `name=` like `clip()` and
  `apply_transform()`.

- `from_polygon`, `from_grid_mask`, `from_pixel_mask`, `from_graph`,
  `linear_track` and `maze` accept `regions=`, so every Cartesian factory
  takes the same `name=`, `units=`, `frame=` and `regions=` keywords.
  `open_field` accepts `regions=` and `arena=`, and `from_samples` and
  `open_field` accept `dimension_ranges=` as a named option.

- Every arena type has `domain_bounds()`, the lower and upper corners of a box
  that encloses its known Cartesian domain (`None` for an unknown domain, a
  track without a width or a polar surround). `Environment.rebin(bin_size=...)`
  uses it to lay out the new grid.

- `neurospatial.ops.geodesic_distance_between_points` accepts `weight=`, the
  edge attribute that measures length (`"distance"` by default; `None` counts
  edges). `Environment.distance_between` now calls it, so the two always
  agree.

- Expose detached, read-only `env.binning` snapshots and public coordinate,
  diffusion-geometry, diffusion-accuracy, MRF-basis and Gaussian-kernel
  operations. Environment owns analysis caches; numerical consumers use public
  operations or explicit geometry. Existing public geometry imports remain
  stable while owned data and codecs move into an independent `geometry/`
  package with enforced dependency rules.

- Preserve linear interpolation and movement time fractions after rotating,
  reflecting or shearing Cartesian 2-D/3-D grids. Planar grids use exact QuadMesh
  plots/animation updates. Planar linear spike counts and dwell share bounded
  source-plane ownership, including paths along inactive-cell boundaries.
  Napari raster helpers explicitly refuse framed grids.

- Certify new affine numerical transforms from stored physical normals and flux
  distances. Unequal scaling along retained orthogonal grid axes can preserve
  diffusion, smoothing, gradients and divergence; skew faces refuse with a
  geometric reason. Existing approximate-mesh similarity behavior is preserved.

- Retain 2-D/3-D source grid frames through affine transforms and whole-bin
  subsets, without exposing source axes as world-aligned grid edges. Reflected
  and deformed hexagons retain exact polygon cells. New binning codec version 3
  stores the frame and reads earlier versions 1 and 2; partial clipping uses
  exact polygon cells rather than a tensor grid.

- Add optional owned `FaceNormals` data to `Binning`, in authoritative neighbor
  pair order. Native Cartesian grids and planar hexagon/triangle cells capture
  physical directions; subsets, clipping, physical walls and affine transforms
  preserve their alignment. Normals survive copying and JSON/NWB storage, but
  enable new numerical transforms only with the source/target face certificate.
  Codec version 2 introduced normals; current version 3 also stores grid frames
  and reads legacy versions 1 and 2. Older readers reject the new nested version.

- Ray casting and cue line of sight now intersect declared physical walls,
  including holes and internal barriers. Analysis crops no longer occlude
  physical rays. **Breaking:** use `boundary_source="analysis"` explicitly for
  analysis-cell boundaries when physical walls are unknown. No wall hit within
  the search distance returns NaN. View encoding, shuffle tests and simulation
  forward and record the choice; wall hits use observer-side cell ownership.
  Stored frames retain bounded boundary-contact behavior after transforms.
  Viewshed bin coverage remains sampled; unsupported wall/owner geometry refuses.

- Border scores now use declared physical footprint rings and internal walls
  by default, with wall-length coverage and distances to actual walls.
  **Breaking:** explicitly choose `boundary_source="analysis"` for the legacy
  boundary-bin approximation when only analysis geometry is available. Result,
  population and classification methods propagate the choice. Summary tables
  explain unavailable wall metrics without dropping other metrics. Physical
  coverage requires exact planar cells and polygonal wall geometry.

- Add `Environment.rebin(bin_size=...)` for rectangular grids, rebuilding over
  the retained arena with an owned `GridBinningSpec` separate from provenance.
  Grid axes and anchor survive crops, clipping, affine transforms and JSON/NWB
  storage; new sizes are physical lengths along those axes. Other families and
  records without a specification refuse this mode. Integer-factor coarsening
  keeps its truncation warning and now also accepts masked and polygon grids
  with uniform rectangular cells. Fields and fitted models are not transferred.

- Add `Environment.combine` for owned disjoint components, with stable keyed
  bin sources, qualified regions and deterministic mutual-nearest-neighbor
  bridges that respect known physical walls. Path-only bridges do not diffuse;
  explicit geometric conductance couples certified child blocks. Exact lookup,
  component geometry and bridge data survive copy, derivation and JSON/NWB
  storage without live provider objects or bridge re-inference.
  **Breaking:** remove `CompositeEnvironment`; use
  `Environment.combine({"key": env, ...})` and the ordinary environment APIs.
  Overlapping or uncertifiable support and incompatible declarations raise.

- Add `Environment.with_metadata(...)` and `with_regions(...)` for immutable
  environment values. Metadata replacements share geometry and start fresh
  analysis caches. **Breaking:** assign units/frame/name at construction or use
  a replacement; edit a standalone `Regions` builder, then publish it with
  `with_regions`. Environment snapshots own caller data and protect geometry,
  provenance, regions and cached numerical exports through copy and persistence.
- Add `Environment.from_bins(...)` with public `neurospatial.binning` records,
  explicit lookup and explicit face availability. `env.edge_pairs` preserves
  supplied neighbor order and defines gradient/flux order. `to_networkx()`
  returns an independent editable graph. Declared navigation path lengths are
  preserved by rigid transforms and scaled by uniform scaling; other affine
  maps require known paths or rebuilt distances.
- Add installed `SnapshotAdapter` objects in the versioned
  `neurospatial.snapshot_adapters.v1` entry-point group, plus
  `neurospatial.testing.assert_environment_contract`. Custom providers must
  convert into supported built-in data snapshots. Original custom saved records
  require their adapter package; canonical resaves use built-in codecs.
- Preserve hexagonal grid shape and active mask across explicit-bin construction
  and persistence, keeping grid-based spatial autocorrelation available.

- Add continuous Arena domains alongside spatial bins. Tracked positions,
  grid masks and image masks remain direct inputs and infer computational
  support without asserting physical walls. Optional polygons, explicit
  internal walls and measured track widths describe known physical geometry.
- Add `Environment.clip(polygon)` for exact planar cell intersections,
  including holes and split bins, with a read-only immediate-parent
  `clip_mapping`. Plotting and containment work without numerical certification;
  smoothing and spatial operators require certified finite-volume geometry.
  Clipping does not transfer fields or fitted models automatically.
- Add explicit `time_allocation="linear"` to single-unit and population spatial
  rate estimation. Spike counts and dwell time share exact retained entry,
  exit and re-entry intervals; the default remains start allocation.

- Plot actual positions directly on decoded posteriors with
  `DecodingResult.plot(true_times=..., true_positions=..., max_gap=...)`.
  Ground-truth alignment is shared with `error_against`, preserving tracking
  gaps and missing observations without manual coordinate conversions.
- Add `plot_peri_event_response` for a matching raster and PSTH. Both panels
  reuse the result's original event cohort and complete half-open bins,
  including exact boundary handling on the absolute recording clock.
- Add `detect_region_visits` and `region_transitions`, with immutable visit and
  transition records preserving region identity, original sample indices and
  continuous observation runs. Partial visits retain observed-boundary flags;
  entry-to-entry transitions include source dwell time and never cross missing
  tracking, recording gaps or excluded epochs.

- Peri-event results expose read-only `event_indices` identifying retained
  events in the original input. Indexing a population preserves this cohort,
  so rasters, PSTHs and event tables can share exposure filtering without
  duplicating it. Hand-built results use `None` for unavailable provenance.

- Check the complete notebook collection in CI, including paired source and
  documentation parity, local links and an acyclic prerequisite graph. Generate
  one shared catalog from notebook metadata for the repository and docs site.

- Download and cache the real J16 bandit recording from
  Zenodo (10.5281/zenodo.23020757), verifying its
  pinned SHA-256 before loading numeric NPZ arrays without pickle. The real-data
  tutorial fetches this archive explicitly and reuses it offline; data
  instructions include the source, license and citation.

- Select units by label with `sel(unit_id=...)` on `SpikeTrains` and every
  population result (spatial, directional, view, object-vector and peri-event).
  `[]` selects by position on all of them, so `spikes[i]` and `rates[i]` are
  the same neuron. A label passed to `[]`, or a position out of range, raises
  an error that names the `sel` call to use. **Breaking:** `SpikeTrains[...]`
  used to look up a label; replace `st[unit_id]` with `st.sel(unit_id=unit_id)`.
- Build a fitted decoder from hand-built rate maps, such as a simulation's
  ground truth, with `BayesianDecoder.from_models(env, encoding_models,
  unit_ids=..., spatial_support=..., dt=...)`. Without `unit_ids`, spike trains
  pair with models by position. **Breaking:** the `BayesianDecoder` constructor
  now takes configuration only. `encoding_models`, `unit_ids`,
  `spatial_support`, `spike_window` and `analysis_settings` are read-only
  attributes, set by `fit`, `from_rates` or `from_models`; replace
  `BayesianDecoder(env, encoding_models=m, unit_ids=ids)` with
  `BayesianDecoder.from_models(env, m, unit_ids=ids)`.
  `dataclasses.replace(decoder, dt=...)` keeps the fitted models.
  Changing fitted encoding settings (`method`, `bandwidth`, `min_occupancy`,
  `penalty`, `rank`) with `replace` now raises; construct and fit a new decoder.
  Prediction defaults remain replaceable. `from_rates` uses the rate result's
  method, bandwidth and recorded encoding settings.
- Add `Environment.get_divergence_operator()`, the cached finite-volume
  divergence operator that `divergence(env, edge_field)` applies, alongside
  `get_differential_operator()`.
- Preserve spatial `analysis_settings` through population indexing, tables,
  xarray/NetCDF and NWB schema 2.4, including selected/observed windows, gap,
  speed and occupancy gates. Expose `spatial_support` on rate results and fitted
  decoders. Legacy results identify unavailable settings as `None`.
- Add runnable condition-comparison and held-out decoding workflows and a
  scientific-task index linking recording import through analysis and export.

- Add scientific invariants across layout transforms, coordinate-unit conversions, single/population estimation, labelled unit permutations and disk NWB round trips, covering grid, masked, hexagonal and graph layouts.

- Give singular rate results the same metric tables and labeled xarray Dataset export as population results, including GAM slices, unit identity, frame and recording-window metadata. Shared table builders/classifiers retain the established statistics and thresholds without wrapping singular GAM results in artificial populations.

- Preserve NWB units' per-unit `obs_intervals` and their shared acquisition `spike_window`, including subset selection and lazy-spike reads. Population analyses can use this intersection explicitly; absent coverage stays None and disjoint coverage stays an empty window.

- Build fitted spatial decoders from `SpatialRatesResult` with `BayesianDecoder.from_rates`, carrying the environment, precision, unit identity, training support and analysis settings. Generated labels remain positional; caller-supplied labels align by identity, including direct constructors, indexing and dataclass replacement. Prediction excludes bins without supported training observations.

- Accept `BayesianDecoder.fit(unit_ids=)` and preserve caller-supplied unit identity for prediction alignment. Labels supplied alongside a spike group must match its labels and order; the shared resolver rejects duplicates.

- Snapshot all public namespace names and function signatures in one sorted, reviewable file, with a unified diff and explicit regeneration command for intentional API changes.

- Give lazy root exports concrete static types for IDEs and type checkers, and verify each headline class/function with a CI typing contract without eager runtime imports.

- Expose spatial rate computation/results, position decoding/results and peri-event histogram/results lazily at the root, alongside core spatial types and domain namespaces.

- Add opt-in `criterion="shuffle"` to all five raw-array cell predicates, with explicit stream labels and p-value levels. Mode-specific keywords raise together when they would be ignored; result methods and batch classifiers remain threshold screens without retained inputs.

- Add five raw-array circular-shift significance functions for place, head-direction, spatial-view and both object-vector frames. Shared valid-window masks, copied inputs and label-keyed random streams preserve recording coverage and seeded single/population agreement.

- Add seeded circular spike-time shifts over joined valid recording windows. Shifts preserve retained spike counts and compressed-clock circular spacings without placing spikes in gaps.

- Add `is_egocentric_object_vector_cell` for heading-relative tuning. **Breaking:** `is_object_vector_cell` now measures allocentric direction and no longer accepts `headings`; call `is_egocentric_object_vector_cell` for the previous heading-relative verdict; each frame predicate forwards its encoder options and retains the existing information threshold and error behavior.

- Add `compute_object_vector_rate(s)` for allocentric animal-to-object direction alongside the egocentric encoders. Both use the shared polar binning, smoothing and recording-window rules, and record a required `direction_frame` on singular and population results.

### Performance

- Dense diffusion kernels (`env.compute_kernel`, `compute_diffusion_kernels`
  and the `"gaussian_kde"` method) use the dense matrix exponential, since
  the heat kernel has no zero entries: a 2,601-bin kernel takes 1.0 s instead
  of 29 s. Values agree to within 1e-15.
- Graph distances run one multi-source shortest-path search and build the
  bin adjacency in one pass over the edges. `distance_field` from 1,000
  sources on a 10,404-bin grid takes 14 ms instead of 0.9 s; geodesic
  `compute_egocentric_distance` to moving targets (20,000 samples) takes
  1.5 s instead of 55 s; geodesic `neighbors_within` for 463 centers takes
  25 ms instead of 0.2 s and returns each neighborhood sorted. Distances are
  bit-identical, and geodesic `decoding_error` shares the same search.
- `graph_convolve(normalize=True)` normalizes with two matrix-vector
  products instead of copying the kernel matrix twice: on 4,615 bins, peak
  memory drops from 341 MB to 0.2 MB and time from 19 ms to 2.4 ms.
- Linear time allocation (`time_allocation="linear"`) locates every
  trajectory piece in one call instead of one call per sample: 20,000
  samples on a 2-D grid, hexagonal or polygon environment take about half
  the time, with bit-identical occupancy.
- Every bin-graph operation (geodesic basis functions, `neighbor_reduce` and
  random-walk transitions included) reads the graph through one adjacency
  builder, so all of them refuse a graph whose nodes are not the bins
  `0 .. n_bins - 1` or whose edges lack the distance attribute, instead of
  silently counting edges. They also refuse a directed graph or a
  multigraph: `distance_field` ignored edge direction while
  `neighbors_within` followed it, and parallel edges summed their lengths.
- Position lookup in a polygon arena (`from_polygon`) or a masked triangular
  mesh tests points against a prepared polygon: containment of a million
  points in a 257-vertex arena takes 0.045 s instead of 0.30 s, with
  identical results. Clipping to a polygon no longer rescans every piece for
  each source cell, and `linear_to_nd` gathers segment ends by index instead
  of one Python lookup per position.
- Reading an environment's cell polygons, which clipping, re-binning, border
  scores, decoded-probability remapping and arena fitting all do, builds and
  validates the cells in vectorized calls, and skips the overlap test for
  neighbors whose bounding boxes meet only along an edge or corner. A
  90,000-bin grid's cells take 0.13 s instead of 3.2 s and 72,000 hexagons'
  0.83 s instead of 2.9 s; `border_score` on a 40,000-bin arena takes 0.67 s
  instead of 2.1 s. The polygons are bit-identical and the validation
  errors unchanged.
- One description of each bin's cell (`geometry.cell_polygons`) now serves
  the analyses, the Matplotlib hexagon drawing (which built its own
  hexagons from center, radius and orientation) and the fastplotlib backend,
  so the cells drawn are the cells analyzed.

- `env.plot()` draws the connections between bins as one collection rather
  than a line each, and marks grid cell edges with unlabeled minor ticks. A
  10,201-bin grid draws in 0.15 s instead of 4.0 s, and a 114,352-bin grid in
  1.1 s instead of 31 s.

- `summary_table()` and `label_cell_types()` prepare the physical wall
  geometry once per environment instead of once per cell. For a 2,500-bin
  arena, 100 cells take 0.35 s instead of 14.6 s and 1,000 cells 1.1 s instead
  of about 150 s, with identical border scores. `border_score` reuses the same
  cached geometry across calls on one environment.

- Shuffle tests and other repeated `diffusion_kde` maps no longer repeat the
  environment's eigendecomposition on every call when the bandwidth is small
  for the arena. `env.diffuse` now solves that full basis once and keeps it
  for later calls at any bandwidth, with identical results. On a 2,500-bin
  open field at `bandwidth=5`, each extra shuffle in `place_cell_significance`
  for 10 cells takes about 35 ms instead of 2 s. The basis takes
  `8 * n_bins**2` bytes (50 MB for 2,500 bins) until `env.clear_cache()`.
  `method="glm"` fits that need the full smoothness basis (a `rank` of half
  the bins or more) likewise solve it once per environment.

- `rate_map_centroid(method="geodesic")` computes the field bins' graph
  distances in one pass instead of one shortest-path search per pair of
  bins: a 200-bin field takes about 2 ms instead of 3 s, with identical
  results.

- `from neurospatial import Environment` no longer imports matplotlib or
  `pandas`; they load when you first plot or ask for a table. The import
  takes about 0.19 s instead of 0.42 s, which helps scripts and worker
  processes that only bin positions.

- Renaming an environment no longer discards its cached analyses: on a
  3,586-bin open field, the first `compute_spatial_rate` call after
  `with_metadata(name=...)` takes 0.51 s instead of 0.88 s.

- Reading graph attributes of `env.connectivity` is about 5 times faster, and
  Dijkstra shortest paths on `env.connectivity` about 2 times faster, because
  attributes are frozen once instead of copied on every read.

- A 200 × 200 grid mask cropped by an `arena=` builds about 2.7 times faster,
  because the bins are selected before the environment is built.

- Building an environment checks its connectivity graph against its bins with
  array operations instead of a Python loop over every bin and pair: for a
  22,500-bin grid the check takes 0.08 s instead of 0.45 s.

- `Environment.occupancy(time_allocation="linear")` on 1-D and 3-D
  rectangular grids splits every interval across the cells its straight path
  crosses at once, instead of one interval at a time: a 20,000-sample 3-D
  trajectory sampled at 5 Hz on a 21 × 21 × 21 grid takes 0.07 s instead of
  1.2 s. Occupancy values are unchanged.

- `Environment.distance_to(metric="euclidean")` and
  `neurospatial.ops.distance_field(metric="euclidean")` find the nearest
  target with a KD-tree instead of a bins × targets distance array: on a
  90,000-bin grid with 22,500 target bins the call takes 0.03 s instead of
  56 s and about 32 GB of temporary memory. Distances can differ from before
  only in the last digit of floating-point rounding.

- `Environment.transitions(times=..., positions=...)` with the default
  `allow_teleports=False` checks that each step joins neighboring bins with a
  sparse adjacency lookup instead of a Python loop: 1,000,000 steps on a
  90,000-bin grid take 0.04 s instead of 0.49 s. The counts are unchanged.

- `nearest_bin` and `interpolate(mode="nearest")` resolve a point that lies
  equally close to several bins by measuring only the bins near that point,
  instead of every bin: for points on the cell corners of a 10,000-bin grid
  this is about 100 times faster and no longer allocates an array the size
  of points × bins. The chosen bin (the lowest-numbered tied bin) is
  unchanged.

- `subset` and `apply_transform` reuse the parent environment's cell faces
  once smoothing or another diffusion analysis has built them, instead of
  building them again: on a 90,000-bin grid `subset` takes 0.43 s instead of
  2.2 s after such an analysis.

- Building an environment is much faster. Layout engines find neighboring
  bins with array operations instead of building a NetworkX graph one bin at
  a time, which the environment then discarded, and the environment builds
  its own read-only graph in one pass. On a 300 × 300 grid mask
  `Environment.from_grid_mask` takes 0.48 s instead of 4.4 s and `subset`
  0.48 s instead of 3.2 s; `Environment.from_samples` with 100,000 positions
  (bin size 1, about 10,000 bins) 0.05 s instead of 0.57 s; a 20,000-bin
  linear track 0.04 s instead of 0.33 s. Bins, neighbor pairs
  (`env.edge_pairs`), their order and their distances are unchanged.

### Fixed

- Closing a napari scene view while napari's perfmon traces its methods no
  longer fails to release the view: it disconnects the slots it connected.
- `ScaleBarConfig(background=None)` draws the scale bar without a box, as
  documented; it drew the default white box behind it.

- The annotation editor opens on **Annotation Controls**, showing the current
  annotation type and name before switching to assisted outlines.

- Annotation editing preserves surviving track edges, node labels and start
  nodes when deleting points in napari. Native additions, deletions and moves
  participate in undo/redo without state-to-view feedback corrupting the graph.
- Edge edits and node deletions invalidate manual linearization overrides,
  while adding a node keeps them, and result conversion rejects edge orders
  that omit, repeat or invent graph edges.
- Reopening polygon annotations preserves interior rings and their parent
  polygons. Invalid initial polygons open for repair, and invalid boundary and
  region polygons are rejected before the viewer closes, keeping the draft
  available for correction instead of failing after editing.
  Simplification no longer implicitly repairs self-intersections.
  A pasted polygon gets its own identity with its own interior rings, so
  deleting the original removes only the original's rings; an interior ring
  pasted alone becomes a separate polygon. A paste is named at once (`zone`
  becomes `zone_2`), so **Done** exports it without waiting for another
  drawing. Annotation counts and auto-names
  count an environment's interior rings as holes and a region's as part of it.
- Annotation environments retain `"cm"` units when calibrated and `"pixels"`
  otherwise; track results carry the same units through `to_environment()`.
- Native track-edge deletion and node renaming now use the same undoable state
  commands as other graph edits. Temporary edge previews do not modify the
  saved graph, and unsupported direct edge reshaping restores the graph view.
- Polygon and track annotation validate their complete results before closing
  the editor. Invalid landmarks, walls and incomplete polygons remain editable
  instead of being dropped during interactive saving; a dialog offers to keep
  editing or to discard the draft, which raises `RuntimeError`. Result warnings
  print to the console after the editor closes, and the editors also wait for
  the user under IPython's `%gui qt`. A hole that splits the environment into
  separate areas raises an error that names the problem. Standalone converters
  retain their documented permissive behavior.
- Deleting polygon annotations keeps drawing bookkeeping synchronized, so the
  next shape receives its own name and role, including after deleting a polygon
  with interior rings.
- Track preview and export resolve edge order and gaps together. Automatic gaps
  follow the selected order, all disconnected components are retained, and
  preview coordinates and manual gaps use the same output units as the result.
- LabelMe and CVAT annotation imports preserve their known `"cm"` or `"pixels"`
  coordinate metadata through subsequent environment construction.

- The warning that a triangular mesh is too skewed for an exact smoothing
  bandwidth appears when you smooth on that mesh (rate maps, `smooth`,
  `diffuse`, kernels, MRF bases, `get_diffusion_geometry`), once per
  environment, at your call. On an environment from `Environment.combine()`,
  it names the mesh component with the suffix
  ` (combined component '<key>')`. Before, it appeared wherever the mesh's
  cell faces were first built: decoding, `compare_spatial_rates` and
  `read_place_field(env=...)` emitted it while comparing environments, and
  a later smoothing call then did not warn; `subset`, gradients and
  `Environment.combine()` (at construction) emitted it too.

- `simulate_trajectory_laps` simulates a running animal: the default speed
  is 20 cm/s expressed in the environment's units (`speed_mean=None`;
  environments without metric units need `speed_mean=`), and positions move
  continuously along the path instead of jumping between bin centers. Every
  position stays inside the environment: on a track the lap runs along the
  centerline and turns at the node where two segments meet, and between
  planar cells (grids, hexagons, triangles, polygon arenas, clipped or
  wall-split cells, mazes) it takes the shortest route inside the two cells
  that keeps to the arena outline and off walls. Before,
  the default `speed_mean=0.1` was read in environment units (0.1 cm/s), so
  three laps of a 1 m track took 45 minutes and 1.3 million samples, 99.99 %
  of them exactly zero steps. Sessions with `duration`, such as
  `linear_track_session` and `tmaze_alternation_session`, snapped the same
  way: 96 % of the running steps of `linear_track_session(duration=60,
  n_laps=6)` were exactly zero. With `duration`, a `speed_mean` you pass now
  gets `speed_std=0.2 * speed_mean` by default (before, a fixed 0.02). Custom
  paths must be chains of neighboring bins (a repeated bin is allowed), and a
  missing default path raises instead of jumping from end to end (see
  Breaking).

  ```python
  simulate_trajectory_laps(env, n_laps=3, seed=1)  # before: 2679 s at 0.1 cm/s; after: 14.4 s, running at ~20 cm/s

  # A 2 cm wide L-shaped track with 10 cm bins, one lap at 20 cm/s:
  track = Environment.linear_track(
      node_positions=[(-5, 0), (5, 0), (5, 10)], bin_size=10, track_width=2, units="cm"
  )
  positions, times = simulate_trajectory_laps(track, n_laps=1, speed_mean=20.0, seed=0)
  track.bin_at(positions) >= 0  # all True: the lap turns at the corner instead of cutting across it
  ```

- A track rotated or shifted with `apply_transform` keeps the linear
  position (`pos_1D`) and track segment (`source_edge_id`) of every bin in
  `get_bin_attributes()` and `env.connectivity`. Before, rounding in the
  moved segment lengths dropped both for about a third of rotation angles,
  and `simulate_trajectory_laps` on such a track raised `KeyError: 0`.

  ```python
  rotated = track.apply_transform(Affine2D(matrix))  # e.g. a 0.4 rad rotation
  rotated.get_bin_attributes()["source_edge_id"]  # before: KeyError (column missing); after: same as track
  ```

- Publishing walls onto a rotated or clipped environment refuses a wall that
  lies in a rounding-sized gap between two neighboring bins. Before, whether
  such a wall was refused or silently ignored depended on the last bits of
  floating-point rounding, so the same call could pass on one machine and
  fail on another. For example, with a short wall declared 1e-12 from a bin
  edge, `env.apply_transform(Affine2D(matrix)).clip(region)` far from the
  origin now raises `ValueError` on every machine, saying that where the wall
  lies relative to the bins is unresolved (which check reports it, and so the
  exact wording, can still vary). The decision now comes from how far each
  face can be from where rounding put it, not from whether the rounded bins
  happen to touch:
  - A wall along the whole face between two bins closes it. Before, a wall
    exactly on a bin edge of a rotated-then-clipped environment was refused
    ("face alignment ... is unresolved") whenever rounding left the bins a
    hair apart, and a wall ending at a face could close two bins on the same
    side of it through the corner where rounding made them meet.
  - A wall along part of such a face, such as a short wall exactly on a bin
    edge, is refused. Before, it was ignored and the bins stayed connected,
    or it narrowed the face, depending on rounding.
  - A wall that crosses a face, at any angle, leaves it open, unless it also
    crosses the line between the two bin centers where rounding left the
    bins apart; that case is still refused.

  To keep a wall that covers only part of a face, clip the environment before
  transforming it. Recentering the coordinates near the origin helps only a
  wall that lies off the bin edge, by shrinking the rounding below its
  distance from the edge.
- When the decoder refuses rate maps estimated on a different environment, its
  error names a difference in the bins themselves (polygon cell shapes or
  which bin owns a boundary) even when the connectivity or the arena also
  differ. Before, it named only the connectivity or arena difference.
  `read_place_field(env=...)` reports differences the same way (see
  Breaking).
- Decoding with rates from an environment with polygon cells (one cut with
  `clip`) on an environment that records no cells, such as explicit bins from
  `from_bins`, compares the bins by center and measure. Before, it raised
  `ValueError` ("The locator does not publish exact planar cell geometry").
  `read_place_field(env=...)` and `compare_spatial_rates` follow the same
  rule.
- `detect_assemblies` orients each ICA and PCA pattern so its largest-magnitude
  weight is positive, and flips its activation with it. Before, the sign was
  arbitrary, so an assembly's members could have negative weights and
  `assembly_activation` could drop below zero during that assembly's events.
  Code that flipped patterns by hand now receives them already oriented.
- `plot_population_coverage` draws 1-D environments, such as the one from
  `linear_track_session`, as a line with a vertical mark at each gap. Before,
  it raised `IndexError` when any bin was uncovered. On a track built from a
  2-D graph, gap marks are now at each gap's linearized position; before, they
  were drawn at its x and y coordinates.
- Decoding with rates from another environment now compares the bins' cell
  shapes, not only their centers and areas. Triangular meshes, hexagonal
  layouts and grids (axis-aligned or rotated) whose cells differ with the
  same centers and areas, such as a 10 x 10 cell and a 20 x 5 cell, used to
  be accepted as the same bins; they now raise `IncompatibleEnvironmentError` naming "cell
  shapes". Environments that smooth a field between the same neighbors
  differently (different face areas in `from_bins`, or one that cannot smooth)
  now differ in "smoothing conductances between neighboring bins".
  `read_place_field(env=...)` makes the same check (see Breaking), and
  `compare_spatial_rates` applies the same bin checks to each pair of a
  `bin_mapping`, so an identity mapping is refused exactly where no mapping
  is: paired bins must also have the same cell shape and, for polygon cells,
  the same polygon and the same bin owning each boundary. Ownership is
  compared without regard to bin numbering, so a renumbered copy of a
  clipped or wall-split arena pairs with the original through `bin_mapping`;
  pieces of one cut cell must keep their relative order, because a point on
  the line between them belongs to the earlier piece. A subset of polygon
  cells still pairs with its parent. Tracks are compared by their
  segments and the linear edges of each bin: two tracks whose bins have the
  same centers but run along different segments, or the same track with
  different `edge_spacing`, now differ in "track geometry". Explicit point
  bins, or a track paired with bins of another kind, are compared by center
  and measure only.
- `traveled_path_length` no longer counts the jump between joined
  recordings or turns the total into `NaN` at a lost frame. Two recordings,
  `[[0, 0], [1, 0]]` and `[[50, 0], [51, 0]]`, measured 51.0 cm, 49 cm of it
  the jump from one to the other; with the second recording's first frame
  marked in `break_before`, or a time gap longer than `max_gap` between them,
  they measure 2.0 cm. One `NaN` row made the whole total `NaN`; now it only
  splits the path.
- The `method="glm"` warnings (smoothing penalty near its search bound, fit did
  not converge, no spikes, no occupancy) now point at your own call. Before,
  they pointed at a line inside neurospatial.
- `compute_boundary_vector_rates` warns when every unit in a population of
  five or more is silent for a minute or more of tracked time, as the other
  population rate functions do. Before, it gave no warning.
- The error for an unknown `method` lists the valid estimators in a fixed
  order. Before, it printed a Python set, so the order changed from run to run.
- The warning about a bandwidth that spans the environment now points at your
  own call for population view rates, object-vector rates, egocentric rates,
  `decode_session` and `BayesianDecoder.fit`. Before, for these it pointed at
  a line inside neurospatial.
- A track graph edge's length is the distance between its nodes' `pos`, for
  the bins and for everything measured along the track. A `distance` edge
  attribute that disagreed used to lay the bins out by one length and place
  bin centers, cell ends and `to_linear` positions by the other (every center
  could land on the first segment); it is now refused, naming the edge. A
  missing `distance` is computed, so `Environment.from_graph` no longer needs
  it.
- `wall_fit="snap"` no longer fails for two kinds of walls: a wall that snaps
  to a single bin edge (it raised "Cannot linemerge"), and a wall reaching a
  slanted outline, whose snapped edges could leave the arena (it raised "lies
  outside the arena domain"). Snapped walls are now kept to the arena;
  environments that built before are unchanged.
- The napari backend showed the wrong events after any jump larger than
  `decay_frames`, forward or backward: moving to frame 1 from napari's
  starting frame 99 showed frames 0-9 instead of 0-1, and frame 10 then
  showed 90 events instead of 6, staying wrong until the end. Napari opens at
  the middle frame, so the first move to the start triggered it. Visibility is
  now the run of frame-sorted events the frame calls for, found by binary
  search and updated where it changes, so any jump shows exactly the right
  events.

- The default smoothing bandwidth for an environment with no neighbor pairs and
  no metric units used each bin's measure to the power `1 / n_dims`, so a track
  bin 2 long in 2-D coordinates counted as 1.41 long. It now uses each bin's
  own measure dimension: a track bin's length, the side of an area bin.

- A combined environment whose components have no polygon cells, such as two
  tracks, reported no `dimension_ranges`, and `compute_spatial_rate` on it
  failed with `TypeError: 'NoneType' object is not iterable`. Its extent is now
  the union of its components' extents, and the default smoothing bandwidth no
  longer needs a known extent.

- `border_score` (and the border scores in `summary_table` and
  `label_cell_types`) scores circular and other curved or diagonal arenas built
  with `from_polygon`. With `boundary_source="physical"` (the default) it had
  refused them, because the wall runs through grid cells that were not kept,
  leaving wall pieces with no bin. Those pieces belong to the neighboring bin,
  the same bin that owns positions there, so a border cell in a 50 cm circle
  scores above 0.5 and a field at the center below 0. An axis-aligned grid on a
  rotated square now scores like the same square built in its own frame
  (within 0.05). Walls that no bin can reach still refuse.

- `env.interpolate(mode="linear")` reads the edge value between the grid's
  edge and its outermost bin centers instead of NaN. Interpolation runs over
  the grid of bin centers, so the outer half of every edge bin, inside the
  environment, had no value; it now holds the edge value along the clamped
  axis, as `mode="nearest"` does there. Points outside the environment still
  read NaN.

- Geodesic `decoding_error` (and `error_against`) measures a position far
  outside the environment from its own nearest bin. The nearest-bin lookup's
  distance cutoff returned `-1` for it, which indexed the last bin: a decode
  1000 cm left of a row of bins was measured from its rightmost bin.

- `env.nearest_bin` checks the number of coordinates before skipping missing
  rows. An all-NaN array with the wrong number of columns returned `-1` for
  every row instead of naming the shape mistake, and a finite one failed with
  a SciPy error.

- `env.smooth` and `env.diffuse` refuse an infinite bandwidth, as
  `env.compute_kernel` already did. `bandwidth=np.inf` had passed the
  positivity check and turned a field of ones into zeros (or NaN), losing all
  its mass.

- `env.interpolate(mode="nearest")` keeps every point the environment
  contains. It had inherited a hidden cutoff of 10 typical bin spacings from
  the nearest-bin lookup, so a point inside a tall or wide cell but far from
  its center read NaN (on a grid of 1 x 100 cells, the point (0.5, 1) of a
  field of ones gave NaN although `env.contains` was True).

- Behavior and event analyses that take a region name (`segment_trials`,
  `detect_region_crossings`, `detect_region_visits`,
  `detect_runs_between_regions`, `running_direction_labels`,
  `detect_laps(method="region")`, `detect_goal_directed_runs`,
  `decision_region_entry_time`, `compute_decision_analysis`,
  `compute_vte_session`, `region_reward_field` and
  `distance_to_boundary(boundary_type="region")`) raise a `ValueError` when
  the region covers no bins. Before, a point region outside every bin or a
  polygon around no bin center silently gave no trials, visits or runs (or a
  misleading "trajectory never enters region" error). For a point region the
  message gives the distance to the nearest bin center and suggests a polygon
  region around the point, the same refusal `env.distance_to(region=...)`
  already gave.

- Every named region of the built-in mazes in `neurospatial.simulation.mazes`
  now covers a bin. Radial-arm arm ends and Hamlet outer boxes sit at the
  center of each arm's end square instead of on its tip, Hampton Court builds
  the central goal area its docstring describes (the goal point lay in
  empty space), and each maze's linearized `env_track` carries the same
  regions, every point moved to the nearest location on the track. Before,
  the track had no regions and several 2-D regions covered no bin.

- On an egocentric polar environment, the bin that stands for a start or goal
  region in trial and decision analyses (`trials_to_region_arrays`, decision
  boundaries) is the region bin nearest the region's center in the animal's
  plane. Before, the center was an average of `(distance, angle)` rows, which
  put a wide wedge 10–40 cm ahead at 25 cm instead of about 16 cm.

- `HeadDirectionOverlay`, `BodypartOverlay`, `ObjectVectorOverlay` and
  `VideoOverlay` raise `CartesianOnlyError` on an egocentric polar
  environment. They draw arena coordinates, and a polar environment's axes
  are `(distance, angle)` around the animal, so the animation used to draw
  allocentric arrows, poses and camera frames on axes where they mean
  nothing. `PositionOverlay` and `EventOverlay` still draw `(distance, angle)`
  rows.

- The multi-session workflow in the user guide compared rate maps with
  `map_probabilities(..., source_probabilities=...)`, which raised
  `TypeError` (the parameter is `source_probs`) and, with the right keyword,
  summed rates as if they were probability mass. It now builds one
  environment for the box, computes both sessions' maps on it, and shows
  `resample_field` for maps that already have different bins. The example
  runs in the documentation tests. The alignment guide's
  `map_probabilities` examples use the right keyword, and its docstring says
  to use `resample_field` for rate maps.

- `Environment.arena` and `Environment.clip_mapping` return detached copies,
  as `Environment.binning` does. Their arrays were read-only but shared with
  the environment, and reshaping one in place
  (`env.arena.active_mask.shape = (-1,)`) broke the environment's own lookups:
  `env.contains` then raised `IndexError`.

- On an egocentric polar environment, the edge `vector` and `angle_2d` in
  `get_edge_attributes()`, `connectivity` and `to_networkx()` are the
  displacement between neighboring bins in the animal's plane (x ahead,
  y left, in length units) and its egocentric direction. Before, they were
  differences of `(distance, angle)` coordinates, mixing a length with
  radians, and an edge across the angular seam showed an angle step of almost
  a full turn instead of one bin.

- `simulate_trajectory_ou(boundary_mode="stop")` holds the animal at the
  wall it reached. Before, the clamp used `bin_at`, which returns `-1` for a
  position outside, and moved the animal to the last bin center, often the
  far corner, where it stayed. `boundary_mode="reflect"` used the same clamp
  after a reflection.

- `PlaceCellModel` and `ObjectVectorCellModel` with `metric="geodesic"` give
  a NaN rate for a NaN position, as `metric="euclidean"` does. Before, the
  missing position took the rate at bin 0.

- A sample outside the environment (bin `-1`) is in no bin in
  `trajectory_similarity`, `compute_home_range` and
  `detect_goal_directed_runs`. Before, `-1` indexed the last bin:
  `trajectory_similarity` scored an outside sample as the last bin
  (Hausdorff, DTW) or as a place both trajectories shared (Jaccard),
  `compute_home_range` returned `-1` as a home-range bin and counted outside
  time in the total, and `detect_goal_directed_runs` failed with
  `NodeNotFound: Node -1`. Now `trajectory_similarity` compares only places
  inside the environment and refuses a trajectory with none,
  `compute_home_range` leaves outside samples out, and
  `detect_goal_directed_runs` ends a recording at an outside sample.

- An environment pickled by another version of neurospatial is refused when
  it is loaded, with the advice to save with `env.to_file(path)` and read with
  `Environment.from_file(path)`. Before, a pickle from the previous release
  loaded and then failed on its first `subset`, `apply_transform`, `rebin` or
  `to_dict` with an `AttributeError`. Pickles now carry a format version.

- On a grid rotated or sheared by `apply_transform`, a position exactly on the
  line (or, in 3-D, the face) between two bins now belongs to the same bin as
  on the grid before the transform: the bin above the line, as on any
  rectangular grid. Before, rounding in the rotation put such a position in
  either bin, or outside the environment, so `bin_at`, `bin_sequence`,
  `occupancy(time_allocation="start")` and spike counts could disagree with
  `occupancy(time_allocation="linear")`, which already used this rule. In a
  test lattice of cell centers, cell edges and corners, 16–41% of the points
  changed bins after a rotation. Positions inside a bin are unchanged, and
  the same rule now applies inside environments built with
  `Environment.combine`. Finding bins on a rotated grid takes about 1.4 times
  as long (0.42 s instead of 0.31 s for a million 2-D positions). A rotated
  grid that is then cut with `clip` has polygon cells instead of a grid, and
  points exactly on its cell edges can still fall outside every cell, as
  before.

- `rebin(2)` on a pixel-mask grid that was clipped to a polygon suggests
  the coarser cell size, `env.rebin(bin_size=10)` for 5 cm pixels, instead
  of `env.rebin(bin_size=...)`. Each built-in layout engine now names the
  option that sets its cell size (`size_parameter`, such as `pixel_size` or
  `hexagon_width`), and the suggestion reads that option. Bins from a custom
  engine no longer get a size guessed from a recorded `bin_size`.

- After `apply_transform` scales the bins, a refused `rebin(2)` suggests
  twice their current size. It used to double the size they were built at,
  so hexagons built 4 cm wide and scaled by two were suggested a rebuild at
  `bin_size=8`, the width they already had, instead of 16; tracks, meshes
  and clipped grids had the same error. After a transform that stretches
  some directions more than others, the suggestion gives no size, since
  the cells no longer have one. Files, dictionaries and NWB files save the
  scale as `length_scale`; files saved earlier give no size after a
  transform.

- After `apply_transform`, a track with a known width still says so. The
  `rebin` refusal on such a track suggested an `Environment.from_graph(...)`
  rebuild without `track_width=`, so following it lost the width; it now
  passes the width in the transformed units (20 for a 10 cm track scaled by
  two). The refusal of `time_allocation="linear"` on a transformed track
  also names the track instead of "this arena".

- `apply_transform` accepts a rotation by an angle so small that its sine is
  below the normal floating-point range (about 1e-308), such as 2e-313
  radians. The check that the stored grid frame matches the transform used
  only relative rounding errors, which vanish for such tiny values, so it
  refused the environment it had just built. Its error bound now also counts
  the absolute rounding of these tiny products.

- A grid environment that went through a chain of scalings and translations
  no longer refuses its own inverse transform. Each step mapped the cell edges
  and, separately, the stored bin centers; after a few steps the two disagreed
  by a few rounding units and the inverse failed with "bins.centers and
  locator geometry does not match the binning geometry". The centers of a
  scaled or translated grid are now the midpoints of its mapped edges. Values
  change by at most one rounding unit of the coordinates (7e-15 cm at 35 cm).

- `Environment.animate_fields` warns once when you pass an option the chosen
  backend ignores, such as `crf=` with `backend="html"` or `overwrite=True`
  with napari, naming the backend that uses it and the call that would. With
  `backend="auto"` the warning says which backend was chosen and why.
  Backend options left out use each backend's own default.

- Video export uses constant-quality encoding (`crf=18`) by default, and
  `crf=` reaches the encoder. `Environment.animate_fields` used to send
  `bitrate=5000` on every call, which replaced constant quality, so `crf=`
  was silently ignored. For a short test animation the default output is
  visually the same (SSIM 0.9999 against the old encoding) and less than
  half the size. Passing both `crf=` and `bitrate=` warns that the bitrate
  wins and `crf` is ignored.

- `Environment.animate_fields(..., dry_run=True)` writes nothing on every
  backend and returns `None` after reporting what it would render. The HTML
  backend ignored `dry_run` and wrote `animation.html` into the working
  directory; napari opened a viewer and the widget displayed. The HTML backend
  now also draws `scale_bar=`, which it ignored.

- Time-series overlays are drawn by the video and widget backends of
  `animate_fields`. Those backends never received the frame timestamps the
  panels are aligned to, so the panels were silently left out.

- Static type checkers accept `Environment.from_polygon(polygon, ...)` with a
  shapely `Polygon`; it was annotated as taking the `Polygon` class itself.
  `from_file`, `from_dict` and `from_nwb` (and `neurospatial.io.from_file`,
  `from_dict` and `neurospatial.io.nwb.read_environment`) keep the static type
  `Environment[Any]`, because the stored data decides whether the
  environment is Cartesian or polar; their docstrings now say so and point
  to `env.coordinate_kind`. The `neurospatial.io.nwb` functions, which load
  lazily, now have their declared types instead of `Any`.

- The presets `Environment.open_field`, `Environment.linear_track` and
  `Environment.maze` are easy to find: the `from_samples` docstring, a new
  Presets section in the environments guide, the quickstart and Core Concepts
  point to them. Every Core Concepts example now runs as written (several used
  undefined `data`, `polygon` and `graph` variables), and the quickstart's
  example peak rate (about 12 Hz) matches what the code prints.

- The `Environment` docstring examples run in the documentation tests. The
  skipped ones now execute on fixed example data, so they show real output:
  `from_dict` compares the round trip with `np.array_equal(env.bin_centers,
  reconstructed.bin_centers)` (it asserted `env == reconstructed`, which is
  False now that environments compare by identity), and `to_linear`,
  `subset`, `interpolate`, `smooth`, `transitions` and `to_nwb` show their
  results. `n_dims`, `from_polygon`, `plot_1d` and
  `linearization_properties` no longer document errors or keys that do not
  exist. Only the napari and video examples of `animate_fields` stay
  skipped, because they need a display and ffmpeg.

- `simulate_trajectory_sinusoidal` runs over the whole length of the track,
  in linear position. It used the x range of the track's coordinates, so a
  bent track was shortened to its horizontal extent: an L-shaped 120 + 80 cm
  track oscillated over 120 cm instead of 200 cm.

- `PlaceCellModel(metric="euclidean")` on an egocentric polar environment
  measures the distance between places in the animal's plane,
  `(d cos(angle), d sin(angle))`, so `width` (and its default, three bin
  spacings) is a length. It used to subtract `(distance, angle)` rows as if
  centimeters and radians were one unit. A per-axis `width` on a polar
  environment raises `CartesianOnlyError` with code that passes one width.

- `neurospatial.testing.assert_environment_contract` works on a track built
  without `track_width`: it checks that position lookups refuse with the fix
  that names `track_width`, instead of failing on the refusal. A track with a
  width gets the full lookup checks against `expected_bins`.

- `ops.spatial_basis` sizes its basis by the track length on a linearized
  track. It used the geometric mean of the axis extents, which is zero for a
  straight track (it raised "sigma values must be positive") and unrelated to
  the length of a bent one: an L-shaped 200 cm track was sized as 98 cm.

- On egocentric polar environments, a `(distance, angle)` row whose angle is a
  whole turn outside the angle range finds the bin of that direction. Before,
  `points=` queries, point regions and the polar lookups refused or skipped
  it as outside the environment, and on a full circle the angle `π` itself,
  the same direction as `-π`, was outside. A partial angle range still
  excludes the directions it leaves out.

- `graph_turn_sequence` labelled every turn backwards. In the package's y-up
  frame (x East, y North), heading North and then turning West is a left turn,
  but it was reported as `"right"`; every `"left"` and `"right"` in its output
  is now swapped back to the animal's own side. Recompute saved turn
  sequences. Positions in image pixels, where y points down, must be flipped
  to y-up first, as the docstring now says.

- `env.layout_parameters` reports only options that shaped the bins.
  `Environment.open_field(..., infer_active_bins=False)` recorded
  `fill_holes=True`, its default, although every bin is active and nothing was
  filled; it now records `fill_holes=False`, and `bin_count_threshold`,
  `dilate` and `close_gaps` are recorded as `0`/`False` whenever active bins
  are not inferred. A 1-D grid (from 1-D samples or a 1-D mask) has no
  diagonal neighbors, and neither has any grid `rebin` derives from it, so it
  records `connect_diagonal_neighbors=False` whatever was passed; it used to
  record the default `True`. The bins are unchanged. A 2-D grid one cell wide
  keeps the choice, because refining it creates diagonal neighbors.

- `Environment.from_graph`, `linear_track` and `maze` accept a NumPy scalar
  `edge_spacing` (for example `np.float32(2.0)` read from a config array) as
  they accept a Python number. It used to raise `IndexError` or `TypeError`.

- `spatial_autocorrelation` accepted hexagonal environments and treated the
  hexagon lattice as a rectangular grid. Its rows are offset, so the
  autocorrelogram and the grid score computed from it were wrong. It now
  raises `NotImplementedError` on every environment without a regular 2-D
  grid of rectangular cells (hexagonal, mesh, track, 3-D, or a grid with
  fewer than half of its cells active), and names
  `spatial_autocorrelation_radial`, which works on every layout. Tracks,
  meshes and sparse grids raised `ValueError` before. Rate-map
  `summary_table()` reports a NaN `grid_score` on hexagonal environments.

- `spatial_autocorrelation` reported lags in cell steps. On a grid whose two
  axes have different cell widths (a `from_polygon` grid of a 50 × 37 cm box
  with `bin_size=3` has 2.94 × 2.85 cm cells; small arenas can differ by tens
  of percent), rotating the autocorrelogram for the grid score and measuring
  peak distances for the grid scale mixed the two widths, so both were
  distorted. The autocorrelogram now has square pixels: lags along the wider
  axis are interpolated onto the finer width whenever the two widths differ
  by more than 1/100 of a cell across the grid. Grids fitted with
  `from_samples` differ by up to a few percent between axes, and their grid
  scores move by about 0.004 (at most 0.04 in a sweep of 30 arenas). On a
  120 cm arena with 2 × 3 cm cells, a hexagonal rate map with 30 cm spacing
  now scores 0.99 with scale 29.7 cm, as on 2 × 2 cm cells (1.03, 29.7 cm);
  it scored -0.13 with scale 26.1 cm. A grid with uneven edges along one axis
  (possible through `Environment.from_bins`) has no single lag per step and
  raises the same `NotImplementedError`, naming
  `spatial_autocorrelation_radial`.

- Grid scores change on every grid. `grid_score` rotated the
  autocorrelogram about the array center, `(n - 1) / 2`, while zero lag sits
  at `n // 2`, so on an even-sized map every rotation was half a pixel off
  zero lag; on an odd-sized map the annulus and the peaks used by
  `grid_scale` and `grid_properties` were centered half a pixel off. Scores
  therefore jumped between even and odd arenas (about 0.1 for the same
  hexagonal cell). The metrics now drop an even axis's most negative lag,
  which has no positive partner, and measure everything about the zero-lag
  pixel. Hexagonal maps score higher, mostly on even-sized grids (median
  +0.09 over 30 random `from_samples` arenas; a perfect synthetic
  autocorrelogram scores 1.52 instead of 1.40); noise and shuffled maps
  change by a median of about 0.01-0.02 either way. Grid-cell labels from
  threshold screens can change for borderline cells whose score was near the
  threshold.

- `grid_properties()` averaged the orientation over every detected peak,
  including the spare one it detects beyond `n_peaks`, which can lie on the
  second ring of fields at another angle. Orientation was off by about 5°
  on synthetic hexagonal maps; it now uses the same `n_peaks` nearest peaks
  as the scale and is within about 1-2°.

- `SpatialRateResult.grid_properties()` converted pixels to distance with
  the smallest cell *area*, so its `scale` was in the wrong units (off by a
  factor of the cell width, e.g. 4× for 4 cm cells). It now uses
  `autocorrelation_pixel_size(env)`, the autocorrelogram's pixel side.

- A position sample with a NaN coordinate is a missing sample in every
  per-sample query. `env.nearest_bin` gives it bin
  `-1` and distance NaN, and `env.interpolate` gives it NaN; both used to
  raise, `nearest_bin` with a SciPy error about finite values. A point with an
  infinite coordinate is outside: bin `-1` and distance `inf`, or NaN from
  `interpolate`. `env.interpolate` also accepts a field with NaN bins, such as
  a rate map with unvisited bins, and returns NaN only where a point needs a
  NaN bin's value; it used to refuse the whole field.

- `env.transitions(times=..., positions=...)` counts a pair only when both of
  its samples are inside the environment, so a sample outside or with a NaN
  coordinate adds no transition. It used to raise "Invalid bin indices ...
  -1 (outside) values are not allowed" for any such sample, although the
  docstring said the trajectory input handles outside samples. A precomputed
  `bins=` sequence that holds `-1` is still refused.

- Track environments (`from_graph`, `linear_track`, `maze`) store each
  connectivity edge's `vector` and `angle_2d` from the lower to the higher bin
  ID, as every other layout does. They pointed the other way, so
  `env.get_edge_attributes()` reported track vectors from target to source.
  On a track with gaps between segments (`edge_spacing > 0`), each node's
  `source_grid_flat_index` and `original_grid_nd_index` now name its cell of
  the linear grid described by `env.grid_shape` and `env.active_mask`; they
  used to give the bin's position among the active bins, which pointed at gap
  cells after the first gap.

- The `edge_id` of each connectivity edge is its row in `env.edge_pairs` on
  every layout, so it can index edge values such as gradients and fluxes.
  Edges across the angular seam of a polar environment, and the edges of a
  hexagonal, triangular-mesh or track environment after `subset()`, used to
  keep IDs that did not match their rows.

- `env.boundary_bins` on a hexagonal environment checks all six neighbors of
  each hexagon, so every hexagon next to a hole, a concave notch or a
  `subset()` cut is a boundary bin. It used to check only four of the six
  (east, west and one diagonal pair), so two of the six hexagons around a
  removed interior hexagon were missed. Border scores with
  `boundary_source="analysis"` and `BoundaryCellModel` firing on hexagonal
  environments with holes or irregular outlines change accordingly; full
  rectangular hexagonal arenas are unchanged.

- `env.apply_transform(...)` no longer refuses a valid environment with
  "polygon cell N disagrees with its locator" after a chain of coordinate
  changes, such as a scaled, rotated and reflected map followed by its
  inverse. Clipped environments (`env.clip(...)`) and hexagonal environments
  after a reflection store exact polygon cells, and the check compared them
  with the cells recomputed from the stored transforms at storage precision
  only, although recomputing them adds floating-point rounding. The check now
  allows that rounding, as it already did for bin centers and mesh vertices,
  and still caps it at a quarter of the smallest cell spacing.

- `Environment.open_field(..., fill_holes=False)` works; it used to fail with
  a `TypeError` about multiple values for `fill_holes`.

- NWB reading and writing (`Environment.from_nwb`, `env.to_nwb` and the
  `neurospatial.io.nwb` functions) report "pynwb is required" only when pynwb
  itself is not installed. Any other import failure, such as a missing or
  broken pynwb dependency like `hdmf`, now reaches you unchanged with the name
  of the module that failed, instead of being reported as a missing pynwb.
  Pose and event reading and writing (`read_pose`, `read_events`,
  `write_events`, `write_laps`, `write_region_crossings` and
  `dataframe_to_events_table`) do the same for their extensions:
  "ndx-pose is required" or "ndx-events is required" appears only when that
  extension itself is not installed.

- `Environment.rebin(factor)` on an environment without a stored grid
  specification (for example one built with `Environment.from_bins` without
  `grid_spec`) records the diagonal-neighbor choice it used to connect the
  coarse grid. It previously guessed the choice from the coarse grid's
  connections, which recorded "no diagonals" when the coarse grid was one cell
  wide, so a later `rebin(bin_size=...)` dropped diagonal neighbors.

- Smoothing on an environment transformed by an affine map fitted to noisy
  landmarks (`estimate_transform(..., kind="affine")`) still refuses, because
  the fit absorbs tracking noise as a real stretch or shear. The refusal now
  reports the measured stretch and angle error, explains that the bandwidth
  would not be applied equally in every direction, and names the fix: fit
  `kind="similarity"` (or `"rigid"`) or smooth on the source environment. It
  previously suggested recentering coordinates, which does not help.

- Triangular-mesh environments saved on one operating system now load on
  another. Loading used to rebuild the Delaunay triangulation and refuse the
  file when it differed from the saved triangles, which happens whenever sample
  points are cocircular (any square lattice), because Qhull breaks those ties
  differently across platforms. Point-to-bin lookup now uses the saved
  triangles directly, with the same edge tolerance as before. A point exactly
  on an edge or vertex shared by several triangles goes to the lowest-numbered
  saved triangle. Files whose triangles overlap or reference missing or
  repeated vertices are still refused, now with a message that names the
  triangles.

- `Environment.rebin(factor=...)` keeps a coarse cell whose center lies on the
  arena boundary, such as the cell beside a missing corner of a grid mask or of
  a grid-aligned polygon. Two-dimensional arenas previously required strictly
  interior centers, unlike 1-D and 3-D masks, so a factor of 2 dropped coarse
  cells that held recorded fine bins (3 of 15 bins of a 4-by-4 mask without one
  corner), and positions in them mapped to `-1`. A factor of 2 now merges every
  fine bin of a grid mask inside the (possibly truncated) coarse extent.

- Both `rebin` modes warn when original bins are left without a new bin,
  naming their count, their share of the area and how to cover them. Positions
  in those bins map to `-1`, so their time and spikes silently dropped out of
  totals: about 2.5% of a circular arena's fine bins at `factor=2`, and 56% of
  a 6-by-6 arena at `bin_size=4`.

- `rebin` warns when new bins on both sides of a barrier in the arena outline
  are connected because they meet only outside the arena. In a U-maze with a
  2-unit barrier, 5-unit bins shortened the path between the arm ends from 37
  to 5. The connections are kept, as in `from_polygon` at the same bin size;
  the warning names them and how to fix it: smaller bins, or the barrier's
  edges declared as internal walls.

- Posterior means on polar environments are the probability-weighted centroid
  in the animal's egocentric plane, reported as `(distance, angle)` with the
  angle in the environment's range. A posterior split across the angle seam
  behind the animal now has a `mean_position` behind it, not straight ahead.
  This covers `mean_position`, `DecodingResult.mean_position` and
  `to_dataframe()`, and `decode_position_summary`; a centroid at the animal has
  a NaN angle.

- Domain functions that read bin centers as Cartesian `(x, y)` coordinates now
  raise `CartesianOnlyError` on polar environments instead of returning wrong
  numbers. The refusals cover `field_shape_metrics`,
  `field_shift_distance`, `spatial_autocorrelation`,
  `resample_field`, `map_probabilities`, `spatial_basis`,
  `graph_turn_sequence` and `detect_laps`. Type checkers reject polar
  environments for these functions. Some functions refuse only their Cartesian
  mode and keep a graph-based mode for polar environments:
  `rate_map_centroid(method="euclidean")`,
  `compute_field_emd(metric="euclidean")`,
  `select_basis_centers(method="kmeans")` (also the default `center_method` of
  the basis functions), `path_progress` and `distance_to_region` with
  `metric="euclidean"`, `trajectory_similarity` with `"hausdorff"` or `"dtw"`,
  and `detect_runs_between_regions` with `min_speed`.

- `Environment.from_bins` and environment loading now check supplied
  finite-volume faces for hexagonal and triangular-mesh bins against the cells:
  each face length must equal the shared cell edge (zero when cells share no
  edge) and each face distance the center-to-center distance. Inconsistent
  faces previously passed silently and changed smoothing and diffusion results.

- Ray-cast view rates no longer refuse when cells clipped to a curved or
  slanted wall reach it: a hit is owned by the cell within that cell's
  coordinate rounding of the hit, instead of an overlay of nearly coincident
  edges. Cells that stop short of the wall still refuse, and the message names
  the route that builds wall-reaching cells:
  `Environment.from_bins(grid.clip(polygon).binning, arena=OpenArena(polygon))`.

- Observers tracked exactly on a wall no longer view their own position. A ray
  or cue sight line that leaves the wall into the room reaches the next wall;
  only facing out through the wall or exactly along it gives a zero-distance
  contact. Standing on an internal wall views the side faced. Gaze hits,
  viewsheds, visible cues, view-rate bins and simulated view cells agree.

- Preserve static attribute and protocol checking for the common Environment;
  runtime Cartesian/polar capability filtering no longer admits missing methods.

- Check physical view-map ownership only for samples with selected exposure.
  Missing wall bins raise actionable guidance; excluded/final samples and raw
  geometric hits retain their meanings. Slanted wall cues tolerate local cue
  rounding while earlier crossings and wall overlaps remain blocked.
- Physical border scores require complete represented and observed wall
  coverage, distinguishing missing measurements from measured zero firing.
  Unsupported scores and batch summaries provide setup guidance rather than
  treating an unobserved wall as zero activity.
  When the border score is unavailable, `summary_table()` labels a spatially
  tuned non-grid cell `"undetermined"` instead of `"place"`, since it may be a
  border cell; single-unit and population tables agree.
  Physical border scores refuse combined environments in which a component has
  no measured footprint, naming the component, instead of scoring its fields
  against walls in other components (euclidean returned -1 for a wall-hugging
  field). Declare each component's outline or use `boundary_source="analysis"`.
  A single arena that declares internal walls but not its footprint
  (`OpenArena(..., physical_footprint_known=False)`) is refused the same way:
  a field along its outer edge was scored against the internal walls alone
  (-1, labeled `"place"`; now NaN, labeled `"undetermined"`). Declare the
  measured outline, for example
  `OpenArena(outline, walls=..., physical_footprint_known=True)`.
- The border-score examples in the neuroscience metrics guide raised on their
  position-derived environments, which have no measured walls. They now
  explain the physical-versus-analysis boundary choice, pass
  `boundary_source="analysis"` and run in the documentation tests.
- Prevent automatic combined-environment bridges from crossing a third
  component, including tiny and nearly collinear footprints. Long affine
  histories retain their arena through storage without using the composite
  nesting budget. Clipped diffusion keeps its own certification boundary.

- Omit transient analysis caches before copy/pickle; retain JSON-compatible
  protected graph metadata. Explicit bins now reject wall-crossing supplied
  pairs, keep drawing outlines separate from physical evidence, and validate
  finite-volume faces against their grid geometry across coordinate scales.
  Clipping preserves declared navigation paths and stores equal parent maps once.

- Reject circular region metadata before exhausting the interpreter stack,
  avoiding a test-worker crash on Windows/Python 3.10.

- Compare point regions by coordinate values, avoiding ambiguous NumPy truth
  values on Python 3.10–3.12 and when comparing independent region copies.
- Label place fields from actual graph connections, preserving diagonal links
  and physical walls after derivation and storage. Polygon clipping now retains
  per-parent ownership at floating-point precision and exposes analysis boundary
  bins. Wall-crossing checks also handle exact on-wall trajectory samples.
- Require declared track width for containment. Track and maze presets accept
  `track_width`.
- Reject cyclic environment metadata before recursive decoding, avoiding a
  Windows/Python 3.10 stack crash while retaining shared acyclic records.

- Preserve coincident track centers, native mesh indexing and reserved user
  graph attributes through environment storage. Malformed JSON/NWB/NPZ records
  now report contextual recovery guidance.

- Preserve intended radial/angular bin counts when a polar step divides its
  range but floating-point division rounds above an integer. Polar circularity
  now defaults to automatic: full circles wrap, partial angle ranges remain
  open, and explicitly wrapping a partial range is rejected.

- Preserve dotted recording names in environment file prefixes, so saving
  `rat1.day1` and `rat1.day2` produces independent file pairs. Explicit `.json`
  and `.npz` paths remain accepted.

- Preserve physical diffusion faces on grids with small coordinate units;
  exactly nonzero axis displacements no longer disappear below an absolute
  `1e-9` cutoff. Diagonal navigation edges still carry no shared face area.

- Keep valid gaze hits on slanted physical walls during view encoding, using
  retained wall contact and parent-bin ownership to avoid crossing missing bins.

- Preserve each component’s declared physical walls when environments are combined,
  including shared room boundaries and measured walls alongside unknown domains.

- Subsets retain exact bin measures, selected finite-volume faces, cell shapes
  and absolute track coordinates. Derived environments can be saved and loaded.
- Translations and similarities retain smoothing, differential operators and
  drawing components; positive diagonal grid scaling also keeps rectilinear
  interpolation and updates the grid edges.
- Triangle plots retain exact mapped vertices under every invertible affine
  transform, including shear and unequal scaling. Smoothing still refuses maps
  that lose the required finite-volume face geometry.

- NWB environment read-back retains geometric lookup, smoothing, boundaries,
  plotting and track linearization, with the original graph attributes.

- Plot graph fields against physical linearized coordinates, preserving
  unsupported bins and inserted display gaps in both lines and shaded areas.
- **Behavior change:** `DecodingResult.error_against` now returns NaN for truth
  outside observed runs instead of clamping to endpoints or interpolating
  across dropouts. Plot overlays use the same `max_gap` rule; decoder scoring
  forwards the fitted decoder's gap configuration.

- Match tutorial raster spikes to the PSTH's half-open window, register video
  preview pixel centers with the full affine transform, and label maze endpoint
  proxies used by transition summaries. Check exact spike edges and affine
  registration across notebook sources and documentation mirrors in CI.
- Omit threshold-based cell labels from the NWB tutorial's persistence summary.

- Resolve heading colormaps such as the default `hsv` to angle-dependent RGBA
  colors in Matplotlib exports and persistent artists. Preserve literal colors,
  update colors with heading, and wrap full turns consistently.

- Apply the full pixel-to-world affine transform to rendered video images,
  preserving Y-axis flips, rotation, shear and translation. Export and widget
  paths share the same mapping and keep axes/data limits in physical units.
  Pixel-position regressions check both initial and updated frames.

- Render supported overlays consistently in embedded and external-frame HTML,
  including regions without other overlays. Preserve global frame clocks and
  overlay histories across parallel workers, and redraw video overlays when
  persistent artists cannot represent them. Warn and skip unsupported HTML
  overlays without mutating or reading them.

- Simulation recovery validation requires finite center-error and correlation
  metrics for every selected unit before passing. Return aligned unit labels,
  spike counts, per-unit outcomes and skip reasons; report evaluable counts
  accurately and plot only jointly finite metric pairs.

- Explain the generalized border score's untuned baseline: a uniform map can
  have a strongly positive score. Add analytic flat, boundary-only and central
  controls, and require geometry-specific interpretation of score thresholds.

- Use a normalized center-surround contrast in the graph-convolution example,
  with a positive center and no response to a constant input.

- Render transformed-layout field markers in display units, honor scatter size
  overrides and retain the requested missing-support color without changing
  shared colormaps.

- Apply inclusive minimum sample-count thresholds consistently across regular
  and hexagonal grids; threshold zero still leaves unvisited bins inactive.

- Clarify that `detect_goal_directed_runs` evaluates one candidate per observed
  sample run, and that success means sufficient directed progress rather than
  arrival. Point completed-traversal analyses to `detect_runs_between_regions`.

- Landmark video calibration now includes the raw-pixel Y-axis flip in the
  returned transform, so landmarks and unseen video points map to the intended
  physical coordinates for rigid, similarity and affine fits.
- Windows CI installs FFmpeg with a pinned setup action instead of the
  unreliable Chocolatey package feed. Every test platform verifies that FFmpeg
  and FFprobe are available before running the tests.
- The linear-track validation example records enough repeated traversals and
  spikes for stable field recovery with continuous Poisson event times.
  Documentation CI uses each job's declared Python version instead of running
  both version labels with the repository's default interpreter.
- Partial missing-rate masks retain the position-dependent Poisson
  factorial terms, preventing incorrect posterior probabilities and MAP bins.
- Decoder xarray exports contain independent writable arrays, coordinates and
  metadata, so editing an export cannot corrupt cached position estimates.
- Fitting a decoder requires observed training support without requiring its
  prediction bin width to fit inside the training recordings.
- Phase-precession shuffle statistics use a data-adaptive slope grid that
  resolves narrow peaks on physical tracks, with the same procedure for the
  observed and shuffled pairings. Physically equivalent position-unit and
  slope-bound conversions preserve significance. Searches requiring more than
  20,000 candidates explain how to narrow slope bounds or normalize positions
  instead of silently losing resolution.
- Affine transforms preserve physical cell measures in 1D, 2D and 3D, including
  anisotropic cells and segment-direction length scaling for embedded tracks.
  Transformed grids reload from NWB through the documented non-grid fallback
  instead of attempting reconstruction with stale, untransformed grid edges.
- Circular polar grids with two angular sectors include both shared radial
  interfaces in their finite-volume diffusion conductance.
- **Behavior change:** Poisson spike simulation samples counts and continuous
  event times inside each observed interval, retaining multiple events under
  coarse or nonuniform sampling. The final sample no longer invents a following
  recording interval. Seeded spike trains change; a given seed remains
  reproducible, and refractory filtering still enforces the requested ISI.
- MSD matches the nearest recorded time, excludes outside/missing/disconnected
  geodesic pairs, and returns NaN for lags with no observed displacement pairs.
  Curvature retains the original sample timestamps through stationary periods
  before smoothing within each observed run.
- Position decoding rejects rate results built on different bin coordinates,
  measures, coordinate systems, units, frames or weighted connectivity, even
  when bin counts match or `validate=False`. Equivalent copied environments
  remain supported.
- Rate results own their analysis settings and return independent copies,
  including nested recording windows. Fitted decoders also return independent
  settings. Editing settings can no longer change training support or reported
  provenance. Previously saved rate-result pickles migrate their stored
  settings on restoration; results predating provenance keep settings as `None`.
- Published connectivity graphs reject node, edge and graph attribute edits,
  in addition to topology changes, so edge-distance edits cannot bypass cache
  invalidation. `env.connectivity.copy()` provides an editable graph for
  separate analyses; protection survives pickling and deep copies. Coordinates,
  grid indices and edge vectors are owned immutable tuples, including after
  JSON/file restoration, so nested edits and graph copies cannot corrupt
  boundary caches or transformed edge geometry.
- The introductory decoding examples execute on partially observed space and
  pass rate results directly, preserving support even after zero filling.

- Editing arrays after handing them to neurospatial no longer changes stored
  state. `SpikeTrains` keeps read-only copies of its trains and labels, so
  editing the caller's labels can no longer create duplicate unit IDs. Every
  result's `unit_ids` is a read-only copy. A `BayesianDecoder` keeps read-only
  copies of its rate maps, labels and training support, so editing
  `rates.firing_rates` after `BayesianDecoder.from_rates(rates)` no longer
  changes its predictions. Arrays stay read-only after pickling and deep copies.
- Static type checkers such as mypy accept every documented spike input: a
  list of per-unit arrays, a 1-D or NaN-padded 2-D array, `SpikeTrains` or a
  pynapple `TsGroup`. This covers every population encoder and significance
  test, `population_peri_event_histogram`, `decode_session`,
  `decode_session_summary` and the `BayesianDecoder` methods. Previously,
  passing a plain list or `SpikeTrains` to `BayesianDecoder.fit` failed type
  checking.
- Predicting with an unfitted `BayesianDecoder` now explains that `fit()`
  returns a new decoder and shows the fix,
  `decoder = decoder.fit(spike_times, times, positions)`. The old message told
  users who had already called `fit()` to call it again.
- Rebinned environments load from files and dictionaries again, and rebinning
  preserves diagonal connectivity on small and sparse grids.
- Linear interpolation retains known values at active-bin centers and grid
  lines next to holes; missing corners with positive weight still produce NaN.
- Circular polar grids with one or two angular bins correctly exclude interior
  radial rings from their boundary. The circular flag also survives NWB saves;
  older NWB records without the flag retain their previous open-axis behavior.
- Type checkers report wrong arguments to environment methods, such as
  `env.bin_at("not an array")` or an unknown keyword; the fitted-state check
  previously hid every decorated method's signature. `plot_field` accepts a
  `matplotlib` `Colormap` as well as a colormap name.
- `subset()` of a grid keeps the parent's edges among the selected bins instead
  of reconnecting them by cell adjacency. A 4-connected grid read from NWB, or a
  saved graph with removed edges, previously came back with edges it never had
  (a 4-connected grid became 8-connected), changing geodesic distances and
  smoothing.
- `to_linear()` and `linear_to_nd()` on tracks read from NWB explain that the
  track graph is not stored and how to rebuild it, instead of requesting a bug
  report.
- The Euclidean `distance_to` refusal on polar environments no longer prints
  `()()`.
- Type checkers accept calls such as `env.smooth(field, bandwidth)` and
  `polar_env.to_dict()` on `Environment` and `EgocentricPolarEnvironment`;
  mypy previously reported "Invalid self argument".
- Polar `boundary_bins` treats a circular angular axis as wrapping: bins beside
  the ±π seam are interior, so a full circular grid's boundary is its innermost
  and outermost rings.
- `grid_cell_session` no longer permutes rows of its environment's
  `bin_centers` while shuffling grid-cell phases; the returned environment's
  centers matched neither its graph nor `bin_at`.
- Refresh active-bin lookup indices when rebuilding a masked polar layout, so
  angular seam edges and point lookup use the new mask.
- Keep the saved connectivity of environments read with `from_file`,
  `from_dict` or `read_environment` on their layout. Gradients and divergence
  work on 4-connected grids read from NWB, and `copy()` of a read-back
  environment keeps 4-connectivity and polar seam edges and arc lengths
  instead of reverting to the rebuilt layout's graph.
- Point dense-kernel and mesh-skew warnings at the scientist's call rather
  than library code.
- Correct spatial information and sparsity for missing data in NumPy and JAX,
  including per-neuron support normalization in population metrics. Observed
  zero activity remains distinct from missing rates.
- Correct missing-bin centering in spatial autocorrelation so zero lag is one
  and constant firing-rate offsets cannot change the correlogram.
- Whiten PCA scores before ICA assembly detection, handle null components, and
  compute explained variance for the recovered ICA components.
- Correct reverse explained variance to swap pre- and post-behavior periods
  while retaining the behavioral template.
- **Breaking:** `mutual_information` now computes discrete mutual information
  from a joint position-response histogram in bits per observation. Old rate-map
  calls raise migration guidance; use `information_per_second` for the previous
  Skaggs information-rate calculation in bits/second.

- Exclude unsupported training locations from fitted/session decoding and
  functional decoding of rate results, including silent bins, explicit priors
  and streamed summaries. Explicit raw-array decoding must supply the support
  prior separately; computational zero filling no longer supplies evidence for
  unobserved space in the fitted workflows.
- Preserve missing geodesic steps as NaN instead of indexing the last spatial
  bin with the outside-position sentinel. Report missing pre-decision/heading
  observations as NaN and expose `PreDecisionMetrics.is_valid`; missing evidence
  cannot produce a positive deliberation label.
- Warn when slicing aligned arrays loses boundaries between observation windows;
  document using original arrays with `epochs=` and half-open event cohorts.
  Correct epoch input forms and the home-range area recipe, and execute those
  recipes in documentation tests.

- Correct workflow guidance on raw-second occupancy thresholds and smoothing missing support, with executable occupancy examples.

- Clarify cell-screen thresholds and the scope of synthetic, biological and cross-package validation.

- Label decoding errors as in-sample and interpret sequence shuffle tests relative to their null. Refresh notebook outputs and synchronize the source and documentation copies.

- Preserve containment and inactive bins after affine environment transforms, including chained transforms, and retain polygon-region holes. Reject singular transforms that collapse bin geometry.
- Preserve generated unit-label provenance and spike-recording windows in NWB spatial-rate round trips (schema `2.3`), so reloaded maps retain their decoder pairing and coverage. Older `2.x` files remain readable with their existing defaults.
- Return `NaN` path progress when the current position is disconnected from the start, even if the goal is reachable.
- Compute video calibration scale from transformed axis lengths so rotations and reflections do not change the reported `cm_per_px`.

- Unit labels of mixed types keep their types: `unit_ids=[1, "u"]` no
  longer turns `1` into the string `"1"`. Result keys, indexed results,
  labelled spike groups and shuffle random streams all use the label as
  given, so a unit's seeded null is the same in single and population calls.
- **Behavior change:** spatial rates use only intervals whose two tracking
  samples both lie inside the environment. An interval ending in a dropout
  (NaN) or outside was previously kept in the occupancy while its spikes
  were dropped, biasing rates low (20% isolated NaN frames read a 5 Hz unit
  as 3.97 Hz); it is now excluded from spikes and occupancy alike, which
  recovers 5 Hz without imputing positions.
- The all-intervals-excluded, spikes-outside-tracking, out-of-bin and
  `min_occupancy`-masks-all warnings point at the user's calling line instead
  of a line inside neurospatial, for every rate family.
- `object_vector_cell_significance` and
  `egocentric_object_vector_cell_significance` build the polar grid and each
  frame's polar bin once per call instead of once per shuffle: about 3x
  faster (0.24 s to 0.08 s for 10 units, 20 shuffles, 60,000 samples) with
  identical results.
- Kinematic speeds treat a zero-length interval (duplicate timestamps) as
  undefined (NaN) instead of infinite, so `pre_decision_speed_stats`, goal
  approach rates and heading labels no longer absorb an `inf` or a
  divide-by-zero warning.
- Kinematic speeds from 1-D (linear-track) positions are the track speed.
  `pre_decision_speed_stats` previously broadcast a 1-D difference against
  the time steps and returned an unrelated number.
- **Breaking:** `Environment.bin_center_of` raises `BinIndexOutOfRangeError`
  for indices outside `[0, n_bins)`, like the graph queries. Negative indices
  previously wrapped silently to the last bins, and indices past the end
  raised NumPy's `IndexError`.
- `DecodingSummary.plot` breaks its entropy and MAP lines at recording gaps
  instead of drawing a straight segment across the pause.
- neurospatial exceptions survive pickling, so errors raised in worker
  processes reach the caller with their original message and attributes;
  previously several failed to unpickle or repeated their message.
- `SimulationSession` checks that `times` and `positions` have one row per
  sample and that `ground_truth` is keyed by exactly the `unit_ids`, so
  relabeling units with `dataclasses.replace` must re-key `ground_truth` too.
  Duplicate `unit_ids` are rejected, since two cells sharing a label would
  both be validated against one ground truth.
  `NWBUnits` checks that `unit_ids` and `obs_intervals` align with
  `spike_times`.
- `ObjectVectorRateResult` and `ObjectVectorRatesResult` reject a
  `direction_frame` other than `"allocentric"` or `"egocentric"`; plots
  previously drew any other value as egocentric.
- `spatial_view_cell_significance` computes the gaze geometry once per
  call instead of once per shuffle. With `gaze_model="ray_cast"` on 3,000
  samples, 10 shuffles drop from 6.95 s to 0.64 s with identical observed
  scores, null scores and p-values.
- Object-vector and egocentric `method="binned"` rates keep bins whose
  occupancy equals `min_occupancy`, as every other rate path does, and warn
  when `min_occupancy` masks every occupied bin.
- `ShuffleTestResult` stores `null_scores` as a read-only copy, and its
  p-value documentation names the finite-null denominator the significance
  functions use.
- `DecodingResult(...)` checks that the posterior is 2-D with one column
  per `env` bin and that `times` has one entry per posterior row, instead of
  silently mapping columns to the wrong bin centers. The `times` checks that
  `to_xarray()` used to apply now fire at construction.
- Smoothing, `gradient`, `divergence` and `heat_kernel_wavelet_basis` on a
  non-grid environment read from NWB explain that the round trip does not
  restore cell geometry and name the original layout, instead of advising a
  factory method the user never skipped.
- `BayesianDecoder.fit` (and the session decoders that build an encoding
  model) raise `ValueError` when the speed, gap, window and `min_occupancy`
  gates leave no occupied bin, instead of returning a model that decodes
  every time bin as a uniform posterior.
- `read_units` reads files in which a unit has no `obs_intervals` rows (a
  unit that was never observed); that unit's coverage is an empty `(0, 2)`
  array, so the shared `spike_window` is empty unless it is excluded with
  `unit_ids=`.

- Center continuous posterior image columns on decoder timestamps, preserving MAP/actual overlays, gapped index clocks and explicit extent overrides. Two-column plots use their timestamp spacing; a single column has a documented 1-second display width, with no changes to posterior arrays or clocks.

- Plot native 1D rate maps as labeled lines over physical bin coordinates, including singular/population results and NaN breaks. Existing graph-track and 2D plotting paths are retained; rate arrays are unchanged.

- Name the current `spike_times` keyword in simulation validation's missing-input diagnostic.

- Name nonnumeric times/positions together in shared conversion errors, retaining shape/order problems from the convertible argument and providing Why/Fix guidance without changing valid arrays.

- Share one swap-aware times/positions validator across encoding and environment trajectory APIs. Timestamp shape, finiteness, ordering and sample-count problems are reported together with a corrected call; missing position samples remain supported.

- Explain invalid circular-shift windows with a valid `windows=` call, preserving all row/shape problems from shared interval normalization.

- Resolve heading interpretation thresholds through `HEAD_DIRECTION_THRESHOLDS`, matching the predicate and batch screen while preserving the default text and positional option.

- Align place shuffle windows with inferred speed gates and 1-D trajectory normalization, preserving retained null spike counts. Validate object-vector metric choices before coordinate construction in both frames, with shared public diagnostics.

- Validate required environments before constructing place/view shuffle windows, so missing environments receive the encoder diagnostic and a corrected call. Object-vector Euclidean significance continues to accept `env=None`.

- Normalize allocentric object bearings exactly like zero-heading egocentric bearings at direction-bin boundaries, and make invalid-environment guidance omit headings for allocentric calls. Result help consistently describes the recorded frame.

- Require the documented spatial-information threshold for every place, grid and border label. In the seeded 10-minute noise example, erroneous border labels fall from 19/20 to 0/20; label precedence and threshold values are unchanged.

- Honor requested duration in lap-based sessions, including linear-track and T-maze conveniences. Keep every one-way traversal and fixed pause on a shared half-open recording clock, derive traversal speeds from available time, and reject infeasible durations with guidance. Direct speed-driven lap trajectories and other simulation methods are unchanged.

### Fixed — documentation

- Document singular/population table parity, readable column order, units/threshold metadata and singular xarray identity. The quickstart covers native 1D rate plots; animation guidance explains explicit overwrite opt-in and the current HTML numeric-colorbar limitation with an executable static-scale/timestamp-label recovery. Posterior plotting help records the centered continuous and short-clock edge conventions.

- Include required unit labels in the manual `SimulationSession` constructor example.

- Teach explicit simulator/NWB holder attributes and a complete file → selected epochs → population fields → decoder → summary/overlay workflow. A synthetic HDF5 example executes the published NWB recipe after file close with physical units, nondefault unit IDs and two analysis epochs; synchronized tutorials preserve the simulation-duration contract.

- Preserve the existing shared-validator NumPy examples and parameter sections while adding timestamp/position diagnostics.

- Teach explicit tracking arrays, typed precomputed-rate and count-array decoding handoffs, and one retained event cohort across gap-aware PSTHs, rasters, regressors and positioned tables. Keep event identifiers and selection masks visible, explain each helper's existing edge closure, and synchronize the updated tutorials.

- Correct both decoder tutorial posterior overlays to use spatial bins and the MAP line's plotted time coordinates. Synchronized examples and an executable continuous/gapped-clock recipe preserve physical coordinates for accuracy metrics and separate position plots.

- Explain graph linearization as geometric coordinates rather than direction separation. The synchronized track tutorial and an executable graph/trial recipe use explicit direction labels and recover separate planted field centers within one bin.

- Distinguish standardized assembly activity and EV/REV effect sizes from calibrated significance, document controlled REV correctly, and explain that selected dimensions can have no thresholded core members. Statistical calculations are unchanged.

- Fix the README's simulated-field peak using a complete 5 cm sampling grid and the result's NaN-aware peak lookup. Reference examples use canonical graph, visibility, region, and immutable-data APIs; expected gotcha errors are checked with markers.

### Documentation

- Add a [simulated mazes page](https://edeno.github.io/neurospatial/user-guide/simulated-mazes/) that shows every maze in `neurospatial.simulation.mazes` at true scale, drawn from the package at each docs build, with each maze's source, default size and named ports and boxes.
- Add a [population analysis guide](https://edeno.github.io/neurospatial/user-guide/population-analysis/) organized by scientific question: place-field coverage and place-cell screens, remapping between conditions, cell assemblies and their reactivation during rest, and pointers to decoding. It maps each question to its module, since coverage and remapping tools live in `neurospatial.encoding` while assembly and reactivation tools live in `neurospatial.decoding`. Its examples run as tests on simulated recordings with planted answers.
- `compute_turn_angles` and `compute_trajectory_curvature` describe what
  they compute for positions with more than two columns: the cross product
  uses x and y but the dot product uses every column, so the angle is neither
  the horizontal-plane nor the 3-D angle; pass `positions[:, :2]`.
  `compute_turn_angles` states that it drops repeated positions first, so its
  output is shorter than the input and not aligned with the frames, and its
  formula now has the sign the code uses (positive is a left turn).
  `compute_trajectory_curvature` states that it returns turning angles in
  radians per frame, not geometric curvature; use `compute_planar_curvature`
  for 1/length. Outputs are unchanged.

- Fix renamed phase-precession imports in executable examples and move the spatial adapter test normalizer import to its owning private module and distinguish independently standardized assembly activation from reactivation strength on a shared template-normalized projection scale.

- Update root/domain imports and hard-break migration guidance, and make population covariance APIs discoverable from the API index. Add an executable simulation → encoding recipe with separate decoding and population-statistics branches, one shared unit selection and explicit baseline-controlled EV/REV interpretation.

- Document recording-window metadata on the spatial result classes now exposed at the root; their existing GLM diagnostics and constructor fields are covered by the public docstring checks.

- Clarify that the head-direction MVL screen weights firing rates and its Rayleigh test weights spike counts, with a rate-times-occupancy fallback. The numerical Rayleigh calculation is unchanged.

- Update cell-criterion migration, README/quickstart, API references, glossary and neuroscience guidance. Execute six new flagship docstrings and synchronize the view, heading and object-vector tutorials; the object-vector tutorial reports its estimator/criterion and adds seeded shuffle results alongside an explicit place-cell control.

- Document finite-count information bias and the measured noise-screen results in every cell predicate, field detector and batch classifier. Explain occupancy bias in Rayleigh tests weighted by spike counts, circular-shift assumptions and the need for calibrated publication verdicts; retain the uniform-spike example and show its shuffle rejection.

- Teach allocentric and egocentric object-vector analysis separately in the guides, migration notes, glossary and synchronized tutorial. Public examples record the frame and use the appropriate heading-free or heading-required call; executable docstrings cover the new APIs.

- Document marker-based pytest checks and current first-run calls. Publish the changelog from one canonical source, preserving copy-only notes and consolidating duplicate release headings.

### Removed

- **Breaking:** remove `Session`, `load_session` and `neurospatial.recording`, plus the unused `PositionLike` trajectory adapter and `validate_simulation`'s raw keyword form. NWB component readers and simulator holders expose arrays for explicit analysis calls; pynapple conversion still returns `(times, positions)`.

- **Breaking:** remove the image-mask `bin_size` keyword shim and both view-result `peak_view_location` methods. Use `pixel_size` and the shared `peak_location()`/`peak_locations()` accessors.

- **Breaking:** remove root decoder/binner, spike-container and epoch-selection re-exports; import them from their domains. Drop public normalizers, event validators, animation internals/protocols, duplicate calibration and renderer helpers, and cache plumbing. Delete the probability-space Poisson wrapper, `integrated_absolute_rotation`, `Affine3D`, `SpikeOverlay` and surrogate compatibility imports.

- Remove the superseded public API curation plans and the test pinning the old root export list; the public API snapshot replaces that export contract.

- Remove the deprecated `detect_cell_types`, `detect_hd_cells`, `detect_view_cells` and `detect_ovcs` methods; use `label_cell_types` or `classify`.

- Remove the deprecated region-crossing positional order. Use `detect_region_crossings(position_bins, times, env, region_name="home")`; `region_name` is required and keyword-only.

### Added — executable documentation

- Require function inputs to be documented under Parameters or Other Parameters; only class constructors may also use Attributes.

- Install widget support in the headless module-doctest CI job so the newly executable widget example runs there too.

- Execute Markdown examples using adjacent `docs-test` markers, cumulative reader state for README/quickstart, fresh seeded blocks for reference fragments, and restored animation setup patches. Replace the indexed snippet manifest and subprocess helper with default pytest coverage.

- Execute flagship docstrings, including NWB geometry and position examples, with only display/video calls skipped. Module doctests write outputs in temporary directories; the NWB workflow enforces its examples separately.

- Check public docstring sections and constructor inputs, and complete the missing examples and parameter documentation.

### Changed — errors that teach

- Corrected-call guidance includes each encoder's and decoder's required arguments and all animation backends. Population egocentric validation reports coordinate and length problems together, and malformed peri-event window bounds fail with guidance before alignment.

- Region fixes show list-valued `end_regions` and handle missing names without a conversion error. Zero-rate posterior errors distinguish all-negative-infinity likelihoods from corrupt NaN inputs.

- Warn visibly when `bin_size` covers every data axis or a peri-event window exceeds 60 seconds, with units and corrected values. Large-grid warnings are now `UserWarning` instead of hidden `ResourceWarning`; the existing hard memory ceiling is unchanged. Length-1 bin-index arrays explain how to unwrap `bin_at` output before a graph query.

- First-run factory, graph-query, encoding, decoding, peri-event, animation and file errors give concrete corrected calls. Segmentation and boundary regressors raise `RegionNotFoundError` with the caller's region argument and available names; NWB readers and direction-label lookups name their corrected arguments.

- Replace `HOW:` labels with `Fix:` in diagnostic messages. Shared timestamp, spike and trajectory validators name their caller, collect all input problems, detect swapped arrays, and check coordinate dimensions before binning. A non-Environment first argument now raises `TypeError` with a corrected call.

- Add `NeurospatialError` as the common base for library exceptions while retaining their standard Python bases. `RegionNotFoundError` also supports `except ValueError` and prints an unquoted `Fix:` line with a suggested region name.
- **Breaking:** raise `BinIndexOutOfRangeError` for graph-query bin indices (formerly `IndexError`; it subclasses `ValueError`, not `IndexError`, so `except IndexError` no longer catches it), `LayoutNotBuiltError` for unbuilt layouts, and `IncompatibleEnvironmentError` for mismatched environment dimensions or decoding bins.

### Changed — behavior analyses respect recording gaps

- Timestamp-based heading rejects malformed position shapes before velocity
  division, preventing a 1-D trajectory from broadcasting into a square matrix.
  The error names the shape and supplies an aligned x/y-coordinate fix.
- Timed home ranges omit bins with zero observed dwell, including at
  `percentile=100`, so rounding in cumulative percentages cannot include an
  isolated sample's bin. Untimed visit counts retain their previous meaning.
- The 13 kinematic/event entry points expose `max_gap=0.5` and `epochs=None`:
  `heading_from_velocity`, `pre_decision_heading_stats`,
  `pre_decision_speed_stats`, `head_sweep_from_positions`,
  `heading_direction_labels`, `compute_path_efficiency`,
  `instantaneous_goal_alignment`, `goal_bias`, `approach_rate`,
  `compute_goal_directed_metrics`, `compute_trajectory_curvature`,
  `compute_home_range`, and `events.add_positions`. Pre-decision and VTE
  composites use their existing window keywords for kinematics too. Examples
  and notebook pairs now pass timestamps to `heading_from_velocity`.
- Speed statistics, approach rates, direction labels, head sweeps, trajectory
  curvature and home-range dwell respect `max_gap` and `epochs`; goal and VTE
  composites forward the same windows. IdPhi sums runs without joining their
  headings, and the two-epoch dwell totals 200 seconds instead of charging the
  pause to a bin. Entirely excluded speed windows return NaN without reduction
  warnings. Samples outside runs have NaN curvature and stationary labels.
- **Breaking:** `heading_from_velocity(times, positions)` replaces scalar `dt`, validates
  finite, strictly increasing aligned timestamps, and computes velocity,
  smoothing and circular interpolation separately per observed run. The
  measured 1,911.44 cm/s teleport no longer produces a heading across the pause.
  Isolated samples and runs without moving anchors have NaN headings.
  Shared heading statistics, goal alignment and simulation callers use actual
  timestamps. Smoothing bandwidth retains its existing units of samples.
- `events.add_positions` accepts `max_gap` and `epochs`, interpolating only
  inside closed observed-run spans. Events in pauses, on isolated samples or
  outside the tracked span now receive NaN coordinates; extrapolation ends.
  Events exactly at either observed run endpoint retain that sample's position.
- Kinematic interval velocity masks unobserved intervals with NaN, preserving
  interval alignment and position-units-per-second measurements.
- All 16 segmentation and sequence entry points now expose keyword-only
  `max_gap=0.5` and `epochs=None`: `detect_region_crossings`,
  `detect_runs_between_regions`, `segment_by_velocity`, `detect_laps`,
  `segment_trials`, `detect_goal_directed_runs`, `running_direction_labels`,
  `detect_boundary_crossings`, `extract_pre_decision_window`,
  `compute_pre_decision_metrics`, `compute_decision_analysis`,
  `compute_vte_trial`, `compute_vte_session`, and `Environment.bin_sequence`,
  `bin_sequence_with_runs`, `transitions`. Use `max_gap=None` to disable the
  gap gate for intentionally coarse sampling; `epochs` still applies.
- Position-only analyses warn when `max_gap` or `epochs` exclude every
  interval, for example tracking sampled more slowly than 2 Hz under the
  default `max_gap=0.5`. The warning names the active gate, reports the median
  sampling interval and points at the calling line, so an empty or all-NaN
  result is no longer indistinguishable from a measurement.
- Pre-decision extraction, metrics, composite decision analysis and trial/session
  VTE accept `max_gap` and `epochs`. Pre-decision samples come only from the
  observed run containing the entry time; entries outside every run return an
  empty window. The pause example retains five post-resumption samples instead
  of ten spanning 1000.9 seconds. Session VTE still respects the trial start.
- Runs, trials, velocity epochs, laps, goal-directed candidates and decision
  boundary crossings accept `max_gap` and `epochs` and analyze each observed
  run separately. The measured 98.5→1100 s run and 0→1100 s trial are no longer
  marked successful across a pause, the 98.1→1100 s movement epoch is clipped,
  and the 88.6→1108.6 s region lap and 599.95 s boundary crossing disappear.
  Auto laps keep the first 10% of the whole input as their template. Running
  direction labels forward the same windows and retain one label per sample.
- `detect_region_crossings` accepts `max_gap` and `epochs`, and detects entries
  and exits separately within observed runs. A first post-pause target sample
  no longer invents an entry at 1100 s. The contiguous detector keeps its
  existing crossing timestamps and region-boundary handling.
- `Environment.bin_sequence` and `bin_sequence_with_runs` accept `max_gap`
  and `epochs`, drop samples that touch no observed interval (including
  singleton inputs), and split same-bin runs and deduplication at recording
  breaks. Original run indices and lengths stay aligned with the input.
  Empirical `transitions` gates every intervening interval in a lagged pair;
  the two-epoch fixture gives 9,998 one-step and 9,994 lag-three pairs. Raw
  bin-only transitions retain their previous behavior without a time gate.
- Empirical transitions return a zero CSR matrix when every pair is excluded
  by gaps or epochs, including lagged pairs under the default adjacency filter.

### Changed — decoding and peri-event histograms respect recording gaps

- Peri-event counts use original spike times against absolute event-shifted
  edges, preserving inclusive starts and exclusive stops at nonzero and Unix
  timestamps. The shared precision guard rejects widths that the absolute
  clock cannot represent, with an origin-shift fix for spike/event times.
- Peri-event histograms share the decoding edge and count helpers: every bin
  is half-open and stays inside its requested window. Spikes at the last
  whole-bin edge are excluded, and large timestamp offsets use relative
  rounding instead of an absolute `1e-9` epsilon.
- Conflicting `epochs` and explicit bounds in `bin_spikes_in_time` report
  the argument conflict with separate `Why:` and `Fix:` lines.
- Single-unit and population peri-event histograms accept `epochs` and
  `spike_window`, keeping only events whose entire analysis window is observed.
  Means and SEM use retained events, and results, child results, plots and
  summaries carry `n_events_dropped`. With neither window supplied, all events
  remain eligible; partial drops add no warning.
- Full and streamed decoding results record `spike_window` and
  `spike_window_assumed`, including summaries and NetCDF-compatible xarray
  attributes. Attaching session metadata preserves the single posterior
  allocation; public construction and replacement still copy input arrays.
- Posterior heatmaps with detected recording breaks use time-bin indices and
  dashed gap markers, preserving visible separation instead of stretching
  bins across a pause. Contiguous and single-bin results keep time axes;
  two timestamps alone cannot distinguish a gap from a larger bin width.
- **Breaking:** `BayesianDecoder.fit(epoch=...)` is replaced by keyword-only `epochs` and
  `spike_window`. Training masks the original arrays instead of concatenating
  epoch slices, preserving aligned speed samples and unit identities.
  `predict`, `predict_summary`, and `score` forward the same window keywords
  and the decoder's configured `max_gap` to observed-run decoding.
- `decode_session` and its streamed summary accept `epochs` and
  `spike_window`, and form bins only within observed sample runs. No posterior
  is invented inside a tracking pause. Decode bins retain immobility and
  out-of-bounds periods; speed/bounds restrict encoding only. Full and streamed
  paths use the same half-open edges and counters, including run breaks.
- `bin_spikes_in_time` accepts `epochs=` and tiles each normalized window
  independently. Shared decoding helpers count only half-open bins and clamp
  their edges to window stops. Final-edge spikes are no longer counted, and
  floating-point rounding uses timestamp-relative slack instead of an absolute
  `1e-9` epsilon (which lost a bin near `1e9` seconds). Partial trailing bins
  are dropped, and unrepresentable bin widths raise with an origin-shift fix.

### Changed — recording gaps and time windows in rate maps

- The three frame-family cell predicates propagate invalid `epochs` and
  `spike_window` diagnostics, including combined argument problems and
  `Why:`/`Fix:` guidance, instead of silently classifying malformed inputs
  as `False`. Each analysis still normalizes the windows once.
- Directional, view and egocentric encoders record the normalized
  `spike_window` on singular, population and zero-unit results. Population
  indexing/iteration preserves it, and xarray exports include the assumption
  as an integer and explicit windows as a flat array for NetCDF round-trips.
- `compute_directional_rates`, `compute_view_rates`, and
  `compute_egocentric_rates` share the population-silence heuristic: with no
  `spike_window`, at least five units silent for at least 60 seconds within
  a tracked run produce one warning. The scan respects gaps and epochs,
  includes leading and trailing silence, and ignores invalid directional,
  view or polar bins; silence is not proof of recording coverage.
- `compute_directional_rate(s)`, `compute_view_rate(s)`,
  `compute_egocentric_rate(s)`, `is_head_direction_cell`, `is_spatial_view_cell`,
  and `is_object_vector_cell` accept keyword-only `max_gap`, `epochs`, and
  `spike_window`. They parse windows once and apply one shared analysis mask
  across units, including empty populations. Directional, view and egocentric
  rates now recover a 5 Hz synthetic rate across a 1000-second recording pause
  instead of charging the pause to a single bin. In an unsmoothed example,
  pooled directional/egocentric rates rise from 0.833 Hz to 5.001 Hz and view
  rates from 0.717 Hz to 4.916 Hz; no bin absorbs the 1000-second pause.
- Directional, view and object-vector rates warn, like spatial rates, when
  the gates exclude every interval (for example `epochs` in milliseconds) or
  when more than half of the spikes fall outside the tracked time (for
  example `spike_times` in milliseconds), instead of silently returning an
  empty or truncated map.
- Directional, view and egocentric binning helpers use one interval mask for
  both spike counts and occupancy. Their default `max_gap=0.5` excludes
  recording pauses instead of charging them to one bin, and their normalized
  `epochs` and `spike_window` keywords restrict the same intervals on both
  sides. **Behavior change:** a spike at `times[-1]` is no longer counted;
  the final sample starts no half-open interval.
- Malformed numeric attributes on IntervalSet-like windows now report the
  window argument, conversion problem, `Why:` and `Fix:` together, without
  hiding invalid values in the other time-window argument.
- `compute_spatial_rates` warns once when at least five units are all silent
  for at least 60 seconds of continuously tracked time and no `spike_window`
  was supplied. This recording-outage heuristic includes leading and trailing
  silence and rest, but never combines silence across untracked pauses;
  an explicit window suppresses it. Its absence does not prove coverage.
- Every rate result exposes `spike_window` and the read-only
  `spike_window_assumed` flag in `summary()`. Spatial encoders record the
  normalized acquisition windows, preserving them when indexing a population
  and in direction-conditioned place fields. Spatial population xarray exports
  store the assumption as an integer and supplied windows as a flat array,
  so both round-trip through NetCDF. Frame-family encoders now record their
  acquisition windows as well.
- **Breaking:** `behavior.in_epochs`, `restrict`, and `restrict_spike_trains` share the
  same window parser as spatial analyses. Nested sequences always describe
  `(n, 2)` rows; parallel `(starts, ends)` arrays are no longer an input form,
  and a tuple or list of two 1-D NumPy arrays raises (naming
  `np.column_stack([starts, stops])`) instead of being read as two rows.
  Overlapping or touching rows merge, zero-width and empty window sets raise
  with a fix, and `epochs=None` leaves data unrestricted. Point membership
  still uses the requested `closed=` setting on the normalized windows.
- Spatial rate functions, `is_place_cell`, and `compute_directional_place_fields`
  accept `epochs=` and `spike_window=`. One shared analysis mask excludes the
  same intervals from spike counts and occupancy, including GLM and empty
  populations. Direction-labelled runs use epochs instead of concatenated
  samples, removing artificial occupancy across breaks (1.6 s instead of
  1.9 s in a repeated-label example).
- **Behavior change:** with `max_gap=None`, intervals starting outside the
  environment now exclude their spikes as well as their occupancy. A spike
  exactly at the last position timestamp, `times[-1]`, lies outside all
  half-open sampling intervals and is no longer counted; it is reported as
  time-dropped.
- `Environment.occupancy` accepts `epochs=` as half-open windows in seconds.
  It excludes intervals that cross window boundaries for both start and
  linear time allocation, interval counts, and smoothed occupancy.

### Fixed — numerical and I/O corrections

- **Behavior change:** `pre_decision_heading_stats` now excludes samples below
  `min_speed` using the same uninterpolated velocity and speed as goal
  alignment. On an east/stop/north path, circular variance and resultant length
  are 0.2929 and 0.7071 (formerly 0.1849 and 0.8151 from stationary headings).
  The all-stationary result remains `(0.0, 1.0, 0.0)`.

- **Behavior change:** `instantaneous_goal_alignment` now returns NaN for
  samples below `min_speed`, and `goal_bias` averages moving samples only.
  On an east/stop/north path, all 30 stopped samples are excluded and
  `goal_bias` is 0.5055 (formerly 0.5862 from interpolated stationary headings).
  Fully stationary trajectories still return NaN without raising.

- **Behavior change:** `heading_from_velocity` and `heading_from_body_orientation`
  interpolate missing or low-speed headings along the shorter arc, uniformly
  in angle. Near a 180° turn, filled headings formerly snapped toward the
  endpoints (errors up to 0.785 rad) because interpolation followed the chord.
  Antipodal turns follow the sign of the stored angle difference; unmasked
  NaN headings no longer contaminate neighboring filled samples.

- **Behavior change:** `heat_kernel_wavelet_basis` now uses the finite-volume
  diffusion generator, scaled by squared bin spacing. On uniform Cartesian
  grids its standard deviation is `sqrt(2 * scale)` bins at every bin size
  (scale 1 formerly spread 2.77, 3.91, and 6.17 bins at sizes 1, 2, and 5).
  Layouts without finite-volume geometry now raise `NotImplementedError`
  with a fix. `chebyshev_filter_basis` keeps its graph-hop locality and
  distance-weighted, spectrally rescaled operator.

- **Behavior change:** `gradient`, `divergence`, and
  `compute_differential_operator` now use the finite-volume cell geometry of
  `env.smooth`: gradient divides by edge length, and divergence weights face
  flux by cell volume with positive values at sources. For `f=x`, gradients
  are 1 at bin spacings 1, 2, and 4 (formerly 1, 2.83, and 8);
  `div(grad(x²+y²))` is 4 in grid interiors (formerly -15.31, -122.51,
  and -980.08). The Laplacian has the continuum sign and units Hz/cm² for
  rates in Hz and positions in cm. Layouts without finite-volume geometry,
  including NWB-reconstructed environments, now raise `NotImplementedError`
  with a fix instead of returning physically inconsistent derivatives.
- `decode_position` (and every decoder built on `normalize_to_posterior`)
  floored the prior at `1e-10`, so a bin with zero prior could still win the
  posterior given a large enough likelihood (for example a MAP in an excluded
  bin with posterior `0.999998`). Zero-prior bins now get exactly zero
  posterior, small positive priors are no longer floored, and the
  `handle_degenerate="uniform"` fallback spreads mass only over bins with
  positive prior (NaN when the prior has none).
- `theta_phase` used a transfer-function Butterworth band-pass that is
  numerically unstable for a narrow theta band at typical LFP sampling rates:
  on a clean 8 Hz sine the phase was off by ~1.56 rad at 2-5 kHz and all-NaN
  at 10 kHz and above. It now filters with second-order sections
  (`sosfiltfilt`); the phase error is below 0.01 rad at 2-30 kHz.
- `circular_linear_correlation`, `circular_circular_correlation` and
  `circular_basis_metrics` computed p-values as `1 - cdf`, which cancels to
  exactly `0.0` for strong effects (below about `1e-16`). They now use survival
  functions, so a strong effect reports its true tiny p-value (for example
  `exp(-500)` for a perfect circular-linear correlation over 1000 samples).
- `Environment.from_grid_mask` (and every `MaskedGridLayout`, including
  `env.subset`) accepted nonuniform, decreasing, duplicate or non-finite
  `grid_edges`, then reported wrong bin sizes (for example `[-1, -1]` or
  `[0, 0]`) and used one width per axis for cell volumes and diffusion. It now
  raises `ValueError` naming the axis unless the edges are finite, strictly
  increasing and uniformly spaced (to within float rounding), and raises when
  coordinates are so large that float64 cannot resolve the bin width, with a fix
  to subtract an origin offset.
- **Behavior change:** `BayesianDecoder.predict`, `predict_summary` and `score`
  passed spike trains to the encoding models by position even when both the fit
  and the predict input were labelled, so a reordered or different pynapple
  `TsGroup` silently paired each unit's spikes with another unit's model. When
  both the fit (a labelled group, or `unit_ids=` at construction) and the
  predict input carry labels, trains are now matched by label in any order, and
  a label mismatch raises `ValueError` listing the missing and unexpected
  labels. Otherwise trains are still paired by position, and a unit-count
  mismatch now raises a `ValueError` that says so (previously a Poisson
  likelihood shape error). A predict input that repeats a label raises.
- `compute_directional_rates`, `compute_view_rates` and
  `compute_egocentric_rates` mis-read a pynapple `TsGroup` (it was coerced as
  one train, giving one unit labelled `0`). They now accept it like
  `compute_spatial_rates`: one rate map per unit, with the group's index as
  `unit_ids`.
- **Behavior change:** passing `unit_ids=` together with a labelled `TsGroup`
  silently replaced the group's labels, so in `compute_spatial_rates` a group
  keyed `[10, 20]` with `unit_ids=[20, 10]` attached unit 10's spikes to label
  20. All four population encoders now raise `ValueError` listing both label
  sets unless `unit_ids` equals the group's index.
- **Behavior change:** repeated `unit_ids` were accepted (for example
  `compute_spatial_rates(..., unit_ids=[5, 5])`). Every place that takes
  `unit_ids` now raises `ValueError` naming the repeated labels: the population
  encoders, `population_peri_event_histogram`, the `BayesianDecoder`
  constructor and `fit` (fitted labels) and `predict` input labels, and
  population result constructors (including `summary_table(unit_ids=)`
  relabelling). `SpikeTrains` already rejected them.
- **Behavior change:** `to_pynapple` passed unsorted timestamps to pynapple,
  which sorts the times without reordering the values, so
  `to_pynapple([0, 2, 1], [10, 20, 30])` returned `t=[0, 1, 2]`,
  `d=[10, 20, 30]` (each value paired with another sample's time). It now
  raises `ValueError` for unsorted, repeated or non-finite timestamps, naming
  the first offending indices, and for a `columns` list whose length does not
  match the value columns (pynapple silently renamed them `0, 1, ...`). These
  checks run before pynapple is imported.
- `DirectionalRatesResult.to_xarray()` wrote `attrs["bandwidth"] = None` for
  unsmoothed results (`bandwidth=None`), so `Dataset.to_netcdf()` raised
  `TypeError`. The attribute is now omitted when no smoothing was applied, as
  for spatial results.
- `read_environment` estimated the bin sizes of reloaded non-grid environments
  (graph tracks, hexagonal, triangular mesh) from the nearest neighbour's
  *index* instead of its distance: a Y-track with 2.94 cm² bins came back with
  1640.25. The estimate now uses the median nearest-neighbour spacing.
- Writing a non-grid environment (graph track, hexagonal, triangular mesh) to
  NWB and reading it back lost its geometry: bin sizes were re-estimated
  (2.94 became 8.68 on a Y-track), `grid_edges` came back `None`, and every
  edge's direction `vector` was reversed (81 of 81 on the Y-track). The NWB
  environment schema is now 1.1: it stores the exact bin sizes and graph grid
  edges, and writes each edge so its vector round-trips. Schema 1.0 files
  still read, with estimated bin sizes.
- **Behavior change:** `DecodingResult` kept a reference to the caller's
  posterior and cached `map_estimate` and the other derived properties, so
  editing that array in place (or reassigning `result.posterior`) left the
  cached values stale (for example a MAP of bin 0 while `posterior.argmax`
  was bin 1). `DecodingResult` is now frozen, and its constructor stores
  read-only copies of `posterior` and `times`. Use
  `dataclasses.replace(result, posterior=new)` for a modified result.
  `decode_position` hands over its freshly computed posterior without a copy.
- **Behavior change:** `to_linear` returned wrong positions on graph
  environments whose `edge_order` differs from `graph.edges()` order, such as
  `Environment.maze("w", ...)`: on a W maze with 50 cm segments, `(75, 0)` on
  the base mapped to 175 instead of 75 and `(0, 40)` on the left arm to 114.03
  instead of 140, and about 38% of on-track points disagreed with `bin_at`.
  `track_linearization` looks a point's nearest segment up by its `edge_id`
  attribute but finds it by its position in `graph.edges()`. Graph layouts now
  linearize a copy numbered in `graph.edges()` order, so `to_linear` returns
  along-track distance for `from_graph`, `maze`, `linear_track` and reloaded
  environments. Any `edge_id` on an input graph is ignored, and the caller's
  graph is not modified.
- **Behavior change:** polar tuning plots were drawn mirrored relative to the
  library's angle conventions. `plot_head_direction_tuning` and
  `plot_circular_basis_tuning` drew 0 at the top and clockwise, so a
  North-preferring (π/2) cell pointed East; they now draw angles as in the
  arena, 0 = East (right), π/2 = North (up), counter-clockwise, and reset a
  caller-supplied polar axis to that orientation. `plot_object_vector_tuning`
  drew +π/2 (left of the animal) on the right; it keeps "ahead" at the top
  and now draws left on the left.
- **Behavior change:** `read_position`, `read_head_direction` and `read_pose`
  returned an NWB series' *stored* values and ignored its `conversion` and
  `offset`, which NWB defines as the map to `unit` (`data * conversion +
  offset`). A pixel series stored 0-500 with `unit="meters"`,
  `conversion=0.002`, `offset=0.1` came back as 0-500 instead of 0.1-1.1 m, and
  `environment_from_position` built a 500 × 500 environment. The readers now
  return values in the series' `unit` (head direction converts before the
  degree-to-radian step), and `lazy=True` raises `ValueError` for a series
  whose scaling is not the identity rather than returning unconverted handles.
  The NWB overlays inherit the fix. `environment_from_position` maps NWB unit
  names to the `Environment.units` registry, so pynwb's default `"meters"`
  becomes `"m"` (no unrecognized-units warning), and likewise `cm`, `mm` and
  `px`.
- **Behavior change:** `environment_from_position` silently set
  `env.units = "cm"` when the position series declared no unit (`unit=""`).
  It now emits a `UserWarning` naming the series and saying to pass `units=`,
  then still assumes `"cm"`. Passing `units=` skips the lookup and the
  warning.
- **Behavior change:** `population_peri_event_histogram` raised
  `AxisError: axis -1 is out of bounds` for a pynapple `TsGroup`, because it
  iterated the group (which yields unit keys, not trains). It now accepts a
  labelled group like the population encoders: one PSTH per unit, with the
  group's index as `unit_ids`. A `unit_ids=` passed with a labelled group must
  equal its index, or the call raises `ValueError` listing both.
- **Behavior change:** `compute_vte_session` cut each pre-decision window from
  the whole session, so a window reached back past the trial start into the
  inter-trial interval or the previous trial. A trial starting at 5.0 s that
  entered the decision region at 5.267 s got the window `[4.267, 5.267]` and a
  head sweep of 12.57 rad, all from movement before the trial; the trial's own
  straight run has 0. Windows are now clipped at the trial start, and
  `window_start` reports the clipped start. A trial left with fewer than 3
  samples before its entry is skipped, now with a `UserWarning` (it was
  skipped silently). `compute_vte_trial` is unchanged.
- **Behavior change:** `method="diffusion_kde"` (the default for
  `compute_spatial_rate(s)` and `smooth_rate_map(s)`) reported huge rates in
  bins far from all occupancy: a simulated 50 Hz place cell in a 40 s open-field
  session got 20,554 Hz in a corner the animal never approached, so the map's
  peak (and anything using it) landed there. Far from occupancy both smoothed
  densities fall to the diffusion operator's numerical accuracy (1e-6 of the
  largest value when its eigenbasis is truncated, float64 roundoff otherwise),
  and the ratio was noise over noise. Bins whose smoothed occupancy is within
  1000 times that accuracy of zero, relative to the largest in their connected
  component (typically 4-7 bandwidths from any occupancy), are now NaN, like
  other unsupported bins (`fill_value=` replaces them). The remaining rates
  match the exact dense kernel to within 1e-4 of the peak rate at bandwidths
  5-20.
- **Behavior change:** the simulators' default place-field width was
  `3 * mean(env.bin_sizes)`, but `bin_sizes` holds per-bin volumes (areas in
  2-D), so a 2-D grid with 2 cm bins got 12 cm fields and one with 5 cm bins
  got 75 cm fields. `PlaceCellModel(width=None)`, and through it
  `simulate_session`, `open_field_session`, `linear_track_session` and
  `tmaze_alternation_session`, now default to 3 × the bin spacing (the median
  bin length along a track, otherwise the median distance between neighbouring
  bin centres, which is `bin_size` on a regular grid): 6 cm at 2 cm bins, 15 cm
  at 5 cm bins. A one-bin
  environment now raises `ValueError` asking for `width=`. Likewise
  `validate_simulation`'s default `max_center_error` is 2 × the bin spacing
  (4 cm at 2 cm bins, previously 8 cm).
- **Behavior change:** `method="binned"` with `bandwidth > 0` had the same
  far-field problem: on a corridor visited only at x < 40 cm, with raw rates
  of at most 50 Hz, it reported 295,658 Hz at x = 104 cm (bandwidth 10) and
  237,467 Hz at x = 190 cm (bandwidth 20). Its smoothed rate is a ratio of
  two diffused sums, and far from every visited bin both are noise. Those
  bins are now NaN under the same rule as `diffusion_kde`; the remaining
  rates match the exact dense average to within 1e-4 of the peak rate.

### Added — `method="glm"`: penalized-Poisson GAM estimator (spatial only)

`compute_spatial_rate` and `compute_spatial_rates` gain a fourth estimator,
`method="glm"`: a batched penalized-Poisson generalized additive model that uses
the cached finite-volume eigenbasis as its smoothness-penalty basis. Occupancy
enters as a **log-offset** (never a denominator) and the smoothness penalty `λ`
is chosen by REML, so the fit returns **finite firing rates everywhere** —
including the low-occupancy and unvisited bins where the ratio estimators
(`diffusion_kde` / `gaussian_kde` / `binned`) produce `NaN`.

- **New keyword-only params** on `compute_spatial_rate(s)`: `penalty`
  (fixed `λ ≥ 0`; `None` → choose by REML) and `rank` (requested basis rank;
  out-of-range values are clamped, not rejected, to the effective rank reported
  via `result.rank`). These are **mutually exclusive** with the ratio-method
  params `bandwidth` / `min_occupancy` / `fill_value`, which now default to
  `None` (resolving to their historical `5.0` / `0.0` / preserve-`NaN`
  behavior). Combining a param with the wrong `method` raises `ValueError`.
- **New result fields** on `SpatialRateResult` / `SpatialRatesResult`:
  `coefficients`, `penalty`, `penalty_weights`, `rank`, `deviance`, `converged`,
  `n_iter`, `reml_objective` (all `None` for the ratio methods). `bandwidth` is
  `None` for glm. `summary_table()` gains the GAM scalar columns for glm results.
- **Spatial only.** `compute_view_rate(s)`, `compute_egocentric_rate(s)`, and the
  directional encoders keep their ratio-only `method` set (no `"glm"`).
- The default `method="diffusion_kde"` path is unchanged (byte-for-byte).

### Added — `method="glm"` through NWB persistence and the decoder

`method="glm"` is now usable end-to-end (encode → persist → decode), not just as
a standalone estimator.

- **NWB round-trip.** `write_spatial_rates` / `read_place_field` now persist a
  glm `SpatialRatesResult` **field-for-field**: the scalars `penalty` / `rank` /
  `n_iter` / `converged` / `reml_objective` and the `(rank,)` `penalty_weights`
  vector in the table's JSON metadata blob, and `deviance` `(n_units,)` plus
  `coefficients` (stored `(n_units, rank)`, transposed back to `(rank, n_units)`
  on read) as per-unit table columns. `bandwidth` is stored nullable (`None` for
  glm). Ratio-method results round-trip unchanged, with the GAM fields `None`.
  The spatial-rates schema version bumps `2.0 → 2.1` (glm-diagnostics addition);
  ratio tables are byte-identical to `2.0` apart from the version string. This
  **removes** the earlier `NotImplementedError` `write_spatial_rates` raised on a
  glm result. The clean-break contract still holds: pre-`0.9`
  `"smoothing_method"`-keyed tables do not read.
- **Decoder.** `decode_session`, `decode_session_summary`, and `BayesianDecoder`
  accept `method="glm"` and forward the glm knobs `penalty` / `rank` into the
  encoding step. `bandwidth` and `min_occupancy` are now **nullable** on all
  three (default `None`, resolving to the encoder defaults `5.0` / `0.0` for the
  ratio methods) so they can stay unset for glm. All three validate the
  method-specific params with the **same** validator the encoder uses, so a
  ratio param combined with `method="glm"` (or a glm param with a ratio method,
  or an out-of-domain `penalty` / `rank`) raises the identical `ValueError` at
  the decoder boundary. The ratio decode path is unchanged.

### Added — `method="glm"` optional float32 JAX acceleration

`compute_spatial_rate(s)(method="glm", backend="jax")` now routes the
penalized-Poisson fit + REML `λ` selection through an optional **float32 JAX
mirror** of the NumPy/SciPy core (installed via the `jax` extra; the base install
and `backend="numpy"` continue to run the float64 core). The float64 core remains
the correctness reference: the JAX path is a faithful mirror — same box
constraint `|B·γ| ≤ η_clip`, out-of-domain guard, and REML objective — cast back
to NumPy float64 at the boundary, so `SpatialRatesResult` diagnostics stay
float64 and the public return contract is unchanged.

- **Parity.** At a fixed `penalty` the float32 fit matches the float64 core to
  ~`1e-6` on the firing-rate map (relative L2 and relative error above a rate
  threshold). Under automatic REML it is a touch looser (float32 selects a
  slightly different `λ` near the broad objective minimum), approximately
  `~1e-3` in measured rate/λ comparisons and still scientifically identical.
- **Speed.** Markedly faster on populations — on a 400-bin, 30-unit, rank-60
  problem the **warm** JAX REML fit is ~40–60× faster than the NumPy path on the
  CPU backend (fixed reference workload, fixed seed). The **first** call on an
  unseen shape pays JIT compilation, so a one-off fixed-penalty fit can be slower
  than NumPy; the win is on warm/repeated fits and grows on GPU.
- **Kernel cleanup.** The constant-field warm start is constructed exactly from
  the MRF basis's leading component intercepts and shared across both backends
  and every REML evaluation, eliminating the basis-wide least-squares SVD
  (including its repeated NumPy REML cost). The JAX Newton step uses the SPD
  Hessian's Cholesky factorization and triangular solves rather than generic LU.
- **No new API.** Dispatch is driven entirely by the existing `backend=` keyword
  (`"numpy"` / `"jax"` / `"auto"`); there is no new user flag. JAX stays an
  optional extra (Linux/macOS).

### Added — `method="glm"`: per-neuron smoothing (`pooled=False`)

`compute_spatial_rate(s)(method="glm")` gain a keyword-only `pooled` flag
(default `True`, unchanged behavior). With `pooled=False` REML selects an
**independent smoothing penalty `λ_k` per neuron** instead of one shared `λ`, so
a sharp field is smoothed less and a broad one more. This is purely additive: the
`pooled=True` default is byte-for-byte identical to before apart from one new
scalar diagnostic (`reml_at_boundary`).

- **Cost.** `pooled=False` runs the REML search **once per informative unit**
  (~one REML per neuron), reusing the existing batched Newton fit per distinct
  `λ`; there is no separate per-neuron fast path.
- **Result fields become per-unit vectors.** On the automatic-REML path
  (`penalty=None`, a penalized basis, ≥1 spiking unit) `penalty` /
  `reml_objective` / `reml_at_boundary` widen to `(n_units,)` and a new
  `penalty_selected_by_reml` `(n_units,)` bool mask records provenance. A
  single-unit `compute_spatial_rate` call unwraps these back to scalars.
  `summary_table()` surfaces them; indexing a population result slices them.
- **Fixed penalty beats `pooled`.** Supplying `penalty=<float>` skips REML and
  records one scalar `λ` regardless of `pooled`. `pooled` is likewise a no-op at
  `penalty_rank == 0` (a shared-basis property, so `λ` stays a scalar `None`) and
  when no unit spikes (the all-zero-spike degenerate path, with **no** pooled REML
  run).
- **Zero-spike units** (whose per-unit `λ` is statistically unidentified) take
  the **pooled `λ` over the informative units** as a fallback, flagged
  `penalty_selected_by_reml=False` with `reml_objective=nan` (a documented
  sentinel); their field floors to the rate floor.
- **Boundary diagnostic.** The new `reml_at_boundary` field (scalar for
  `pooled=True`, `(n_units,)` for `pooled=False`, `None` when REML did not run)
  flags a `λ` selected **near** a REML search bound (within `5·xatol`): `λ` itself
  is weakly identified — its optimum may lie at or beyond the bound. The fitted
  field remains finite, but its sensitivity to `λ` should be checked. A single
  warning names the boundary side and the affected units (by their `unit_ids`);
  the applied `λ` is the finite value returned near the bound (the interval is
  never expanded).
- **Validation.** `pooled` is a strict `bool` (rejects `"true"` / `1` / `0` /
  arrays / `None`) and **glm-only** (`pooled=False` with a ratio method raises;
  `pooled=True` with one is the harmless default).
- **NWB.** The spatial-rates schema bumps `2.1 → 2.2`: `pooled` and a scalar
  `reml_at_boundary` join the GAM metadata blob, and the per-unit
  `penalty` / `reml_objective` / `reml_at_boundary` / `penalty_selected_by_reml`
  vectors are persisted as table columns when present. A schema-`2.1` file with
  no `pooled` key reads back **method-conditionally** — `pooled=True` for a glm
  table, `pooled=None` for a ratio table.

### Changed — BREAKING: `smoothing_method` renamed to `method` (estimator axis)

The smoothing/estimator keyword is now uniformly named `method` across every
smoothing encoder, result class, the decoder, and NWB metadata — one name, one
meaning. This is a **hard rename with no alias** (per project policy); callers
that named `smoothing_method=` or read `.smoothing_method` must update. Callers
that never touched it see identical behavior — the default stays
`"diffusion_kde"` (and `"binned"` for the egocentric encoders), and no numerics
change.

- **Renamed keyword `smoothing_method` → `method`** on `compute_spatial_rate`,
  `compute_spatial_rates`, `compute_view_rate`, `compute_view_rates`,
  `compute_egocentric_rate`, `compute_egocentric_rates`, `is_place_cell`,
  `compute_directional_place_fields`, `decode_session`,
  `decode_session_summary`, `BayesianDecoder`, and
  `simulation.validate_simulation`. Each encoder keeps its existing method value
  set and default.
- **Renamed field `smoothing_method` → `method`** on `SpatialRateResult`,
  `SpatialRatesResult`, `ViewRateResult`, and `ViewRatesResult`.
- **NWB:** `write_spatial_rates` now stores the estimator under the metadata key
  `"method"` (was `"smoothing_method"`); the spatial-rates schema version bumps
  to `2.0`. This is a clean break with no back-compatibility shim — spatial-rates
  tables written by earlier versions (schema `1.x`) no longer read.
- **`decode_session_summary`:** because `method` now names the smoothing
  estimator, it is no longer accepted as a per-block decode kwarg. The Poisson
  observation model (the only supported likelihood) is applied unconditionally.
- `method="glm"` (a penalized-Poisson GAM estimator, `compute_spatial_rate(s)`
  only) lands on this renamed axis — see the "Added — `method="glm"`" entry
  above.

### Added — `env.diffuse`: matrix-free diffusion smoothing (0.8.0, performance)

Smoothing no longer materializes the dense `(n_bins, n_bins)` diffusion kernel on
its hot paths. A new method

```python
env.diffuse(fields, bandwidth, *, mode="density", backend="numpy")
```

applies the finite-volume heat operator `H = exp(-t L)` **without building an
`(n, n)` matrix**, using a cached, per-component, bandwidth-aware **truncated
symmetric eigenbasis** of `S = M^{-1/2}(D − W) M^{-1/2}`. Time and memory scale
with `n_bins × rank` (`rank ~ measure(domain)/σ^d`), not `n_bins²`, so smoothing
now scales to large/fine grids. The eigenbasis depends only on geometry, so it is
built once and reused across every bandwidth, mode, and neuron (auto-invalidated
when the environment is mutated). `fields` may be 1-D `(n_bins,)` or a 2-D batch
`(n_bins, n_fields)`.

- **`env.diffuse` is a pure linear operator** — no output clip, no
  renormalization. The always-retained per-component null mode makes mass
  conservation exact under truncation (`mode="transition"` preserves `sum`;
  `mode="average"` preserves a constant field), so smoothing a **signed** field
  is preserved. Positivity, where required, is the consumer's job.
- **`env.smooth` now routes through `env.diffuse`** and gains a documented
  **approximation contract**: it reproduces the dense kernel to within a
  near-lossless truncation tolerance (dropped modes contribute ≤ `tol` (default
  `1e-6`) in the **M-weighted norm**; the raw per-bin error carries a
  volume-conditioning factor `κ(M) = sqrt(max vol / min vol)`, worst on polar
  `r→0` / skewed mesh). On a non-negative input the linear apply may leave
  tolerance-level negatives (bounded relative to the dense output) instead of the
  dense kernel's exact 0-floor — clip the result yourself if you need a strict
  floor.
- **`backend="jax"`** runs the apply **in JAX** (the cached NumPy eigenbasis is
  cast to `jnp`), so `jit` / `grad` / GPU work through the smoothing. The JAX
  `diffusion_kde` encoders no longer round-trip through NumPy.
- The `diffusion_kde`, `binned`, and diffuse-`resample_field` consumers route
  through `env.diffuse`; strict `> 0` support gates (`binned`, resample) derive
  their support from the **W-component structure** (exact, truncation-proof), not
  the smoothed denominator's sign, so truncation cannot emit a spurious `NaN`.
  `diffusion_kde` clips its own output `≥ 0` (decode nonnegativity).

**Breaking:** the `kernel=` parameter is **removed** from
`neurospatial.encoding._smoothing.smooth_rate_map` and `smooth_rate_maps_batch`.
Passing a precomputed dense kernel is obsolete — the cached eigenbasis now
provides the cross-neuron reuse the parameter existed for. There is no
backward-compat shim (per the project default); callers passing `kernel=` should
simply drop it. `env.compute_kernel` is **unchanged** (it still returns the dense
`(n, n)` matrix via the `expm` path, byte-identical, for callers that genuinely
need the matrix), as is `transitions(method="diffusion")`.

### Changed — diffusion smoothing bandwidth is now the true physical σ (breaking, correctness)

The `diffusion_kde` / diffusion-kernel `bandwidth` is now the **true physical
standard deviation (σ)** on every environment layout, independent of bin size or
resolution. Previously the effective smoothing width scaled with bin size (2D
place fields at `bin_size=1` oversmoothed by ~70% for the same `bandwidth`), so
place-field widths and spatial information were not comparable across
resolutions or with other tools. This is a **behavior-changing correctness fix**:
smoothed values change even on uniform grids — that difference *is* the
correction.

- **New finite-volume operator.** The kernel is now the finite-volume heat
  operator `H = exp(-t L)`, `t = σ²/2`, `L = M⁻¹(D − W)` with
  `W[i, j] = A[i, j] / d[i, j]` (`A` = shared-face measure, `d` = center
  distance) and `M` = per-bin cell volumes. On any K-orthogonal layout this has
  the continuum limit `−∇²`, so a point source smooths to physical σ exactly.
- **Impact on existing results.** For the same `bandwidth`, **2D place fields
  now smooth ~1.5–1.7× less**. To approximate the *old* amount of smoothing,
  scale `bandwidth` by roughly `√(bin_size)` (rough, mode-dependent — prefer
  re-choosing `bandwidth` as a physical σ in your units).
- **Correct orientation per consumer.** `compute_kernel(mode="transition")`
  returns `Hᵀ` (column-stochastic, mass-conserving smoothing of extensive
  quantities); `mode="density"` returns `H·M⁻¹` (count → density, integrates
  to 1 under bin volumes); `transitions(method="diffusion")` now returns the
  **row-stochastic** `H` via transpose (correct on non-uniform bin volumes —
  polar, mesh — where it no longer assumes symmetry).
- **Breaking: public `neurospatial.ops.compute_diffusion_kernels` signature.**
  The old Gaussian-weight form
  `compute_diffusion_kernels(graph, bandwidth_sigma, bin_sizes=..., mode=...)`
  is **replaced** by
  `compute_diffusion_kernels(graph, *, volumes, sigma, mode)`. The face measure
  is read from a per-edge `"A"` attribute (single source of truth, like
  `"distance"`); a missing `"A"` on an edge raises, and `A == 0` means no
  diffusion across that edge. `mode` now also accepts `"average"` (row-stochastic
  `H`) at the low level.
- **`min_occupancy` caveat.** `min_occupancy` is documented in seconds, but the
  KDE paths compare it to `occupancy_density = K @ occupancy`, which under the
  new density kernel is seconds-per-cell-volume on non-uniform grids — a
  pre-existing unit mismatch that this change neither fixes nor worsens for
  uniform grids, and that lies **outside** the grid-invariance guarantee.
  Tracked as a follow-up.
- **Out of scope (unchanged):** nonuniform-Cartesian custom `grid_edges` inherit
  the uniform-cell approximation and are excluded from the physical-σ guarantee;
  performance (dense `expm`) is unchanged.

### Added — `mode="average"` intensive-field smoother

- **New public `mode="average"`** on `Environment.compute_kernel` and
  `Environment.smooth` (and the low-level `compute_diffusion_kernels`): the
  row-stochastic heat operator `H` that **averages an intensive field** (a rate
  map or probability *density*). Unlike `density` (`H·M⁻¹`), it carries no
  cell-volume bias on non-uniform bin volumes (polar, mesh), and unlike
  `transition` it is the correct choice for a rate map rather than a total.
  Discrete probability *mass* (a posterior summing to 1) still uses `transition`.
  `env.smooth`'s **default stays `density`** (unchanged behavior for existing
  mode-less calls); `average` is recommended for intensive rate maps.
- **`smooth_rate_map(method="binned")`** and **`resample_field(method="diffuse")`**
  now smooth their intensive fields through the row-stochastic average
  (masked / valid-bin-normalized), removing the volume bias on non-uniform `M`.
  For `resample_field`, this also fixes a down-bias where covered bins adjacent
  to an uncovered region were pulled toward zero, and makes a source `NaN`
  interpolate from valid neighbours instead of propagating. Uniform-grid results
  are unchanged (the per-cell volume factor cancels in the rate/weight ratio).

### Corrected guidance

- **`method="binned"` is not a dense-kernel memory mitigation.**
  Earlier notes (through v0.6.0) recommended `binned` to avoid the dense
  `(n_bins, n_bins)` kernel, but `binned` smooths its rate map through the same
  diffusion kernel (via `env.smooth`), so **all** smoothing methods build a dense
  kernel. The only memory mitigation is reducing the bin count (a larger
  `bin_size`). Docstrings and the high-bin warnings are corrected accordingly.

### UX hardening — fail-loud errors, one count convention, docs & viewer polish (0.8.0)

A broad usability pass: silent failures now raise or warn with actionable
messages, a few APIs were made consistent, and the docs/viewers were polished.

#### Breaking changes

- **`add_positions` is now `add_positions(events, *, times, positions)`** —
  reordered to the canonical `(data, times, positions)` order and made
  **keyword-only**. A bare 1-D trajectory makes both arrays 1-D, so a positional
  swap was shape-indistinguishable and silently mis-interpolated; keyword-only
  removes the ambiguity. *Migration:*
  `add_positions(events, times=times, positions=positions)`.
- **Assembly functions take `(n_time_bins, n_neurons)`** — `detect_assemblies`,
  `assembly_activation`, `pairwise_correlations`, and `reactivation_strength`
  now use the same time-first count convention as `decode_position` and
  `bin_spikes_in_time`, so a binned count matrix feeds them directly.
  *Migration:* pass the default `bin_spikes_in_time(...)` output as-is, or
  transpose an existing `(n_neurons, n_time_bins)` matrix.
- **Behavior result `summary()` returns a `dict`** of scalar metrics (was a
  formatted string) on every `behavior` result class. *Migration:* use
  `str(result)` for the human-readable form.
- **Fail-loud instead of silent sentinels.** `bin_at` on a graph/track
  environment raises on wrong-dimension points (was all `-1`);
  `heading_from_velocity` raises when every sample is below `min_speed` (opt out
  with `allow_all_nan=True`); graph queries reject a multi-point coordinate batch.

#### Added

- **`units=` and `frame=` keyword args** on the factory methods (`from_samples`,
  `open_field`, `linear_track`, `maze`) set the metadata at construction:
  `Environment.from_samples(pos, bin_size=2.0, units="cm")`.
- **Graph queries accept coordinates**, not just bin indices — `neighbors`,
  `path_between`, and `reachable_from` map a coordinate via `bin_at` (integers
  are still treated as indices).
- **`ResultMixin` on every result class** — concise `__repr__`/`_repr_html_`
  (summary metrics, not array dumps) and a scalar `summary()` dict.
- `dir(neurospatial.ops)` now surfaces the lazily-exported ops (autocomplete).

#### Fixed

- **`min_occupancy` thresholds raw occupancy seconds, not smoothed density** —
  fixes silent all-zero place fields on the documented golden path; applied
  identically across `diffusion_kde` / `gaussian_kde` / `binned` (single and
  batch). `min_occupancy=0.0` (the default) is unchanged.
- **Grid allocation is preflighted** — a transposed `(2, N)` trajectory (read as
  N dimensions) raises in ~1 ms instead of OOMing in `histogramdd`/`meshgrid`; a
  likely-transposed array now *warns* rather than false-rejecting a valid
  low-sample N-D environment.
- Non-finite query rows map to the `-1` "outside" sentinel **per row** (one NaN
  no longer collapses the whole occupancy/rate map on graph/masked envs).
- `to_file` refuses to overwrite by default (`overwrite=True` to allow);
  `occupancy()` checks shape before monotonicity (clear swapped-argument error);
  `from_graph` validates the edge `distance` attribute.
- `SpatialRateResult.plot()` documents the real `colorbar`/`colorbar_label`
  kwargs and labels the colorbar "Firing Rate (Hz)"; batch `plot()` raises an
  actionable error when no unit index is given.
- **Interactive-viewer accessibility** — the standalone HTML player ignores
  global keyboard shortcuts when an interactive control has focus, adds
  `:focus-visible` styles, and stops announcing every autoplay frame to screen
  readers; the napari region dock and track builder gain a compact layout,
  visible labels, and accessible controls.

#### Documentation

- Docs version bumped to 0.8.0; dead links and the fork-clone step fixed; a
  value-first, runnable quickstart; grouped/collapsible nav; a new advanced
  architecture page; colorblind-safe `viridis` in examples; example-notebook
  links normalized with an internal link-check step in docs CI.

## [0.6.0] - 2026-07-03

### Commit highlights

#### Features
- feat(io/nwb): SpatialRatesResult round-trip (write_spatial_rates/read_place_field) + lazy reads (92cb14a)
- feat(decoding): add immutable BayesianDecoder (fit/predict/predict_summary/score) over the decode core (5ec00da)
- feat(recording): add frozen Session bundle + load_session (from_arrays/from_nwb, with_environment/restrict) (5edf393)
- feat(behavior): add restrict/in_epochs/restrict_spike_trains (array or IntervalSet epochs) (9b940fa)
- feat(encoding): add SpikeTrains ragged-spike container (label access, filter, unit_table) (1eba7ca)
- feat(typing): add PositionLike/SpikeTrainsLike/EnvironmentLike Protocols + pynapple ingress (optional) (b35330c)
- feat(decoding): honor float32 end-to-end through decode_session(_summary) via a dtype knob (fd58811)
- feat(encoding): speed filtering masks both spikes and occupancy in encode path (c514061)
- feat(decoding): add memory-safe summary decode + dtype/time_chunk on decode_position (afc1d68)
- feat: Update documentation and code to reflect 'unit' terminology for v0.6 API consistency (a5520ab)
- feat: Add ux-reviewer agent for evaluating user experience in scientific software (b2d3cdb)
- feat: Update API for detect_region_crossings and enhance documentation (0c0488e)
- feat(environment): experiment-shaped factory presets (open_field, linear_track, maze) (928a921)
- feat(encoding,behavior,decoding): enforce naming contract (classify/label_cell_types/is_place_cell/peak_location; decode_position result arg; deprecation aliases) (e3c9c94)
- feat(results)!: split terminal verbs — dense to_dataframe + new summary_table; PSTH ResultMixin (breaking, D1) (ccc72a6)
- feat(results)!: to_xarray returns a labeled xr.Dataset (breaking, D1) (14fe4f3)
- feat(encoding,events): thread unit_ids through population results and compute functions (c3e29e9)
- feat(decoding): add decode_session() one-call encode->bin->decode golden path (b1fabc4)

### Bug Fixes
- Merge pull request #25 from edeno/phase-3-pynapple-validation (6d8f7e2)
- fix(io/pynapple): validate shapes in to_pynapple (ValueError, not raw AssertionError) (241ed10)
- Merge pull request #24 from edeno/phase-3-trajectory-extra (3d635b1)
- fix(decoding): drop nonexistent neurospatial[trajectory] hints (scikit-image is core) (51e1ac5)
- Merge pull request #23 from edeno/phase-3-nwb-extra-msgs (8f4ac4d)
- fix(io/nwb): ndx-pose/ndx-events ImportError hints name the real [nwb] extra (14a8d93)
- Merge pull request #22 from edeno/phase-3-bugfixes (e5c11d9)
- fix(interop): restrict speed under fit(epoch=); mixed-type unit_ids; correct nwb extra name (56d0b51)
- fix(io/nwb): persist+validate env on rates round-trip (no degenerate env); atomic write; occupancy integrity; lazy length checks + unit caching; add nwb CI job (fefe6c3)
- fix(decoding): score warns/raises on undecodable bins; validate BayesianDecoder config+fitted state; add is_fitted, warn_on_drop, score distance=; error provenance (ff606f3)
- fix(recording): raise on malformed NWB env (not silent None); add environment_name; warn on empty restrict; Position self-validates (822ebc4)
- fix(behavior): raise on ambiguous nested-list epochs; validate closed on empty epochs; doc NaN exclusion (a3d6ee2)
- fix(typing): extract TsGroup trains by unit-id index (not iterate-keys); narrow EnvironmentLike; fix pynapple tests (9fd8d86)
- fix(decoding): route log_poisson_likelihood/poisson_likelihood dt through shared validate_dt (9b939a5)
- fix(decoding): validate dt in decode_position_summary too; test decode_position(_summary) dt guards; unify dt message; fix examples README sync wording (917ad4b)
- fix(decoding): unify dt validation (reject str/bool) via shared helper; clean ValueError for unparseable dtype (726ed71)
- fix(decoding): clean error for non-numeric/bool dt; restrict sync prune to numbered examples (23501df)
- fix(decoding): validate dt (finite, >0) in decode_session(_summary) before grid math (2766022)
- fix(decoding): preserve float32 in result-object handoff; validate time_chunk as positive int (not bool/float/str) (20b0e63)
- fix(decoding): reject time_chunk=None in summary decoders (it defeats the never-materialize-full-posterior contract) (eeb3d80)
- fix(encoding): warn when interval filtering empties the rate map (max_gap/out-of-bounds, not just min_speed) (7536d53)
- fix(decoding): validate prior shape in decode_position_summary (was silently truncating over-long 2D priors) (8b18f59)
- fix(encoding): align spike counts with occupancy on the FULL interval mask (max_gap, out-of-bounds, speed) (87b2164)
- fix(encoding): raise on speed-without-min_speed; warn on all-excluded speed filter; tighten final-sample gate (d13c968)
- fix(decoding): robust scaling test, precise float32 summary reductions, quiet degenerate-row warning (0847aa7)
- fix: address Phase 1 PR review (linear_track NaN guard, unit_table validation, all-NaN peaks, decode_position error, maze kind, honest annotations, docs) (92067e7)
- fix(encoding,docs): add peak_locations() to batch results; correct CLAUDE.md peak/cell-type contract; dedup CHANGELOG (aee29bf)
- fix(environment): order-based (coordinate-independent) maze topology; no track_graph mutation (9d9cc69)
- fix(results): raise (not silently skip) on xarray coord shape mismatch; omit None units (eeac275)
- fix(decoding): validate times up front in decode_session (beginner-grade non-finite error) (ec427eb)
- fix(decoding): warn on out-of-window spike drop in decode_session (units footgun) (09b1dea)
- fix: address Phase 0 PR review findings (E1006 code, docs accuracy, test gaps) (3f779e7)
- fix(decoding): keep decode_session export in neurospatial.decoding only (e6b2030)
- fix(environment): distance_to raises RegionNotFoundError for missing region (KeyError-compatible) (85410c0)
- fix(errors): remove internal-doc (CLAUDE.md) references from user-facing errors (63c8062)
- fix(environment): correct factory examples + error code in bare-Environment() message (3eaa207)
- fix(environment): beginner-grade error for bare Environment() pointing to factories (80d6ae7)
- fix(events): reject Inf event_times in align_spikes_to_events (matches docstring) (a364db1)
- fix(behavior): normalize array-likes at trajectory public boundaries before .ndim (2d4b5f8)
- fix(encoding): address review findings on spike-drop warning (4b3dfa5)
- fix(encoding): warn when spikes are dropped outside trajectory window or inactive bins (0d04d01)

### Documentation
- docs(interop): add Interoperability guide (session-first-optional: pynapple/NWB/Session/SpikeTrains/BayesianDecoder) (7848436)
- docs(plan): add Phase 3 interop/ergonomics design RFC (locks Protocols, Session, BayesianDecoder) (a0dc512)
- docs(decoding): widen likelihood Raises docstrings to match new dt validation (65b0e2c)
- docs(changelog): sync hosted changelog with latest v0.6 fixes (dt/dtype validation, float32 result handoff, time_chunk) (bdf2afd)
- docs(animation): fix broken per-frame memmap rate-map example; clarify jupytext vs docs-mirror sync; soften index parity claim (06f5e91)
- docs(examples): add missing example-23 row to index; correct CI sync guidance; prune stale mirrors in sync script (ebf0397)
- docs: surface decode_session_summary/scale APIs (api index, workflow long-session callout, batch processing, snippet CI) (15dd728)
- docs(changelog): sync hosted changelog with v0.6 scale API (dtype end-to-end, time_chunk hybrid + None rejection, summary speed forwarding) (e3eb03c)
- docs(encoding): correct compute_spatial_rates dtype note for R8 (decode_session now honors float32 end-to-end); test blockwise prior validation (cc7c498)
- docs: teach compute_spatial_rates batch path in README/animation/overlays/metrics (not per-neuron loops) (fe83cc4)
- docs(changelog): smoothing kernels warn and proceed (no hard gate / allow_large) (4a099e2)
- docs(examples): re-sync stale bayesian-decoding mirror from source; add CI sync guard (961ea4c)
- docs(decoding): teach batch/decode_session path not the per-neuron loop; add Phase 2 entries to docs changelog (241a8d5)
- docs/fix(decoding): correct time_chunk memory claim; DecodingSummary map_estimate + post-init validation; test gaps (59b3a56)
- docs(encoding): clarify float32 dtype decode-memory scope; fix batch return annotations (4dbfbc9)
- docs(encoding): teach compute_spatial_rates batch path, not the per-neuron loop (952b861)
- docs(encoding): note joblib warning-swallowing in population_coverage; coerce label_cell_types score dtype (27be8cf)
- docs: v0.6 naming contract in CLAUDE.md + migration guide + breaking-change CHANGELOG (1.6, 1.7) (c91184a)
- docs(encoding): note is_place_cell (field-based) vs classify (info-threshold) divergence (review nit) (d725d9f)
- docs,fix(encoding,events): document unit_ids/unit_table/unit_id; guard ndim; honest unit_id scalar (2a4d1ac)
- docs: sync Phase 0 plan §0.7 to shipped decode_session; archive re-review (d5cb4eb)
- docs(reviews): archive Phase 0 independent review with resolution note (d296b58)
- docs,ci: bump installation.md to v0.5.0; execute nb-20 in notebook CI (0abba24)
- docs: align decode_session example with manual path + execute notebook (review fixes) (b0b1e55)
- docs: teach decode_session as the one-call decode golden path (720547f)
- docs: fix degenerate Workflow 1 example + review nits (Phase 0.6) (4bb7636)
- docs: teach one canonical beginner path; fix broken API snippets (Phase 0.6) (da3ba4c)
- fix(errors): remove internal-doc (CLAUDE.md) references from user-facing errors (63c8062)
- docs(plan): apply independent + maintainer review findings to v0.6 plan (8cf9c92)
- docs(plan): add v0.6 UX implementation plan + review synthesis (9ccf0f7)
- docs: update CHANGELOG.md for v0.5.0 (9552a27)

### Other Changes
- Merge pull request #27 from edeno/chore/release-0.6.0 (ce62eff)
- chore(release): 0.6.0 — bump version, cut CHANGELOG [0.6.0], sync docs; fix stale doc refs (aa3e80f)
- chore(reviews): strip trailing blank line at EOF (git diff --check hygiene) (b393fd3)
- Merge pull request #21 from edeno/phase-3-simplify (19beb30)
- refactor(interop): dedup pynapple adapters, collapse Session spike coercion, avoid double spike/interval normalization (35af797)
- refactor(encoding): store SpikeTrains.trains as an immutable tuple; fix lazy-export comment (229135e)
- test(io): cover to_pynapple TypeError guard for non-result + values=None (3d27e81)
- chore(deps): lock pynapple optional extra (quantities, tabulate) (dd06e7e)
- test(decoding): structural throughput guard for summary decoders (per-block decode count = ceil(n_time/time_chunk), independent of n_neurons) (b0da2c1)
- test(encoding): enforce batch throughput contract — occupancy/kernel computed once, not per-neuron (deterministic call-count) (2aa7c21)
- test(decoding): cover decode_position time_chunk<1 guard; route summary prior-shape check through shared helper (f0d40d7)
- refactor(smoothing): warn (don't hard-gate) on high-bin dense kernels; drop allow_large/_KERNEL_HARD_LIMIT_BINS (a3e74eb)
- refactor(decoding): make decode_session_summary block-alignment check unconditional (survive -O) (08568b9)
- test(encoding): guard population_coverage docstring arg order (55c6bee)
- refactor(environment): sync compute_kernel protocol signature with allow_large (63c6d09)
- refactor: Remove type ignore comments for clarity in various encoding functions (fe31432)
- refactor: Rename methods and update docstrings for clarity in encoding tests (64d30ab)
- feat(encoding,behavior,decoding): enforce naming contract (classify/label_cell_types/is_place_cell/peak_location; decode_position result arg; deprecation aliases) (e3c9c94)
- test(encoding): rename stale to_dataframe/neuron_id test names to summary_table/unit_id (review nit) (7e882c0)
- refactor(decoding): let encoder own the drop warning in decode_session None branch (891a5be)
- refactor(encoding): rename normalize_spike_times -> as_spike_trains (f4cf99a)
- refactor(decoding): polish decode_session per review (times guard, ArrayLike, tests) (9bd454d)
- test: let CLAUDE.md backstop raise on unreadable file (review nit) (5ae370c)
- fix(environment): beginner-grade error for bare Environment() pointing to factories (80d6ae7)
- test(events): strengthen finite-event_times assertion (review nit) (8cad979)
- test(behavior): add list-input normalization tests for traveled_path_length (b81d78b)
- chore(worktrees): ignore .claude/worktrees/ for per-task subagent worktrees (994e796)

**Full Changelog**: https://github.com/edeno/neurospatial/compare/v0.5.0...v0.6.0


All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the project is pre-1.0, minor releases may still include breaking changes;
these are called out under a dedicated **Breaking changes** heading.

### Changed

- The internal `_build_encoding_model` (shared by `decode_session` /
  `decode_session_summary` / `BayesianDecoder.fit`) gained an optional
  `context` parameter that names the caller in its up-front
  timestamp-validation error. `BayesianDecoder.fit` passes
  `context="BayesianDecoder.fit"`, so an `epoch` that selects too-few training
  samples now raises `"At least 2 samples required for BayesianDecoder.fit,
  got N"` instead of the misleading `decode_session` provenance. The default
  preserves every existing message.
- `decode_session` / `decode_session_summary` now accept `positions=None` when
  `encoding_models` is supplied (the passthrough decode never uses a position
  track). Previously this raised `"as_times_positions received a timestamp array
  but no positions"`; now the position track is normalized only when actually
  needed (the encode step, or a `PositionLike` `times`). Every existing caller
  that passes `positions` is byte-for-byte unchanged. This enables the
  fitted-model decode path used by `BayesianDecoder.predict` /
  `predict_summary`.

### Fixed

- The public likelihood functions `log_poisson_likelihood` and
  `poisson_likelihood` now **validate `dt` via the shared `validate_dt`
  helper**, consistent with the decode entry points. A non-numeric `dt`
  (including a numeric string like `"0.1"`), a `bool` (`dt=True`), and a
  non-finite `dt` (`nan`/`inf`) now raise a clear `ValueError` instead of the
  weaker `dt <= 0` guard (which leaked a raw `TypeError` on strings, silently
  accepted `dt=True` as `1`, and let `nan`/`inf` slip through). The error
  message changed from `"dt must be positive"` to `"dt must be a finite number
  > 0"`.
- `bin_spikes_in_time` now **validates `dt` consistently** with
  `decode_session` / `decode_session_summary` via a shared `validate_dt` helper:
  a non-numeric `dt` (including a numeric string like `"0.1"`) and a `bool`
  (`dt=True`) now raise a clear `ValueError` (`"dt must be a finite number >
  0, ..."`). Previously a numeric string leaked a raw `TypeError` from
  `"0.1" <= 0` and `dt=True` was silently accepted and used as a chunk size of
  `1`. `decode_position` routes through the same helper, so an invalid `dt`
  there also raises the clean message instead of a cryptic downstream error.
- An **unparseable `dtype`** (e.g. `dtype="bogus"`) now raises a clear
  `ValueError` naming `dtype` across the decode/encode entry points
  (`decode_position`, `decode_position_summary`, `compute_spatial_rates`,
  `decode_session`, `decode_session_summary`) instead of a raw NumPy
  `TypeError: data type 'bogus' not understood`.
- `decode_session` and `decode_session_summary` now **validate `dt`** (finite,
  `> 0`) up front with a clear `ValueError`, matching `bin_spikes_in_time`'s
  wording (`"dt must be finite and > 0, got ..."`). Previously the shared
  `_build_encoding_model` built the decode time grid directly, bypassing
  `bin_spikes_in_time`'s guard, so an invalid `dt` leaked a cryptic error:
  `dt=0` → `ZeroDivisionError`, `dt=NaN` → "cannot convert float NaN to
  integer", `dt<0` → a misleading "span smaller than one bin" message, and
  `dt=inf` → a similar cryptic failure.
- `decode_position` now **preserves `float32`** when handed a rate-result object
  (anything exposing `.firing_rates`). Previously the friendly object path
  promoted a `float32` `.firing_rates` to `float64`, silently losing part of the
  `dtype=np.float32` memory win that the raw-array path already delivered. The
  object path now matches the raw-array path byte-for-byte: `float32` stays
  `float32`, `float64` stays `float64`, an integer rate map is promoted to
  `float64`, and a `None` / dict / non-2-D `.firing_rates` still raises the same
  clear `ValueError`.
- `time_chunk` is now validated as a **positive integer (not `bool`)** across
  `normalize_to_posterior`, `decode_position`, `decode_position_summary`, and
  `decode_session_summary`, via a shared validator that raises a clear
  `ValueError` naming the value and its type. Previously a float (`1.5`) or
  string (`"2"`) leaked a raw `TypeError` from `range(...)`/comparison, and
  `True` was silently accepted as a chunk size of `1`.
- The summary decoders `decode_position_summary` and `decode_session_summary`
  now **reject `time_chunk=None`** (raising a clear `ValueError`). Previously a
  `None` value set the streaming block to the full session length, materializing
  the full `(n_time, n_bins)` posterior transiently and defeating the
  memory-safe "never materialize the full posterior" contract these functions
  promise. `time_chunk` must be a positive integer (default `1024`); use
  `decode_position` / `decode_session` if you want the full posterior.

### Added

- NWB `SpatialRatesResult` round-trip + lazy reads (`neurospatial.io.nwb`).
  `write_spatial_rates(nwbfile, result, *, name="spatial_rates", overwrite=False)`
  stores a population result on a **unit axis** — a `DynamicTable` (one row per
  unit) in `analysis/` with a `unit_id` column, a 2-D `firing_rate` column of
  shape `(n_units, n_bins)`, and one column per `unit_table` field; occupancy is
  stored once as a companion `TimeSeries`, `smoothing_method` / `bandwidth` /
  bin counts ride in the table description, and bin centers are shared via the
  existing `bin_centers` dataset. The full `Environment` is now **persisted**
  alongside the rates (via `write_environment` under the derived name
  `f"{name}_environment"`), so it round-trips with its **connectivity edges and
  geometry intact**. The write is **atomic**: all name collisions (the table,
  `f"{name}_occupancy"`, `f"{name}_environment"`) and shape validation are
  resolved before the first object is added, so a duplicate without `overwrite`
  raises before any mutation and `overwrite=True` cleans every companion; a
  later add failure rolls back the partial write. `firing_rates` / `occupancy`
  are defensively copied so the NWB containers never alias the live result, and a
  `unit_table` column named `unit_id` / `firing_rate` (reserved) raises a clear
  `ValueError`. `read_place_field(nwbfile, *, name="spatial_rates", env=None)` is
  the inverse, reconstructing a `SpatialRatesResult` with `firing_rates` /
  `occupancy` / `unit_ids` / `unit_table` / `smoothing_method` / `bandwidth` all
  preserved (**`unit_ids` and `unit_table` links survive** non-default ids and
  non-trivial tables). When `env=` is omitted it restores the **persisted
  environment with full connectivity** (`read_place_field(nwb).env.neighbors(i)`
  matches the original; there is no connectivity-less bin-centers fabrication),
  and it raises if neither an `env=` nor a persisted env is present. A mismatched
  or stale `env=` (its `n_bins` disagreeing with the stored rates) now raises a
  clear `ValueError` instead of silently attaching, the companion occupancy
  length is validated at read against the table's recorded `n_bins`, and a `name`
  pointing at a non-spatial-rates table raises a clear `ValueError`. Shape
  mismatches raise param-named `ValueError`s and duplicate names honor
  `overwrite`. `read_position` / `read_pose` / `read_units` gain a keyword-only
  `lazy=False`: `lazy=True` returns h5py-backed handles (per-unit spike-time
  handles for `read_units`) that materialize only when sliced / `np.asarray`-ed —
  valid only while the backing `NWBFile` is open — while the default eager path
  stays byte-for-byte unchanged. The lazy `read_position` / `read_pose` paths now
  **validate lengths** via the handles' `.shape[0]` (no materialization), so a
  positions/timestamps or per-bodypart mismatch raises exactly as the eager path
  (lazy pose no longer silently misaligns bodyparts of differing length), and the
  lazy per-unit spike-time handle **caches** its materialized array (the ragged
  slice is read and sorted at most once). A `test_nwb.yml` CI job installs the
  `nwb` extra and runs the NWB tests (`tests/nwb` + `tests/test_recording.py`),
  which the default `dev`-only job skips. `neurospatial` still never imports
  pynwb (loaded lazily in `io/nwb`).
- `BayesianDecoder` — an immutable (`frozen`) `fit`/`predict`/`predict_summary`/
  `score` wrapper over the decode core (`neurospatial.decoding`, also exported at
  the top level). `fit(spike_times, times, positions, *, speed=None,
  min_speed=None, epoch=None)` builds encoding models by reusing
  `decode_session`'s internal encoder and returns a **new** fitted decoder
  (never mutates the original); an optional `epoch` restricts the training data
  first (via `behavior.restrict` / `restrict_spike_trains`) for train/test
  splits. `predict` / `predict_summary` delegate to `decode_session` /
  `decode_session_summary` with the fitted models, so a fitted decoder's
  posterior is **byte-exact** with `decode_session` on the same inputs; `score`
  reports decode error (`"median_error"` / `"mean_error"`, lower is better) via
  `DecodingResult.error_against`. `score` gained a `distance=` option
  (`"euclidean"` default or `"geodesic"`, forwarded to `error_against`) so
  scoring can use the environment's graph distance, not only straight-line
  error, and now **does not silently drop undecodable bins**: it **warns**
  (naming the excluded fraction) when any decode time bin is undecodable
  (all-non-finite posterior row, which `nanmedian` / `nanmean` would otherwise
  ignore) and **raises** a clear `ValueError` — instead of returning `nan` — when
  *no* bin is decodable (naming the likely degenerate-encoding-model or
  seconds-vs-milliseconds unit-mismatch cause); the all-decodable path stays
  warning-free. Invalid `metric` / `distance` are validated **before** decoding
  so a typo does not cost a full decode. Construction now validates config and
  fitted state: `dt` (via the shared `validate_dt`) and `dtype` are checked at
  build time, and a directly-injected fitted decoder
  (`BayesianDecoder(env, encoding_models=..., unit_ids=...)`) is checked for
  fitted-state coupling (`unit_ids` present, 2-D models, and a bin/unit-count
  match against `env`) instead of detonating later inside the core. A new
  read-only `is_fitted` property lets callers branch without catching
  `RuntimeError`, and a `warn_on_drop` config field (default `True`) threads to
  both the `fit` encode step and the `predict` / `predict_summary` decode steps
  as a single knob to silence the spikes-out-of-window warnings. Accepts
  `SpikeTrainsLike` / `PositionLike` inputs, and decodes through the
  `Environment`, so geodesic / linearized-track / graph-based decoding works
  (unlike pynapple `decode_1d` / `decode_2d`). Unfitted `predict` /
  `predict_summary` / `score` raise a clear `RuntimeError`.
- `Session` — a frozen **discoverability bundle** (`neurospatial.recording`,
  also exported at the top level) grouping `env` / `position` / `spikes` /
  `epochs` / `metadata`. It is **not a god-object**: it exposes the raw arrays
  (`session.times` / `session.positions` / `session.spikes`) but carries **no**
  heavy analysis methods — compute stays functional, e.g.
  `compute_spatial_rates(session.env, session.spikes, session.times,
  session.positions)`. `position` uniformly exposes `.t` / `.values` (arrays are
  wrapped in a small internal `Position` holder; a pynapple `Tsd` / `TsdFrame`
  already conforms). Constructors: `Session.from_arrays(*, env=None, times,
  positions, spike_times, unit_ids=None, unit_table=None, epochs=None,
  metadata=None)` (accepts arrays or a `PositionLike`, and a list / 2-D array /
  `SpikeTrains` / pynapple `TsGroup` for spikes, threading `unit_ids` /
  `unit_table`) and `Session.from_nwb(path_or_file, *, environment_name=None,
  unit_ids=None, **read_kwargs)`. Frozen / immutable: `with_environment(env)` and
  `restrict(epochs)` return a **new** `Session` and never mutate the original.
  `restrict` slices the position and the spikes to the epochs and is
  **identity-preserving** — restriction trims spikes per unit (never drops
  units), so it rebuilds a `SpikeTrains` carrying the original `unit_ids` /
  `unit_table` unchanged, and records the epochs on the new session. A
  `restrict` that keeps **zero** position samples (epochs that miss the session
  entirely — often a seconds-vs-milliseconds unit mismatch) emits a
  `UserWarning` naming the likely cause and returns the (empty) session. A
  mismatched `position.t` / `position.values` length (also self-enforced by the
  internal `Position` holder, which additionally requires a 1-D `t`), a
  `position` that is not `PositionLike` (missing `.t` / `.values`), or a
  non-`EnvironmentLike` `env` raises a clear `ValueError`.
- `load_session(source, **kwargs)` — dispatches an NWB file path (`str` /
  `os.PathLike`) or an open pynwb `NWBFile` to `Session.from_nwb`; any other
  `source` raises a clear `TypeError` directing you to `Session.from_arrays`.
  `Session.from_nwb` builds the bundle via the existing lazy
  `neurospatial.io.nwb` readers (`read_units` / `read_position` /
  `read_environment`), so `neurospatial.recording` **never imports pynwb /
  pynapple** and `import neurospatial` stays cheap. The environment is read by
  **presence** (membership in `nwbfile.scratch`), not by catching an error: a
  genuinely-absent environment maps to `env=None`, while an environment that is
  **present but unreadable** (malformed / wrong schema) now **raises** instead of
  being silently swallowed to `None`. The new `environment_name=` selector reads
  the standard `spatial_environment` scratch entry by default and can select an
  environment written under a custom name. (The lazily-materialized `lazy=True`
  NWB read path is intentionally deferred to a later phase.)
- `restrict` / `in_epochs` / `restrict_spike_trains` — array-native epoch
  selection ("give me my running periods / trial N") in a new
  `neurospatial.behavior.epochs`. `epochs` accepts `(start, end)` scalars, two
  `(starts, ends)` 1-D arrays, an `(n, 2)` array, **or a pynapple `IntervalSet`**
  — the `IntervalSet` is **duck-typed** (`.start` / `.end`), so this stays
  array-first and **never imports pynapple**. The one genuinely ambiguous form
  — a length-2 pair of length-2 sequences (`[[0, 5], [10, 15]]`), which could
  mean two `(start, end)` interval rows **or** two parallel `(starts, ends)`
  arrays — **raises** `ValueError`; pass an `(n, 2)` NumPy array (interval rows)
  or explicit 1-D `start`/`end` arrays to disambiguate. Endpoints are **inclusive** by
  default (`closed="both"`, matching `behavior.segmentation` and pynapple; also
  `"left"` / `"right"` / `"neither"`). `restrict(times, *arrays, epochs=...)`
  slices `times` and any arrays **aligned to `times`** (e.g. `positions`) by the
  same in-epoch mask, order preserved (`t, pos = restrict(times, positions,
  epochs=run_epochs)`); with no extra arrays it restricts an event-time array by
  its own timestamps (`restrict(spike_train, epochs=...)`).
  `restrict_spike_trains(trains, epochs)` restricts **ragged** per-unit spikes,
  each train by its **own** timestamps, and accepts a plain sequence or a
  `SpikeTrains`. `restrict` is also exported at the top level (`neurospatial.restrict`).
- `SpikeTrains` — a frozen ragged-spike-train container (label access
  `st[unit_id]`, `filter("region == 'CA1'")`, optional per-unit `unit_table`),
  the one justified new container (ragged per-unit spike times genuinely don't
  fit a rectangular array). Exported from both `neurospatial` (top level) and
  `neurospatial.encoding`. It **duck-types as `SpikeTrainsLike`** — it is not a
  `Mapping`, exposes a non-callable `.index` property (the unit ids), and its
  `__iter__` yields the per-unit **train arrays** — so it flows through the
  Phase 3.1 spike-input adapter's iterate branch and into `compute_spatial_rates`
  (and the other batch encoders/decoders) with `unit_ids` preserved. Label
  access (`st[unit_id]`) and the adapter's positional iteration coexist because
  they use different dunders (`__getitem__` vs `__iter__` / `.index`). Frozen
  and immutable: `trains` is stored as a `tuple` so in-place mutation raises,
  `filter` returns a new container and never mutates the original; duplicate
  `unit_ids` raise `ValueError`.
- Input Protocol surface + pynapple ingress/egress (optional). A new
  `neurospatial/_typing.py` defines the structural Protocols that let
  third-party objects flow into the **array-first** scientific core without the
  core ever importing or `isinstance`-checking them:
  - `PositionLike` — a `.t` / `.values` time-series (pynapple `Tsd` / `TsdFrame`
    conform). `compute_spatial_rate` / `compute_spatial_rates` and
    `decode_session` / `decode_session_summary` now accept a `PositionLike` in
    the `times` slot (with `positions` omitted) and normalize it to plain
    `float64` arrays at the boundary via `as_times_positions`. The plain-array
    path is unchanged byte-for-byte.
  - `SpikeTrainsLike` — the accepted spike-input union, plus a real pynapple
    `TsGroup`. A `TsGroup` is a `collections.UserDict`, so **iterating it yields
    the unit-id keys, not the per-unit trains**; `SpikeTrainsLike` is therefore
    the *indexable-by-id* surface (`.index` of unit ids + `group[uid]` returning
    a per-unit `Ts` with `.t`). A new `encoding.as_spike_trains_with_ids`
    extracts trains by indexing each id (never by iterating), so a raw `TsGroup`
    flows correctly into `compute_spatial_rates` / `decode_session`; it surfaces
    the ids without changing `as_spike_trains`'s `list[NDArray]` contract, and
    when a group carries ids and the caller passes no `unit_ids=`, they now flow
    into `SpatialRatesResult.unit_ids` instead of being silently dropped.
  - `EnvironmentLike` — a public re-export of `EnvironmentProtocol`. The
    internal `isinstance(env, Environment)` check in `CompositeEnvironment` is
    replaced by a duck-typed `is_environment_like` check, fixing the surprise
    that the sibling `EgocentricPolarEnvironment` (not an `Environment`
    subclass) was rejected even though it is a legitimate environment.
- pynapple I/O shim behind a new optional `pynapple` extra:
  `neurospatial.io.from_pynapple` (`TsGroup` → `(trains, unit_ids)`;
  `Tsd` / `TsdFrame` → `(times, positions)`; `IntervalSet` → `(start, end)`) and
  `neurospatial.io.to_pynapple` (a decoded MAP track / `times`+`values` →
  `Tsd` / `TsdFrame`). `import pynapple` is lazy inside these functions, so the
  package and the array path import and run with pynapple absent; calling them
  without it raises a clear `ImportError` naming `neurospatial[pynapple]`. The
  scientific modules never import pynapple.
- Speed filtering on the encode path. `compute_spatial_rate` and
  `compute_spatial_rates` gain keyword-only `speed` / `min_speed` parameters
  (also forwarded by `decode_session` / `decode_session_summary`). When
  `min_speed` is set, low-speed periods are excluded using **one shared
  per-interval speed gate** applied to **both** the spike numerator and the
  occupancy denominator, so a `min_speed` knob can never silently bias firing
  rates by filtering only one side. The spike gate matches the occupancy gate
  exactly: occupancy keeps interval `k` iff `speed[k] >= min_speed`, and a
  spike at time `t` is kept iff
  `speed[searchsorted(times, t, "right") - 1] >= min_speed` — the same
  per-interval criterion, so identical intervals drop on both sides. When
  `speed` is omitted it is auto-derived with a **forward difference**
  (`speed[k] = ||positions[k+1] - positions[k]|| / (times[k+1] - times[k])`,
  with `speed[n-1] = speed[n-2]`) to match `env.occupancy`'s
  `time_allocation="start"` interval semantics; pass an explicit `speed` for
  geodesic / linearized-track environments. `min_speed=None` (the default)
  applies no filtering and leaves output byte-for-byte unchanged.
  - Passing `speed` **without** `min_speed` now raises `ValueError` (instead of
    silently ignoring `speed`), mirroring `env.occupancy`, which raises on
    `min_speed` without `speed`.
  - When the interval filter excludes **all** trajectory intervals — whether
    via `min_speed`, `max_gap`, or the out-of-bounds-start rule (e.g. a
    wrong-units threshold) — `compute_spatial_rate` / `compute_spatial_rates`
    now emit one `UserWarning` naming the active gate(s) and suggesting fixes
    (check units; pass `max_gap=None`), instead of silently returning an empty
    rate map. The warning fires once per call (not per neuron in the batch
    path) and is suppressed by `warn_on_drop=False`.
- `decode_session` and `decode_session_summary` gain a keyword-only `dtype`
  parameter (`np.float32` / `np.float64`, default `np.float64`). "Decode in
  this dtype": a single `decode_session(dtype=np.float32)` controls **both**
  the encoding-model working set and the posterior dtype, end-to-end — the
  functions no longer force-promote encoding models back to `float64`. On
  `decode_session_summary` it is now an explicit parameter rather than a
  `decode_kwargs` entry. Default `np.float64` leaves every existing caller
  byte-for-byte unchanged; any other dtype raises `ValueError`.

### Performance

- `decode_session(dtype=np.float32)` / `decode_session_summary(dtype=np.float32)`
  now actually halve the decode working set on the beginner golden path: the
  `float32` rate-map dtype is honored end-to-end (encoding-model working set +
  posterior) instead of being silently promoted back to `float64` inside the
  session helpers. Values match `float64` within `float32` tolerance (the rate
  computation is done in `float64` and only the result is cast, per
  `compute_spatial_rates`).

### Breaking changes

- `to_xarray()` now returns a labeled `xarray.Dataset` instead of an
  `xarray.DataArray` with integer coordinates. This is a clean break: there is
  no `DataArray` shim and no `to_dataset()` alias. Two distinct shapes are
  produced:
  - **Population rate results** (`SpatialRatesResult`, `DirectionalRatesResult`,
    `ViewRatesResult`, `EgocentricRatesResult`) return a `Dataset` with dims
    `("unit_id", "bin")`. `unit_id` is the index coordinate holding the *real*
    per-unit identity labels (`result.unit_ids`), so units are selected by
    label. The `bin` dimension carries non-index `bin_center_x` / `bin_center_y`
    (/ `bin_center_z`) coordinates for Cartesian environments, or
    `bin_center_distance` / `bin_center_angle` for the polar egocentric result.
    The rate matrix is the `firing_rate` data var; `occupancy` is a `("bin",)`
    data var. `attrs` carry `units`, `bandwidth` (where applicable), an `env`
    fingerprint, and `software_version`. Duplicate `unit_ids` now raise
    `ValueError` (label-based selection requires uniqueness).
  - **Decode results** (`DecodingResult`) return a `Dataset` with dims
    `("time", "bin")` (a posterior over space per time bin; no `unit_id` axis).
    The `posterior` data var holds the posterior, with the same `bin_center_*`
    coordinate logic and `units` / `env` / `software_version` attrs.

    Before → after:

    ```python
    # before (DataArray, integer coords)
    da = result.to_xarray()
    da.sel(neuron=0)
    # after (Dataset, real unit_id labels)
    ds = result.to_xarray()
    ds.sel(unit_id=result.unit_ids[0])
    ```

- The two terminal verbs now mean **one** thing on every result class.
  `to_dataframe()` on the batch (plural) encoding results — `SpatialRatesResult`,
  `DirectionalRatesResult`, `ViewRatesResult`, `EgocentricRatesResult` — is now
  **dense tidy**: one row per `(unit, bin)` (single-unit results: one row per
  `bin`), always carrying a `unit_id` column plus the bin-center coordinate
  columns (`bin_center_x`/`y`/`z` for Cartesian, `bin_center_distance`/`angle`
  for polar egocentric, `bin_center_angle` for directional), `firing_rate`, and
  `occupancy`. The **per-unit summary** that `to_dataframe()` used to return
  (one row per neuron with `peak_x`, `peak_rate`, `spatial_info`, `sparsity`,
  `grid_score`, `border_score`, `cell_type`, etc.) has moved to the new
  `summary_table()`, which is `unit_id`-indexed. This is a clean break: there is
  no mode flag and no transition shim. The `neuron_ids=` keyword on the old
  per-unit `to_dataframe()` is replaced by `unit_ids=` on `summary_table()`
  (defaulting to the result's own `unit_ids`).

    Before → after:

    ```python
    # before — to_dataframe() returned one row per neuron with metric columns
    df = result.to_dataframe()           # columns: neuron_id, peak_x, ...
    place = df[df["cell_type"] == "place"]

    # after — summary_table() is the per-unit summary; to_dataframe() is dense
    summary = result.summary_table()     # one row per unit, unit_id-indexed
    place = summary[summary["cell_type"] == "place"]
    dense = result.to_dataframe()         # one row per (unit, bin), carries unit_id
    ```

### Added

- Memory-safe summary decoding for long sessions. `decode_position_summary`
  is a new sibling of `decode_position` that streams over time, computing the
  posterior one time-block at a time and reducing each block to per-time
  scalars/vectors (`map_position` / `map_bin`, `mean_position`,
  `posterior_entropy`, `peak_prob`) without ever materializing the full
  `(n_time, n_bins)` posterior. It returns a new `DecodingSummary` frozen
  dataclass (alongside `DecodingResult`) carrying `ResultMixin` and the
  standard terminal verbs — `to_dataframe()` (one row per time bin),
  `summary()`, `plot()`, and `to_xarray()` (a track `Dataset` with a `time`
  dim and **no** `bin` posterior axis) — sharing accessor names and column
  conventions with `DecodingResult` so user code ports between the two.
  `decode_session_summary` is the matching one-call encode→bin→decode wrapper
  (sibling of `decode_session`). The summary reductions are bit-for-bit
  identical to reducing the full posterior for `map_position` / `map_bin`, and
  match to floating-point tolerance for `mean_position` / `posterior_entropy` /
  `peak_prob`.

- Experiment-shaped factory presets on `Environment` that speak experiment
  vocabulary and delegate to the existing `from_*` factories:
  - `Environment.open_field(positions, bin_size, ...)` — the only
    positions-based preset; delegates to `from_samples` with `fill_holes=True`
    flipped on (a sensible open-arena default that fills interior gaps).
  - `Environment.linear_track(*, endpoints=..., node_positions=..., bin_size)`
    — builds a 1D track graph (`is_linearized_track == True`) from an explicit
    topology (two endpoints for a straight track, or waypoints for a
    piecewise-linear track) and delegates to `from_graph`.
  - `Environment.maze(kind, *, track_graph=..., node_positions=..., bin_size)`
    — assembles the standard W / plus / T track-graph topology (or accepts a
    ready `networkx` graph) and delegates to `from_graph`.

  Track/maze presets require an explicit topology spec; raw positions cannot
  infer a linear/W/plus/T graph, and calling them without a topology raises a
  clear `ValueError`.

- `to_xarray()` on `DirectionalRatesResult`, `ViewRatesResult`, and
  `EgocentricRatesResult` (the directional/view/egocentric population results
  previously had no xarray export). Each returns the labeled `xr.Dataset`
  described under Breaking changes above.

- Durable unit identity on encoding/events results. Every population result
  (`SpatialRatesResult`, `DirectionalRatesResult`, `ViewRatesResult`,
  `EgocentricRatesResult`, `PopulationPeriEventResult`) now carries a
  `unit_ids: np.ndarray` field (plus an optional `unit_table: pd.DataFrame |
  None`), and every single-unit result (`SpatialRateResult`,
  `DirectionalRateResult`, `ViewRateResult`, `EgocentricRateResult`,
  `PeriEventResult`) carries a singular `unit_id`. Indexing or iterating a
  population result stamps the per-unit label onto the child
  (`rates[i].unit_id == rates.unit_ids[i]`, iteration preserves order and
  labels). The batch compute functions (`compute_spatial_rates`,
  `compute_directional_rates`, `compute_view_rates`,
  `compute_egocentric_rates`, `population_peri_event_histogram`) gained a
  keyword-only `unit_ids=` parameter that threads onto the result; a
  wrong-length value raises a clear `ValueError`. Fully back-compatible:
  `unit_ids` defaults to `np.arange(n_units)` and the new fields are
  `compare=False`, so existing callers and equality/hash behavior are
  unchanged.

- `summary_table()` — the per-unit summary terminal verb — on every batch
  encoding result (`SpatialRatesResult`, `DirectionalRatesResult`,
  `ViewRatesResult`, `EgocentricRatesResult`) and on `PopulationPeriEventResult`.
  Returns one row per unit, `unit_id`-indexed, with that result's scalar metric
  columns (peak location/rate, spatial info, grid/border score, cell type,
  preferred direction/distance, etc.). Accepts an optional `unit_ids=` to
  relabel the index.

- PSTH results now carry the uniform result surface. `PeriEventResult` and
  `PopulationPeriEventResult` inherit the canonical `ResultMixin` and implement
  the terminal verbs: `to_dataframe()` (dense — one row per time bin for the
  single-unit result, one row per `(unit, time-bin)` for the population result,
  always carrying `unit_id`), `summary()` (flat dict of headline scalars —
  peak rate/latency, baseline rate; population adds `mean_peak_rate` /
  `population_peak_latency`), `PopulationPeriEventResult.summary_table()` (one
  row per unit with `peak_rate` / `peak_latency` / `baseline_rate`), and
  `plot()` (delegates to `plot_peri_event_histogram`, returns the axis).

- `decode_session(env, spike_times, times, positions, *, dt, ...)` — one-call
  encode→bin→decode golden path in `neurospatial.decoding.session`.  Glues
  `compute_spatial_rates`, `bin_spikes_in_time`, and `decode_position` into a
  single function so beginners can decode position in ≤10 lines.  Exported from
  `neurospatial.decoding` (`from neurospatial.decoding import decode_session`).
  Accepts an optional `encoding_models=` array to bypass the encoding step
  entirely.
  Extra keyword arguments are forwarded verbatim to `decode_position`.

- `as_spike_trains` — public helper that coerces the various spike-input
  formats (1D array, NaN-padded 2D array, list of scalars, list of 1D arrays)
  into the canonical list of per-neuron spike-time arrays. Exported from
  `neurospatial.encoding` (and present in `__all__`); the implementation lives
  in `neurospatial.encoding._spikes`. It standardizes the container shape only
  — spike-time values are never shifted, rescaled, or aligned. (This is the
  previously-internal `normalize_spike_times`, renamed before any public
  release so the name reads as a structural conversion, not a value transform;
  no deprecated alias is kept since the public name was never released.)

- `classify(*, ...)` — a single-type boolean cell-type predicate (returns
  `NDArray[np.bool_]`) on every batch encoding result: `EgocentricRatesResult`
  (OVC, `min_info=0.3`), `ViewRatesResult` (view cell, `min_info=0.5`),
  `DirectionalRatesResult` (HD cell, `min_mvl`/`alpha`), and `SpatialRatesResult`
  (place cell, `min_spatial_info=0.5`). These replace the per-domain
  `detect_ovcs` / `detect_view_cells` / `detect_hd_cells` detectors (now
  deprecated aliases).

- `label_cell_types(...)` on `SpatialRatesResult` — the multi-class string
  labeler (`"place"`/`"grid"`/`"border"`/`"unclassified"`, returns
  `NDArray[np.str_]`). This is the renamed `detect_cell_types` and is kept
  deliberately SEPARATE from the boolean `classify` (different return type).

- `is_place_cell(...)` — a single-neuron place-cell predicate, both as a free
  function in `neurospatial.encoding.spatial` (exported from
  `neurospatial.encoding`) and as a `SpatialRateResult.is_place_cell()` method.
  Mirrors `is_spatial_view_cell` / `is_object_vector_cell` and agrees with
  `detect_place_fields` (returns `True` iff that detector finds ≥1 field).

- `decode_position(env, spike_counts, encoding_models, dt, ...)` now accepts a
  population rate result object (anything exposing a `firing_rates` attribute,
  e.g. `SpatialRatesResult`) directly in place of the raw `(n_neurons, n_bins)`
  array, removing the `np.stack([r.firing_rate ...])` glue between the encoding
  and decoding steps.

- New keyword-only parameter `warn_on_drop: bool = True` on
  `bin_spike_train`, `bin_spike_trains` (`encoding/_binning.py`),
  `compute_spatial_rate`, and `compute_spatial_rates` (`encoding/spatial.py`).
  Set to `False` to intentionally silence all spike-drop warnings (e.g. when
  the caller handles the diagnostic themselves).

### Performance

- `decode_session_summary` now **streams the time-binning** so the full
  `(n_time, n_neurons)` spike-count matrix is never materialized. It builds the
  encoding model once over the whole session (small, `(n_neurons, n_bins)`),
  then bins spikes block-by-block against a contiguous slice of the global time
  grid and decodes + reduces each block via the same shared inner-loop helper as
  `decode_position_summary`. Peak memory is now
  `O(time_chunk × max(n_neurons, n_bins))` plus the `(n_neurons, n_bins)`
  encoding model — **independent of session length** — meeting the
  1 hr / 25 ms / 5000-bin / <500 MB summary-decode DoD golden path (the dense
  `(144000, 1000)` count matrix alone would be ~1.15 GB). The result is
  byte-for-byte identical to the prior materialize-then-stream path; per-block
  counts are binned against the precomputed global edges so they match a single
  global histogram exactly, and boundary spikes are counted exactly once.
  `decode_session` (the full-posterior path) is unchanged.

- `decode_position` gains two keyword-only memory knobs with **no change to its
  return contract** (`.posterior` stays a fully-materialized `ndarray`):
  - `dtype=np.float32` stores and computes the posterior in single precision,
    halving stored and transient memory (parity with float64 to ~1e-6
    relative). Every `DecodingResult` method works unchanged on a float32
    posterior.
  - `time_chunk` is now **hybrid**. `time_chunk=None` (the default) keeps the
    full-matmul path **byte-for-byte unchanged** — the Poisson log-likelihood is
    computed once over the whole window and normalized at once (transient peak
    ~3× the stored posterior). An **explicit `time_chunk=k`** now computes the
    Poisson log-likelihood **blockwise directly into the preallocated
    posterior**, so the full-size log-likelihood and its working copy are never
    materialized — cutting the transient peak to **~1×** over the returned
    posterior (the posterior itself is unavoidably 1×, since `decode_position`
    returns the full dense array). The opt-in path is **tolerance-equal**, not
    byte-exact, to the full path: the per-block likelihood matmul is a different
    BLAS shape than the full matmul, so it differs by ~1e-15 (MAP/argmax
    identical; every row sums to 1). For a path that never holds even the full
    posterior, use `decode_position_summary`.

  For sessions where even the stored dense posterior is too large to hold, use
  the new `decode_position_summary` / `decode_session_summary` (see **Added**),
  which never materialize the full `(n_time, n_bins)` posterior.

- `compute_spatial_rates` gains a keyword-only `dtype` (`np.float32` /
  `np.float64`, default `np.float64`). `dtype=np.float32` halves the stored
  `(n_units, n_bins)` rate-map array. The rate computation (GEMM / division) is
  still performed in float64 and only the final result is cast, so float32
  values match the float64 default within float32 tolerance. `decode_session` /
  `decode_session_summary` now accept their own `dtype` parameter (default
  float64) that honors float32 end-to-end — the encoding-model working set and
  the posterior — so `decode_session(dtype=np.float32)` halves the decode
  working set on the golden path (see the `decode_session` / `decode_session_summary`
  `dtype` entry above). Default `np.float64` leaves every existing caller
  byte-for-byte unchanged; any other dtype raises `ValueError`.

- Documented the dense diffusion-kernel **O(n²) memory cost** and added a loud
  high-bin memory **warning**. The heat kernel `exp(-tL)` of a connected graph
  is dense by construction (every entry > 0), so it always costs
  `n_bins**2 * 8` bytes of float64 memory (≈ 3.2 GB at 20,000 bins).
  `compute_diffusion_kernels` and `env.compute_kernel` now emit a loud
  `UserWarning` (with a GB estimate) above 3,000 bins and then **proceed** —
  there is **no hard limit** and no `allow_large` opt-out. The warning names the
  size, the GB estimate, the dense O(n²) reason, and the fixes (reduce bins or
  use `smoothing_method="binned"`). No numerical results change — this is
  documentation plus a warn-and-proceed guard. The reliable scale wins this
  release remain float32 rate maps and the memory-safe summary decode (above). A
  faster, lower-peak `expm_multiply` / Chebyshev rewrite of the kernel is a
  **deferred stretch goal** and is intentionally **not** part of this release.

- Warned on the dense **Gaussian-KDE** high-bin path the same way as the
  diffusion kernel. `smoothing_method="gaussian_kde"` builds a dense
  `(n_bins, n_bins)` weight matrix (`exp(-d²/2σ²)`, every entry > 0), so it
  carries the same O(n_bins²) memory cost; it now emits a loud `UserWarning`
  (with a GB estimate) above the shared `_LARGE_KERNEL_THRESHOLD` (3,000 bins)
  and proceeds — no hard limit, no `allow_large`. One warn threshold is shared
  by both dense smoothing paths instead of a divergent copy. Also corrected
  stale `encoding/_smoothing.py` docs that wrongly described the diffusion
  kernel as "sparse" / `O(n_bins)` — it is dense `(n_bins, n_bins)`,
  O(n_bins²) per neuron, with a one-time O(n_bins³) matrix-exponential build.
  No numerical results change.

- `SpatialRatesResult.summary_table()` no longer double-computes grid and
  border scores. It previously ran the expensive per-neuron grid/border score
  computation **twice** per call (once for the `grid_score`/`border_score`
  columns and again inside `label_cell_types()`); it now computes each once and
  forwards them. `label_cell_types()` gains optional keyword-only
  `grid_scores=` / `border_scores=` parameters to accept precomputed score
  arrays (validated to be 1-D and length `n_neurons`); when omitted it
  recomputes as before, so existing callers are unchanged.

- `population_coverage()` gains a keyword-only `n_jobs` parameter (default `1`)
  to parallelize per-neuron place-field detection via joblib (`-1` uses all
  CPUs). `n_jobs=1` keeps the sequential path with no joblib overhead; results
  are byte-for-byte identical regardless of `n_jobs` (returned data identical;
  per-neuron exclusion warnings are not surfaced under `n_jobs != 1`).

### Changed

- **Default rate-map output changed for gappy / out-of-bounds data.** With the
  new `max_gap` default of `0.5 s`, `compute_spatial_rate` /
  `compute_spatial_rates` (and `decode_session` / `decode_session_summary`,
  which forward `max_gap`) now exclude spikes inside large tracking gaps and
  out-of-bounds excursions from the numerator so it matches the occupancy
  denominator. See the **Fixed** entry "Firing-rate numerator/denominator
  alignment on the FULL interval mask" for the full rationale and the
  `max_gap=None` opt-out.

- `detect_region_crossings` argument order changed to follow the
  behavioral-segmentation convention:
  `(position_bins, times, env, *, region_name, direction=...)`. The old
  positional order `(position_bins, times, region_name, env, ...)` is still
  accepted for one release (transitional dispatch emits a `DeprecationWarning`)
  and will be removed in 0.7.

- Docs/examples now teach `decode_session` as the one-call decode golden path;
  the manual 3-call path (`compute_spatial_rates` → `bin_spikes_in_time` →
  `decode_position`) is kept as an "Advanced: manual three-call path" section.
  `examples/20_bayesian_decoding` now leads with `decode_session`; a new
  "Workflow 2: Bayesian Decoding (one call)" section was added to
  `docs/user-guide/workflows.md` (with a `workflows_decode_session_golden_path`
  CI snippet in `docs/snippets.yml`); and `README.md` points to
  `from neurospatial.decoding import decode_session` as the position-decoding
  entry point.

- Docs (Phase 0.6 sweep): rewrote Workflow 1 in `docs/user-guide/workflows.md` to use the
  canonical `compute_spatial_rate(env, spike_times, times, positions, ...).firing_rate` idiom
  with `simulate_trajectory_ou` + `PlaceCellModel` fixtures, replacing the hand-rolled
  `np.histogram` / `scipy.ndimage.gaussian_filter` approach. Added a CI snippet entry
  (`workflows_place_field_canonical`) to `docs/snippets.yml`.

### Deprecated

All of the following emit a `DeprecationWarning` and are scheduled for removal
in 0.7. Each old name forwards to its replacement with unchanged behavior.

- `EgocentricRatesResult.detect_ovcs` → `EgocentricRatesResult.classify`.
- `ViewRatesResult.detect_view_cells` → `ViewRatesResult.classify`.
- `DirectionalRatesResult.detect_hd_cells` → `DirectionalRatesResult.classify`.
- `SpatialRatesResult.detect_cell_types` → `SpatialRatesResult.label_cell_types`
  (the multi-class string labeler; not folded into `classify`).
- `ViewRateResult.peak_view_location` → `ViewRateResult.peak_location`.
- `ViewRatesResult.peak_view_location` → `ViewRatesResult.peak_locations`.
- `detect_region_crossings` old positional order
  `(position_bins, times, region_name, env, ...)` → new order
  `(position_bins, times, env, *, region_name, ...)`.

### Fixed

- `decode_position_summary` now validates `prior` shape (was silently
  truncating over-long 2-D priors), matching `decode_position`. A 1-D prior
  must be `(n_bins,)` and a 2-D time-varying prior must be exactly
  `(n_time, n_bins)`; an over-long or short 2-D prior, a wrong-length 1-D
  prior, or a non-1-D/2-D prior now raises `ValueError` before streaming
  instead of silently slicing the prior to the decoded time range.

- **Firing-rate numerator/denominator alignment on the FULL interval mask.**
  A firing-rate map is `spike_counts (numerator) / occupancy (denominator)`
  per bin. `env.occupancy` drops a trajectory interval `k` for **three**
  reasons — `dt[k] > max_gap` (large tracking gap), `speed[k] < min_speed`
  (low speed), and `start_bin[k] < 0` (interval's start sample out of the
  active environment) — but the spike binner previously only filtered by the
  time window and (since the speed-filter work) by speed. A spike inside a
  dropped interval (e.g. a 1 s tracking gap, or an out-of-bounds excursion)
  was therefore **counted in the numerator** while occupancy **excluded that
  interval's time from the denominator**, inflating/biasing the rate. The
  spike numerator and the occupancy denominator now drop the **identical** set
  of intervals via one shared `interval_valid_mask` helper (the single source
  of truth that `env.occupancy` also consumes). `compute_spatial_rate` /
  `compute_spatial_rates` gain a keyword-only `max_gap: float | None = 0.5`
  (matching `env.occupancy`'s default, so occupancy behavior is unchanged)
  that gates **both** sides identically.
  - **Behavior change:** rate maps now differ for sessions that contain large
    tracking gaps (intervals longer than `max_gap`) or out-of-bounds samples —
    previously those rates were inflated. This is a correctness fix. Pass
    `max_gap=None` to disable gap gating on **both** sides (restoring the
    pre-fix, no-gap-gating behavior while keeping numerator and denominator
    aligned).
  - **No more silent empty rate maps.** When the interval filter excludes
    **every** trajectory interval (so occupancy is all-zero and the rate map is
    all-NaN/0), `compute_spatial_rate` / `compute_spatial_rates` now emit a
    single `UserWarning` naming the active gate(s) (`max_gap`, `min_speed`,
    and/or the out-of-bounds-start possibility) and suggesting fixes (check
    units; pass `max_gap=None`). Previously only the `min_speed` gate warned —
    a too-large `max_gap` (or a wrong-units one) and the out-of-bounds-start
    rule emptied the map **silently**. Gated by `warn_on_drop=True` (the
    default); fires once per call (not per neuron in the batch path).

- `decode_session` now warns loudly when most spikes fall outside the decode
  time window `[times.min(), times.max()]` instead of silently dropping them.
  Previously, when `encoding_models=` was passed (which skips
  `compute_spatial_rates`), spikes outside the window were silently discarded
  by `bin_spikes_in_time`'s `np.histogram`, so a milliseconds-vs-seconds unit
  mismatch produced an all-zero count matrix and a plausible-but-wrong
  posterior with no warning.  `decode_session` now owns a single
  `UserWarning` (naming the dropped count/total, percentage, decode window,
  spike range, and units hypothesis) that covers **both** the
  `encoding_models`-provided and `encoding_models=None` branches; the
  encoder's now-redundant duplicate is suppressed.  A new keyword-only
  `warn_on_drop: bool = True` parameter silences it for genuinely sparse
  sessions.

- The bare-`Environment()` error now uses a unique code `[E1006]` (was
  `[E1001]`, which collided with "No active bins found") and points at the
  correct docs host (`https://edeno.github.io/neurospatial/`).  Documented in
  `docs/errors.md`.

- `Environment.distance_to(region_name)` now raises `RegionNotFoundError`
  (from `neurospatial._exceptions`) instead of a bare `KeyError` when the
  named region is absent.  `RegionNotFoundError` subclasses `KeyError`, so all
  existing `except KeyError` blocks keep working without change.

- Removed stale `compute_firing_rate(...)` calls (that function does not exist publicly) from
  `docs/user-guide/workflows.md` (Workflow 3) and `docs/user-guide/spatial-analysis.md`;
  replaced with the correct `compute_spatial_rate(env, spike_times, times, positions, ...).firing_rate`
  API and argument order.

- Replaced 11 broken `env.plot(field, ax=...)` calls in `docs/user-guide/spike-field-primitives.md`
  and `docs/user-guide/rl-primitives.md` with `env.plot_field(field, ax=...)`. The `env.plot()`
  method's first positional argument is `ax`, not a field array, so passing a field there was silently
  broken.

- Updated `examples/20_bayesian_decoding.py` (and the jupytext-paired `.ipynb`) to use the batch
  `compute_spatial_rates(env, spike_times_list, times, positions, ...).firing_rates` for encoding
  models and the canonical `bin_spikes_in_time(spike_trains, dt, t_start, t_stop)` helper for
  time-binned spike counts; regenerated the notebook via `jupytext --sync`.

- Bumped stale version strings from `v0.4.0` to `v0.5.0` in `docs/index.md` (status line and
  BibTeX entry) and `README.md` (dependency table header and BibTeX entry).

- `GraphValidationError` messages in `layout/validation.py` and the wrapping
  `ValueError` in `environment/core.py` no longer reference the internal
  developer guide `CLAUDE.md`.  Error text now points to the public issue
  tracker (`https://github.com/edeno/neurospatial/issues`) instead.  A
  permanent repo-wide backstop test (`tests/test_no_internal_doc_refs.py`)
  asserts that no source file under `src/neurospatial/` contains this string,
  preventing the leak from regressing.

- `Environment.__init__` now raises a beginner-grade `ValueError` when called
  without arguments (i.e. bare `Environment()`).  The old message "layout
  parameter is required" gave no actionable guidance; the new message explains
  that `Environment` must be created through a factory method, shows a concrete
  correct example (`Environment.from_samples(data, bin_size=2.0)`), lists the
  other available factories (`from_polygon`, `from_graph`, `from_grid_mask`,
  `from_pixel_mask`), and links to the online docs — matching the style already
  used by `EnvironmentNotFittedError`.  The exception type remains `ValueError`
  so existing `except ValueError` callers are unaffected.

- `align_spikes_to_events` in `events/alignment.py` now rejects `event_times`
  containing `Inf` values with a descriptive `ValueError`, matching the
  existing `spike_times` Inf check and fulfilling the docstring promise.
  Previously an `Inf` event time silently produced an empty-or-wrong result.

- `behavior.trajectory` public functions (`compute_turn_angles`,
  `compute_step_lengths`, `mean_square_displacement`) and
  `behavior.navigation.traveled_path_length` now coerce `positions` (and
  `times` for MSD) with `np.asarray` at the public boundary before any
  `.ndim`/`.shape` access. Passing a plain Python list no longer raises a
  confusing `AttributeError`; valid list-of-lists inputs succeed, and
  malformed inputs raise a descriptive `TypeError` or `ValueError`.

- `bin_spike_train` and `bin_spike_trains` in `encoding/_binning.py` no
  longer silently drop spikes outside the trajectory time window or spikes
  that map to inactive environment bins.  When the dropped fraction exceeds
  50 % (or all spikes are dropped), a `UserWarning` is emitted naming the
  dropped count, total, both time ranges, and a units-hypothesis hint (e.g.
  spike_times in milliseconds vs. times in seconds).  Two separate messages
  cover the two drop causes (time-window and inactive-bin).  The batch path
  (`bin_spike_trains`, `compute_spatial_rates`) warns exactly **once per
  cause** in the main process — never from joblib worker processes where
  warnings are commonly swallowed.  Default behaviour for in-window spikes
  is byte-for-byte unchanged.

### Documentation

- `population_coverage` docstring example now shows the vectorized batch path
  (`compute_spatial_rates(...).firing_rates`) instead of the per-neuron
  `compute_spatial_rate` loop; the pre-existing arg-order bug
  (`population_coverage(firing_rates, env)`) has been corrected to
  `population_coverage(env, firing_rates)`.
- `population_coverage` shape-mismatch `ValueError` message now steers users to
  `compute_spatial_rates` (the batch function) rather than the slow
  `compute_spatial_rate` + `np.stack` recipe.
- `compute_spatial_rate` (singular) docstring now includes a short note pointing
  many-neuron users to `compute_spatial_rates` (plural), which shares occupancy
  and smoothing-kernel work across the whole population.

## [v0.5.0] - 2026-06-04

## What's Changed

### Features

### Bug Fixes
- fix(io,regions): atomic writes, NWB metadata round-trip, deep immutability (4307973)
- fix(animation): grid artist reuse, frame_times, figure/capture leaks (8f862d3)
- fix(decoding,stats,events): PSTH window, weighted Rayleigh, posterior NaN (301d2b0)
- fix(simulation): RNG independence, exact Poisson, mixed-mode kwargs (f00c048)
- fix(encoding): bearing wrap, occupancy masking, phase-precession optimizer (1525ffd)
- fix(environment,behavior,annotation): invariants, segmentation, leaks (d5c9f34)
- fix(ops,layout): correctness + safety fixes in core primitives (cefe030)
- docs(plan): mark test-suite remediation complete (9f18cc6)
- fix(encoding): recover egocentric distance tuning in binned rate (ef5090a)
- fix(simulation): place uniform field centers in the interior, not on the boundary (9872487)

### Documentation
- docs(plan): mark test-suite remediation complete (9f18cc6)
- docs: address review follow-up on the fix-all changeset (a2ca036)
- test: reword two docstrings to drop implementation-plan references (28105fe)
- docs: refresh UX-facing onboarding docs (4080f49)
- docs: update CHANGELOG.md for v0.4.0 (c03df84)

### Other Changes
- chore(release): 0.5.0 (#4) (d1afe9d)
- chore: remove completed test-suite remediation plan (8a7a04b)
- test(animation): drive visual regression through production renderer (8e5ed03)
- test: dedup shared test helpers into shared modules (review follow-up) (215c971)
- test: reword two docstrings to drop implementation-plan references (28105fe)
- test: tighten thresholds, strengthen sim recovery, hygiene (Phase 7) (fad0dcb)
- test: replace mocks with real-path tests where they hid integration (Phase 8) (ad3d105)
- test(ops,layout,environment): core-primitives behavioral coverage (Phase 5) (e23365d)
- test(nwb): add NWBHDF5IO disk round-trip tests for writers (Phase 6) (628acb2)
- test(animation): verify real cross-backend color-mapping parity (Phase 4) (b72dc61)
- test(decoding,stats,events): add closed-form + analytic-reference correctness tests (Phase 3) (d4f8da4)
- test(encoding): add end-to-end recovery + NumPy/JAX parity tests (Phase 2) (a8b216e)
- test(encoding): add object_vector_score tests; fix OVC convention doc + CLAUDE.md drift (d73cdc8)

**Full Changelog**: https://github.com/edeno/neurospatial/compare/v0.4.0...v0.5.0

## [0.4.0] - 2026-05-26

This release is the v0.4 UX cleanup: a wide-ranging consolidation of
public-API names, argument orders, return types, error semantics, and
example coverage. There are **no deprecations**; every change is a
clean delete-and-replace. Pin to `<0.4.0` if you need the old surface.

### Breaking changes

#### Parameter renames

- **`distance_metric` / `distance_type` / `use_geodesic` → `metric`** across
  all physical-distance APIs. Legal values are `{"euclidean", "geodesic"}`.
  Affects `Environment.distance_to`, `compute_egocentric_rate(s)`,
  `compute_egocentric_distance`, `compute_spatial_rate(s)`,
  `ObjectVectorCellModel`, `PlaceCellModel`, `BoundaryCellModel`, and the
  boundary / border modules.
- **`smoothing_sigma` / `kernel_bandwidth` → `bandwidth`** across smoothing
  APIs (`compute_spatial_rate(s)`, `compute_view_rate(s)`,
  `compute_egocentric_rate(s)`, `Environment.smooth`, KDE helpers).
- **`velocity_threshold` / `speed_threshold` / `threshold` → `min_speed`**
  across velocity-based behaviour segmentation
  (`segment_by_velocity`, `heading_from_velocity`, etc.).
- **Overlay `data=` → semantic name.** `PositionOverlay(data=...)` →
  `PositionOverlay(positions=...)`; `HeadDirectionOverlay(data=...)` →
  `HeadDirectionOverlay(headings=...)`.

#### Result-class field renames

- **`EgocentricRateResult.ego_env` → `env`**;
  **`ViewRateResult.view_occupancy` → `occupancy`**.
- **`PeriEventResult.firing_rate`** is now a cached attribute, not a method.
  Replace `result.firing_rate()` with `result.firing_rate`.
- **`DecodingResult.uncertainty` → `posterior_entropy`** (matches the free
  function in `decoding/estimates.py`).
- **Singular vs plural method/attribute normalization** on result classes
  (single-neuron results use singular methods; batch results use plural).
  Renames: `SpatialRateResult.peak_firing_rates()` → `peak_firing_rate()`,
  `SpatialRateResult.peak_locations()` → `peak_location()`,
  `ViewRateResult.peak_view_locations()` → `peak_view_location()`.
- **`is_X_cell` method names** normalized to match the free-function names
  (`is_object_vector_cell`, `is_spatial_view_cell`,
  `is_head_direction_cell`).

#### Argument-order canonicalization

- **Encoding functions are now `env`-first**, with the canonical order
  `(env, spike_times, times, positions, headings?, object_positions?, *, ...)`.
  Affects `compute_spatial_rate(s)`, `compute_egocentric_rate(s)`,
  `compute_view_rate(s)`, `detect_place_fields`, `is_spatial_view_cell`,
  `is_object_vector_cell`, `is_border_cell`, and friends.

  ```python
  # v0.3
  compute_spatial_rate(spike_times, times, positions, env)
  compute_egocentric_rate(spike_times, times, positions, headings,
                          object_positions, env=env)
  # v0.4
  compute_spatial_rate(env, spike_times, times, positions)
  compute_egocentric_rate(env, spike_times, times, positions,
                          headings, object_positions)
  ```

- **`compute_directional_rate` / `is_head_direction_cell`** keep the
  heading-domain-native `(spike_times, times, headings, *, ...)`
  signature — this is the documented exception to the env-first rule
  (heading is a circular angular variable, not a spatial position).
  See the function docstrings and `CLAUDE.md` "Canonical Argument
  Order".
- **Egocentric ops** `allocentric_to_egocentric` /
  `egocentric_to_allocentric` reorder to `(positions, headings, targets)`.
- **Behavioural segmentation** functions reordered to
  `(position_bins, times, env, *, ...)`.
- **`distance_to_reward`** in `events.regressors` reordered to
  `(env, times, positions, reward_times, ...)`.
- **`fit_isotonic_trajectory` / `fit_linear_trajectory`** reordered to
  `(env, posterior, times, *, ...)` with a standardized `method`
  keyword.
- **`*` keyword-only separator** added consistently across the public
  API. Numerical parameters and verbose flags become keyword-only.

#### Coordinate / convention changes

- **`Environment.is_1d` → `Environment.is_linearized_track`.** Same
  semantics (a 1-D graph track embedded in 2-D world coordinates); the
  new name resolves the historical "is this n_dims==1 or a 2-D track?"
  ambiguity. Serialized environment metadata uses the new key — pre-v0.4
  saved environments will need to be re-saved.
- **`GridProperties.peak_coords` is now `(x_offset, y_offset)`** instead
  of `(row_offset, col_offset)`. Swap `peak_coords[:, 0]` (was row) for
  `peak_coords[:, 1]` (now y) when reading the second component.
- **`simulate_trajectory_ou(speed_units=...)`** is now required (was
  defaulted). Speed defaults switch from m/s to cm/s. Mismatch between
  `speed_units` and `env.units` raises rather than silently rescaling.

#### Removed (no aliases, no deprecation)

- **`Environment.save` / `Environment.load`.** The pickle path is gone.
  Use `Environment.to_file` / `Environment.from_file` (JSON metadata
  plus npz arrays).
- **`Environment.mask_for_region`.** Use `Environment.region_mask`.
- **`from_image` / `from_mask` factory aliases.** Replaced by
  `from_pixel_mask(image_mask, pixel_size, ...)` and
  `from_grid_mask(active_mask, grid_edges, ...)`.
- **`path_efficiency` (float-returning).** Use `compute_path_efficiency`
  which returns a `PathEfficiencyResult`.
- **Cross-domain re-exports.** Each public symbol now has exactly one
  canonical import path; the top-level `neurospatial` namespace no
  longer re-exports symbols from `encoding`, `decoding`, etc.

### Added

- **`PlaceFieldsResult` dataclass.** `detect_place_fields` returns a
  frozen dataclass with `fields`, `excluded_reason`, and `n_excluded`
  fields. Still iterable / sized / indexable, so existing `for f in
  detect_place_fields(...)` and `len(...)` patterns keep working.
  Closes the "silent drop when mean rate too high" failure mode.
- **`BinSequenceWithRuns` dataclass + new method.**
  `Environment.bin_sequence` always returns an `ndarray`;
  `Environment.bin_sequence_with_runs` returns a dataclass with `bins`,
  `run_starts`, `run_lengths`.
- **`MSDResult` and friends.** Misc result-type cleanup in trajectory
  analysis: `MSDResult`, `SpatialAutocorrelationResult`,
  `PathEfficiencyResult`.
- **`Environment.is_polar` property and `coordinate_kind` attribute.**
  `from_polar_egocentric` sets `coordinate_kind="polar"`. Methods that
  assume Cartesian (`distance_to`, `distance_between`,
  `Environment.contains`, `apply_transform`, `bin_at` on `(x, y)`
  input) raise on polar environments with a clear error.
  `plot_field` switches axis labels and skips the equal-aspect call so
  egocentric polar firing fields still render correctly.
- **Custom exception classes.** `EnvironmentNotFittedError` (already
  existed) now has a free-function variant; added `RegionNotFoundError`,
  `RegionAlreadyExistsError`, and three more in `_exceptions.py`.
- **`Environment.from_pixel_mask` and `Environment.from_grid_mask`
  factories** (replacing `from_image` / `from_mask`).
- **`Environment._state_version` invalidation token.** Cached
  properties verify the version on access; subset / transform / rebin
  bump it, so stale caches are surfaced loudly instead of returning
  silently-wrong results.
- **`Environment.__str__` returns `info()`** for quick inspection.
- **Glossary page** at [docs/glossary.md](https://edeno.github.io/neurospatial/glossary/) defining 14
  core terms. Linked from `docs/getting-started/core-concepts.md` and
  the README.
- **`docs/api/index.md` expansion.** Structured sections for
  `encoding`, `decoding`, `behavior`, `events`, `ops.egocentric`,
  `ops.visibility`, `ops.basis`, `stats`, `animation`, `io.nwb`.
- **`docs/examples/index.md` rewrite.** Goal → notebook table plus
  full per-notebook entries with Time + Prerequisites.
- **Notebooks 24–27.** Object-vector cells, head-direction tuning,
  peri-event PSTH, and NWB loading round-trip.
- **README "Your First Place Field" front-door example.** Canonical
  pattern using `simulate_trajectory_ou`, `PlaceCellModel`,
  `generate_population_spikes`, and `compute_spatial_rate`.
- **CI doc-snippet test.** `scripts/test_doc_snippets.py` plus
  `.github/workflows/test_docs.yml` re-executes a curated manifest of
  doc snippets on every PR.
- **CI notebook regen test.** `.github/workflows/test_notebooks.yml`
  re-executes `11_place_field_analysis.ipynb` per PR to catch silent
  regressions in the example surface.
- **Shared example styling.** `examples/_style.py` Wong / Okabe-Ito
  palette and fixed figure sizes. Wired into every tutorial notebook
  that previously set matplotlib rcParams inline (01-08, 19, 20,
  22-27). Notebooks 09-18 and 21 had no rcParams blocks and
  intentionally keep matplotlib defaults.

### Changed

- **Silent failures replaced with loud failures.**
  - `subset()` round-trip now returns a `MaskedGrid` instead of a one-off
    `subset` layout kind, so the result is fully serializable.
  - `bin_at` vs `map_points_to_bins` standardize on `-1` for
    out-of-environment samples in trajectory contexts.
  - `detect_place_fields` returns a `PlaceFieldsResult` with
    `excluded_reason` set instead of silently returning `[]`.
  - `batch_grid_scores` / `batch_border_scores` use NaN as the explicit
    failure marker and warn once per batch.
  - Fitted-state checks at entry of `compute_spatial_rate(s)`,
    `compute_egocentric_rate(s)`, `compute_view_rate(s)`,
    `decode_position` raise immediately instead of failing deep in the
    call stack.
  - `spike_times` validation rejects unsorted / negative / non-finite
    values with diagnostic messages.
  - `decode_position(validate=True)` is the default; rejects negative
    spike counts and posteriors that don't sum to 1.
- **Canonical exception types** throughout. Manual "not fitted" checks
  migrated to `EnvironmentNotFittedError`; warning-and-overwrite paths
  in `Regions.__setitem__` now raise.
- **Errors carry units and stack context.** Length-mismatch errors
  from `_binning` include a `context` arg so messages say "in
  compute_spatial_rate: ..."; magnitude errors include the offending
  unit.
- **Warning hygiene.** `UserWarning` for data-quality, `RuntimeWarning`
  for numerical fallbacks, `stacklevel=2` everywhere.
- **Production `print()` calls** replaced with module-level
  `logger.info` / `logger.debug`.
- **`Environment.bin_attributes`, `edge_attributes`,
  `differential_operator`** converted from `@cached_property` to
  methods (`get_bin_attributes()`, etc.) so the cost is visible.
- **`Environment.units`** validated against a small registry (`{"cm",
  "m", "mm", "px", None}`) with a `UserWarning` for unknown values.
  Documented as advisory.
- **Heading convention** documented explicitly in every function that
  takes a `headings` argument (allocentric world-frame: 0 = East,
  +π/2 = North; egocentric for OVC tuning: 0 = ahead, +π/2 = left).
- **`events.__init__`** is now eager (was lazy).
- **Bandit-task notebook** prints the download URL and exits cleanly
  when `data/` is missing; CI no longer fails on the example.

### Fixed

- **`repr(env)` `name=None` bug** for empty-string names. Now uses
  `repr(self.name)` so empty strings are visible as `''`.
- **`Environment._state_version` cache invalidation** prevents
  stale-cache reads after mutating operations.
- **Polar environment misuse** is now an error instead of producing
  silently-wrong distances or transforms.

### Removed

- **`Environment.save` / `Environment.load`** (pickle). Replaced by
  `to_file` / `from_file`.
- **`Environment.mask_for_region`.** Use `region_mask`.
- **`from_image` / `from_mask` factory aliases.** Replaced by
  `from_pixel_mask` / `from_grid_mask`.
- **`path_efficiency` float-returning function.** Use
  `compute_path_efficiency`.
- **All cross-domain re-exports** from top-level `neurospatial`.

### Major feature additions (v0.3.x development cycle)

The following features were developed during the v0.3.x development
line and ship as part of v0.4.0. The names below reflect the final
v0.4 surface — many of these symbols were introduced under earlier
names that were renamed during the M2 consolidation pass (see
**Breaking changes** above for the v0.3 → v0.4 mapping).

#### Added (features)

- **Spatial View Cells**: Firing-rate fields indexed by gaze location
  - `compute_view_rate()` / `compute_view_rates()` — single / batch
  - `ViewRateResult` frozen dataclass (`firing_rate`, `occupancy`,
    `env`, plus `view_spatial_information()`, `is_spatial_view_cell()`,
    `sparsity()`, `selectivity()` methods)
  - `is_spatial_view_cell()` free-function classifier
  - `SpatialViewCellModel` simulation model with three gaze models
    (`fixed_distance`, `ray_cast`, `boundary`)

- **Visibility and Gaze**: Ray-casting visibility for view cells
  - `FieldOfView` frozen dataclass with species presets
    (`FieldOfView.rat()`, `FieldOfView.primate()`)
  - `ViewshedResult` frozen dataclass (visible bins + visibility
    fraction)
  - `compute_viewed_location()` — gaze-directed location projection
  - `compute_viewshed()` / `compute_viewshed_trajectory()` /
    `compute_view_field()` — observer-position visibility analysis
  - `visible_cues()` — line-of-sight check to cue / landmark positions
  - `visibility_occupancy()` — time each bin was visible

- **Object-Vector Cells**: Firing fields in egocentric polar coordinates
  - `compute_egocentric_rate()` / `compute_egocentric_rates()`
  - `EgocentricRateResult` / `EgocentricRatesResult` frozen dataclasses
    (`firing_rate`, `occupancy`, `env`, plus `preferred_distance()`,
    `preferred_direction()`, `egocentric_spatial_information()`,
    `is_object_vector_cell()` methods)
  - `object_vector_score()` — distance × direction selectivity metric
  - `is_object_vector_cell()` free-function classifier
  - `plot_object_vector_tuning()` — polar heatmap visualization
  - `ObjectVectorCellModel` simulation model with von Mises directional
    tuning
  - `ObjectVectorOverlay` for animation with object–animal vectors

- **Egocentric Reference Frames**: Foundation for object-vector and view cells
  - `EgocentricFrame` dataclass with `to_egocentric()` / `to_allocentric()`
  - `allocentric_to_egocentric()` / `egocentric_to_allocentric()` —
    batch frame transforms
  - `compute_egocentric_bearing()` — angle to targets relative to
    heading (egocentric convention: 0 = ahead, +π/2 = left)
  - `compute_egocentric_distance()` — Euclidean and geodesic distance
  - `heading_from_velocity()` / `heading_from_body_orientation()` —
    derive heading from tracking data
  - `Environment.from_polar_egocentric()` — egocentric polar coordinate
    environment with optional circular connectivity

- **3D Transform Support**: Full N-dimensional affine transformation capabilities
  - New `AffineND` class for N-dimensional affine transforms using (N+1)×(N+1) homogeneous matrices
  - `Affine3D` type alias for convenience (equivalent to `AffineND` with n_dims=3)
  - 3D factory functions: `translate_3d()`, `scale_3d()`, `from_rotation_matrix()`
  - Integration with `scipy.spatial.transform.Rotation` for 3D rotations
  - `estimate_transform()` now auto-detects dimensionality (2D or 3D) from input points
  - `apply_transform_to_environment()` supports N-dimensional environments with validation
  - 45 new tests for 3D transforms including scipy integration
  - Backward compatible: `Affine2D` unchanged for existing 2D workflows

- **N-D Probability Mapping**: `alignment.py` now accepts N×N rotation matrices
  - `map_probabilities_to_nearest_target_bin()` supports 3D environments
  - Updated `_transform_source_bin_centers()` validates rotation matrix dimensionality
  - For 2D: Use `get_2d_rotation_matrix(angle_degrees)`
  - For 3D: Use `scipy.spatial.transform.Rotation.as_matrix()`

#### Changed (internal)

- **Internal**: Refactored `environment.py` (5,335 lines) into modular package structure for improved maintainability
  - Split into 11 focused modules: `core.py` (1,023 lines), `factories.py` (630 lines), `queries.py` (897 lines), `trajectory.py` (1,222 lines), `transforms.py` (634 lines), `fields.py` (564 lines), `metrics.py` (469 lines), `regions.py` (398 lines), `serialization.py` (315 lines), `visualization.py` (211 lines), `decorators.py` (77 lines)
  - Implemented mixin pattern: Environment inherits from all functionality mixins
  - No breaking changes - `from neurospatial import Environment` continues to work
  - All 1,076 tests passing (100% success rate)
  - Improved code organization for easier contribution and maintenance
  - Largest module is trajectory.py at 1,222 lines (down from original analysis.py at 2,104 lines)

#### Documentation

- **3D Support**: Updated dimensionality support documentation to reflect 3D transforms availability
  - Updated `docs/dimensionality_support.md` with 3D transform examples and feature matrix
  - Updated `docs/user-guide/alignment.md` with comprehensive 3D transformation examples
  - Added complete 3D alignment workflow example
  - Updated compatibility matrix: ~75% of neurospatial now works in 3D (up from 70%)

## [0.2.0] - 2025-11-04

### Added

#### Environment Operations (Complete Feature Set)

**Core Analysis Operations (P0)**

- `Environment.occupancy()` - Compute time-in-bin from trajectory data with speed filtering, gap handling, and optional kernel smoothing
- `Environment.bin_sequence()` - Convert trajectories to bin sequences with run-length encoding
- `Environment.transitions()` - Compute empirical transition matrices with adjacency filtering and normalization
- `Environment.components()` - Find connected components in environment graph
- `Environment.reachable_from()` - Compute reachable bins via BFS or geodesic distance

**Smoothing & Resampling (P1)**

- `Environment.smooth()` - Apply diffusion kernel smoothing to arbitrary fields
- `Environment.rebin()` - Conservative grid coarsening with mass/mean aggregation (grid-only)
- `Environment.subset()` - Extract subregions by bins, regions, or polygons

**Interpolation & Field Utilities (P2)**

- `Environment.interpolate()` - Evaluate bin-valued fields at continuous points (nearest/linear modes)
- `Environment.occupancy()` linear mode - Ray-grid intersection for accurate boundary handling (grid-only)
- `field_ops.py` module:
  - `normalize_field()` - Normalize to probability distribution
  - `clamp()` - Bound field values
  - `combine_fields()` - Weighted combination (mean/max/min)
  - `divergence()` - KL/JS divergence and cosine distance

**Utilities & Polish (P3)**

- `Environment.region_membership()` - Vectorized bin-to-region containment checks
- `Environment.distance_to()` - Compute distances to target bins or regions (Euclidean/geodesic)
- `Environment.rings()` - K-hop neighborhoods via BFS layers
- `Environment.copy()` - Deep/shallow copying with cache invalidation
- `spatial.map_points_to_bins()` - Enhanced with `max_distance` and `max_distance_factor` thresholds for deterministic boundary decisions

**Diffusion Kernel Infrastructure**

- `kernels.py` module:
  - `compute_diffusion_kernels()` - Matrix-exponential heat kernel on graphs with volume correction
  - `Environment.compute_kernel()` - Convenience wrapper with caching
  - Support for both transition and density normalization modes

**Documentation**

- `docs/user-guide/spatial-analysis.md` - Comprehensive 1,400+ line guide covering all operations with scientific context
- `docs/examples/08_complete_workflow.ipynb` - Enhanced workflow notebook with movement/navigation analysis
- All methods have NumPy-style docstrings with working examples
- "Why This Matters" sections explaining scientific motivation for key operations

### Changed

- **GraphLayout**: Now supports 1D layouts correctly (conditional `angle_2d`, dynamic `dimension_ranges`)
- **KDTree operations**: Now deterministic by default using `tie_break="lowest_index"`
- **All environment operations**: Use `@check_fitted` decorator for consistent state enforcement
- **Input validation**: Comprehensive validation with diagnostic error messages across all operations
- **Caching**: Object identity-based caching for kernels and spatial queries

### Fixed

- GraphLayout `angle_2d` computation for 1D graphs (was unconditionally assuming 2D)
- GraphLayout `dimension_ranges` now correctly handles 1D case
- Disconnected graph handling in connectivity tests
- Hexagonal layout interpolation edge cases

### Testing

- **1067 tests passing** (up from 614 in v0.1.0)
- **0 skipped tests** (eliminated all 12 previous skips)
- Performance benchmarks: occupancy on 100k samples, large transition matrices, kernel computation
- Integration tests: end-to-end workflows, multi-layout compatibility
- Edge case coverage: empty environments, single bins, disconnected graphs

### Internal

- Systematic debugging skill used to eliminate all test skips
- Test-driven development for all features
- Code review and UX review completed
- Pre-commit hooks for code quality

## [0.1.0] - 2025-11-03

### Added

- **CompositeEnvironment API parity**: Added `bins_in_region()`, `mask_for_region()`, `shortest_path()`, `info()`, `save()`, and `load()` methods to CompositeEnvironment for full API compatibility with Environment class
- **KDTree-optimized spatial queries**: CompositeEnvironment.bin_at() now uses KDTree for O(M log N) performance instead of O(N×M) sequential queries (enabled by default via `use_kdtree_query=True`)
- **Structured logging infrastructure**: New `_logging.py` module with NullHandler by default, enabling optional logging for debugging and workflow tracing
- **Centralized numerical constants**: New `_constants.py` module consolidating all magic numbers (tolerances, KDTree parameters, epsilon values) for consistent behavior
- **Comprehensive type validation**: CompositeEnvironment constructor now validates input types with actionable error messages
- **Graph metadata validation**: Added `validate_connectivity_graph()` to enforce required node/edge attributes from layout engines
- **Dimensionality support documentation**: New `docs/dimensionality_support.md` clarifying 1D/2D/3D feature support with compatibility matrix

### Changed

- **Updated alignment module**: Now uses centralized constants (`IDW_MIN_DISTANCE`, `KDTREE_LEAF_SIZE`)
- **Updated regions module**: Uses `POINT_TOLERANCE` constant for consistent geometric comparisons
- **Enhanced error messages**: CompositeEnvironment now provides detailed diagnostics for dimension mismatches and type errors
- **Clarified 2D-only transforms**: Updated `transforms.py` docstring to explicitly state 2D-only status and suggest scipy for 3D

### Fixed

- Removed unused `type: ignore` comment in `regular_grid.py`
- Fixed potential `KeyError` in logging by renaming `name` parameter to `env_name` (avoids conflict with LogRecord reserved field)

### Documentation

- Added comprehensive dimensionality support guide (1D/2D/3D feature matrix)
- Updated CLAUDE.md with latest patterns and requirements
- Added 18 new tests for CompositeEnvironment type validation
- Added 23 new tests for Environment error path coverage
- Added 28 new tests for graph validation

### Internal

- Consolidated duplicate dimension inference code
- All 614 tests passing
- Ruff and mypy checks passing
- Test coverage: 78%

### Highlights

- Initial release of neurospatial
- Core `Environment` class with factory methods
- Multiple layout engines (regular grid, hexagonal, triangular, graph-based)
- Region support for defining ROIs
- Composite environment functionality
- Alignment and transformation tools
- Comprehensive test suite
- NumPy-style docstrings throughout
- Automatic active bin detection from data samples
- NetworkX-based connectivity graphs
- 1D linearization for track-based experiments
- Spatial queries (bin_at, neighbors, shortest_path, distance_between)
- Visualization with matplotlib
- Morphological operations (dilation, closing, hole filling)

[Unreleased]: https://github.com/edeno/neurospatial/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/edeno/neurospatial/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/edeno/neurospatial/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/edeno/neurospatial/compare/v0.2.0...v0.4.0
[0.2.0]: https://github.com/edeno/neurospatial/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/edeno/neurospatial/releases/tag/v0.1.0
