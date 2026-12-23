# Handoff: the desktop GUI

Repo: `AhanDatta/Poker-Trainer`. The GUI branch (`951ca23` "Replace the
terminal UI with a desktop GUI; interactive review and hand export" and the
commits after it) is merged into `main`. Section 7 is the newest: the
`preflop-model` branch merged with the GUI, and preflop grading in it, on its
own branch. No PR exists for that one, so don't open one unless the user asks. The user's rules for commits and tests
are in `docs/HANDOFF-preflop-calibration.md`, section 2.

## What the GUI branch did

The user asked for three things, and all three are implemented:

1. **Review frequencies that didn't match.** The old TUI grid drew every
   cell at full height, quantized the mixes, and mixed class averages with
   exact-combo numbers. Now every number in the review comes from one
   per-combo table, `trainer::nodes::NodeHands`:
   - a cell's colored height is the share of that class's combos in range;
   - the bar under the grid is the reach-weighted average of the cells;
   - "class average" and "your exact combo" are labeled separately.

   A kittest test asserts that the grid average equals the range strategy.
2. **Interactive chart (GTO Wizard style).**
   - Click a class to see per-combo rows (mix, reach, EV); click a combo for
     its details.
   - The timeline shows every decision on the line for both players, and
     flags opponent deviations.
   - Tabs switch the grid to EV or to either player's range.
   - "Explore in Study ↗" opens the spot in study mode.
3. **Export.** The review's "⬇ Export" menu and History's "Copy export"
   produce Markdown (setup, stack depth, bet sizes, solver settings, hand
   history, and the solver's view of every decision; optionally every hand
   class) or JSON (adds the per-combo data). Files go to `<data dir>/poker-trainer/exports`.

The ratatui crate `crates/tui` was deleted. Its `charts_cmd.rs` and
`selfplay.rs` moved to `crates/gui`. The binary is still `poker-trainer`,
with the same CLI subcommands; `export` (`export_cmd.rs`) and
`solve-preflop` (`solve_preflop_cmd.rs`) came with `preflop-model`.

### Code map
- `crates/trainer/src/nodes.rs` (new): `NodeHands`, with the strategy
  quantized to u16 and the EV to i16 × `ev_scale`. Also
  `class_strategies`, `range_strategy`, `range_ev`, `combo_rows`,
  `SparseRange`, `LineNode`, `StreetSolve`, `range_notation`, and base64
  helpers.
- `crates/trainer/src/review.rs`: the background review records a
  `StreetSolve` (with `LineNode`s for both players) for each solved street.
  Heads-up uses `hu_config`/`run_hu`; 3-way uses `multi_config`/`run_multi`.
- `crates/trainer/src/save.rs`, `hand.rs`, `session.rs`: line data goes to
  `details.jsonl` next to `hands.jsonl`, and hands record a byte range into
  it. It's loaded lazily by `LiveHand::streets()`; `has_line_data()` tells
  whether a hand has any. Hands saved before this change have no line data,
  and the GUI's `legacy_view` handles them.
- `crates/trainer/src/export.rs` (new): `hand_markdown`,
  `hand_markdown_with(ExportOptions)`, `hand_json`, `file_name`. (The CSV
  files of `poker-trainer export` are `csv_export.rs`.)
- `crates/trainer/src/preflop_grade.rs`, `preflop_line.rs`: the hero's
  preflop grades, and a hand's preflop line with what the charts do at each
  decision (what the review, the table and the exports show).
- `crates/preflop`: the preflop model behind `solve-preflop` and the built-in
  9-max charts.
- `crates/gui/src/`:
  - `app.rs` (App, Screen, input, top bar, tick, on_exit flush)
  - `setup.rs`, `sizes.rs`, `table.rs`, `history.rs`
  - `score.rs` (score and sessions)
  - `review.rs`, `review/preflop.rs` (preflop decisions)
  - `strategy.rs` (grid/table views shared by review and study)
  - `study.rs`
  - `widgets.rs` (`hand_grid`, cards, bars, `action_keys`), `theme.rs`
  - `main.rs` (clap CLI)
- Tests:
  - `crates/gui/tests/ui.rs`: egui_kittest tests covering setup, play,
    review, export, explore-in-study, study flop/turn/editor, sessions,
    and setup controls; `tests/preflop.rs`: preflop grading and the
    position picker, without a solver; `tests/review_states.rs`: reviews
    opened mid-solve, of old saves, and of pots the solver doesn't analyze.
  - `crates/trainer/tests/line_data.rs`: heads-up and 3-way line data, plus
    save/load.
  - Unit tests in `nodes.rs` and `sizes.rs`.
- `crates/gui/examples/screenshots.rs`: plays a scripted hand and saves a
  PNG of every screen.

### Build, test, look at it
```bash
cargo build --workspace --all-targets
cargo test --workspace            # all green at 951ca23 (debug; ~3 min)
cargo clippy --workspace --all-targets   # clean at 951ca23
```
Screenshots on a headless Linux box need `apt-get install -y xvfb
libxkbcommon-x11-0 libegl1 libgl1-mesa-dri`. Then:
```bash
cargo build --release -p poker-trainer --example screenshots
xvfb-run -a -s "-screen 0 1440x900x24" ./target/release/examples/screenshots OUT_DIR [players] [seed] [width] [height]
```
The size is in points; the window is points × the display's scale. The
user's laptop is 1920×1080 at 150%, so a maximized window is about
1280×690 points: check layouts at that size too.
Gotchas:
- Don't run `cargo fmt --all`. The base branch isn't rustfmt-clean, so it
  reformats solver files this branch never touched. Run `rustfmt --edition
  2021` on the files you change instead.
- egui's default fonts lack → ↑ ↓ ▲ ▼ (they render as boxes). Use ➡ ⬆ ⬇.
- In kittest, `get_by_label*` panics when more than one node matches. Use
  the `has`/`click`/`wait_for` helpers in `tests/ui.rs`.

## What's left (the user's latest request)

The user asked:
- "Does this work with the GPU integration?"
- "Ensure that you're consistently using property-based testing as is done
  in the rest of the codebase."
- "Go back and check for issues in the code and test more extensively."

Items 1 and 2 are done; 3 is done except for some extra GUI tests. Item 4 (GUI polish) came after. Here's where each stands.

### 1. GPU integration (done)

Verified on the user's Windows machine (RTX 4060 Laptop, CUDA 13.4, MSVC
host compiler):
- `cargo build --workspace --all-targets --features poker-trainer/gpu`
  builds, and the kernels compile to sm_89 fatbins. The GCC `alignas` and
  CUDA 13.0 `views::iota` problems seen in a Linux container don't affect
  this setup. They're still open for Linux builds, and they're solver-kernel
  issues outside this branch.
- `cargo test -p trainer -p poker-trainer --features poker-trainer/gpu`
  passes.
- New `crates/trainer/tests/gpu_review.rs` plays the same seeded hands with
  the CPU backend and with `gpu`/`auto`, and compares every line node
  (actions, combos, per-combo mix and EV):
  - With a GPU, the measured max differences were 3e-4 in mix and 3e-4 of
    the pot in EV. Asserted under 5e-3, with no "GPU not used" notes.
  - Without one (a non-gpu build, or a gpu build with
    `CUDA_VISIBLE_DEVICES=-1`), results are bit-identical to the CPU, and
    `backend = "gpu"` adds the note.
- New kittest `gpu_backend_reviews_and_says_where_it_solved` checks the
  setup toast in non-gpu builds, and that the review screen shows the
  fallback note exactly when the solve fell back.
- 3-way solves had no GPU path at this base (`b30e64a`); they do since the
  merge in section 7, and the setup text says so.

### 2. Property-based tests (done)

- `trainer/src/nodes/proptests.rs`: storage within quantization, JSON
  round-trip, grid/bar/rows agreement, class fill, base64, sparse ranges,
  range notation through `holdem`'s parser. A mutation check (10 planted
  bugs) caught all 10.
- `trainer/tests/save_props.rs`: random save sequences (re-saves, reopened
  stores, partial lines in either file) load back exactly; bad references
  are errors.
- `trainer/tests/export_props.rs`: random 2/3/6/9-player hands exported
  mid-hand, mid-review and reviewed.
- `gui/src/proptests.rs` (`proptest` is now a gui dev-dependency): sizes
  text, action keys, action colors, grid hit-testing (helper extracted as
  `widgets::grid_index_at`), `random_cards`, `range_text`, class indices.
  5 planted bugs caught.

Found and fixed while writing them:
- Floats didn't round-trip exactly through saves (serde_json's default f64
  parsing is off by an ulp for about 9% of values). The workspace now
  enables serde_json's `float_roundtrip`.
- A partial last line in `hands.jsonl` (a crash mid-write) swallowed the
  next saved hand. `save::append_lines` now ends a torn line first (pre-existing
  bug, from before this branch).

### 3. Bug review (done) and broader tests (partly)

A reviewer pass over 951ca23 found these. All were verified and fixed, with
regression tests:
1. With `target = None`, the Review tab showed whatever hand was on the
   table, even one still in play (revealing the opponents' cards).
   `review::hand_of` now finds the reviewed hand by id, and
   `open_review` refuses unfinished hands. Kittest
   `review_stays_on_its_hand_and_settings_wait_for_the_hand`.
2. Study's per-combo cache was keyed by a raw `Arc` address (ABA after
   reuse, which could show stale data or panic on out-of-bounds actions).
   It now holds the `Arc<NodeView>` and compares with `ptr_eq`. No
   deterministic test, because the bug needs allocator reuse.
3. Graded decisions were published before their street's line data. While a
   re-solve ran, or forever if it was cancelled or failed, the review showed
   the "older version" legacy view. `Worker::publish` now pushes a street
   and its decisions together, also on early exit. `line_data.rs` checks
   the invariant while reviews run (the old code fails it on every run).
   The legacy view's text now also covers "data couldn't be read".
4. After a heads-up re-solve, later nodes' `reach_fraction` was measured
   on the widened ranges. A per-combo correction now restores true shares.
   New test `re_solved_lines_keep_true_range_shares` (fails without the
   fix). Node ranges and `hands.reach` deliberately stay the re-solve's,
   consistent with the grid.
5. Esc from Study and Sessions reached Setup mid-hand, with no guard. The
   settings form is now locked while a hand is in play; continuing or
   starting a session mid-hand is refused.
6. The header and the grid defaulted to different variants when only one
   variant's flop solved. They now share a default.

Also, `read_details` bounds-checks the reference against the file size.

Still open from the original list:
- kittests for a 3-way hand review, History keyboard navigation and "Copy
  export", and sizes-editor edits applied to the session (a legacy saved
  hand is covered since section 7);
- shrinking `details.jsonl`, which is about 200 KB per reviewed heads-up
  hand.

When done, update the README's Testing section if new kinds of tests are
added. If something is skipped (e.g. no GPU to run on), say so.

### 4. GUI polish and redesign (done)

The user then asked to "make it intuitive and nice". From a screenshot
audit they chose three redesigns (table, review coach summary, history and
score); first-run guidance was offered and declined. All done:

- **Fixes:** glyphs the fonts lack (✓ → ✔ for grades, → ← ↑ ↓ ▲ ▼ □ ◆ ●);
  a property test (`every_label_glyph_is_in_the_fonts`) scans the GUI's
  string literals for missing glyphs. "You's strategy" / "You calls"
  grammar. The hand grid fills its width (cells may be wider than tall).
  The strategy bar matches the grid's width. Checkboxes and radio buttons
  are lighter, with an outline. The top bar shows percentages after 5
  graded decisions and the frequency score after 20.
- **EV grid:** colored against the range's combo-weighted average EV, with
  a legend; before, almost everything was green because absolute EV is
  mostly positive.
- **Table:** a felt of fixed proportions, sized to the window; hole cards
  shown in full beside or above/below the nameplate, toward the middle;
  bets placed by a small search (first free spot near the seat, on the
  felt, nearest its own seat); dealer button likewise. `table_layout` is a
  pure function, and a property test checks it for 2–9 players at every
  window size from the minimum (760×540 table area) up. The side panel
  has a solver box (stage, progress bar, iteration and exploitability,
  elapsed, *Open review*) instead of the status line that got cut off,
  and the hand log draws cards in color.
- **Review:** a "Your decisions" strip under the header lists the hero's
  graded decisions worst first (`review::coach_items`); clicking one jumps
  there; **M** / *Next mistake* cycles through Inaccuracy-or-worse ones
  (`review::next_mistake`, property-tested).
- **History:** filters (all / with mistakes, by position), a board column,
  colored grade pills with tooltips, whole-row click. `history::listed`
  and `hand_grades` are public for tests.
- **Score:** grade counts and average loss first; the frequency score in
  words once there are 20 decisions (a progress bar before that); the
  statistics are under *Details*.

Tests: kittests `history_filters_and_score_states`, plus coach-strip checks
in `setup_play_review_export`; properties for the table layout, log text,
EV colors, grid sizing and next-mistake.

### 5. Thin ranges looked empty (fixed, 2026-12-16)

The user reported hand 237's turn showing (almost) no combos in their
range. The data was right: their flop bet was a size the solver uses with
1.8% of the range, so the turn range was 12 combos, no class above 8%,
and every cell was drawn nearly empty. The off-equilibrium widening only
applies below 1.5% (`off_equilibrium_threshold`), so it didn't kick in.
The user chose a display fix and no change to the solve:
`widgets::scale_thin` scales heights when the fullest hand is under 25%
(`THIN_RANGE`), and `thin_note` says so in the grid title (review, legacy
review, both study grids). `widgets::share_pct` stops small shares
printing as 0%. The decision strip and history no longer show a cost for
Best grades.

### 6. Play and review use the space (2026-12-16)

The user said the UI had a lot of empty space and could be bigger and
easier to read, in play and review. Their screen is 1920×1080 at 150%
scaling (about 1280×690 points maximized), which is where it was tuned.

- **Table:** the felt's margins depend on the table size (heads-up has no
  side seats, so the felt can use nearly the whole width) and grow with
  the window; the felt can reach 1500 wide (was 1040). Seats scale up with
  the felt to 1.4× (1.2× at 7–9 players; was capped at 1×), and their text,
  the bets, the dealer button and the pot line scale with them. Board cards
  are 22% of the felt's height (up to 132). The hand log is 22% of the
  window (250–360) with bigger text. The action buttons are 46 tall with
  17-point text (`widgets::BIG_BUTTON`, `BIG_TEXT`, `big_button`).
- **Review:** the grid takes the height left after the title and tabs,
  leaving `strategy::summary_height` for the bar, legend and two lines
  under it (the panel scrolls if they wrap); cells may be 1.6× as wide as
  tall (`GRID_CELL_ASPECT`), and the cell text grows with the cell
  (`widgets::grid_fonts`, up to 19 points; it was stuck at 8). Rows above
  the grid are merged: the title carries the pot and what came before
  (`widgets::wrapped_with_button` keeps it clear of *Explore in Study*),
  the tabs carry a short caption, and range details and the thin-range
  note moved under the grid / into a hover. The decision strip fits one
  row (its summary is just the bb given up). The side panels have widths
  from the window (`review::detail_width`, `timeline_width`), and the
  action tables are narrow enough for them (an "EV" header instead of a
  prefix, the taken action in gold with ⬅ instead of "⬅ taken"), so the
  panel no longer widens for an opponent's decision and the grid keeps its
  size as you step through the line. The right panel's blocks use its
  full width (`widgets::full_section`).
- Study mode shares the grid and buttons, so it got the bigger cell text
  and buttons too.

Tests: kittest `layout_fills_a_laptop_screen` (planted regressions: a
grid capped at 300, no room under it, wide marks moving the panel, each
fail it); properties `table_grows_with_the_window`,
`panels_leave_the_middle_room`, `grid_fonts_fit`, and `grid_size_fits`
now checks the grid uses its width. No benchmark: layout is a few
rectangles per frame.

### 7. Preflop grading in the GUI (2026-12-22)

Preflop grading was finished on `preflop-model`, but in the terminal UI this
branch had replaced. The user asked to continue the preflop grading, so that
branch was merged (it also brings the 3-way GPU solver, `hero_position`, the
CSV export, and the preflop model with `solve-preflop`) and the grading was
built into the GUI:

- **Rule (decided with the user, unchanged):** the chart's frequency of the
  action taken, Best at 50% or the main action, then 15 / 5 / 1%. No EV,
  counted apart from the solver's grades, and only where a chart covers the
  spot.
- **Review:** `review::Sel` is a preflop decision or a street's node. The
  timeline starts with the preflop line, also for hands that ended preflop
  or aren't solved yet. The middle is the chart's mix for the range at the
  spot, the right panel the grade, the mix for the hand, the random number's
  pick and notes (no chart, other stacks, charts changed since).
  *Explore in Study* opens study mode's charts at that decision, with the
  hand's own table size, stacks, bet sizes and charts.
- **Elsewhere:** table side panel, history pills (left of the "|"; those that
  don't fit are counted), the score screen's own section, the top bar, and
  the Markdown and JSON exports.
- **Setup:** the position picker, and the mode cards stack at laptop width.

A review of the result found these, all fixed with regression tests:
- Grades at exactly 15%, 5% or 1% came out one step too low when the chart's
  arithmetic left a rounding error. `verdict_of` has a tolerance
  (`FREQ_EPS`), and saved grades get their verdict again when loaded.
- Exports without `reveal_cards` gave away folded opponents' cards through
  "their exact hand". `export::shows_cards` decides that in one place.
- The review of an old save had no keys and no "next mistake", and a pot the
  solver doesn't analyze didn't say why nothing was graded after the flop.
- "All Best or Good" was said with decisions still ungraded; the strip now
  counts them ("3 of 5 graded: ...").
- A flop dealt in study mode from a preflop decision waited behind the hand's
  own review.
- The selected decision could be off screen in the timeline.
- `solve-preflop` noticed an output path it can't write only after solving.

Not tested here: the GPU paths (no GPU on the machine this was done on).
Open: see step 5 in `docs/ROADMAP.md` (EVs for grades against model-made
charts, chart sets for other stacks and rake, multiway calibration).
