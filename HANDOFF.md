# Handoff: finish the GUI branch

Repo: `AhanDatta/Poker-Trainer`. Branch: `claude/wizardly-cerf-mkcyak`. One
commit sits on top of `b30e64a`: `951ca23` "Replace the terminal UI with a
desktop GUI; interactive review and hand export". It's pushed, and the working
tree is clean. No PR exists, so don't open one unless the user asks.

## What the branch already does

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
with the same CLI subcommands.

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
  `hand_markdown_with(ExportOptions)`, `hand_json`, `file_name`.
- `crates/gui/src/`:
  - `app.rs` (App, Screen, input, top bar, tick, on_exit flush)
  - `setup.rs`, `sizes.rs`, `table.rs`, `history.rs`
  - `score.rs` (score and sessions)
  - `review.rs`
  - `strategy.rs` (grid/table views shared by review and study)
  - `study.rs`
  - `widgets.rs` (`hand_grid`, cards, bars, `action_keys`), `theme.rs`
  - `main.rs` (clap CLI)
- Tests:
  - `crates/gui/tests/ui.rs`: 5 egui_kittest tests covering setup, play,
    review, export, explore-in-study, study flop/turn/editor, sessions,
    and setup controls.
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
xvfb-run -a -s "-screen 0 1440x900x24" ./target/release/examples/screenshots OUT_DIR [players] [seed]
```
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

Item 1 is done; 2 and 3 are not. Here's where each stands.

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
- 3-way solves have no GPU path at this base (`b30e64a`). The setup text
  says "Heads-up solves", which matches.

### 2. Property-based tests (proptest, like the rest of the codebase)
The codebase already has `holdem/tests/properties.rs`,
`trainer/tests/properties.rs` and solver proptests (see the README's
"Testing" section for their style). Proptest is a workspace dependency.
`trainer` has it as a dev-dependency; **`crates/gui` doesn't yet**. The new
code has only example-based tests. Properties worth adding:
- **`nodes.rs`**, on random `NodeInfo`s (random combos without board
  conflicts, reach ≥ 0, strategies that sum to 1, EVs including large and
  negative values):
  - `from_info` round-trips the mix within 1/65535 and the EV within
    `ev_scale`;
  - each combo's mix sums to 1;
  - `range_strategy` equals the reach-weighted average over combos, which
    equals the class-weighted average of `class_strategies`;
  - `range_ev` equals the reach-weighted average of mixed EVs;
  - `combo_rows(class)` covers exactly that class's live combos;
  - zero total reach and empty ranges don't panic or produce NaN;
  - the base64 helpers and `SparseRange` round-trip;
  - `range_notation` round-trips through `holdem`'s range parser for
    weights in {0, 0.x, 1}.
- **save/load:** random sequences of hands with or without line data. The
  byte ranges into `details.jsonl` stay valid across appends and continued
  sessions, and `streets()` returns what was saved (to quantization).
- **export:** for random played hands (as in `trainer/tests/selfplay.rs`):
  - `hand_json` is valid JSON;
  - every action in the history appears in the Markdown;
  - amounts in bb equal chips / 100;
  - the result matches the session net;
  - nothing panics for hands that end preflop, all-in early, or go 4+-way.
- **gui pure helpers:**
  - `sizes::parse_sizes` round-trips with its text form;
  - `widgets::action_keys` keys are unique and stable;
  - `theme::action_color` is defined for any action list;
  - `hand_grid` hit-testing maps every point inside the grid to the right
    `row*13+col`;
  - study card-text parsing and `random_cards` never return duplicates or
    dead cards;
  - `strategy::class_of` / `valid_class` are consistent with
    `holdem::combo`.

### 3. Bug review and broader tests
Two reviewer agents were started and stopped before reporting, so there are
no review findings yet. Areas to read carefully:
- **review.rs:** stale `sel`/`class`/`combo` indices after a variant switch
  (V), after a new hand, or while a running review adds streets.
  `legacy_view` uses `decisions[0]` and `rs.legacy.min(decisions.len() - 1)`;
  check the empty case.
- **app.rs/study.rs:** keyboard shortcuts must not fire while a text field
  has focus (`read_input` checks `wants_keyboard_input`; verify every
  screen). Check that study state is rebuilt when the settings fingerprint
  changes, and that config edits take effect mid-hand.
- **nodes.rs/review.rs:**
  - i16 EV quantization when EVs are huge, `ev_scale` is 0, or values are NaN;
  - card removal in `class_strategies`;
  - seat and player index mapping in 3-way pots;
  - re-solved rare nodes;
  - hands with no solved streets;
  - cancelled reviews.
- **save.rs:** appending to `details.jsonl` after a crash or partial write,
  and continuing a session created by an older version.
- **More kittest coverage:**
  - a 3-way hand review;
  - a legacy (old-format) saved hand;
  - History keyboard navigation and "Copy export";
  - sizes editor edits applied to the session;
  - the GPU option in a non-GPU build (shows the warning, and solves still
    complete).
- Size: `details.jsonl` is about 200 KB per reviewed heads-up hand. That's
  acceptable but could shrink (e.g. drop combos with zero reach, or store
  the EV more compactly).

When done, update the README's Testing section if new kinds of tests are
added, commit on `claude/wizardly-cerf-mkcyak`, push it, and report to the
user. If something is skipped (e.g. no GPU to run on), say so.
