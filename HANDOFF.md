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

None of this is finished. Here's where each stands.

### 1. GPU integration

**Verified by reading the code:**
- Setup has a "Solve on: CPU / Auto / GPU" control (`setup.rs`, `SetupItem::SolveOn`).
  It warns when the build lacks the `gpu` feature. `tests/ui.rs` (around
  line 402) clicks it.
- `crates/gui/Cargo.toml` has `gpu = ["trainer/gpu"]`.
- The backend reaches the solver through `hu_config`
  (`cfg.backend = s.backend.into()`). Both the review and study mode use
  `hu_config`/`run_hu` (`trainer/src/study.rs:803`).
- After a GPU solve, the solver copies its results back to the host
  (`download_from_gpu` in `solver/src/lib.rs`). `query()` then works as on
  the CPU, so the line data (built from `query`) shouldn't depend on the
  backend.
- `run_hu` adds a review note when GPU was requested but not used ("solved
  on the CPU (GPU not used: …)"). The review screen shows notes.

**Not verified:**
- **`--features gpu` has never been compiled on this branch.** There's no
  CUDA toolkit or GPU in the container. nvcc can be fetched from PyPI
  (allowed host). Unpack the wheels and point `CUDA_PATH` at the result:
  ```bash
  pip download --no-deps -d dl "nvidia-cuda-nvcc==13.2.86" "nvidia-nvvm==13.2.86" \
    "nvidia-cuda-crt==13.2.86" "nvidia-cuda-cccl==13.2.86" "nvidia-cuda-runtime>=13.2,<13.3"
  ```
  ```bash
  mkdir x && for w in dl/*.whl; do python3 -I -m zipfile -e "$w" x/; done
  ```
  ```bash
  chmod +x x/nvidia/cu13/bin/* x/nvidia/cu13/nvvm/bin/*
  ```
  ```bash
  CUDA_PATH=$PWD/x/nvidia/cu13 cargo build -p poker-trainer --features gpu
  ```
- Results so far. These are **pre-existing solver kernel issues on Linux**,
  not caused by this branch:
  - CUDA 13.0: `cuda/include/solver/core.cuh:74`, where
    `cuda::std::views::iota` doesn't exist in 13.0's CCCL. So 13.0 is too
    old, even though the README says "13.x".
  - CUDA 13.2 and 13.5 with the GCC host compiler:
    `cuda/kernels/terminal.cu:42`, where
    `extern __shared__ alignas(16) unsigned char terminal_shared[];` gives
    "attribute does not apply to any entity". On GCC, `__shared__` expands
    to a GNU attribute that can't come before `alignas`. It probably
    compiles with MSVC on Windows, where the user builds.
  - Candidate fix: change it to `__align__(16)`. It was tried, but the
    build was stopped before finishing, so it's unverified and was
    reverted. More `-Werror all-warnings` failures may follow it.
  - Ask the user before changing solver kernels, since that's outside
    this branch's scope.
- Once it compiles, add a test that runs without a GPU. In a gpu build with
  no driver and `backend = Gpu`, a reviewed hand should still have full line
  data, plus the "GPU not used" note. Look at `crates/solver/tests/gpu_fault.rs`
  and `solver/src/tests.rs` (around 370–405) for how the solver tests this.
  A kittest check that the note shows on the review screen would also help.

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
