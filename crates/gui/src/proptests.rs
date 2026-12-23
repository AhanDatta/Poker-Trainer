//! Property-based tests for the GUI's pure helpers: bet-size text, action
//! keys and colors, grid hit-testing, random cards, range text and class
//! indices.

use crate::review::{next_mistake, CoachItem, Sel};
use crate::strategy::{class_of, ev_cells, ev_spread, valid_class};
use crate::study::{random_cards, range_text};
use crate::table::{board_cards, table_layout, SeatLayout, BET_SIZE, DEALER_SIZE};
use crate::theme::action_color;
use crate::widgets::{
    action_keys, card_token, grid_index_at, scale_thin, share_pct, thin_note, GridCell, Job, THIN_RANGE,
};
use egui::{pos2, vec2, Rect};
use holdem::combo::{combo_cards, HandClass, COMBO_CLASS, NUM_CLASSES, NUM_COMBOS};
use holdem::{Action, BetSize, Card, CardSet, Range};
use proptest::prelude::*;
use std::collections::HashSet;
use trainer::nodes::ClassStrategy;
use trainer::Verdict;

fn bet_size(raises: bool) -> impl Strategy<Value = BetSize> {
    let pot = (1u32..=1000).prop_map(|p| BetSize::Pot(p as f64 / 100.0));
    let mult = (11u32..=100).prop_map(|m| BetSize::Mult(m as f64 / 10.0));
    if raises {
        prop_oneof![pot, mult, Just(BetSize::AllIn)].boxed()
    } else {
        prop_oneof![pot, Just(BetSize::AllIn)].boxed()
    }
}

fn same_size(a: BetSize, b: BetSize) -> bool {
    match (a, b) {
        (BetSize::Pot(x), BetSize::Pot(y)) | (BetSize::Mult(x), BetSize::Mult(y)) => (x - y).abs() < 1e-9,
        (BetSize::AllIn, BetSize::AllIn) => true,
        _ => false,
    }
}

/// A node's action list as the bet menu builds it: maybe fold, check or
/// call, then raises from small to large.
fn actions() -> impl Strategy<Value = Vec<Action>> {
    (any::<bool>(), prop::collection::btree_set(1i64..20_000, 0..9)).prop_map(|(facing, raises)| {
        let mut v = if facing { vec![Action::Fold, Action::Call] } else { vec![Action::Check] };
        v.extend(raises.into_iter().map(Action::Raise));
        v
    })
}

proptest! {
    // 256 cases; PROPTEST_CASES=N for more.
    #![proptest_config(ProptestConfig::default())]

    /// The sizes editor's text (sizes joined by ", ", or plain numbers)
    /// parses back to the same sizes.
    #[test]
    fn sizes_text_round_trips(raises in any::<bool>(), sizes in prop::collection::vec(any::<u8>(), 0..6), sep in prop_oneof![Just(", "), Just(","), Just(" ")]) {
        let sizes: Vec<BetSize> = sizes
            .iter()
            .map(|&k| match (k % 3, raises) {
                (0, _) => BetSize::AllIn,
                (1, true) => BetSize::Mult(1.1 + k as f64 / 10.0),
                _ => BetSize::Pot(0.05 + k as f64 / 50.0),
            })
            .collect();
        let text = sizes.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(sep);
        let back = crate::sizes::parse_sizes(&text, raises).unwrap();
        prop_assert_eq!(back.len(), sizes.len(), "{:?}", text);
        for (a, b) in back.iter().zip(&sizes) {
            prop_assert!(same_size(*a, *b), "{:?}: {:?} vs {:?}", text, a, b);
        }
    }

    /// Plain numbers are a % of the pot for bets and a multiple for raises;
    /// bets never accept multiples.
    #[test]
    fn plain_numbers_and_multiples(x in 2u32..500, raises in any::<bool>(), size in bet_size(true)) {
        let parsed = crate::sizes::parse_sizes(&x.to_string(), raises).unwrap();
        let want = if raises { BetSize::Mult(x as f64) } else { BetSize::Pot(x as f64 / 100.0) };
        prop_assert!(same_size(parsed[0], want));
        let r = crate::sizes::parse_sizes(&size.to_string(), false);
        prop_assert_eq!(r.is_err(), matches!(size, BetSize::Mult(_)));
    }

    /// Parsing arbitrary text never panics.
    #[test]
    fn sizes_parse_never_panics(text in ".{0,40}", raises in any::<bool>()) {
        let _ = crate::sizes::parse_sizes(&text, raises);
    }

    /// Every action gets a key, and keys are unique (F, C, then 1..9 for
    /// raises in order).
    #[test]
    fn action_keys_are_unique(acts in actions()) {
        let keys = action_keys(&acts);
        prop_assert_eq!(keys.len(), acts.len());
        let set: HashSet<char> = keys.iter().copied().collect();
        prop_assert_eq!(set.len(), keys.len(), "{:?} -> {:?}", acts, keys);
        let raise_keys: Vec<char> =
            acts.iter().zip(&keys).filter(|(a, _)| matches!(a, Action::Raise(_))).map(|(_, &k)| k).collect();
        let want: Vec<char> = (1..=raise_keys.len() as u32).map(|n| char::from_digit(n, 10).unwrap()).collect();
        prop_assert_eq!(raise_keys, want);
    }

    /// Colors exist for any index (out of range too); actions of different
    /// kinds never share a color, and the largest of several raises gets
    /// the darkest.
    #[test]
    fn action_colors(acts in actions(), extra in 0usize..4) {
        let colors: Vec<_> = (0..acts.len() + extra).map(|i| action_color(&acts, i)).collect();
        let passive = acts.iter().position(|a| matches!(a, Action::Check | Action::Call)).unwrap();
        for (i, a) in acts.iter().enumerate() {
            if matches!(a, Action::Raise(_) | Action::Fold) {
                prop_assert_ne!(colors[i], colors[passive]);
            }
        }
        let raises: Vec<usize> = (0..acts.len()).filter(|&i| matches!(acts[i], Action::Raise(_))).collect();
        if raises.len() >= 2 {
            let darkness = |c: egui::Color32| -(c.r() as i32 + c.g() as i32 + c.b() as i32);
            let last = colors[*raises.last().unwrap()];
            prop_assert!(raises.iter().all(|&i| darkness(colors[i]) <= darkness(last)));
            prop_assert_ne!(colors[raises[0]], last);
            // The same darkest color however many raises there are.
            let two = [Action::Check, Action::Raise(100), Action::Raise(200)];
            prop_assert_eq!(last, action_color(&two, 2));
        }
    }

    /// Every point of the grid maps to the cell drawn there; points
    /// outside map to nothing (cells may be wider than tall).
    #[test]
    fn grid_hit_testing(
        x0 in -500.0f32..500.0,
        y0 in -500.0f32..500.0,
        w in 1.0f32..1500.0,
        aspect in 0.5f32..1.0,
        fx in -0.2f32..1.2,
        fy in -0.2f32..1.2,
    ) {
        let h = w * aspect;
        let rect = Rect::from_min_size(pos2(x0, y0), vec2(w, h));
        let p = pos2(x0 + fx * w, y0 + fy * h);
        let got = grid_index_at(rect, p);
        if rect.contains(p) {
            let g = got.expect("inside the grid");
            prop_assert!(g < NUM_CLASSES);
            let (cw, ch) = (w / 13.0, h / 13.0);
            let (row, col) = ((g / 13) as f32, (g % 13) as f32);
            let (sx, sy) = (1e-3 * w, 1e-3 * h);
            prop_assert!(p.x >= x0 + col * cw - sx && p.x <= x0 + (col + 1.0) * cw + sx, "{:?} col {}", p, col);
            prop_assert!(p.y >= y0 + row * ch - sy && p.y <= y0 + (row + 1.0) * ch + sy, "{:?} row {}", p, row);
        } else {
            prop_assert_eq!(got, None);
        }
    }

    /// The grid fits the space (beyond its 240-point minimum), is at most
    /// the given height, never taller than wide, and its cells are at most
    /// GRID_CELL_ASPECT times as wide as tall; it uses the width it has up
    /// to that shape.
    #[test]
    fn grid_size_fits(aw in 0.0f32..3000.0, ah in 0.0f32..3000.0, max_h in 200.0f32..900.0) {
        let aspect = crate::widgets::GRID_CELL_ASPECT;
        let s = crate::widgets::grid_size(vec2(aw, ah), max_h);
        prop_assert!(s.x >= 240.0 && s.y >= 200.0f32.min(240.0));
        prop_assert!(s.x <= aw.max(240.0) + 1e-3);
        prop_assert!(s.y <= ah.min(max_h).max(240.0) + 1e-3);
        prop_assert!(s.y <= s.x + 1e-3);
        prop_assert!(s.x <= aspect * s.y.max(240.0) + 1e-3);
        let h = ah.min(max_h).max(240.0);
        prop_assert!(s.x >= aw.min(aspect * h).max(240.0) - 1e-3, "{:?} leaves width unused", s);
    }

    /// Grid cell text fits its cell: the label ("AKo", the widest) across
    /// it and the label plus the second line down it, at any cell size;
    /// and a bigger cell never gets smaller text.
    #[test]
    fn grid_fonts_fit(cw in 18.0f32..120.0, ch in 18.0f32..120.0, grow in 1.0f32..2.0) {
        let (label, sub) = crate::widgets::grid_fonts(cw, ch);
        prop_assert!(label >= 8.0 && sub >= 7.0 && sub <= label);
        // Above the minimum sizes (cells under ~20 points), the text fits.
        if label > 8.0 && sub > 7.0 {
            prop_assert!(3.0 * 0.62 * label <= 0.6 * cw + 1e-3, "label {} too wide for {}", label, cw);
            prop_assert!(1.15 * (label + sub) + 0.1 * cw.min(ch) <= ch + 1e-3, "{} + {} too tall for {}", label, sub, ch);
        }
        let (l2, s2) = crate::widgets::grid_fonts(cw * grow, ch * grow);
        prop_assert!(l2 >= label && s2 >= sub);
    }

    /// Random cards are distinct, avoid the dead cards, and are as many as
    /// asked for (or every live card).
    /// EV colors follow EV: a better hand is never redder than a worse one,
    /// hands above the range's average are green and those below red.
    #[test]
    fn ev_colors_follow_ev(cells in prop::collection::vec(prop::option::of((0.0f32..6.0, -5000.0f32..5000.0)), 1..40)) {
        let classes: Vec<Option<ClassStrategy>> = cells
            .iter()
            .map(|c| c.map(|(combos, ev)| ClassStrategy { combos, live: 6, freq: vec![1.0], ev: vec![ev], mixed_ev: ev }))
            .collect();
        let (mean, spread) = ev_spread(&classes);
        let present: Vec<&ClassStrategy> = classes.iter().flatten().collect();
        if present.iter().any(|c| c.combos > 0.0) {
            let lo = present.iter().map(|c| c.mixed_ev).fold(f32::INFINITY, f32::min);
            let hi = present.iter().map(|c| c.mixed_ev).fold(f32::NEG_INFINITY, f32::max);
            prop_assert!(mean >= lo - 1e-2 && mean <= hi + 1e-2, "mean {} outside [{}, {}]", mean, lo, hi);
        }
        prop_assert!(spread >= 10.0);
        let out = ev_cells(&classes);
        prop_assert_eq!(out.len(), classes.len());
        let greenness = |c: egui::Color32| c.g() as i32 - c.r() as i32;
        let mut pairs: Vec<(f32, i32)> = Vec::new();
        for (cell, class) in out.iter().zip(&classes) {
            match class {
                Some(c) => {
                    let color = cell.solid.expect("EV cells are solid");
                    let g = greenness(color);
                    if c.mixed_ev > mean + 0.2 * spread {
                        prop_assert!(g > 0, "{} above the mean {} but not green: {:?}", c.mixed_ev, mean, color);
                    }
                    if c.mixed_ev < mean - 0.2 * spread {
                        prop_assert!(g < 0, "{} below the mean {} but not red: {:?}", c.mixed_ev, mean, color);
                    }
                    pairs.push((c.mixed_ev, g));
                }
                None => prop_assert!(cell.solid.is_none()),
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in pairs.windows(2) {
            prop_assert!(w[0].1 <= w[1].1 + 1, "EV {} greener than EV {}", w[0].0, w[1].0);
        }
    }

    /// At any window size and table size, seats don't run into each other
    /// or the board, every bet sits on the felt in front of its own seat,
    /// and nothing leaves the table area.
    #[test]
    fn table_layout_has_no_collisions(n in 2usize..=9, w in 760.0f32..2600.0, h in 540.0f32..1600.0) {
        let full = Rect::from_min_size(pos2(0.0, 0.0), vec2(w, h));
        let t = table_layout(full, n);
        let felt = t.felt;
        prop_assert!(full.contains_rect(felt));
        prop_assert_eq!(t.seats.len(), n);
        let board = board_cards(felt);
        let label = crate::table::pot_label(felt, t.scale);
        // The board cards and the label (not their bounding box).
        let on_board = |r: Rect| board.iter().chain([&label]).any(|b| b.intersects(r));
        let bet_box = |l: &SeatLayout| Rect::from_center_size(l.bet, BET_SIZE * t.scale);
        let dealer_box = |l: &SeatLayout| Rect::from_center_size(l.dealer, DEALER_SIZE * t.scale);
        let parts = |l: &SeatLayout| [l.plate, l.cards[0], l.cards[1]];
        for (i, a) in t.seats.iter().enumerate() {
            for r in parts(a).iter().chain([&bet_box(a), &dealer_box(a)]) {
                prop_assert!(full.contains_rect(*r), "seat {} of {}: {:?} leaves {:?}", i, n, r, full);
            }
            prop_assert!(felt.contains_rect(bet_box(a)), "seat {} of {}: bet {:?} off the felt {:?}", i, n, a.bet, felt);
            prop_assert!(!on_board(bet_box(a)), "seat {} of {}: bet {:?} on the board", i, n, bet_box(a));
            prop_assert!(!on_board(dealer_box(a)), "seat {} of {}: dealer button on the board", i, n);
            for r in parts(a) {
                prop_assert!(!on_board(r), "seat {} of {}: {:?} on the board", i, n, r);
                prop_assert!(!bet_box(a).intersects(r), "seat {} of {}: bet on its own seat", i, n);
                prop_assert!(!dealer_box(a).intersects(r), "seat {} of {}: dealer button on its own seat", i, n);
            }
            prop_assert!(!dealer_box(a).intersects(bet_box(a)));
            // Each bet is nearer its own plate than any other plate.
            let own = a.plate.distance_to_pos(a.bet);
            for (j, b) in t.seats.iter().enumerate().filter(|(j, _)| *j != i) {
                prop_assert!(b.plate.distance_to_pos(a.bet) > own, "{}-handed {}x{}: seat {}'s bet is nearer seat {}", n, w, h, i, j);
                for r in parts(a).iter().chain([&bet_box(a), &dealer_box(a)]) {
                    for q in parts(b).iter().chain([&bet_box(b), &dealer_box(b)]) {
                        prop_assert!(!r.intersects(*q), "{}-handed {}x{}: seat {} {:?} hits seat {} {:?}", n, w, h, i, r, j, q);
                    }
                }
            }
        }
    }

    /// The table uses the room it gets: the felt fills most of the width
    /// or most of the height (up to its size cap), and a bigger window
    /// never gets a smaller felt or smaller seats.
    #[test]
    fn table_grows_with_the_window(n in 2usize..=9, w in 760.0f32..2600.0, h in 540.0f32..1600.0, gw in 1.0f32..1.6, gh in 1.0f32..1.6) {
        let full = Rect::from_min_size(pos2(0.0, 0.0), vec2(w, h));
        let t = table_layout(full, n);
        let felt = t.felt;
        prop_assert!(felt.width() >= 1499.0 || felt.width() >= 0.7 * w || felt.height() >= 0.7 * h,
            "{}-handed {}x{}: felt {:?} leaves the room empty", n, w, h, felt);
        let big = table_layout(Rect::from_min_size(pos2(0.0, 0.0), vec2(w * gw, h * gh)), n);
        prop_assert!(big.felt.width() >= felt.width() - 1e-3 && big.felt.height() >= felt.height() - 1e-3,
            "{}-handed: {:?} in {}x{}, {:?} in the bigger window", n, felt, w, h, big.felt);
        prop_assert!(big.scale >= t.scale - 1e-4);
    }

    /// The side panels leave the middle (the table, the review's grid)
    /// most of the window at any width, more as the window widens.
    #[test]
    fn panels_leave_the_middle_room(w in 1000.0f32..4000.0, grow in 1.0f32..2.0) {
        use crate::review::{detail_width, timeline_width};
        use crate::table::log_width;
        let middle = |w: f32| w - detail_width(w) - timeline_width(w);
        prop_assert!(middle(w) >= 0.33 * w, "review middle {} of {}", middle(w), w);
        prop_assert!(w - log_width(w) >= 0.7 * w);
        prop_assert!(middle(w * grow) >= middle(w) - 1e-3);
        prop_assert!(w * grow - log_width(w * grow) >= w - log_width(w) - 1e-3);
    }

    /// Card names in log text become cards; nothing else changes.
    #[test]
    fn log_text_cards(words in prop::collection::vec(prop_oneof![
        Just("Ah".to_string()), Just("Td".to_string()), Just("2c".to_string()), Just("Ks,".to_string()),
        Just("(pot".to_string()), Just("5bb)".to_string()), Just("As".to_string()), Just("Ahh".to_string()),
        Just("xAh".to_string()), Just("calls".to_string()), Just("9s".to_string()), "[a-zA-Z0-9]{1,5}",
    ], 0..12)) {
        let text = words.join(" ");
        let job = Job::new(14.0).rich(&text, egui::Color32::WHITE).build();
        let mut expect = String::new();
        let mut cards = 0;
        for (i, w) in words.iter().enumerate() {
            if i > 0 { expect.push(' '); }
            match card_token(w) {
                Some((c, len)) => {
                    expect.push(c.rank_char());
                    expect.push(crate::theme::suit_symbol(c.suit()));
                    expect.push_str(&w[len..]);
                    cards += 1;
                }
                None => expect.push_str(w),
            }
        }
        prop_assert_eq!(&job.text, &expect);
        let colored = job.sections.iter().filter(|s| s.format.color != egui::Color32::WHITE).count();
        prop_assert_eq!(colored, cards);
    }

    /// Next mistake: from anywhere, pressing it repeatedly visits every
    /// decision graded Inaccuracy or worse once, worst first, then wraps.
    #[test]
    fn next_mistake_cycles(verdicts in prop::collection::vec(0u8..5, 0..10), start in prop::option::of(0usize..12)) {
        let all = [Verdict::Best, Verdict::Good, Verdict::Inaccuracy, Verdict::Mistake, Verdict::Blunder];
        // The first two are preflop decisions.
        let sel = |k: usize| if k < 2 { Sel::Preflop(k) } else { Sel::Street(k / 3, k % 3) };
        let items: Vec<CoachItem> = verdicts
            .iter()
            .enumerate()
            .map(|(k, &v)| CoachItem {
                sel: sel(k),
                street: holdem::Street::Flop,
                label: format!("a{k}"),
                verdict: all[v as usize],
                loss: 0.0,
                loss_pct: 0.0,
                chart: (k < 2).then_some(0.1),
            })
            .collect();
        let bad: Vec<Sel> = items.iter().filter(|i| i.verdict >= Verdict::Inaccuracy).map(|i| i.sel).collect();
        let cur = start.map(sel);
        let first = next_mistake(&items, cur);
        if bad.is_empty() {
            prop_assert_eq!(first, None);
        } else {
            let mut seen = vec![first.unwrap()];
            for _ in 1..bad.len() {
                seen.push(next_mistake(&items, seen.last().copied()).unwrap());
            }
            let mut sorted = seen.clone();
            sorted.sort();
            let mut expect = bad.clone();
            expect.sort();
            prop_assert_eq!(sorted, expect, "each mistake once");
            prop_assert_eq!(next_mistake(&items, seen.last().copied()), Some(seen[0]), "wraps around");
            if !bad.contains(&cur.unwrap_or(Sel::Street(99, 99))) {
                prop_assert_eq!(seen[0], bad[0], "starts with the worst");
            }
        }
    }

    /// Thin ranges: when every hand is below THIN_RANGE, heights scale so
    /// the fullest fills its cell, keeping proportions; otherwise nothing
    /// changes. EV (solid) cells are never touched.
    #[test]
    fn thin_ranges_fill_out(cells in prop::collection::vec((0.0f32..1.0, any::<bool>(), 0u8..4), 1..60)) {
        let mut grid: Vec<GridCell> = cells
            .iter()
            .map(|&(f, solid, zero)| GridCell {
                fill: if zero == 0 { 0.0 } else { f },
                mix: vec![(1.0, egui::Color32::RED)],
                solid: solid.then_some(egui::Color32::GREEN),
                sub: None,
            })
            .collect();
        let before = grid.clone();
        let max = before.iter().filter(|c| c.solid.is_none()).map(|c| c.fill).fold(0f32, f32::max);
        let k = scale_thin(&mut grid);
        prop_assert!(k >= 1.0);
        prop_assert_eq!(thin_note(k).is_empty(), k == 1.0);
        if max > 0.0 && max < THIN_RANGE {
            prop_assert!((k - 1.0 / max).abs() <= 1e-3 * k);
            let new_max = grid.iter().filter(|c| c.solid.is_none()).map(|c| c.fill).fold(0f32, f32::max);
            prop_assert!((new_max - 1.0).abs() < 1e-4, "fullest hand at {}", new_max);
        } else {
            prop_assert_eq!(k, 1.0);
        }
        for (a, b) in before.iter().zip(&grid) {
            if a.solid.is_some() {
                prop_assert_eq!(a.fill, b.fill);
            } else {
                prop_assert!((b.fill - (a.fill * k).min(1.0)).abs() < 1e-5);
                prop_assert_eq!(a.fill == 0.0, b.fill == 0.0, "empty stays empty");
            }
        }
    }

    /// Small shares never read as 0%; the text parses back to the share to
    /// within its rounding.
    #[test]
    fn share_pct_keeps_small_shares(x in prop_oneof![Just(0.0f64), 0.0f64..1.0, 0.0f64..0.01, 0.0f64..0.001]) {
        let t = share_pct(x);
        prop_assert!(t.ends_with('%'));
        prop_assert_eq!(t == "0%", x == 0.0, "{} for {}", t, x);
        if t == "<0.01%" {
            prop_assert!(x > 0.0 && 100.0 * x < 0.01);
            return Ok(());
        }
        let p: f64 = t.trim_end_matches('%').parse().unwrap();
        let step = if 100.0 * x >= 1.0 { 0.5 } else if 100.0 * x >= 0.1 { 0.05 } else { 0.005 };
        prop_assert!((p - 100.0 * x).abs() <= step + 1e-9, "{} for {}", t, x);
    }

    #[test]
    fn random_cards_are_live_and_distinct(dead in any::<u64>(), n in 0usize..60) {
        let dead = CardSet(dead & ((1u64 << 52) - 1));
        let cards = random_cards(dead, n);
        let live = 52 - dead.len();
        prop_assert_eq!(cards.len(), n.min(live));
        prop_assert_eq!(CardSet::from_cards(&cards).len(), cards.len());
        prop_assert!(cards.iter().all(|c| !dead.contains(*c)));
    }

    /// The range editor's text parses back to the same range (weights to
    /// the 3 decimals it's written with).
    #[test]
    fn range_text_round_trips(classes in prop::collection::vec((0u8..4, 0.001f32..0.999), NUM_CLASSES)) {
        let mut w = vec![0f32; NUM_COMBOS];
        for (g, &(kind, x)) in classes.iter().enumerate() {
            let v = match kind { 0 | 1 => 0.0, 2 => 1.0, _ => x };
            for c in HandClass::from_grid_index(g).combos() {
                w[c] = v;
            }
        }
        let text = range_text(&w);
        let back = Range::parse(&text).map_err(|e| TestCaseError::fail(format!("{text:?}: {e:?}")))?;
        for (c, &x) in w.iter().enumerate() {
            prop_assert!((back.weight(c) - x).abs() <= 0.0005 + 1e-6, "combo {}: {} vs {}", c, back.weight(c), x);
        }
    }
}

/// Class indices agree with the hand-class tables for every combo.
#[test]
fn class_indices() {
    for (c, &class) in COMBO_CLASS.iter().enumerate().take(NUM_COMBOS) {
        let g = class_of(c);
        assert!(valid_class(g));
        assert_eq!(g, class as usize);
        let (a, b): (Card, Card) = combo_cards(c);
        assert!(HandClass::from_grid_index(g).combos().contains(&c), "{a}{b}");
    }
    assert!(!valid_class(NUM_CLASSES));
}

/// Text in string and char literals of a Rust source (comments skipped).
fn literals(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = src.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '/' if chars.peek() == Some(&'/') => {
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
            }
            '"' => {
                let mut s = String::new();
                while let Some(c) = chars.next() {
                    match c {
                        '\\' => {
                            chars.next();
                        }
                        '"' => break,
                        c => s.push(c),
                    }
                }
                out.push(s);
            }
            // A char literal (not a lifetime): 'x' or '\n'.
            '\'' => {
                let mut look = chars.clone();
                let (a, b) = (look.next(), look.next());
                if a != Some('\\') && b == Some('\'') {
                    out.push(a.unwrap().to_string());
                    chars.next();
                    chars.next();
                }
            }
            _ => {}
        }
    }
    out
}

/// Every character the GUI draws from literals is in egui's fonts (a
/// missing one renders as an empty box, as ✓ and ◆ once did).
#[test]
fn every_label_glyph_is_in_the_fonts() {
    let sources = [
        ("app.rs", include_str!("app.rs")),
        ("history.rs", include_str!("history.rs")),
        ("review.rs", include_str!("review.rs")),
        ("score.rs", include_str!("score.rs")),
        ("setup.rs", include_str!("setup.rs")),
        ("sizes.rs", include_str!("sizes.rs")),
        ("strategy.rs", include_str!("strategy.rs")),
        ("study.rs", include_str!("study.rs")),
        ("table.rs", include_str!("table.rs")),
        ("theme.rs", include_str!("theme.rs")),
        ("widgets.rs", include_str!("widgets.rs")),
        // Trainer text shown in the GUI (notes, verdicts, labels).
        ("trainer review.rs", include_str!("../../trainer/src/review.rs")),
        ("trainer nodes.rs", include_str!("../../trainer/src/nodes.rs")),
        ("trainer fmt.rs", include_str!("../../trainer/src/fmt.rs")),
        ("trainer scoring.rs", include_str!("../../trainer/src/scoring.rs")),
        ("trainer study.rs", include_str!("../../trainer/src/study.rs")),
        ("trainer hand.rs", include_str!("../../trainer/src/hand.rs")),
    ];
    let ctx = egui::Context::default();
    let _ = ctx.run(Default::default(), |_| {});
    let mut missing = std::collections::BTreeMap::<char, Vec<&str>>::new();
    ctx.fonts_mut(|f| {
        for (name, src) in sources {
            for lit in literals(src) {
                for c in lit.chars().filter(|c| !c.is_ascii()) {
                    for font in [egui::FontId::proportional(14.0), egui::FontId::monospace(14.0)] {
                        if !f.has_glyph(&font, c) {
                            let v = missing.entry(c).or_default();
                            if !v.contains(&name) {
                                v.push(name);
                            }
                        }
                    }
                }
            }
        }
    });
    assert!(missing.is_empty(), "glyphs missing from the fonts: {missing:?}");
}

/// Hand 237 (a user's export): after a flop bet the solver makes with 1.8%
/// of the range, the hero's turn range is 12 combos, no hand above 7%. The
/// grid drew it as empty; scaled, its fullest hand fills a cell and the
/// title says so.
#[test]
fn rare_line_turn_range_is_visible() {
    let range = Range::parse(
        "AKo:0.01,K3s:0.01,K2s:0.01,J3s:0.04,J2s:0.01,KTo:0.01,QTo:0.01,T3s:0.01,T2s:0.01,K9o:0.01,Q9o:0.01,J9o:0.01,94s:0.01,93s:0.02,92s:0.02,Q8o:0.01,T8o:0.03,98o:0.07,84s:0.01,83s:0.04,82s:0.02,K7o:0.04,J7o:0.05,T7o:0.03,97o:0.05,73s:0.08,72s:0.05,A6o:0.03,K6o:0.05,Q6o:0.05,J6o:0.01,T6o:0.02,96o:0.03,86o:0.03,76o:0.01,62s:0.03,K5o:0.01,J5o:0.04,85o:0.02,52s:0.03,A4o:0.02,K4o:0.06,Q4o:0.01,94o:0.01,84o:0.01,64o:0.03,43s:0.01,42s:0.01,K3o:0.01,73o:0.02,63o:0.02,53o:0.04,43o:0.01,32s:0.02,K2o:0.02,62o:0.01,52o:0.03,42o:0.01,32o:0.05",
    )
    .unwrap();
    let board = holdem::card::parse_cards("4s Kh 6h Ac").unwrap();
    let mut cells = crate::strategy::range_cells(range.weights(), &board, egui::Color32::RED);
    let max = cells.iter().map(|c| c.fill).fold(0f32, f32::max);
    assert!(max > 0.0 && max <= 0.08, "every hand thinly in range: {max}");
    let shown = cells.iter().filter(|c| c.fill > 0.0).count();
    let k = scale_thin(&mut cells);
    assert!(k > 10.0, "scaled ×{k}");
    let max = cells.iter().map(|c| c.fill).fold(0f32, f32::max);
    assert!((max - 1.0).abs() < 1e-4);
    assert_eq!(cells.iter().filter(|c| c.fill > 0.0).count(), shown, "the same hands");
    let note = thin_note(k);
    assert!(note.contains("thin range") && note.contains("% in range"), "{note}");
}
