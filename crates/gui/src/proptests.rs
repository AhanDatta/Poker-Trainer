//! Property-based tests for the GUI's pure helpers: bet-size text, action
//! keys and colors, grid hit-testing, random cards, range text and class
//! indices.

use crate::strategy::{class_of, valid_class};
use crate::study::{random_cards, range_text};
use crate::theme::action_color;
use crate::widgets::{action_keys, grid_index_at};
use egui::{pos2, vec2, Rect};
use holdem::combo::{combo_cards, HandClass, COMBO_CLASS, NUM_CLASSES, NUM_COMBOS};
use holdem::{Action, BetSize, Card, CardSet, Range};
use proptest::prelude::*;
use std::collections::HashSet;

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
    #![proptest_config(ProptestConfig::with_cases(256))]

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
    /// outside map to nothing.
    #[test]
    fn grid_hit_testing(x0 in -500.0f32..500.0, y0 in -500.0f32..500.0, side in 1.0f32..1500.0, fx in -0.2f32..1.2, fy in -0.2f32..1.2) {
        let rect = Rect::from_min_size(pos2(x0, y0), vec2(side, side));
        let p = pos2(x0 + fx * side, y0 + fy * side);
        let got = grid_index_at(rect, p);
        if rect.contains(p) {
            let g = got.expect("inside the grid");
            prop_assert!(g < NUM_CLASSES);
            let cell = side / 13.0;
            let (row, col) = ((g / 13) as f32, (g % 13) as f32);
            let slack = 1e-3 * side;
            prop_assert!(p.x >= x0 + col * cell - slack && p.x <= x0 + (col + 1.0) * cell + slack, "{:?} col {}", p, col);
            prop_assert!(p.y >= y0 + row * cell - slack && p.y <= y0 + (row + 1.0) * cell + slack, "{:?} row {}", p, row);
        } else {
            prop_assert_eq!(got, None);
        }
    }

    /// Random cards are distinct, avoid the dead cards, and are as many as
    /// asked for (or every live card).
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
