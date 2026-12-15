//! Property-based tests for the review's per-combo line data: random solver
//! nodes (random boards, combos, reach, mixes and EVs, including huge,
//! negative and non-finite values) stored as [`NodeHands`], and every view
//! derived from them.

use super::*;
use holdem::combo::combo_mask;
use holdem::Range;
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

/// A random board of `len` cards.
fn board(rng: &mut StdRng, len: usize) -> Vec<Card> {
    let mut deck: Vec<u8> = (0..52).collect();
    deck.shuffle(rng);
    deck[..len].iter().map(|&i| Card::from_index(i)).collect()
}

/// Combos that don't touch the board.
fn live(board: &[Card]) -> Vec<u16> {
    let dead = CardSet::from_cards(board).0;
    (0..NUM_COMBOS as u16).filter(|&c| combo_mask(c as usize) & dead == 0).collect()
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    seed: u64,
    board_len: usize,
    actions: usize,
    /// Share of the live combos the solver reports.
    density: f64,
    /// Share of reported hands with zero reach.
    zero_reach: f64,
    /// Largest |EV| in chips.
    ev_max: f32,
    /// Some EVs are NaN or infinite.
    non_finite: bool,
    /// Every hand has zero reach.
    no_reach: bool,
}

fn shape() -> impl Strategy<Value = Shape> {
    (
        any::<u64>(),
        3usize..=5,
        1usize..=5,
        0.0f64..=1.0,
        0.0f64..=1.0,
        prop_oneof![Just(0.0f32), 1.0f32..100.0, 100.0f32..1e5, 1e5f32..1e9],
        prop::bool::weighted(0.15),
        prop::bool::weighted(0.1),
    )
        .prop_map(|(seed, board_len, actions, density, zero_reach, ev_max, non_finite, no_reach)| {
            Shape { seed, board_len, actions, density, zero_reach, ev_max, non_finite, no_reach }
        })
}

/// A random solver node on a random board, plus combos to keep.
fn node(s: Shape) -> (Vec<Card>, NodeInfo, Vec<usize>) {
    let mut rng = StdRng::seed_from_u64(s.seed);
    let board = board(&mut rng, s.board_len);
    let combos: Vec<u16> = live(&board).into_iter().filter(|_| rng.random_bool(s.density)).collect();
    let n = combos.len();
    let na = s.actions;
    let reach: Vec<f32> =
        (0..n)
            .map(|_| {
                if s.no_reach || rng.random_bool(s.zero_reach) {
                    0.0
                } else {
                    rng.random_range(1e-4f32..=1.0)
                }
            })
            .collect();
    let mut strategy = vec![0f32; na * n];
    for h in 0..n {
        // Sometimes pure, sometimes mixed.
        let w: Vec<f32> =
            (0..na).map(|_| if rng.random_bool(0.3) { 0.0 } else { rng.random_range(0.0f32..1.0) }).collect();
        let total: f32 = w.iter().sum();
        for a in 0..na {
            strategy[a * n + h] = if total > 0.0 { w[a] / total } else { (a == 0) as u8 as f32 };
        }
    }
    let ev: Vec<f32> = (0..na * n)
        .map(|_| {
            if s.non_finite && rng.random_bool(0.05) {
                [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][rng.random_range(0..3)]
            } else if s.ev_max > 0.0 {
                rng.random_range(-s.ev_max..=s.ev_max)
            } else {
                0.0
            }
        })
        .collect();
    let keep: Vec<usize> =
        (0..2).filter_map(|_| combos.get(rng.random_range(0..n.max(1))).map(|&c| c as usize)).collect();
    let actions =
        (0..na).map(|a| if a == 0 { Action::Check } else { Action::Raise(100 * a as Chips) }).collect();
    let info = NodeInfo {
        player: 0,
        actions,
        combos,
        strategy,
        ev,
        reach,
        reach_fraction: [1.0, 1.0],
        pot: 600,
        invest: [0, 0],
    };
    (board, info, keep)
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Stored hands are exactly those in range plus the kept ones, and each
    /// stored mix and EV is the solver's to within its quantization step.
    #[test]
    fn stores_the_solver_node(s in shape()) {
        let (_, info, keep) = node(s);
        let hands = NodeHands::from_info(&info, &keep);
        let n = info.num_hands();
        let want: Vec<u16> = (0..n)
            .filter(|&h| info.reach[h] > 0.0 || keep.contains(&(info.combos[h] as usize)))
            .map(|h| info.combos[h])
            .collect();
        prop_assert_eq!(&hands.combos, &want);
        prop_assert!(hands.ev_scale > 0.0 && hands.ev_scale.is_finite());
        for k in 0..hands.len() {
            let h = info.combos.iter().position(|&c| c == hands.combos[k]).unwrap();
            prop_assert_eq!(hands.reach[k], info.reach[h]);
            let mut sum = 0.0;
            for a in 0..info.actions.len() {
                let f = hands.freq(k, a);
                prop_assert!((f - info.strategy[a * n + h]).abs() <= 0.5 / 65535.0 + 1e-6);
                sum += f;
                let e = info.ev[a * n + h];
                let got = hands.ev(k, a);
                prop_assert!(got.is_finite());
                if e.is_finite() {
                    let tol = hands.ev_scale * 0.51 + e.abs() * 1e-6;
                    prop_assert!((got - e).abs() <= tol, "ev {} stored as {} (scale {})", e, got, hands.ev_scale);
                } else {
                    prop_assert_eq!(got, 0.0);
                }
            }
            // Each mix still sums to 1 (rounding each action's share).
            prop_assert!((sum - 1.0).abs() <= info.actions.len() as f32 * 0.5 / 65535.0 + 1e-5);
        }
    }

    /// Saved and loaded (JSON with packed arrays), a node is unchanged.
    #[test]
    fn json_round_trip(s in shape()) {
        let (_, info, keep) = node(s);
        let hands = NodeHands::from_info(&info, &keep);
        let back: NodeHands = serde_json::from_str(&serde_json::to_string(&hands).unwrap()).unwrap();
        prop_assert_eq!(back, hands);
    }

    /// The grid, the whole-range bar and the per-combo rows agree: the
    /// range's frequencies and EV are the reach-weighted averages over its
    /// combos, and the combo-weighted averages over its classes; each
    /// class's rows are exactly its stored combos.
    #[test]
    fn views_agree(s in shape()) {
        let (board, info, keep) = node(s);
        let hands = NodeHands::from_info(&info, &keep);
        let na = hands.num_actions;
        let classes = hands.class_strategies(&board);
        let range = hands.range_strategy();
        let range_ev = hands.range_ev();
        let total: f64 = hands.reach.iter().map(|&w| w as f64).sum();
        prop_assert!(range.iter().all(|x| x.is_finite()) && range_ev.is_finite());
        let finite = |c: &ClassStrategy| c.freq.iter().chain(&c.ev).all(|x| x.is_finite()) && c.mixed_ev.is_finite();
        prop_assert!(classes.iter().flatten().all(finite));
        if total <= 0.0 {
            prop_assert!(range.iter().all(|&x| x == 0.0));
            prop_assert_eq!(range_ev, 0.0);
            prop_assert!(classes.iter().all(|c| c.is_none()));
        } else {
            prop_assert!(close(range.iter().sum::<f64>(), 1.0, 1e-4));
            let class_total: f64 = classes.iter().flatten().map(|c| c.combos as f64).sum();
            prop_assert!(close(class_total, total, 1e-4));
            prop_assert!(close(hands.range_combos() as f64, total, 1e-4));
            for a in 0..na {
                let by_combo: f64 =
                    (0..hands.len()).map(|h| hands.reach[h] as f64 * hands.freq(h, a) as f64).sum::<f64>() / total;
                let by_class: f64 =
                    classes.iter().flatten().map(|c| c.combos as f64 * c.freq[a] as f64).sum::<f64>() / class_total;
                prop_assert!(close(range[a], by_combo, 1e-6));
                prop_assert!(close(range[a], by_class, 1e-4), "action {}: {} vs {}", a, range[a], by_class);
            }
            let ev_scale = (0..hands.len()).flat_map(|h| hands.evs(h)).fold(1.0f64, |m, e| m.max(e.abs() as f64));
            let by_class: f64 =
                classes.iter().flatten().map(|c| c.combos as f64 * c.mixed_ev as f64).sum::<f64>() / class_total;
            prop_assert!((range_ev as f64 - by_class).abs() <= 1e-4 * ev_scale, "{} vs {}", range_ev, by_class);
        }
        let mut seen = 0;
        for (g, c) in classes.iter().enumerate() {
            let rows = hands.combo_rows(g);
            seen += rows.len();
            prop_assert!(rows.iter().all(|r| COMBO_CLASS[r.combo] as usize == g));
            prop_assert!(rows.iter().all(|r| combo_mask(r.combo) & CardSet::from_cards(&board).0 == 0));
            prop_assert!(rows.windows(2).all(|w| w[0].reach >= w[1].reach), "most reach first");
            let w: f32 = rows.iter().map(|r| r.reach).sum();
            match c {
                None => prop_assert!(w == 0.0),
                Some(c) => {
                    prop_assert!(close(w as f64, c.combos as f64, 1e-5));
                    prop_assert!(c.live >= rows.len() && (0.0..=1.0).contains(&c.fill()));
                    for a in 0..na {
                        let f: f32 = rows.iter().map(|r| r.reach * r.mix[a]).sum::<f32>() / w;
                        prop_assert!((f - c.freq[a]).abs() < 1e-4);
                    }
                }
            }
        }
        prop_assert_eq!(seen, hands.len(), "every stored combo is in exactly one class");
        for &c in &keep {
            prop_assert!(hands.combo_row(c).is_some(), "kept combo {}", c);
        }
    }

    /// A class's fill in the grid equals the range's class fill when the
    /// node holds the whole range.
    #[test]
    fn class_fill_matches(s in shape()) {
        let (board, mut info, _) = node(s);
        let n = info.num_hands();
        info.reach.iter_mut().for_each(|r| *r = r.min(1.0));
        let hands = NodeHands::from_info(&info, &[]);
        let mut dense = vec![0f32; NUM_COMBOS];
        for h in 0..n {
            dense[info.combos[h] as usize] = info.reach[h];
        }
        let fill = class_fill(&dense, &board);
        for (g, c) in hands.class_strategies(&board).iter().enumerate() {
            prop_assert!((0.0..=1.0).contains(&fill[g]));
            let f = c.as_ref().map_or(0.0, |c| c.fill());
            prop_assert!((f - fill[g]).abs() < 1e-5, "class {}: {} vs {}", g, f, fill[g]);
        }
    }

    /// Base64 packing round-trips any bytes, and decoding never panics.
    #[test]
    fn base64(bytes in prop::collection::vec(any::<u8>(), 0..300), junk in ".{0,40}") {
        let text = b64_encode(&bytes);
        prop_assert_eq!(text.len(), bytes.len().div_ceil(3) * 4);
        prop_assert_eq!(b64_decode(&text).unwrap(), bytes);
        let _ = b64_decode(&junk);
    }

    /// Sparse ranges round-trip dense weights, also through JSON.
    #[test]
    fn sparse_range(seed in any::<u64>(), density in 0.0f64..=1.0) {
        let mut rng = StdRng::seed_from_u64(seed);
        let dense: Vec<f32> =
            (0..NUM_COMBOS).map(|_| if rng.random_bool(density) { rng.random_range(1e-3f32..=1.0) } else { 0.0 }).collect();
        let s = SparseRange::from_dense(&dense);
        prop_assert_eq!(s.to_dense(), dense.clone());
        prop_assert!(close(s.total() as f64, dense.iter().map(|&x| x as f64).sum(), 1e-5));
        for c in (0..NUM_COMBOS).step_by(37) {
            prop_assert_eq!(s.weight(c), dense[c]);
        }
        let back: SparseRange = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        prop_assert_eq!(back, s);
    }

    /// Class notation (as exported) parses back to the same range on the
    /// live combos, to the 2 decimals it's written with.
    #[test]
    fn range_notation_parses_back(seed in any::<u64>(), board_len in prop_oneof![Just(0usize), 3usize..=5]) {
        let mut rng = StdRng::seed_from_u64(seed);
        let board = board(&mut rng, board_len);
        let mut w = vec![0f32; NUM_COMBOS];
        for g in 0..NUM_CLASSES {
            let x = match rng.random_range(0..4) {
                0 | 1 => 0.0,
                2 => 1.0,
                _ => rng.random_range(0.01f32..0.99),
            };
            for c in HandClass::from_grid_index(g).combos() {
                w[c] = x;
            }
        }
        let text = range_notation(&w, &board);
        let parsed = Range::parse(&text).map_err(|e| TestCaseError::fail(format!("{text:?}: {e:?}")))?;
        for c in live(&board) {
            let c = c as usize;
            prop_assert!((parsed.weight(c) - w[c]).abs() <= 0.005 + 1e-6, "{}: {} vs {} in {:?}", c, parsed.weight(c), w[c], text);
        }
    }
}
