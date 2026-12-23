//! Property-based tests for saving review line data: random sequences of
//! saves (hands with and without line data, already-saved hands, reopened
//! sessions, and crashes that leave a partly written line in either file)
//! always load back with every hand and the exact line data it was saved
//! with.

use holdem::combo::combo_mask;
use holdem::{Action, Card, CardSet, Street};
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use solver::NodeInfo;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use trainer::nodes::{LineNode, NodeHands, SparseRange, StreetSolve};
use trainer::save::{read_details, SavedHand, SessionStore, DETAILS};
use trainer::{LiveHand, Session, SolvedBy, SolverTag, StepResult, TrainerConfig, Variant};

/// A finished hand to use as the template for saved hands.
fn template() -> &'static SavedHand {
    static T: OnceLock<SavedHand> = OnceLock::new();
    T.get_or_init(|| {
        let cfg = TrainerConfig { seed: Some(1), players: 2, ..Default::default() };
        let mut session = Session::new(cfg).unwrap();
        let mut hand = session.new_hand();
        while hand.run_until_hero() == StepResult::HeroToAct {
            let acts = hand.hero_actions();
            hand.hero_act(acts[0]).unwrap();
        }
        hand.to_saved()
    })
}

/// Random line data for a street (a few nodes of random solver output).
fn streets(seed: u64) -> Vec<Arc<StreetSolve>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut deck: Vec<u8> = (0..52).collect();
    deck.shuffle(&mut rng);
    let count = rng.random_range(1..=3);
    (0..count)
        .map(|k| {
            let street = [Street::Flop, Street::Turn, Street::River][k];
            let board: Vec<Card> = deck[..street.board_len()].iter().map(|&i| Card::from_index(i)).collect();
            let dead = CardSet::from_cards(&board).0;
            let live: Vec<u16> = (0..1326u16).filter(|&c| combo_mask(c as usize) & dead == 0).collect();
            let nodes = (0..rng.random_range(0..4))
                .map(|i| {
                    let na = rng.random_range(1..=4);
                    let combos: Vec<u16> = live.iter().copied().filter(|_| rng.random_bool(0.2)).collect();
                    let n = combos.len();
                    let info = NodeInfo {
                        player: i % 2,
                        actions: (0..na)
                            .map(|a| if a == 0 { Action::Check } else { Action::Raise(a as i64 * 200) })
                            .collect(),
                        strategy: (0..na * n).map(|_| rng.random_range(0.0f32..=1.0)).collect(),
                        ev: (0..na * n).map(|_| rng.random_range(-5e4f32..5e4)).collect(),
                        reach: (0..n).map(|_| rng.random_range(0.0f32..=1.0)).collect(),
                        combos,
                        reach_fraction: [1.0, 0.5],
                        pot: 600,
                        invest: [0, 0],
                    };
                    LineNode {
                        history_index: i,
                        seat: i % 2,
                        player: i % 2,
                        labels: info.actions.iter().map(|a| format!("{a:?}")).collect(),
                        actions: info.actions.clone(),
                        taken: Some(0),
                        pot: 600,
                        to_call: 0,
                        history: "BB Check · BTN Bet 2bb (33%)".into(),
                        hands: NodeHands::from_info(&info, &[]),
                        ranges: vec![SparseRange::from_dense(&info_range(&info)); 2],
                        reach_fraction: vec![1.0, rng.random_range(0.0..=1.0)],
                        resolved: rng.random_bool(0.2),
                        exploitability_pct: rng.random_range(0.0..5.0),
                        notes: vec![],
                        solver: rng.random_bool(0.5).then(|| SolverTag {
                            by: SolvedBy::GpuFast,
                            gpu_fallback: rng.random_bool(0.5).then(|| "why".to_string()),
                        }),
                    }
                })
                .collect();
            Arc::new(StreetSolve {
                variant: if rng.random_bool(0.5) { Variant::Gto } else { Variant::Actual },
                street,
                board,
                seats: vec![0, 1],
                names: vec!["BB".into(), "BTN".into()],
                pot: 600,
                stacks: vec![9700, 9700],
                ranges: vec![SparseRange::default(), SparseRange::default()],
                exploitability_pct: 0.4,
                multiway: false,
                nodes,
                notes: vec!["a note".into()],
            })
        })
        .collect()
}

fn info_range(info: &NodeInfo) -> Vec<f32> {
    let mut w = vec![0f32; 1326];
    for (h, &c) in info.combos.iter().enumerate() {
        w[c as usize] = info.reach[h];
    }
    w
}

#[derive(Clone, Debug)]
enum Op {
    /// Save a batch: `Some(seed)` = a hand with line data, `None` = without.
    Save(Vec<Option<u64>>),
    /// Save again a hand saved earlier (as a resumed session would: it has
    /// its reference and no live line data).
    Resave,
    /// A crash mid-write left part of a line at the end of a file.
    Torn { details: bool, bytes: Vec<u8> },
    /// Close and open the session again.
    Reopen,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => prop::collection::vec(prop::option::weighted(0.6, any::<u64>()), 1..4).prop_map(Op::Save),
        1 => Just(Op::Resave),
        1 => (any::<bool>(), prop::collection::vec(32u8..127, 1..40)).prop_map(|(details, bytes)| Op::Torn { details, bytes }),
        1 => Just(Op::Reopen),
    ]
}

fn scratch(case: u64) -> PathBuf {
    let d = std::env::temp_dir().join(format!("poker-trainer-save-props-{}-{case}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn append_raw(path: &Path, bytes: &[u8]) {
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
    f.write_all(bytes).unwrap();
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn saved_line_data_loads_back(ops in prop::collection::vec(op(), 1..12), case in any::<u64>()) {
        let root = scratch(case);
        let mut store = SessionStore::create(&root, 1_700_000_000).unwrap();
        let mut want: HashMap<u64, Vec<StreetSolve>> = HashMap::new();
        let mut saved: Vec<SavedHand> = Vec::new();
        let mut next_id = 1;
        for op in &ops {
            match op {
                Op::Save(batch) => {
                    let hands: Vec<SavedHand> = batch
                        .iter()
                        .map(|seed| {
                            let mut h = template().clone();
                            h.id = next_id;
                            next_id += 1;
                            h.streets = seed.map(streets).unwrap_or_default();
                            h
                        })
                        .collect();
                    let refs = store.append_hands(&hands).unwrap();
                    prop_assert_eq!(refs.len(), hands.len());
                    for (mut h, r) in hands.into_iter().zip(refs) {
                        prop_assert_eq!(r.is_some(), !h.streets.is_empty());
                        want.insert(h.id, h.streets.iter().map(|s| (**s).clone()).collect());
                        h.details = r;
                        h.streets.clear();
                        saved.push(h);
                    }
                }
                Op::Resave => {
                    if let Some(mut h) = saved.iter().rev().find(|h| h.details.is_some()).cloned() {
                        let original = want[&h.id].clone();
                        h.id = next_id;
                        next_id += 1;
                        let refs = store.append_hands(std::slice::from_ref(&h)).unwrap();
                        prop_assert_eq!(refs[0], h.details, "a resaved hand keeps its reference");
                        want.insert(h.id, original);
                        saved.push(h);
                    }
                }
                Op::Torn { details, bytes } => {
                    let file = if *details { DETAILS } else { "hands.jsonl" };
                    append_raw(&store.dir().join(file), bytes);
                }
                Op::Reopen => store = SessionStore::open(&root, &store.id).unwrap(),
            }
        }
        let meta = trainer::save::SessionMeta {
            version: trainer::save::FORMAT_VERSION,
            id: store.id.clone(),
            created: 0,
            updated: 0,
            config: TrainerConfig::default(),
            lineup: vec![],
            button: 0,
            next_id,
            summary: Default::default(),
        };
        store.write_meta(&meta).unwrap();
        let loaded = store.load().unwrap();
        let ids: Vec<u64> = loaded.hands.iter().map(|h| h.id).collect();
        let saved_ids: Vec<u64> = saved.iter().map(|h| h.id).collect();
        prop_assert_eq!(ids, saved_ids, "every saved hand loads (torn lines are only lost themselves)");
        let charts = Arc::new(trainer::preflop::ChartSet::builtin(2));
        for h in loaded.hands {
            let id = h.id;
            let expect = &want[&id];
            prop_assert_eq!(h.details.is_some(), !expect.is_empty());
            if let Some(at) = h.details {
                let back = read_details(&store.details_path(), at).unwrap();
                prop_assert_eq!(&back, expect, "hand {}", id);
            }
            let live = LiveHand::from_saved(h, TrainerConfig::default().menu, Arc::clone(&charts), Some(store.details_path()));
            prop_assert_eq!(live.has_line_data(), !expect.is_empty());
            let back: Vec<StreetSolve> = live.streets().unwrap().iter().map(|s| (**s).clone()).collect();
            prop_assert_eq!(&back, expect);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A corrupted reference (offset or length past the end, or
    /// overflowing) is an error, never a panic or a huge allocation.
    #[test]
    fn bad_references_are_errors(offset in any::<u64>(), len in any::<u64>()) {
        let root = scratch(offset ^ len.rotate_left(17));
        let store = SessionStore::create(&root, 1_700_000_000).unwrap();
        let mut h = template().clone();
        h.streets = streets(offset);
        let r = store.append_hands(&[h]).unwrap()[0].unwrap();
        let size = std::fs::metadata(store.details_path()).unwrap().len();
        let at = trainer::save::DetailsRef { offset: offset % (size + 10), len: len % (size + 10) };
        let res = read_details(&store.details_path(), at);
        if at.offset + at.len > size {
            prop_assert!(res.is_err());
        }
        let huge = trainer::save::DetailsRef { offset, len: u64::MAX };
        prop_assert!(read_details(&store.details_path(), huge).is_err());
        prop_assert!(read_details(&store.details_path(), r).is_ok());
        std::fs::remove_dir_all(root).unwrap();
    }
}
