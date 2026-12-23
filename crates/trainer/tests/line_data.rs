//! The review's line data: every decision on the hand's line (both players)
//! is recorded with the solver's per-combo strategy, matches the graded
//! decisions exactly, survives saving, and exports.

#![allow(clippy::field_reassign_with_default)]

use holdem::combo::combo_index;
use holdem::{Action, Street};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use trainer::save::SessionStore;
use trainer::{LiveHand, Session, StepResult, TrainerConfig};

fn quick_config(seed: u64, players: usize) -> TrainerConfig {
    let mut cfg = TrainerConfig::default();
    cfg.seed = Some(seed);
    cfg.players = players;
    cfg.opponent = "Calling Station".into();
    cfg.solver.flop_mode = trainer::FlopMode::Fast;
    cfg.solver.flop_turn_samples = 3;
    cfg.solver.flop_river_samples = 2;
    cfg.solver.max_iterations = 40;
    cfg.solver.target_exploitability_pct = 5.0;
    cfg.solver.multiway_turn_samples = 2;
    cfg.solver.multiway_river_samples = 2;
    cfg
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("poker-trainer-line-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Plays a hand (betting on low random numbers) and waits for its review.
fn play(session: &mut Session) -> LiveHand {
    let mut hand = session.new_hand();
    while hand.run_until_hero() == StepResult::HeroToAct {
        let acts = hand.hero_actions();
        let roll = hand.current_roll().unwrap();
        let raise = acts.iter().copied().find(|a| matches!(a, Action::Raise(_)));
        let passive = acts.iter().copied().find(|a| matches!(a, Action::Check | Action::Call));
        let pick =
            if hand.state.street != Street::Preflop && roll < 40 { raise.or(passive) } else { passive };
        hand.hero_act(pick.unwrap_or(acts[0])).unwrap();
    }
    if let Some(r) = hand.review() {
        let t = Instant::now();
        loop {
            // While the review runs, every published decision already has
            // its street's line data (they're published together).
            let (done, orphan) = r.with_status(|st| {
                let orphan = st.decisions.iter().find(|d| {
                    !st.streets.iter().any(|s| {
                        s.variant == d.variant
                            && s.nodes.iter().any(|n| n.history_index == d.spot.history_index)
                    })
                });
                (st.finished, orphan.map(|d| (d.variant, d.spot.history_index)))
            });
            assert_eq!(orphan, None, "a decision without its line node");
            if done {
                break;
            }
            assert!(t.elapsed() < Duration::from_secs(300), "review timed out");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    hand
}

/// Checks a finished hand's line data against its history and grades.
#[allow(clippy::needless_range_loop)] // several parallel per-action arrays
fn check_line(hand: &LiveHand) -> usize {
    let streets = hand.streets().unwrap();
    let st = hand.review().unwrap().status();
    let mut nodes = 0;
    for s in &streets {
        assert_eq!(s.ranges.len(), s.seats.len());
        // Ranges only narrow along the street: each player's share of the
        // street-start range never grows (also after a re-solve, which
        // widens the ranges it solves with).
        for w in s.nodes.windows(2) {
            for p in 0..s.seats.len() {
                let (a, b) = (w[0].reach_fraction[p], w[1].reach_fraction[p]);
                assert!(b <= a + 1e-6 && a <= 1.0 + 1e-6, "player {p}: share {a} then {b}");
            }
        }
        assert_eq!(s.board.len(), s.street.board_len());
        for node in &s.nodes {
            nodes += 1;
            let rec = &hand.state.history[node.history_index];
            assert_eq!(rec.player, node.seat, "node at the acting seat");
            assert_eq!(rec.street, s.street);
            let taken = node.taken.expect("the action taken is in the tree");
            assert_eq!(node.actions[taken], rec.action);
            assert_eq!(node.labels.len(), node.actions.len());
            assert_eq!(node.ranges.len(), s.seats.len());
            // The acting player's actual hand is there when it's in the
            // solved range (always for the hero; an AI may hold a hand the
            // charts never play this way).
            let hole = hand.state.hole[node.seat];
            let row = node.combo_row(combo_index(hole[0], hole[1]));
            if node.seat == hand.hero {
                assert!(row.is_some(), "the hero's hand is kept");
            }
            if let Some(row) = &row {
                assert!((row.mix.iter().sum::<f32>() - 1.0).abs() < 1e-3);
            }
            // Whole-range frequencies are a distribution.
            let rs = node.range_strategy();
            assert!((rs.iter().sum::<f64>() - 1.0).abs() < 1e-3, "{rs:?}");
            if let (true, Some(row)) = (node.seat == hand.hero, &row) {
                // The hero's nodes match the graded decisions exactly.
                let d = st
                    .decisions
                    .iter()
                    .find(|d| d.variant == s.variant && d.spot.history_index == node.history_index)
                    .expect("a graded decision for each hero node");
                assert_eq!(d.actions, node.actions);
                assert_eq!(d.chosen, taken);
                for a in 0..d.actions.len() {
                    assert!((d.hero_strategy[a] - row.mix[a]).abs() < 1e-3, "mix {a}");
                    let tol = 0.01 * d.pot.max(100) as f32;
                    assert!(
                        (d.hero_ev[a] - row.ev[a]).abs() < tol,
                        "ev {a}: {} vs {}",
                        d.hero_ev[a],
                        row.ev[a]
                    );
                    assert!((d.range_strategy[a] - rs[a]).abs() < 1e-3, "range {a}");
                }
            }
        }
    }
    // Every graded decision has its node.
    for d in &st.decisions {
        assert!(streets.iter().any(
            |s| s.variant == d.variant && s.nodes.iter().any(|n| n.history_index == d.spot.history_index)
        ));
    }
    nodes
}

#[test]
fn heads_up_line_data_saves_and_loads() {
    let root = scratch("hu");
    let mut session = Session::new(quick_config(8, 2)).unwrap();
    session.start_saving(root.clone());
    let mut villain_nodes = 0;
    let mut checked = 0;
    for _ in 0..40 {
        let hand = play(&mut session);
        if hand.review().is_some() {
            check_line(&hand);
            let streets = hand.streets().unwrap();
            villain_nodes += streets.iter().flat_map(|s| &s.nodes).filter(|n| n.seat != hand.hero).count();
            if !streets.is_empty() {
                checked += 1;
                let md = trainer::export::hand_markdown(&hand, &session.config);
                assert!(md.contains("## Hand history") && md.contains("## Solver review"), "{md}");
                let json = trainer::export::hand_json(&hand, &session.config);
                assert!(json["streets"].as_array().is_some_and(|a| !a.is_empty()));
            }
        }
        session.finish_hand(hand);
        session.refresh();
        if checked >= 3 && villain_nodes > 0 {
            break;
        }
    }
    assert!(checked >= 3 && villain_nodes > 0, "checked {checked}, villain nodes {villain_nodes}");
    session.flush(Duration::from_secs(5));
    let id = session.save_id().unwrap().to_string();
    let originals: Vec<_> = session.history.iter().map(|h| h.streets().unwrap()).collect();

    // Continue the session from disk: line data is read back when asked for.
    let loaded = SessionStore::open(&root, &id).unwrap().load().unwrap();
    let resumed = Session::resume(loaded, root.clone(), &session.config).unwrap();
    assert_eq!(resumed.history.len(), originals.len());
    for (h, orig) in resumed.history.iter().zip(&originals) {
        let back = h.streets().unwrap();
        assert_eq!(back.len(), orig.len());
        for (a, b) in back.iter().zip(orig) {
            assert_eq!(**a, **b, "line data round-trips");
        }
        if !back.is_empty() {
            check_line(h);
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn three_way_line_data() {
    let mut cfg = quick_config(21, 6);
    cfg.opponent = "Calling Station".into();
    cfg.hero_position = trainer::HeroPosition::seats(["BB"]).unwrap();
    let mut session = Session::new(cfg).unwrap();
    for _ in 0..60 {
        let hand = play(&mut session);
        let streets = hand.streets().unwrap();
        if let Some(s) = streets.iter().find(|s| s.multiway) {
            assert_eq!(s.seats.len(), 3);
            check_line(&hand);
            return;
        }
        session.finish_hand(hand);
    }
    panic!("no 3-way pot in 60 hands");
}

/// After a re-solve from a rarely reached point (frequent here: a high
/// threshold), later nodes on the street still report true shares of the
/// street-start range, not shares of the re-solve's widened ranges.
#[test]
fn re_solved_lines_keep_true_range_shares() {
    let mut cfg = quick_config(5, 2);
    cfg.solver.off_equilibrium_threshold = 0.6;
    let mut session = Session::new(cfg).unwrap();
    for _ in 0..60 {
        let hand = play(&mut session);
        if hand.review().is_some() {
            check_line(&hand);
            let streets = hand.streets().unwrap();
            let later = streets
                .iter()
                .any(|s| s.nodes.iter().position(|n| n.resolved).is_some_and(|i| i + 1 < s.nodes.len()));
            if later {
                return;
            }
        }
        session.finish_hand(hand);
    }
    panic!("no re-solve followed by another decision in 60 hands");
}
