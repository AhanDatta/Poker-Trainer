//! The review with `[solver] backend = "gpu"`/`"auto"`: the same seeded
//! hands reviewed on the CPU and with the GPU backend record the same line
//! (decisions, actions, combos), and the per-combo strategies and EVs agree
//! within the GPU's fast-precision rounding. Builds without the `gpu`
//! feature, and machines without a usable GPU, still get complete line data
//! plus a note saying the solve stayed on the CPU.

#![allow(clippy::field_reassign_with_default)]

use holdem::{Action, Street};
use std::time::{Duration, Instant};
use trainer::{LiveHand, Session, SolverBackend, StepResult, TrainerConfig};

/// A small, fixed-length review (no early stop, so CPU and GPU run the same
/// number of iterations and their results are comparable).
fn config(seed: u64, backend: SolverBackend) -> TrainerConfig {
    let mut cfg = TrainerConfig::default();
    cfg.seed = Some(seed);
    cfg.players = 2;
    cfg.opponent = "Calling Station".into();
    cfg.solver.flop_mode = trainer::FlopMode::Fast;
    cfg.solver.flop_turn_samples = 3;
    cfg.solver.flop_river_samples = 2;
    cfg.solver.max_iterations = 30;
    cfg.solver.target_exploitability_pct = 0.0;
    cfg.solver.backend = backend;
    cfg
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
        while !r.is_finished() {
            assert!(t.elapsed() < Duration::from_secs(300), "review timed out");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    hand
}

/// Whether this process can solve on the GPU (a `gpu` build with a working
/// device and driver).
fn gpu_usable() -> bool {
    #[cfg(feature = "gpu")]
    {
        match solver::gpu::Gpu::new() {
            Ok(_) => true,
            Err(e) => {
                eprintln!("no usable GPU ({e}): checking the CPU fallback only");
                false
            }
        }
    }
    #[cfg(not(feature = "gpu"))]
    false
}

fn gpu_notes(hand: &LiveHand) -> Vec<String> {
    let st = hand.review().unwrap().status();
    st.notes.into_iter().filter(|n| n.contains("GPU not used")).collect()
}

/// Largest per-combo differences between two reviews of the same hand.
#[derive(Default, Debug)]
struct Diff {
    nodes: usize,
    mix: f32,
    /// EV difference as a fraction of the node's pot.
    ev_pot: f32,
}

fn compare(cpu: &LiveHand, other: &LiveHand, d: &mut Diff) {
    let a = cpu.streets().unwrap();
    let b = other.streets().unwrap();
    assert_eq!(a.len(), b.len(), "same streets solved");
    for (sa, sb) in a.iter().zip(&b) {
        assert_eq!(
            (sa.variant, sa.street, &sa.board, &sa.seats),
            (sb.variant, sb.street, &sb.board, &sb.seats)
        );
        assert_eq!(sa.nodes.len(), sb.nodes.len(), "same decisions on the line");
        for (na, nb) in sa.nodes.iter().zip(&sb.nodes) {
            assert_eq!(na.history_index, nb.history_index);
            assert_eq!(na.seat, nb.seat);
            assert_eq!(na.actions, nb.actions);
            assert_eq!(na.taken, nb.taken);
            assert_eq!(na.hands.combos, nb.hands.combos, "same combos in range");
            let pot = na.pot.max(100) as f32;
            for h in 0..na.hands.len() {
                for k in 0..na.actions.len() {
                    d.mix = d.mix.max((na.hands.freq(h, k) - nb.hands.freq(h, k)).abs());
                    d.ev_pot = d.ev_pot.max((na.hands.ev(h, k) - nb.hands.ev(h, k)).abs() / pot);
                }
            }
            d.nodes += 1;
        }
    }
}

/// Reviews the same hands with each backend and compares them to the CPU.
fn check_backend(backend: SolverBackend, seed: u64) {
    let usable = gpu_usable();
    let mut cpu = Session::new(config(seed, SolverBackend::Cpu)).unwrap();
    let mut gpu = Session::new(config(seed, backend)).unwrap();
    let mut diff = Diff::default();
    let mut compared = 0;
    let mut gpu_solved = 0;
    for _ in 0..40 {
        let hc = play(&mut cpu);
        let hg = play(&mut gpu);
        assert_eq!(hc.state.history, hg.state.history, "seeded sessions play the same hand");
        if hc.review().is_some() && !hc.streets().unwrap().is_empty() {
            compare(&hc, &hg, &mut diff);
            compared += 1;
            let notes = gpu_notes(&hg);
            let solved_off_river = hg.streets().unwrap().iter().any(|s| s.street != Street::River);
            match (backend, usable) {
                // A usable GPU: no fallback notes.
                (_, true) => assert!(notes.is_empty(), "{notes:?}"),
                // The GPU was asked for but can't be used: one note per
                // solve, and the review is still complete.
                (SolverBackend::Gpu, false) => {
                    assert!(!notes.is_empty(), "the review says the GPU wasn't used")
                }
                // Auto falls back quietly.
                _ => assert!(notes.is_empty(), "{notes:?}"),
            }
            if usable && (backend == SolverBackend::Gpu || solved_off_river) {
                gpu_solved += 1;
            }
        }
        cpu.finish_hand(hc);
        gpu.finish_hand(hg);
        if compared >= 4 && (!usable || gpu_solved >= 2) {
            break;
        }
    }
    eprintln!("{backend:?}: {compared} hands, {gpu_solved} with GPU solves, {diff:?}");
    assert!(compared >= 4, "only {compared} reviewed hands");
    assert!(!usable || gpu_solved >= 2, "only {gpu_solved} hands solved on the GPU");
    if usable {
        // Fast precision (double-single terminal sums) after 30 iterations;
        // measured: mix 3e-4, EV 3e-4 of the pot.
        assert!(diff.mix < 0.005, "{diff:?}");
        assert!(diff.ev_pot < 0.005, "{diff:?}");
    } else {
        // Without a GPU the solve is the CPU's, bit for bit.
        assert_eq!(diff.mix, 0.0, "{diff:?}");
        assert_eq!(diff.ev_pot, 0.0, "{diff:?}");
    }
}

#[test]
fn gpu_backend_review_matches_the_cpu() {
    check_backend(SolverBackend::Gpu, 8);
}

#[test]
fn auto_backend_review_matches_the_cpu() {
    check_backend(SolverBackend::Auto, 31);
}
