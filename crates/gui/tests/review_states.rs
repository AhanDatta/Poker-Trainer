//! Reviews that aren't the plain "solved, all there" case, headlessly
//! (egui_kittest): opened while the solver still runs, and then exploring a
//! preflop decision; hands saved before line data existed; pots the solver
//! doesn't analyze.

use egui::Key;
use egui_kittest::kittest::Queryable;
use egui_kittest::Harness;
use holdem::{Action, Street};
use poker_trainer::review::Sel;
use poker_trainer::study::Phase;
use poker_trainer::{App, Screen};
use std::time::{Duration, Instant};
use trainer::config::VillainRange;
use trainer::preflop_line::preflop_line;
use trainer::review::Variant;
use trainer::{FlopMode, LiveHand, Session, TrainerConfig, Verdict};

fn cfg(seed: u64, players: usize) -> TrainerConfig {
    let mut cfg = TrainerConfig {
        seed: Some(seed),
        players,
        ai_delay_ms: 0,
        opponent: "Calling Station".into(),
        ..Default::default()
    };
    cfg.solver.flop_mode = FlopMode::Fast;
    cfg.solver.flop_turn_samples = 2;
    cfg.solver.flop_river_samples = 2;
    cfg.solver.max_iterations = 10;
    cfg.solver.target_exploitability_pct = 10.0;
    cfg.solver.multiway_turn_samples = 1;
    cfg.solver.multiway_river_samples = 1;
    cfg.solver.multiway_target_pct = 20.0;
    cfg
}

fn app(cfg: TrainerConfig) -> App {
    App::new(Session::new(cfg).unwrap(), "/nonexistent/x.toml".into())
}

fn harness(app: App) -> Harness<'static, App> {
    let mut h =
        Harness::builder().with_size([1280.0, 690.0]).build_state(|ctx, app: &mut App| app.ui(ctx), app);
    h.run_steps(2);
    h
}

fn has(h: &Harness<'static, App>, text: &str) -> bool {
    h.query_all_by_label_contains(text).next().is_some()
}

fn click(h: &mut Harness<'static, App>, text: &str) {
    h.query_all_by_label_contains(text).next().unwrap_or_else(|| panic!("no {text:?}")).click();
    h.run_steps(2);
}

fn graded_preflop(h: &LiveHand) -> usize {
    h.preflop_grades().iter().filter(|g| g.verdict.is_some()).count()
}

/// All the hero's decisions in the hand, graded or not.
fn decisions_made(h: &LiveHand) -> usize {
    h.state.history.iter().filter(|r| r.player == h.hero).count()
}

/// Plays hands without the UI, checking or calling, until one is over and
/// `good` (its review is then still running, unless `wait`).
fn play_until(app: &mut App, wait: bool, good: impl Fn(&LiveHand) -> bool) {
    for _ in 0..200 {
        app.play();
        while !app.hand_finished() {
            let hand = app.hand.as_ref().unwrap();
            if hand.hero_to_act() {
                let acts = hand.hero_actions();
                let call = acts.iter().copied().find(|a| matches!(a, Action::Check | Action::Call));
                app.hero_act(call.unwrap_or(acts[0]));
            } else {
                app.tick();
            }
        }
        let hand = app.current().unwrap();
        if wait {
            if let Some(r) = hand.review() {
                let t = Instant::now();
                while !r.is_finished() {
                    assert!(t.elapsed() < Duration::from_secs(120), "the review never finished");
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
        if good(hand) {
            return;
        }
    }
    panic!("no such hand in 200");
}

/// The review opens on the preflop decision while the solver works on the
/// flop, and doesn't claim more than is graded; browsing the charts from
/// there leaves the solver alone, and a flop dealt in study mode gets it.
#[test]
fn a_review_opened_while_the_solver_runs() {
    let mut c = cfg(11, 2);
    c.solver.max_iterations = 100_000;
    c.solver.target_exploitability_pct = 1e-6;
    let mut a = app(c);
    // (The preflop decisions are fine: that says nothing about the flop yet.)
    let good = |h: &LiveHand| h.preflop_grades().iter().all(|g| g.verdict <= Some(Verdict::Good));
    play_until(&mut a, false, |h| h.review().is_some() && h.preflop_grades()[0].verdict.is_some() && good(h));
    // The hands passed over: their reviews were stopped, and end in a moment.
    let t = Instant::now();
    while a.session.stats().reviews_pending > 1 {
        assert!(t.elapsed() < Duration::from_secs(60), "a stopped review goes on");
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut h = harness(a);
    assert!(has(&h, "Dealing the next hand stops this review"));
    assert!(!has(&h, "Keep playing"));
    h.state_mut().open_review(None);
    h.run_steps(3);
    let hand = h.state().review_hand().unwrap();
    assert!(!hand.review().unwrap().is_finished() && hand.streets().unwrap().is_empty());
    assert!(matches!(h.state().review.sel, Some(Sel::Preflop(_))));
    assert!(has(&h, "Your decision") && has(&h, "Solving"));
    let (graded, made) = (graded_preflop(hand), decisions_made(hand));
    assert!(has(&h, &format!("{graded} of {made} graded so far: all Best or Good")));

    // Study solves are short, so the test doesn't wait for one.
    h.state_mut().session.config.solver.max_iterations = 1;
    click(&mut h, "Explore in Study ↗");
    assert_eq!(h.state().screen, Screen::Study);
    assert_eq!(h.state().session.stats().reviews_pending, 1, "the charts need no solver");
    for _ in 0..6 {
        let st = h.state_mut().study.as_mut().unwrap();
        let call = st.actions().iter().position(|a| matches!(a, Action::Check | Action::Call));
        let Some(k) = call.filter(|_| st.cards_needed() == 0) else { break };
        st.take(k);
        h.run_steps(1);
    }
    assert_eq!(h.state().session.stats().reviews_pending, 1);
    h.run_steps(3); // the picker has just appeared: let the layout settle
    click(&mut h, "Random");
    assert!(h.state().toast.as_ref().is_some_and(|t| t.0.contains("cancelled to free the solver")));
    assert!(matches!(h.state().study.as_ref().unwrap().phase, Phase::Postflop(_)));
    let t = Instant::now();
    while h.state().session.stats().reviews_pending > 0 {
        assert!(t.elapsed() < Duration::from_secs(60), "the hand's review still holds the solver");
        std::thread::sleep(Duration::from_millis(20));
        h.step();
    }
}

/// Hands saved before line data and preflop grades existed: the preflop line
/// (graded on load) and the graded postflop decisions, with the same keys and
/// "next mistake" as any review, and what solved them.
#[test]
fn old_saves_show_the_preflop_line_and_the_graded_decisions() {
    let mut a = app(cfg(5, 6));
    play_until(&mut a, true, |h| {
        let post = h.review().map_or(0, |r| r.status().decisions.len());
        post >= 2 && h.preflop_grades().iter().any(|g| g.verdict >= Some(Verdict::Inaccuracy))
    });
    let hand = a.current().unwrap();
    let mut saved = hand.to_saved();
    (saved.details, saved.preflop_grades) = (None, None);
    saved.streets.clear();
    let old = LiveHand::from_saved(saved, hand.menu().clone(), std::sync::Arc::clone(hand.charts()), None);
    assert_eq!(old.preflop_grades(), hand.preflop_grades());
    let line = preflop_line(&old);
    let post = old.review().unwrap().status().decisions.len();
    let hero = old.hero;
    a.start_hand();
    a.session.history.push(old);
    let last = a.session.history.len() - 1;
    a.open_review(Some(last));
    let mut h = harness(a);
    assert!(has(&h, "saved by an older version") && has(&h, "Solved on CPU"));
    assert_eq!(h.state().review.sel, Some(Sel::Street(0, 0)), "opens after the flop");
    let mut rows: Vec<Sel> = line
        .iter()
        .enumerate()
        .filter(|(_, d)| d.seat() == hero || d.node.actions[d.taken.unwrap()] != Action::Fold)
        .map(|(i, _)| Sel::Preflop(i))
        .collect();
    rows.extend((0..post).map(|i| Sel::Street(0, i)));
    for _ in 0..rows.len() {
        h.key_press(Key::ArrowUp);
        h.run_steps(1);
    }
    for (k, &sel) in rows.iter().enumerate() {
        if k > 0 {
            h.key_press(Key::ArrowDown);
            h.run_steps(1);
        }
        h.run_steps(1);
        assert_eq!(h.state().review.sel, Some(sel));
        if let Sel::Preflop(i) = sel {
            assert!(has(&h, &format!("Spot [{}]", line[i].key)), "{}", line[i].key);
        }
        assert_eq!(has(&h, "Solved on CPU"), matches!(sel, Sel::Street(..)));
    }
    // M goes through the mistakes, the preflop one included.
    let mut seen = Vec::new();
    for _ in 0..rows.len() {
        h.key_press(Key::M);
        h.run_steps(1);
        seen.extend(h.state().review.sel);
    }
    assert!(seen.iter().any(|s| matches!(s, Sel::Preflop(i) if line[*i].seat() == hero)), "{seen:?}");
    // And a click on a row selects it.
    let first = line.iter().find(|d| d.seat() == hero).unwrap();
    click(&mut h, &format!("You  {}", first.label()));
    assert_eq!(h.state().review.sel, Some(Sel::Preflop(first.index)));
}

/// V switches between the solves with GTO and with the villain's actual
/// ranges, in a full review and in an old save's.
#[test]
fn v_switches_the_solve() {
    let mut c = cfg(5, 2);
    c.solver.villain_range = VillainRange::Both;
    let mut a = app(c);
    play_until(&mut a, true, |h| h.review().is_some_and(|r| r.status().decisions.len() >= 4));
    let hand = a.current().unwrap();
    let mut saved = hand.to_saved();
    saved.details = None;
    saved.streets.clear();
    let old = LiveHand::from_saved(saved, hand.menu().clone(), std::sync::Arc::clone(hand.charts()), None);
    a.start_hand();
    a.session.history.push(old);
    let last = a.session.history.len() - 1;
    let mut h = harness(a);
    for (i, is_old) in [(last - 1, false), (last, true)] {
        h.state_mut().open_review(Some(i));
        h.state_mut().review.variant = None; // (kept from hand to hand)
        h.run_steps(3);
        assert_eq!(has(&h, "saved by an older version"), is_old);
        for want in [Variant::Actual, Variant::Gto, Variant::Actual] {
            h.key_press(Key::V);
            h.run_steps(2);
            assert_eq!(h.state().review.variant, Some(want), "old save: {is_old}");
        }
    }
}

/// A pot with four or more players to the end isn't analyzed: the table and
/// the review say so, next to the preflop grades.
#[test]
fn a_pot_that_isnt_analyzed_says_why() {
    let mut a = app(cfg(2, 6));
    play_until(&mut a, true, |h| {
        h.hero_saw_flop()
            && graded_preflop(h) > 0
            && h.review().is_some_and(|r| r.with_status(|s| s.decisions.is_empty() && !s.notes.is_empty()))
    });
    let hand = a.current().unwrap();
    assert!(hand.streets().unwrap().is_empty());
    assert!(hand.state.history.iter().any(|r| r.player == hand.hero && r.street != Street::Preflop));
    let mut h = harness(a);
    assert!(has(&h, "Ready: no graded postflop decisions"));
    h.key_press(Key::R);
    h.run_steps(3);
    assert_eq!(h.state().screen, Screen::Review);
    assert!(matches!(h.state().review.sel, Some(Sel::Preflop(_))));
    assert!(has(&h, "pots with 4+ players aren't analyzed"));
    // The preflop grades say nothing about the rest.
    let hand = h.state().review_hand().unwrap();
    let (graded, made) = (graded_preflop(hand), decisions_made(hand));
    assert!(graded < made && has(&h, &format!("{graded} of {made} graded: ")));
}

/// However a decision gets selected, its row on the left is on screen.
#[test]
fn the_selected_row_stays_in_view() {
    let mut a = app(cfg(5, 6));
    play_until(&mut a, true, |h| {
        let nodes: usize = h.streets().unwrap().iter().map(|s| s.nodes.len()).sum();
        nodes >= 9 && preflop_line(h).len() >= 6
    });
    a.open_review(None);
    let mut h = harness(a);
    h.set_size(egui::vec2(1000.0, 640.0));
    h.run_steps(3);
    let hand = h.state().review_hand().unwrap();
    let streets = hand.streets().unwrap();
    let last = Sel::Street(streets.len() - 1, streets.last().unwrap().nodes.len() - 1);
    let result = |h: &Harness<'static, App>| h.query_all_by_label("Result").next().unwrap().rect().top();
    let before = result(&h);
    assert!(before > 640.0, "the line ends at {before}: it has to scroll");
    for _ in 0..40 {
        h.key_press(Key::ArrowDown);
        h.run_steps(1);
    }
    h.run_steps(30);
    assert_eq!(h.state().review.sel, Some(last));
    // The last row ends right above the result.
    assert!(result(&h) <= 660.0, "the last row is off screen: {}", result(&h));
    for _ in 0..40 {
        h.key_press(Key::ArrowUp);
        h.run_steps(1);
    }
    h.run_steps(30);
    // Back at the top: the first preflop decision is on screen again (and
    // the end isn't).
    let line = preflop_line(h.state().review_hand().unwrap());
    let Some(Sel::Preflop(first)) = h.state().review.sel else { panic!("a preflop decision") };
    let row = h.query_all_by_label_contains(line[first].label()).map(|n| n.rect());
    let row = row.filter(|r| r.left() < 100.0).map(|r| r.top()).fold(f32::MAX, f32::min);
    let panel = h.query_all_by_label("Next mistake  [M]").next().unwrap().rect().bottom();
    assert!(row >= panel, "the first row is at {row}, under the strip that ends at {panel}");
    assert!(result(&h) > 640.0);
}
