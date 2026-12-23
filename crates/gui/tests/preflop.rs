//! Drives the preflop review headlessly (egui_kittest): grades on the table,
//! in the review, the history, the score and the top bar, "explore in
//! study" from a preflop decision, and the setup screen's position picker.
//! No solver runs here: preflop reviews don't need one.

use egui::Key;
use egui_kittest::kittest::Queryable;
use egui_kittest::Harness;
use holdem::{Action, Street};
use poker_trainer::review::{coach_items, next_mistake, reviewable, Sel};
use poker_trainer::study::Phase;
use poker_trainer::{history, App, Screen};
use trainer::preflop_line::preflop_line;
use trainer::{HeroPosition, LiveHand, Session, TrainerConfig, Verdict};

fn app(seed: u64, players: usize) -> App {
    let mut cfg = TrainerConfig { seed: Some(seed), players, ai_delay_ms: 0, ..Default::default() };
    cfg.solver.enabled = false;
    App::new(Session::new(cfg).unwrap(), "/nonexistent/x.toml".into())
}

fn harness_at(app: App, w: f32, h: f32) -> Harness<'static, App> {
    let mut h = Harness::builder().with_size([w, h]).build_state(|ctx, app: &mut App| app.ui(ctx), app);
    h.run_steps(2);
    h
}

fn harness(app: App) -> Harness<'static, App> {
    harness_at(app, 1440.0, 900.0)
}

fn has(h: &Harness<'static, App>, text: &str) -> bool {
    h.query_all_by_label_contains(text).next().is_some()
}

fn click(h: &mut Harness<'static, App>, text: &str) {
    h.query_all_by_label_contains(text).next().unwrap_or_else(|| panic!("no {text:?}")).click();
    h.run_steps(2);
}

/// Plays `n` hands without the UI. Preflop the hero's random number picks
/// any menu action (on and off chart); after the flop it checks or calls.
fn play(app: &mut App, n: usize) {
    for _ in 0..n {
        app.play();
        while !app.hand_finished() {
            let hand = app.hand.as_ref().unwrap();
            if hand.hero_to_act() {
                let acts = hand.hero_actions();
                let roll = hand.current_roll().unwrap() as usize;
                let a = if hand.state.street == Street::Preflop {
                    acts[roll % acts.len()]
                } else {
                    acts.iter()
                        .copied()
                        .find(|a| matches!(a, Action::Check | Action::Call))
                        .unwrap_or(acts[0])
                };
                app.hero_act(a);
            } else {
                app.tick();
            }
        }
        app.tick();
    }
}

fn ended_preflop(h: &LiveHand) -> bool {
    h.state.board.is_empty()
}

fn mistake(v: Option<Verdict>) -> bool {
    v.is_some_and(|v| v >= Verdict::Inaccuracy)
}

/// After a hand that ended preflop, the table shows its grades and R opens
/// the review: the decision, its grade, the chart and the line.
#[test]
fn a_hand_that_ended_preflop_is_reviewed() {
    let mut a = app(5, 6);
    loop {
        play(&mut a, 1);
        let hand = a.current().unwrap();
        if ended_preflop(hand) && hand.preflop_grades().first().is_some_and(|g| mistake(g.verdict)) {
            break;
        }
    }
    let mut h = harness(a);
    let (grade, label, line) = {
        let hand = h.state().current().unwrap();
        let g = hand.preflop_grades()[0].clone();
        (g.clone(), trainer::preflop_line::grade_label(hand, &g), preflop_line(hand))
    };
    let verdict = grade.verdict.unwrap();
    // The table: a pill per grade, and the review can be opened.
    assert!(has(&h, "Review  [R]"));
    assert!(h.query_all_by_label(verdict.symbol()).next().is_some(), "the grade's pill");
    assert!(has(&h, &label));
    h.key_press(Key::R);
    h.run_steps(3);
    assert_eq!(h.state().screen, Screen::Review);
    let d = &line[grade.decision];
    assert_eq!(h.state().review.sel, Some(Sel::Preflop(grade.decision)));
    assert!(has(&h, "Your decision"));
    assert!(has(&h, &d.grade_text()), "{}", d.grade_text());
    assert!(has(&h, &format!("{} {}", verdict.symbol(), verdict.label())));
    assert!(has(&h, "Chart, your hand ("));
    assert!(has(&h, "Whole range:") && has(&h, "of hands) · a cell's colored height"));
    assert!(has(&h, &d.before("you")), "{}", d.before("you"));
    assert!(has(&h, &format!("Spot [{}]", d.key)));
    // No EVs and no solver to wait for.
    assert!(!has(&h, "given up") && !has(&h, "Solving") && !has(&h, "The solver is working"));
    assert!(has(&h, "off the chart") && has(&h, "Next mistake"));
    // Esc goes back to the table.
    h.key_press(Key::Escape);
    h.run_steps(2);
    assert_eq!(h.state().screen, Screen::Table);
}

/// Over many random hands: every hand the hero decided something in opens,
/// at a decision of the hero's; ⬇/⬆ walk every listed decision and back;
/// M cycles through the mistakes; and each decision's panel and grid are
/// that decision's.
#[test]
fn every_preflop_decision_can_be_stepped_to() {
    let mut a = app(17, 6);
    play(&mut a, 40);
    let mut h = harness(a);
    let hands = h.state().session.history.len();
    let (mut opened, mut villains, mut mistakes) = (0, 0, 0);
    for i in 0..hands {
        let hand = &h.state().session.history[i];
        let line = preflop_line(hand);
        let hero = hand.hero;
        let decided = line.iter().any(|d| d.seat() == hero);
        assert_eq!(reviewable(hand), decided);
        let listed: Vec<Sel> = line
            .iter()
            .enumerate()
            .filter(|(_, d)| d.seat() == hero || d.node.actions[d.taken.unwrap()] != Action::Fold)
            .map(|(k, _)| Sel::Preflop(k))
            .collect();
        let items = coach_items(hero, &line, &[], &[]);
        h.state_mut().open_review(Some(i));
        h.run_steps(2);
        assert_eq!(h.state().screen == Screen::Review, decided);
        if !decided {
            assert!(h.state().toast.as_ref().is_some_and(|t| t.0.contains("no decisions")));
            continue;
        }
        opened += 1;
        let first = Sel::Preflop(line.iter().position(|d| d.seat() == hero).unwrap());
        assert_eq!(h.state().review.sel, Some(first), "opens at the first own decision");
        for _ in 0..listed.len() {
            h.key_press(Key::ArrowUp);
            h.run_steps(1);
        }
        for (k, &sel) in listed.iter().enumerate() {
            if k > 0 {
                h.key_press(Key::ArrowDown);
                h.run_steps(1);
            }
            h.run_steps(1);
            assert_eq!(h.state().review.sel, Some(sel));
            let Sel::Preflop(at) = sel else { unreachable!() };
            let d = &line[at];
            assert!(has(&h, &format!("Spot [{}]", d.key)), "{}", d.key);
            assert_eq!(has(&h, "Their actual hand:"), d.seat() != hero);
            villains += (d.seat() != hero) as usize;
        }
        let bad = items.iter().filter(|i| i.verdict >= Verdict::Inaccuracy).count();
        for _ in 0..bad {
            let expect = next_mistake(&items, h.state().review.sel);
            h.key_press(Key::M);
            h.run_steps(1);
            assert_eq!(h.state().review.sel, expect);
            mistakes += 1;
        }
        h.state_mut().screen = Screen::History;
    }
    assert!(opened >= 30 && villains >= 20 && mistakes >= 10, "{opened} {villains} {mistakes}");
}

/// "Explore in Study" from any preflop decision opens the charts at that
/// very decision: same player, actions, range and mixes, at every table
/// size, whatever the session's table is by then.
#[test]
fn explore_opens_the_charts_at_the_decision() {
    for players in [2, 6, 9] {
        let mut a = app(29, players);
        play(&mut a, 40);
        // The session moves on to another table.
        a.session.set_players(if players == 6 { 2 } else { 6 }).unwrap();
        let mut h = harness(a);
        let mut deep = 0;
        for i in 0..h.state().session.history.len() {
            let hand = &h.state().session.history[i];
            let line = preflop_line(hand);
            // The hero's last decision: the longest line.
            let Some(at) = line.iter().rposition(|d| d.seat() == hand.hero) else { continue };
            h.state_mut().open_review(Some(i));
            h.state_mut().review.sel = Some(Sel::Preflop(at));
            h.run_steps(2);
            click(&mut h, "Explore in Study ↗");
            assert_eq!(h.state().screen, Screen::Study);
            let st = h.state().study.as_ref().unwrap();
            let Phase::Preflop(nav) = &st.phase else { panic!("the preflop browser") };
            let (node, d) = (nav.node().unwrap(), &line[at]);
            assert_eq!(nav.line().len(), at);
            assert_eq!(
                (&node.position, &node.labels, &node.grid),
                (&d.node.position, &d.node.labels, &d.node.grid)
            );
            assert_eq!(st.cursor, d.class, "the hand is selected");
            deep = deep.max(at);
        }
        assert!(deep >= 2, "{players} players: lines of up to {deep} actions");
    }
}

/// The history shows preflop grades and its "With mistakes" filter counts
/// them; the score screen and the top bar count them apart from the
/// solver's.
#[test]
fn preflop_grades_are_counted_everywhere() {
    let mut a = app(41, 6);
    play(&mut a, 25);
    a.start_hand();
    let mut h = harness(a);
    let st = h.state().session.stats();
    assert!(st.preflop_decisions > 10 && st.decisions == 0);
    let good = format!("Preflop {:.0}% good", 100.0 * st.preflop_accuracy());
    assert!(has(&h, &good), "{good}");
    assert!(!has(&h, "Graded"), "no solver grades");
    // The score.
    h.state_mut().goto(Screen::Score);
    h.run_steps(2);
    for v in [Verdict::Best, Verdict::Blunder] {
        let n = st.preflop_verdicts.get(&v).copied().unwrap_or(0);
        assert!(n > 0 && has(&h, &format!("{} {} {n}", v.symbol(), v.label())), "{v:?} {n}");
    }
    assert!(has(&h, "Your preflop grades") && has(&h, "Your postflop grades"));
    // The history.
    let hist = &h.state().session.history;
    let bad: Vec<usize> = (0..hist.len())
        .rev()
        .filter(|&i| hist[i].preflop_grades().iter().any(|g| mistake(g.verdict)))
        .collect();
    let f = history::HistoryFilter { mistakes_only: true, position: None };
    assert_eq!(history::listed(hist, &f), bad);
    assert!(!bad.is_empty() && bad.len() < hist.len());
    for hand in hist {
        let g = history::hand_grades(hand);
        assert_eq!(g.len(), hand.preflop_grades().iter().filter(|g| g.verdict.is_some()).count());
        assert!(g.iter().all(|g| g.street == Street::Preflop && g.chart.is_some() && !g.label.is_empty()));
    }
    h.state_mut().goto(Screen::History);
    h.run_steps(2);
    click(&mut h, "With mistakes");
    assert!(has(&h, &format!("{} of {} hands", bad.len(), h.state().session.history.len())));
    let id = h.state().session.history[bad[0]].id;
    click(&mut h, &format!("#{id}"));
    h.run_steps(2);
    assert_eq!(h.state().screen, Screen::Review, "a hand without a solver review opens");
    assert_eq!(h.state().review_hand().map(|x| x.id), Some(id));
}

fn rect_of(h: &Harness<'static, App>, text: &str) -> egui::Rect {
    h.query_all_by_label_contains(text).next().unwrap_or_else(|| panic!("no {text:?}")).rect()
}

/// On a laptop screen the preflop grid is as tall as the solver's and
/// everything under it shows; at the smallest window the top bar's numbers
/// stay clear of its tabs.
#[test]
fn the_layout_fits() {
    let mut a = app(3, 6);
    play(&mut a, 60);
    let charted = |x: &LiveHand| preflop_line(x).iter().all(|d| d.charted);
    let i = a
        .session
        .history
        .iter()
        .position(|x| x.preflop_grades().len() >= 2 && charted(x))
        .expect("a longer line the charts cover");
    a.open_review(Some(i));
    let mut h = harness_at(a, 1280.0, 690.0);
    h.run_steps(3);
    let hero = h.state().review_hand().unwrap().hero;
    let line = preflop_line(h.state().review_hand().unwrap());
    let mut grids = Vec::new();
    for (k, d) in line.iter().enumerate() {
        if d.seat() != hero && d.node.actions[d.taken.unwrap()] == Action::Fold {
            continue;
        }
        h.state_mut().review.sel = Some(Sel::Preflop(k));
        h.run_steps(3);
        let title = rect_of(&h, "from the charts");
        let below = rect_of(&h, "a cell's colored height");
        let hint = rect_of(&h, "Outlined: the actual hand");
        assert!(below.top() - title.bottom() >= 400.0, "grid area {}", below.top() - title.bottom());
        assert!(hint.bottom() <= 690.0, "the hint ends at {}", hint.bottom());
        assert!(!rect_of(&h, "· pot ").intersects(rect_of(&h, "Explore in Study")));
        grids.push(rect_of(&h, "Selected hand").left());
    }
    assert!(grids.len() >= 2 && grids.windows(2).all(|w| w[0] == w[1]), "the panel moved: {grids:?}");
    h.set_size(egui::vec2(1000.0, 640.0));
    h.run_steps(3);
    let tab = rect_of(&h, "Sessions");
    let stats = rect_of(&h, "Hands ");
    assert!(tab.right() < stats.left(), "tabs {tab:?} under the numbers {stats:?}");
}

/// Picks `option` in the dropdown showing `current`.
fn pick(h: &mut Harness<'static, App>, current: &str, option: &str) {
    h.query_all_by_value(current).next().unwrap_or_else(|| panic!("no dropdown at {current:?}")).click();
    h.run_steps(2);
    click(h, option);
}

/// The setup screen's position picker: chosen positions with a box each;
/// the last one can't be unticked; positions another table doesn't have are
/// dropped, with a word about it; hands are dealt there.
#[test]
fn positions_are_picked_on_the_setup_screen() {
    let mut h = harness(app(8, 6));
    let position = |h: &Harness<'static, App>| h.state().session.config.hero_position.clone();
    let seats = |s: &[&str]| HeroPosition::seats(s).unwrap();
    assert!(!has(&h, "HJ"), "no boxes while rotating");
    pick(&mut h, "Rotate", "Chosen positions");
    assert_eq!(position(&h), seats(&["BTN"]));
    // The boxes: exact labels (positions also show in texts).
    let tick = |h: &mut Harness<'static, App>, name: &str| {
        h.query_all_by_label(name).next().unwrap_or_else(|| panic!("no box {name}")).click();
        h.run_steps(2);
    };
    tick(&mut h, "HJ");
    assert_eq!(position(&h), seats(&["HJ", "BTN"]), "in preflop order");
    tick(&mut h, "BTN");
    assert_eq!(position(&h), seats(&["HJ"]));
    tick(&mut h, "HJ");
    assert_eq!(position(&h), seats(&["HJ"]), "one position stays");
    assert!(h.state().toast.as_ref().is_some_and(|t| t.0.contains("stays ticked")));
    tick(&mut h, "SB");
    // Hands are dealt in those positions.
    play(h.state_mut(), 6);
    for x in &h.state().session.history {
        assert!(["HJ", "SB"].contains(&x.state.position_name(x.hero)));
    }
    h.state_mut().goto(Screen::Setup);
    h.run_steps(2);
    // Heads-up has an SB but no HJ.
    pick(&mut h, "6-max", "Heads-up");
    assert_eq!(h.state().session.config.players, 2);
    assert_eq!(position(&h), seats(&["SB"]));
    assert!(h.state().toast.as_ref().is_some_and(|t| t.0.contains("were unticked")));
}
