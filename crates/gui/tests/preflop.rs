//! Drives the preflop review headlessly (egui_kittest): grades on the table,
//! in the review, the history, the score and the top bar, "explore in
//! study" from a preflop decision, and the setup screen's position picker.
//! No solver runs here: preflop reviews don't need one.

use egui::Key;
use egui_kittest::kittest::Queryable;
use egui_kittest::Harness;
use holdem::{Action, Street};
use poker_trainer::review::{coach_items, next_mistake, reviewable, Sel};
use poker_trainer::setup::SetupItem;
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
    let found = (0..200).any(|_| {
        play(&mut a, 1);
        let hand = a.current().unwrap();
        ended_preflop(hand) && hand.preflop_grades().first().is_some_and(|g| mistake(g.verdict))
    });
    assert!(found, "no graded preflop mistake in 200 hands");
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
/// that decision's, with the chart's numbers for the hand held.
#[test]
fn every_preflop_decision_can_be_stepped_to() {
    let mut a = app(17, 6);
    play(&mut a, 40);
    let mut h = harness(a);
    let hands = h.state().session.history.len();
    let (mut opened, mut villains, mut mistakes) = (0, 0, 0);
    let (mut deviations, mut in_line, mut off_range) = (0, 0, 0);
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
            // Each action's frequency is in its row, in both tables (the
            // decision's, and the selected hand's if it's in the range).
            let centers = |text: &str| -> Vec<egui::Pos2> {
                h.query_all_by_label(text).map(|n| n.rect().center()).filter(|c| c.x > 700.0).collect()
            };
            for (f, label) in d.mix.iter().zip(&d.node.labels) {
                let numbers = centers(&format!("{:5.1}%", 100.0 * f));
                let rows = centers(label);
                let row = |y: f32| numbers.iter().any(|n| (n.y - y).abs() < 4.0);
                let hits = rows.iter().filter(|r| row(r.y)).count();
                let tables = 1 + d.node.grid[d.class].is_some() as usize;
                assert!(hits >= tables, "{label} at {f}: {hits} rows of {tables} in {:?}", d.mix);
            }
            let roll = h.state().review_hand().unwrap().roll(d.history_index);
            let pick = format!("the chart's mix plays {}", d.node.labels[d.rng_pick(roll)]);
            assert_eq!(has(&h, &pick), d.verdict().is_some(), "RNG {roll:02}: {pick}");
            if d.seat() == hero {
                continue;
            }
            // An opponent's hand: rare for the chart, in line, or not in
            // the range at all.
            villains += 1;
            let f = d.mix[d.taken.unwrap()];
            let rare = d.charted && f < 0.1;
            assert_eq!(has(&h, "Deviation: the chart plays"), rare, "{f} {}", d.key);
            assert_eq!(has(&h, "In line with the chart"), d.charted && f >= 0.5, "{f} {}", d.key);
            let off = d.node.grid[d.class].is_none();
            assert_eq!(has(&h, "Their hand never gets here"), off);
            deviations += rare as usize;
            in_line += (d.charted && f >= 0.5) as usize;
            off_range += off as usize;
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
    assert!(deviations >= 2 && in_line >= 10 && off_range >= 1, "{deviations} {in_line} {off_range}");
}

/// "Explore in Study" from any preflop decision opens the charts at that
/// very decision: same player, actions, range and mixes, at every table
/// size, whatever the session's table and stacks are by then.
#[test]
fn explore_opens_the_charts_at_the_decision() {
    for players in [2, 6, 9] {
        let mut a = app(29, players);
        play(&mut a, 40);
        // The session moves on to another table.
        a.session.set_players(if players == 6 { 2 } else { 6 }).unwrap();
        a.session.config.stack_bb = 40.0;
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
                (&node.position, &node.actions, &node.labels, &node.grid),
                (&d.node.position, &d.node.actions, &d.node.labels, &d.node.grid)
            );
            assert_eq!(st.cursor, d.class, "the hand is selected");
            deep = deep.max(at);
        }
        assert!(deep >= 2, "{players} players: lines of up to {deep} actions");
    }
}

/// The built-in charts are for 100bb stacks: at other depths the review says
/// that they (and the grade) are a rough guide.
#[test]
fn other_stacks_make_the_charts_a_rough_guide() {
    for stack in [40.0, 100.0] {
        let mut a = app(5, 6);
        a.session.config.stack_bb = stack;
        let found = (0..200).any(|_| {
            play(&mut a, 1);
            a.current().unwrap().preflop_grades().first().is_some_and(|g| g.verdict.is_some())
        });
        assert!(found, "no graded decision in 200 hands");
        a.open_review(None);
        let h = harness(a);
        assert!(has(&h, "Your decision") && has(&h, "Spot ["));
        let note = "for 100bb stacks and this hand was played at 40bb";
        assert_eq!((has(&h, note), has(&h, "100bb stacks")), (stack == 40.0, stack == 40.0));
    }
}

/// The setup screen says so too, unless the player's own charts are used;
/// and with the solver off, the table doesn't promise postflop grades.
#[test]
fn texts_fit_the_settings() {
    let mut a = app(5, 6);
    let mut stack = |bb: f64, own: Option<&str>| {
        a.session.config.stack_bb = bb;
        a.session.config.charts_6max = own.map(String::from);
        poker_trainer::setup::value(&a, SetupItem::Stack).1
    };
    assert_eq!(stack(100.0, None), "Starting stacks.");
    assert!(stack(40.0, None).contains("your preflop grades) are a rough guide"));
    let own = stack(40.0, Some("charts_6max_40bb.txt"));
    assert!(own.contains("Your own preflop charts") && !own.contains("rough"), "{own}");
    let mut a = app(5, 6);
    a.play();
    for on in [false, true] {
        a.session.config.solver.enabled = on;
        let mut h = harness(a);
        assert_eq!(has(&h, "The solver is off, so nothing after the flop is graded"), !on);
        assert_eq!(has(&h, "the solver starts when the flop is dealt"), on);
        a = std::mem::replace(h.state_mut(), app(1, 2));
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
    assert!(!has(&h, &format!("{good} ·")), "nothing follows it");
    // The score.
    h.state_mut().goto(Screen::Score);
    h.run_steps(2);
    for v in [Verdict::Best, Verdict::Blunder] {
        let n = st.preflop_verdicts.get(&v).copied().unwrap_or(0);
        assert!(n > 0 && has(&h, &format!("{} {} {n}", v.symbol(), v.label())), "{v:?} {n}");
    }
    assert!(has(&h, "Your preflop grades") && has(&h, "Your postflop grades"));
    let total =
        format!("{} decisions · {:.0}% Best or Good.", st.preflop_decisions, 100.0 * st.preflop_accuracy());
    assert!(has(&h, &total), "{total}");
    // (Built-in charts and other stacks: said once it matters.)
    // The hands count, not the setting.
    let note = "The built-in charts are for 100bb stacks: some of these hands";
    for (stack, hands, said) in [(100.0, 0, false), (40.0, 0, false), (40.0, 6, true), (100.0, 0, true)] {
        h.state_mut().session.config.stack_bb = stack;
        if hands > 0 {
            // (The hand in play was dealt at 100bb.)
            while !h.state().hand_finished() {
                h.state_mut().tick();
                if h.state().hand.as_ref().is_some_and(|x| x.hero_to_act()) {
                    let first = h.state().hand.as_ref().unwrap().hero_actions()[0];
                    h.state_mut().hero_act(first);
                }
            }
            play(h.state_mut(), hands);
            h.state_mut().goto(Screen::Score);
        }
        h.run_steps(2);
        assert_eq!(has(&h, note), said, "stacks set to {stack}bb, {hands} more hands");
    }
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

/// The history's grades stay clear of "Copy export" at the smallest window:
/// what doesn't fit is counted.
#[test]
fn many_grades_fit_a_history_row() {
    let mut a = app(3, 6);
    let graded = |h: &LiveHand| h.preflop_grades().first().is_some_and(|g| g.verdict.is_some());
    let found = (0..200).any(|_| {
        play(&mut a, 1);
        graded(a.current().unwrap())
    });
    assert!(found, "no graded decision in 200 hands");
    a.start_hand();
    a.session.history.drain(..a.session.history.len() - 1);
    // A hand with a long preflop line: its own grade, many times.
    let hand = a.session.history.pop().unwrap();
    let charts = std::sync::Arc::clone(hand.charts());
    for n in [1, 5, 6, 7, 12] {
        let mut saved = hand.to_saved();
        let g = saved.preflop_grades.as_ref().and_then(|g| g.first()).expect("a graded decision").clone();
        saved.preflop_grades = Some(vec![g; n]);
        a.session.history.push(LiveHand::from_saved(saved, hand.menu().clone(), charts.clone(), None));
    }
    a.screen = Screen::History;
    let mut h = harness_at(a, 1000.0, 640.0);
    h.run_steps(3);
    let symbol = h.state().session.history[0].preflop_grades()[0].verdict.unwrap().symbol();
    let button = rect_of(&h, "Copy export").left();
    let pills: Vec<egui::Rect> = h.query_all_by_label(symbol).map(|n| n.rect()).collect();
    assert!(pills.len() >= 1 + 5 + 3, "{} pills", pills.len());
    assert!(pills.iter().all(|r| r.right() < button), "{pills:?} under the button at {button}");
    // The rest of the 12, counted.
    let row = pills.iter().map(|r| r.top()).fold(f32::MAX, f32::min);
    let shown = pills.iter().filter(|r| (r.top() - row).abs() < 2.0).count();
    assert!(shown < 12 && has(&h, &format!("+{}", 12 - shown)), "{shown} of 12");
    // With room, all of them.
    h.set_size(egui::vec2(1440.0, 900.0));
    h.run_steps(3);
    assert_eq!(h.query_all_by_label(symbol).count(), 1 + 5 + 6 + 7 + 12);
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
    // The button is the small blind there, and called that.
    h.state_mut().session.config.hero_position = seats(&["BTN"]);
    h.event(egui::Event::PointerGone); // hovering another setting would explain that one
    h.run_steps(2);
    h.state_mut().setup_focus = SetupItem::Position;
    h.run_steps(2);
    assert!(has(&h, "Only SB") && has(&h, "You always play the SB") && !has(&h, "BTN"));
}
