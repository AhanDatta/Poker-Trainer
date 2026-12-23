//! Drives the GUI headlessly (egui_kittest): setup, playing hands, the
//! review (grid, combos, villain decisions, export), history, sessions,
//! settings and study mode.

use egui::Key;
use egui_kittest::kittest::Queryable;
use egui_kittest::Harness;
use holdem::{Action, Street};
use poker_trainer::review::Sel;
use poker_trainer::strategy::GridView;
use poker_trainer::{App, Screen};
use std::time::Duration;
use trainer::{Session, TrainerConfig};

fn quick_cfg(seed: u64) -> TrainerConfig {
    let mut cfg = TrainerConfig {
        seed: Some(seed),
        ai_delay_ms: 0,
        opponent: "Calling Station".into(),
        ..Default::default()
    };
    cfg.solver.flop_mode = trainer::FlopMode::Fast;
    cfg.solver.flop_turn_samples = 3;
    cfg.solver.flop_river_samples = 2;
    cfg.solver.max_iterations = 30;
    cfg.solver.target_exploitability_pct = 5.0;
    cfg
}

fn harness(app: App) -> Harness<'static, App> {
    Harness::builder().with_size([1440.0, 900.0]).build_state(|ctx, app: &mut App| app.ui(ctx), app)
}

fn frame(h: &mut Harness<'static, App>) {
    h.step();
}

/// Whether some widget's label contains `text`.
fn has(h: &Harness<'static, App>, text: &str) -> bool {
    h.query_all_by_label_contains(text).next().is_some()
}

/// Steps frames until `text` shows (solves run in the background).
fn wait_for(h: &mut Harness<'static, App>, text: &str) {
    for _ in 0..6000 {
        h.step();
        if has(h, text) && h.state().study.as_ref().is_none_or(|s| !s.busy()) {
            h.step();
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("{text:?} never showed");
}

/// Clicks the first widget whose label contains `text`.
fn click(h: &Harness<'static, App>, text: &str) {
    h.query_all_by_label_contains(text).next().unwrap_or_else(|| panic!("no {text:?}")).click();
}

/// Plays hands through the UI until `n` hands have a finished review with
/// graded decisions and at least one opponent decision on the line.
fn play_reviewed(h: &mut Harness<'static, App>, n: usize) {
    let mut done = 0;
    for _ in 0..40_000 {
        frame(h);
        let app = h.state_mut();
        let Some(hand) = app.current() else { continue };
        if hand.hero_to_act() {
            let roll = hand.current_roll().unwrap();
            let acts = hand.hero_actions();
            let bet = hand.state.street != Street::Preflop && roll < 35;
            let a = acts
                .iter()
                .copied()
                .find(|a| bet && matches!(a, Action::Raise(_)))
                .or_else(|| acts.iter().copied().find(|a| matches!(a, Action::Check | Action::Call)))
                .unwrap_or(acts[0]);
            app.hero_act(a);
        } else if hand.is_finished() {
            if let Some(r) = hand.review() {
                while !r.is_finished() {
                    std::thread::sleep(Duration::from_millis(20));
                }
                let good = r.with_status(|s| {
                    !s.decisions.is_empty()
                        && s.streets.iter().any(|st| st.nodes.iter().any(|n| n.seat != hand.hero))
                });
                if good {
                    done += 1;
                    if done >= n {
                        frame(h);
                        return;
                    }
                }
            }
            h.state_mut().start_hand();
        }
    }
    panic!("not enough reviewed hands");
}

#[test]
fn setup_play_review_export() {
    let app = App::new(Session::new(quick_cfg(3)).unwrap(), "/nonexistent/x.toml".into());
    let mut h = harness(app);
    h.run_steps(2);
    assert!(has(&h, "Opponent"), "Opponent");
    assert!(has(&h, "Play hands"), "Play hands");
    // Start playing with the big button.
    click(&h, "▶  Play");
    h.run_steps(2);
    assert_eq!(h.state().screen, Screen::Table);
    // Action buttons show when the hero is to act.
    for _ in 0..2000 {
        frame(&mut h);
        if h.state().current().is_some_and(|x| x.hero_to_act()) {
            break;
        }
    }
    frame(&mut h);
    assert!(has(&h, "[C]") || has(&h, "[F]"));
    // Clicking an action button acts.
    let before = h.state().current().unwrap().state.history.len();
    let label = "[C]";
    click(&h, label);
    h.run_steps(2);
    assert!(h.state().current().is_none_or(|x| x.state.history.len() > before || x.is_finished()));

    play_reviewed(&mut h, 1);
    h.key_press(Key::R);
    h.run_steps(3);
    assert_eq!(h.state().screen, Screen::Review);
    assert!(has(&h, "Your decision"), "Your decision");
    assert!(has(&h, "Solver, your exact combo:"), "Solver, your exact combo:");
    assert!(has(&h, "Selected hand"), "Selected hand");
    assert!(has(&h, "Strategy"), "Strategy");
    assert!(has(&h, "Explore in Study ↗"), "Explore in Study ↗");

    // The coach strip: every graded hero decision of the solve once, worst
    // first; M jumps to the worst mistake.
    assert!(has(&h, "Your decisions"), "Your decisions");
    let (items, hero_graded) = {
        let app = h.state();
        let hand = app.review_hand().unwrap();
        let streets = hand.streets().unwrap();
        let v = streets.iter().map(|s| s.variant).min_by_key(|v| *v as u8).unwrap();
        let f: Vec<_> = streets.iter().filter(|s| s.variant == v).collect();
        let status = hand.review().unwrap().status();
        let graded = status.decisions.iter().filter(|d| d.variant == v).count()
            + hand.preflop_grades().iter().filter(|g| g.verdict.is_some()).count();
        let line = trainer::preflop_line::preflop_line(hand);
        (poker_trainer::review::coach_items(hand.hero, &line, &f, &status.decisions), graded)
    };
    assert_eq!(items.len(), hero_graded, "one entry per graded decision");
    assert!(items.iter().any(|i| i.chart.is_some()), "the preflop decisions too");
    assert!(items.windows(2).all(|w| w[0].verdict >= w[1].verdict), "worst first");
    let before = h.state().review.sel;
    let expect = poker_trainer::review::next_mistake(&items, before);
    h.key_press(Key::M);
    h.run_steps(2);
    match expect {
        Some(sel) => assert_eq!(h.state().review.sel, Some(sel), "M shows the next mistake"),
        None => {
            assert_eq!(h.state().review.sel, before);
            assert!(!has(&h, "Next mistake"), "no button without mistakes");
        }
    }
    let last = items.last().unwrap().sel;
    let label = format!("{} {}", items.last().unwrap().street.name(), items.last().unwrap().label);
    h.query_all_by_label_contains(&label).last().expect("a coach entry").click();
    h.run_steps(2);
    let sel = h.state().review.sel.unwrap();
    assert!(
        items.iter().any(|i| i.sel == sel && i.label == items.last().unwrap().label),
        "{sel:?} vs {last:?}"
    );

    // The whole-range bar and the grid come from the same numbers: the
    // reach-weighted average of the class mixes is the range mix.
    {
        let app = h.state();
        let hand = app.review_hand().unwrap();
        let streets = hand.streets().unwrap();
        for s in &streets {
            for node in &s.nodes {
                let classes = node.hands.class_strategies(&s.board);
                let total: f32 = classes.iter().flatten().map(|c| c.combos).sum();
                for (a, &f) in node.range_strategy().iter().enumerate() {
                    let avg: f32 =
                        classes.iter().flatten().map(|c| c.combos * c.freq[a]).sum::<f32>() / total;
                    assert!((avg as f64 - f).abs() < 1e-3, "action {a}: grid {avg} vs range {f}");
                }
            }
        }
    }

    // Step to an opponent's decision with the keyboard.
    let hero = h.state().review_hand().unwrap().hero;
    let mut seen_villain = false;
    for _ in 0..30 {
        h.key_press(Key::ArrowDown);
        h.run_steps(2);
        let app = h.state();
        let hand = app.review_hand().unwrap();
        let streets = hand.streets().unwrap();
        let v = streets[0].variant;
        let f: Vec<_> = streets.iter().filter(|s| s.variant == v).collect();
        let Some(Sel::Street(si, ni)) = app.review.sel else { continue };
        if f[si].nodes[ni].seat != hero {
            seen_villain = true;
            break;
        }
    }
    assert!(seen_villain);
    assert!(has(&h, "'s decision"), "'s decision");
    assert!(
        has(&h, "The solver's strategy for their whole range:"),
        "The solver's strategy for their whole range:"
    );

    // Select a class and a combo: the combo's full strategy shows.
    {
        let app = h.state_mut();
        app.review.class = Some(0); // AA
        app.review.view = GridView::Ev;
    }
    h.run_steps(2);
    assert!(has(&h, "EV"), "EV");
    {
        let app = h.state();
        let hand = app.review_hand().unwrap();
        let streets = hand.streets().unwrap();
        let v = streets[0].variant;
        let f: Vec<_> = streets.iter().filter(|s| s.variant == v).collect();
        let Some(Sel::Street(si, ni)) = app.review.sel else { panic!("a postflop decision") };
        let node = &f[si].nodes[ni];
        // Pick the class with the most combos and click its first combo.
        let classes = node.hands.class_strategies(&f[si].board);
        let g = (0..169).filter(|&g| classes[g].is_some()).max_by(|&a, &b| {
            classes[a].as_ref().unwrap().combos.total_cmp(&classes[b].as_ref().unwrap().combos)
        });
        let g = g.unwrap();
        let combo = node.hands.combo_rows(g)[0].combo;
        drop(streets);
        let app = h.state_mut();
        app.review.class = Some(g);
        app.review.combo = Some(combo);
    }
    h.run_steps(2);
    assert!(has(&h, "of this combo reaches here"), "of this combo reaches here");

    // Export: copy as Markdown from the menu.
    click(&h, "⬇ Export");
    h.run_steps(2);
    click(&h, "Copy as Markdown");
    h.run_steps(2);
    let toast = h.state().toast.as_ref().map(|t| t.0.clone()).unwrap_or_default();
    assert!(toast.contains("Copied"), "{toast}");

    // History lists the hand; Esc returns.
    h.state_mut().goto(Screen::History);
    h.run_steps(2);
    assert!(has(&h, "Finished hands"), "Finished hands");
    assert!(has(&h, "Copy export"), "Copy export");
}

#[test]
fn saved_files_and_explore_in_study() {
    let dir = std::env::temp_dir().join(format!("poker-trainer-gui-{}-export", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut app = App::new(Session::new(quick_cfg(5)).unwrap(), "/nonexistent/x.toml".into());
    app.export_dir = dir.clone();
    let mut h = harness(app);
    h.state_mut().play();
    play_reviewed(&mut h, 1);
    h.state_mut().open_review(None);
    h.run_steps(2);
    // Save both formats through the review code.
    {
        let app = h.state();
        let hand = app.review_hand().unwrap();
        let md = poker_trainer::review::write_export(hand, &app.session.config, &dir, "md").unwrap();
        let json = poker_trainer::review::write_export(hand, &app.session.config, &dir, "json").unwrap();
        let text = std::fs::read_to_string(md).unwrap();
        assert!(text.contains("## Hand history") && text.contains("## Solver review"), "{text}");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(json).unwrap()).unwrap();
        assert_eq!(v["format"], "poker-trainer-hand/1");
    }
    // Explore the first street in study mode at its second decision.
    click(&h, "Explore in Study ↗");
    h.run_steps(3);
    assert_eq!(h.state().screen, Screen::Study);
    for _ in 0..3000 {
        frame(&mut h);
        if h.state().study.as_ref().is_some_and(|s| !s.busy()) {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    h.run_steps(2);
    assert!(has(&h, "to act · pot"), "to act · pot");
    assert!(has(&h, "Selected hand"), "Selected hand");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn study_preflop_flop_and_editor() {
    let mut cfg = quick_cfg(5);
    cfg.players = 6;
    cfg.solver.max_iterations = 60;
    cfg.solver.target_exploitability_pct = 2.0;
    let app = App::new(Session::new(cfg).unwrap(), "/nonexistent/x.toml".into());
    let mut h = harness(app);
    h.run_steps(2);
    // Switch the mode card, then start.
    click(&h, "Solver study");
    h.run_steps(2);
    click(&h, "▶  Open study");
    h.run_steps(2);
    assert_eq!(h.state().screen, Screen::Study);
    assert!(has(&h, "UTG to act"), "UTG to act");
    assert!(has(&h, "Raise to 2.5bb  [1]"), "Raise to 2.5bb  [1]");
    // UTG, HJ, CO fold; BTN raises; SB folds; BB calls (keys and a click).
    for k in [Key::F, Key::F, Key::F, Key::Num1, Key::F] {
        h.key_press(k);
        h.run_steps(1);
    }
    click(&h, "Call");
    h.run_steps(2);
    assert!(has(&h, "Deal the flop"), "Deal the flop");
    // Range view of the BB.
    click(&h, "BB's range");
    h.run_steps(1);
    assert!(has(&h, "BB's range ("), "BB's range (");
    // Pick the flop from the card picker: K♠ 7♦ 2♣.
    for c in ["K♠", "7♦", "2♣"] {
        click(&h, c);
        h.run_steps(1);
    }
    wait_for(&mut h, "to act · pot");
    click(&h, "Strategy");
    h.run_steps(2);
    assert!(has(&h, "to act · pot 5.5bb"), "to act · pot 5.5bb");
    // Check, check: the turn card is needed.
    h.key_press(Key::C);
    h.run_steps(1);
    wait_for(&mut h, "to act · pot");
    h.key_press(Key::C);
    h.run_steps(1);
    wait_for(&mut h, "Deal the next card");
    // Back to the flop decision.
    click(&h, "◀ Back");
    h.run_steps(1);
    wait_for(&mut h, "to act · pot");
    assert!(has(&h, "BTN"), "BTN");
    // The spot editor starts from the current spot.
    click(&h, "Type a spot…");
    h.run_steps(2);
    assert!(has(&h, "Type a spot"), "Type a spot");
    assert!(has(&h, "BB range"), "BB range");
    click(&h, "Solve");
    h.run_steps(2);
    assert!(h.state().study.as_ref().unwrap().editor.is_none());
    // Esc goes back to setup; the study resumes.
    h.key_press(Key::Escape);
    h.run_steps(2);
    assert_eq!(h.state().screen, Screen::Setup);
}

#[test]
fn sessions_continue_new_delete() {
    let root = std::env::temp_dir().join(format!("poker-trainer-gui-{}-sessions", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut app = App::new(Session::new(quick_cfg(4)).unwrap(), "/nonexistent/x.toml".into());
    app.enable_saving(root.clone());
    let mut h = harness(app);
    h.state_mut().play();
    play_reviewed(&mut h, 1);
    h.state_mut().start_hand();
    // Finish this one quickly by folding / checking down.
    for _ in 0..5000 {
        frame(&mut h);
        let app = h.state_mut();
        let Some(hand) = app.current() else { continue };
        if hand.is_finished() {
            break;
        }
        if hand.hero_to_act() {
            let acts = hand.hero_actions();
            let a =
                acts.iter().copied().find(|a| matches!(a, Action::Check | Action::Call)).unwrap_or(acts[0]);
            app.hero_act(a);
        }
    }
    h.state_mut().session.flush(Duration::from_secs(5));
    let first = h.state().session.save_id().expect("saved").to_string();
    let hands = h.state().session.history.len();
    // Sessions screen: start a new one.
    h.state_mut().open_sessions();
    h.run_steps(2);
    click(&h, "+  Start a new session");
    h.run_steps(2);
    assert!(h.state().session.history.is_empty());
    // Continue the first.
    h.state_mut().open_sessions();
    h.run_steps(2);
    assert_eq!(h.state().sessions.len(), 1);
    click(&h, "Continue");
    h.run_steps(2);
    assert_eq!(h.state().session.save_id(), Some(first.as_str()));
    assert_eq!(h.state().session.history.len(), hands);
    // Saved hands keep their per-decision solver data (read back from disk).
    let reviewed = h.state().session.history.iter().find(|x| x.has_line_data()).expect("line data saved");
    assert!(!reviewed.streets().unwrap().is_empty());
    let idx = h.state().session.history.iter().position(|x| x.has_line_data()).unwrap();
    h.state_mut().open_review(Some(idx));
    h.run_steps(3);
    assert!(has(&h, "Selected hand"), "Selected hand");
    // A second session to delete.
    h.state_mut().new_session();
    h.state_mut().play();
    play_reviewed(&mut h, 1);
    h.state_mut().session.flush(Duration::from_secs(5));
    h.state_mut().open_sessions();
    h.run_steps(2);
    assert_eq!(h.state().sessions.len(), 2);
    h.state_mut().confirm_delete = Some(first.clone());
    h.run_steps(2);
    click(&h, "Delete it");
    h.run_steps(2);
    assert_eq!(h.state().sessions.len(), 1);
    assert_ne!(h.state().sessions[0].id, first);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn setup_controls_and_sizes() {
    let app = App::new(Session::new(TrainerConfig::default()).unwrap(), "/nonexistent/x.toml".into());
    let mut h = harness(app);
    h.run_steps(2);
    // Solve on: CPU / Auto / GPU.
    click(&h, "Auto");
    h.run_steps(1);
    assert_eq!(h.state().session.config.solver.backend, trainer::SolverBackend::Auto);
    click(&h, "Exact");
    h.run_steps(1);
    assert_eq!(h.state().session.config.solver.flop_mode, trainer::FlopMode::Exact);
    // Bet sizes editor.
    click(&h, "Edit sizes…");
    h.run_steps(2);
    assert_eq!(h.state().screen, Screen::Sizes);
    assert!(has(&h, "Reset to defaults"), "Reset to defaults");
    assert!(has(&h, "Solve cost"), "Solve cost");
    h.key_press(Key::Escape);
    h.run_steps(1);
    assert_eq!(h.state().screen, Screen::Setup);
    // Help.
    click(&h, "?");
    h.run_steps(1);
    assert_eq!(h.state().screen, Screen::Help);
    assert!(has(&h, "Postflop grades (EV lost"), "the solver's grades");
    assert!(has(&h, "Preflop grades (how often the chart"), "the charts' grades");
}

/// "Solve on: GPU": the toast in builds without GPU support, and a review
/// that completes either way, saying so when the solve stayed on the CPU.
#[test]
fn gpu_backend_reviews_and_says_where_it_solved() {
    let app = App::new(Session::new(quick_cfg(5)).unwrap(), "/nonexistent/x.toml".into());
    let mut h = harness(app);
    h.run_steps(2);
    h.query_all_by_label("GPU").next().expect("the GPU option").click();
    h.run_steps(1);
    assert_eq!(h.state().session.config.solver.backend, trainer::SolverBackend::Gpu);
    let toast = h.state().toast.as_ref().map(|(t, _)| t.clone());
    assert_eq!(toast.is_some_and(|t| t.contains("no GPU support")), !solver::GPU_SUPPORT);

    h.state_mut().play();
    play_reviewed(&mut h, 1);
    h.key_press(Key::R);
    h.run_steps(3);
    assert_eq!(h.state().screen, Screen::Review);
    assert!(has(&h, "Selected hand"), "the review shows line data");
    let notes = h.state().current().unwrap().review().unwrap().status().notes;
    let fell_back = notes.iter().any(|n| n.contains("GPU not used"));
    if !solver::GPU_SUPPORT {
        assert!(fell_back, "{notes:?}");
    }
    assert_eq!(has(&h, "GPU not used"), fell_back, "the review screen shows the fallback note");
}

/// The review stays on the hand it was opened on: after the next hand is
/// dealt, the Review tab shows the reviewed hand, never the one in play
/// (whose opponents' cards it would reveal), and an unfinished hand can't
/// be opened. Mid-hand, settings are locked however the setup screen is
/// reached, and sessions can't be switched.
#[test]
fn review_stays_on_its_hand_and_settings_wait_for_the_hand() {
    let app = App::new(Session::new(quick_cfg(4)).unwrap(), "/nonexistent/x.toml".into());
    let mut h = harness(app);
    h.run_steps(2);
    h.state_mut().play();
    play_reviewed(&mut h, 1);
    h.state_mut().open_review(None);
    h.run_steps(2);
    assert_eq!(h.state().screen, Screen::Review);
    let reviewed = h.state().review.hand_id.expect("a reviewed hand");

    // Deal the next hand and stop while the hero is to act.
    h.state_mut().start_hand();
    h.state_mut().goto(Screen::Table);
    for _ in 0..2000 {
        frame(&mut h);
        if h.state().current().is_some_and(|x| x.hero_to_act()) {
            break;
        }
    }
    let live = h.state().current().unwrap().id;
    assert!(live != reviewed && !h.state().current().unwrap().is_finished());
    h.state_mut().open_review(None);
    h.run_steps(1);
    assert_eq!(h.state().screen, Screen::Table, "an unfinished hand doesn't open");
    assert!(h.state().toast.as_ref().is_some_and(|(t, _)| t.contains("Finish the hand")));

    h.query_all_by_label("Review").next().expect("the Review tab").click();
    h.run_steps(3);
    assert_eq!(h.state().screen, Screen::Review);
    assert_eq!(h.state().review_hand().map(|x| x.id), Some(reviewed), "still the reviewed hand");
    assert_eq!(h.state().review.hand_id, Some(reviewed));

    // Settings: the setup screen reached mid-hand (as Esc from study or
    // sessions does) is locked.
    h.state_mut().screen = Screen::Setup;
    h.run_steps(2);
    assert!(has(&h, "A hand is in progress"), "the lock is explained");
    let before = h.state().session.config.solver.backend;
    click(&h, "Auto");
    h.run_steps(1);
    assert_eq!(h.state().session.config.solver.backend, before, "no edits mid-hand");
    let hands = h.state().session.history.len();
    h.state_mut().new_session();
    assert_eq!(h.state().session.history.len(), hands, "same session");
    assert_eq!(h.state().current().map(|x| x.id), Some(live), "the hand in play is kept");
}

#[test]
fn history_filters_and_score_states() {
    let app = App::new(Session::new(quick_cfg(6)).unwrap(), "/nonexistent/x.toml".into());
    let mut h = harness(app);
    h.run_steps(2);
    // Before any hand: the score explains itself.
    h.state_mut().goto(Screen::Score);
    h.run_steps(2);
    assert!(has(&h, "No graded decisions yet"), "empty grades");
    assert!(has(&h, "not enough data yet"), "empty score");

    h.state_mut().play();
    play_reviewed(&mut h, 2);
    // Let the last hand settle into the history.
    h.state_mut().start_hand();
    for _ in 0..50 {
        frame(&mut h);
    }
    h.state_mut().goto(Screen::History);
    h.run_steps(2);
    assert!(has(&h, "Your decisions"), "grades column");
    let (all, with_mistakes, pos) = {
        let app = h.state();
        let hist = &app.session.history;
        let all = poker_trainer::history::listed(hist, &Default::default());
        let f = poker_trainer::history::HistoryFilter { mistakes_only: true, position: None };
        let bad = poker_trainer::history::listed(hist, &f);
        let pos = hist[0].state.position_name(hist[0].hero).to_string();
        (all, bad, pos)
    };
    assert_eq!(all.len(), h.state().session.history.len());
    assert!(all.windows(2).all(|w| w[0] > w[1]), "newest first");
    // From the solver's and the charts' grades themselves.
    let bad = |v: trainer::Verdict| v >= trainer::Verdict::Inaccuracy;
    let (post, pre): (Vec<bool>, Vec<bool>) = h
        .state()
        .session
        .history
        .iter()
        .map(|x| {
            let gto = |d: &&trainer::DecisionReview| d.variant == trainer::Variant::Gto;
            let post =
                x.review().is_some_and(|r| r.status().decisions.iter().filter(gto).any(|d| bad(d.verdict)));
            (post, x.preflop_grades().iter().filter_map(|g| g.verdict).any(bad))
        })
        .unzip();
    let expected: Vec<usize> = (0..post.len()).rev().filter(|&i| post[i] || pre[i]).collect();
    assert_eq!(with_mistakes, expected);
    assert!((0..post.len()).any(|i| post[i] && !pre[i]), "a hand with only a postflop mistake");
    click(&h, "With mistakes");
    h.run_steps(2);
    assert!(h.state().history_filter.mistakes_only);
    assert!(has(&h, &format!("{} of {} hands", with_mistakes.len(), all.len())));
    if with_mistakes.is_empty() {
        assert!(has(&h, "No hands match"));
        click(&h, "Show all hands");
        h.run_steps(2);
        assert!(!h.state().history_filter.mistakes_only);
    } else {
        click(&h, "All hands");
        h.run_steps(2);
    }
    // Position filter keeps only that seat's hands.
    h.state_mut().history_filter.position = Some(pos.clone());
    h.run_steps(2);
    let shown = poker_trainer::history::listed(&h.state().session.history, &h.state().history_filter);
    assert!(!shown.is_empty());
    for &i in &shown {
        let x = &h.state().session.history[i];
        assert_eq!(x.state.position_name(x.hero), pos);
    }
    h.state_mut().history_filter = Default::default();
    h.run_steps(2);
    // Clicking a row (its hand number) opens that hand's review.
    let reviewed = all.iter().copied().find(|&i| h.state().session.history[i].review().is_some()).unwrap();
    let id = h.state().session.history[reviewed].id;
    click(&h, &format!("#{id}"));
    h.run_steps(3);
    assert_eq!(h.state().screen, Screen::Review);
    assert_eq!(h.state().review_hand().map(|x| x.id), Some(id));

    // The score's grade counts match the session's.
    h.state_mut().goto(Screen::Score);
    h.run_steps(2);
    let st = h.state().session.stats();
    assert!(st.decisions > 0);
    assert!(has(&h, "Your preflop grades") && has(&h, "Your postflop grades"));
    let best = st.verdicts.get(&trainer::Verdict::Best).copied().unwrap_or(0);
    assert!(has(&h, &format!("Best {best}")), "Best {best}");
    assert!(has(&h, &format!("{} decision", st.decisions)));
    if h.state().session.report().is_none_or(|r| r.decisions < 20) {
        assert!(has(&h, "not enough data yet"));
    }
    // The top bar's numbers never run into the tabs: a narrow window shows
    // fewer of them.
    for w in [1440.0, 1280.0, 1000.0] {
        h.set_size(egui::vec2(w, 690.0));
        h.run_steps(2);
        let (tab, stats) = (rect_of(&h, "Sessions"), rect_of(&h, "· net"));
        assert!(stats.left() > tab.right(), "{stats:?} over {tab:?} at {w} points");
        assert!(has(&h, "Graded"), "the solver's grades at {w} points");
    }
}

/// The top of the widget whose label contains `text`, and its rect.
fn rect_of(h: &Harness<'static, App>, text: &str) -> egui::Rect {
    h.query_all_by_label_contains(text).next().unwrap_or_else(|| panic!("no {text:?}")).rect()
}

/// On a laptop screen (1920x1080 at 150% scaling: 1280x690 points), the
/// table's buttons are big, and the review's grid takes the room it has:
/// tall, with everything under it on screen, the title clear of its
/// button, and the same size for every decision (the side panels don't
/// change width with their content).
#[test]
fn layout_fills_a_laptop_screen() {
    let (w, ht) = (1280.0, 690.0);
    let app = App::new(Session::new(quick_cfg(3)).unwrap(), "/nonexistent/x.toml".into());
    let mut h = Harness::builder().with_size([w, ht]).build_state(|ctx, app: &mut App| app.ui(ctx), app);
    h.run_steps(2);
    h.state_mut().play();
    for _ in 0..2000 {
        frame(&mut h);
        if h.state().current().is_some_and(|x| x.hero_to_act()) {
            break;
        }
    }
    frame(&mut h);
    let key = if has(&h, "[C]") { "[C]" } else { "[F]" };
    let b = rect_of(&h, key);
    assert!(b.height() >= poker_trainer::widgets::BIG_BUTTON - 0.5, "action button {b:?}");
    assert!(b.bottom() <= ht, "action button {b:?} off screen");

    play_reviewed(&mut h, 1);
    h.state_mut().open_review(None);
    h.run_steps(3);
    assert_eq!(h.state().screen, Screen::Review);
    let measure = |h: &Harness<'static, App>| {
        let tabs = rect_of(h, "Strategy");
        let below = rect_of(h, "a cell's colored height");
        let hint = rect_of(h, "Outlined: the actual hand");
        let panel = rect_of(h, "Selected hand");
        let title = rect_of(h, "· pot ");
        let explore = rect_of(h, "Explore in Study");
        (below.top() - tabs.bottom(), hint.bottom(), panel.left(), title, explore)
    };
    let (grid, hint, panel, title, explore) = measure(&h);
    // The grid plus its bar and legend: the grid alone was under 300
    // points tall here before it took the free height.
    assert!(grid >= 400.0, "grid area only {grid} tall");
    assert!(hint <= ht, "the hint under the grid ends at {hint}, off screen");
    assert!(!title.intersects(explore), "title {title:?} under the button {explore:?}");
    // An opponent's decision: same panel width, same grid.
    let hero = h.state().review_hand().unwrap().hero;
    let villain = {
        let hand = h.state().review_hand().unwrap();
        let streets = hand.streets().unwrap();
        let variant = streets[0].variant;
        let line: Vec<_> = streets.iter().filter(|s| s.variant == variant).collect();
        line.iter()
            .enumerate()
            .find_map(|(si, s)| s.nodes.iter().position(|n| n.seat != hero).map(|ni| (si, ni)))
            .unwrap()
    };
    h.state_mut().review.sel = Some(Sel::Street(villain.0, villain.1));
    h.state_mut().review.class = None;
    h.run_steps(3);
    assert!(has(&h, "'s decision"));
    let (grid2, hint2, panel2, _, _) = measure(&h);
    assert_eq!(panel, panel2, "the decision panel moved");
    assert_eq!(grid, grid2, "the grid changed size");
    assert!(hint2 <= ht);
}
