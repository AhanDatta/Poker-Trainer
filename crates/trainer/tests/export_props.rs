//! Property-based tests for hand exports: random hands (2 to 9 players,
//! random hero actions, so hands end preflop, go all-in early or reach
//! multiway pots) export at any point, mid-hand, mid-review or reviewed,
//! as valid JSON and Markdown whose history, amounts, preflop grades and
//! result match the hand.

#![allow(clippy::field_reassign_with_default)]

use holdem::{Action, Street};
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::sync::Arc;
use std::time::{Duration, Instant};
use trainer::export::{hand_json, hand_markdown, hand_markdown_with, ExportOptions};
use trainer::fmt::BB;
use trainer::preflop::ChartSet;
use trainer::preflop_line::preflop_line;
use trainer::{LiveHand, Session, StepResult, TrainerConfig};

fn config(seed: u64, players: usize) -> TrainerConfig {
    let mut cfg = TrainerConfig::default();
    cfg.seed = Some(seed);
    cfg.players = players;
    cfg.solver.flop_mode = trainer::FlopMode::Fast;
    cfg.solver.flop_turn_samples = 2;
    cfg.solver.flop_river_samples = 2;
    cfg.solver.max_iterations = 10;
    cfg.solver.target_exploitability_pct = 5.0;
    cfg.solver.multiway_turn_samples = 1;
    cfg.solver.multiway_river_samples = 1;
    cfg
}

/// The action lines of the Markdown's hand-history block.
fn action_lines(md: &str) -> Vec<&str> {
    let block = md.split("## Hand history\n\n```\n").nth(1).expect("a hand history block");
    let block = &block[..block.find("```").expect("the block ends")];
    block
        .lines()
        .skip_while(|l| !l.starts_with("*** PREFLOP"))
        .filter(|l| {
            !l.is_empty()
                && !l.starts_with("***")
                && !l.starts_with("Board run out")
                && !l.starts_with("Rake:")
                && !l.starts_with("Result for Hero")
                && !l.starts_with("Opponents' cards")
                && !l.contains(" collects ")
                && !l.contains(" shows ")
        })
        .collect()
}

/// Checks the preflop part of both exports against the hand's preflop line
/// and grades.
fn check_preflop(hand: &LiveHand, json: &serde_json::Value, md: &str) -> Result<(), TestCaseError> {
    let line = preflop_line(hand);
    let rows = json["preflop"].as_array().unwrap();
    prop_assert_eq!(rows.len(), line.len());
    prop_assert_eq!(line.len(), hand.state.history.iter().filter(|r| r.street == Street::Preflop).count());
    let mut grades = Vec::new();
    for (row, d) in rows.iter().zip(&line) {
        let rec = &hand.state.history[row["history_index"].as_u64().unwrap() as usize];
        prop_assert_eq!(row["seat"].as_u64(), Some(rec.player as u64));
        prop_assert!((row["pot_bb"].as_f64().unwrap() * BB as f64 - rec.pot_before as f64).abs() < 1e-6);
        let taken = d.taken.expect("the action is one of the table's");
        prop_assert_eq!(d.node.actions[taken], rec.action);
        prop_assert_eq!(row["taken"].as_str(), Some(&*d.node.labels[taken]));
        prop_assert_eq!(row["charted"].as_bool(), Some(d.charted));
        prop_assert_eq!(row["charts_changed"].as_bool(), d.grade.as_ref().map(|_| d.charts_changed));
        for (a, l) in d.node.labels.iter().enumerate() {
            let near = |v: &serde_json::Value, x: f64| (v[l.as_str()].as_f64().unwrap() - x).abs() < 1e-4;
            prop_assert!(near(&row["mix"], d.mix[a] as f64), "{} {:?}", row, d.mix);
            prop_assert!(near(&row["range_strategy"], d.node.range_strategy[a]), "{} {:?}", row, d.node);
        }
        if !row["grade"].is_null() {
            prop_assert_eq!(rec.player, hand.hero, "only the hero is graded");
            grades.push(row["grade"]["verdict"].clone());
        }
    }
    let want: Vec<_> = hand.preflop_grades().iter().map(|g| serde_json::json!(g.verdict)).collect();
    prop_assert_eq!(&grades, &want, "the hand's grades, in line order");

    // Markdown: the hero's decisions and the opponents' that aren't folds.
    let section = md.split("\n## Preflop — against the charts\n").nth(1);
    let section = section.map_or("", |s| s.split("\n## ").next().unwrap());
    let shown =
        line.iter().filter(|d| d.seat() == hand.hero || d.node.actions[d.taken.unwrap()] != Action::Fold);
    let shown: Vec<_> = shown.collect();
    let blocks: Vec<&str> = section.split("\n#### ").skip(1).collect();
    prop_assert_eq!(blocks.len(), shown.len(), "one block per decision shown:\n{}", section);
    for (b, d) in blocks.iter().zip(&shown) {
        let mut texts = vec![format!("chose **{}**", d.label())];
        if let Some(v) = d.verdict() {
            texts.push(format!("— {} {}: {}", v.symbol(), v.label(), d.grade_text()));
        } else if d.seat() == hand.hero {
            // Without a grade: not over yet, or no chart.
            let why = if hand.is_finished() { "no chart covers this spot" } else { "not graded (yet)" };
            texts.push(why.to_string());
        }
        if d.seat() == hand.hero {
            // The hand's mix, then the range's.
            for (a, l) in d.node.labels.iter().enumerate() {
                let mark = if d.taken == Some(a) { " ← chosen" } else { "" };
                let (mix, range) = (100.0 * d.mix[a] as f64, 100.0 * d.node.range_strategy[a]);
                texts.push(format!("| {l}{mark} | {mix:.1}% | {range:.1}% |"));
            }
            if d.verdict().is_some() {
                let roll = hand.roll(d.history_index);
                let pick = &d.node.labels[d.rng_pick(roll)];
                texts.push(format!("{roll:02} → the chart's mix plays {pick}."));
            }
        }
        if d.seat() == hand.hero {
            texts.extend(d.charts_note().map(String::from));
        }
        for t in &texts {
            prop_assert!(b.contains(t.as_str()), "{:?} in\n{}", t, b);
        }
    }
    Ok(())
}

/// Without `reveal_cards`, no part of the Markdown shows (or describes) an
/// opponent's hand that wasn't shown down.
fn check_hidden_cards(hand: &LiveHand, md: &str) -> Result<(), TestCaseError> {
    let shown_down = hand.settlement().is_some_and(|s| s.showdown);
    // The board and the hero's cards show anyway; a pair of cards is hidden.
    for p in (0..hand.state.num_players()).filter(|&p| p != hand.hero) {
        if shown_down && !hand.state.folded[p] {
            continue;
        }
        let [a, b] = hand.state.hole[p];
        let text = |c: holdem::Card| trainer::nodes::card_text(c);
        for pair in [
            format!("{} {}", text(a), text(b)),
            format!("{} {}", text(b), text(a)),
            format!("{}{}", text(a), text(b)),
            format!("{}{}", text(b), text(a)),
        ] {
            prop_assert!(!md.contains(&pair), "{} of seat {} in\n{}", pair, p, md);
        }
        // Nor what the strategy is for it, at the seat's own decisions.
        let head = format!("{} (", hand.state.position_name(p));
        for block in md.split("\n#### ").filter(|b| b.starts_with(&head)) {
            let own = block.split("\n## ").next().unwrap();
            for text in ["Hand class", "Their actual hand"] {
                prop_assert!(!own.contains(text), "{} of seat {} in\n{}", text, p, own);
            }
        }
    }
    if !shown_down {
        prop_assert!(!md.contains("Their actual hand"), "{}", md);
    }
    Ok(())
}

/// Checks both exports of a hand against the hand itself.
fn check(hand: &LiveHand, cfg: &TrainerConfig) -> Result<(), TestCaseError> {
    let st = &hand.state;
    let json = hand_json(hand, cfg);
    let text = serde_json::to_string(&json).unwrap();
    let back: serde_json::Value = serde_json::from_str(&text).unwrap();
    prop_assert_eq!(&back, &json, "the JSON export is valid JSON");
    let hist = json["history"].as_array().unwrap();
    prop_assert_eq!(hist.len(), st.history.len());
    for (h, rec) in hist.iter().zip(&st.history) {
        prop_assert_eq!(h["seat"].as_u64(), Some(rec.player as u64));
        prop_assert_eq!(h["street"].as_str(), Some(rec.street.name()));
        prop_assert!((h["put_in_bb"].as_f64().unwrap() * BB as f64 - rec.put_in as f64).abs() < 1e-6);
        prop_assert!((h["pot_before_bb"].as_f64().unwrap() * BB as f64 - rec.pot_before as f64).abs() < 1e-6);
    }
    prop_assert_eq!(json["seats"].as_array().unwrap().len(), st.num_players());
    match hand.hero_net() {
        Some(net) => {
            prop_assert!((json["result_bb"].as_f64().unwrap() * BB as f64 - net as f64).abs() < 1e-6)
        }
        None => prop_assert!(json["result_bb"].is_null()),
    }

    for opts in [ExportOptions::default(), ExportOptions { class_strategies: true, reveal_cards: false }] {
        let md = hand_markdown_with(hand, cfg, opts);
        prop_assert!(md.contains("## Setup") && md.contains("## Hand history"));
        let lines = action_lines(&md);
        prop_assert_eq!(lines.len(), st.history.len(), "one line per action:\n{}", md);
        for (line, rec) in lines.iter().zip(&st.history) {
            let pos = st.position_name(rec.player);
            prop_assert!(line.starts_with(pos), "{:?} by {}", line, pos);
        }
        if let Some(net) = hand.hero_net() {
            prop_assert!(md.contains("Result for Hero: "), "{}", md);
            let sign = if net >= 0 { "+" } else { "−" };
            let want = format!("Result for Hero: {sign}{}", trainer::fmt::bb(net.abs()));
            prop_assert!(md.contains(&want), "{} in\n{}", want, md);
        }
        check_preflop(hand, &json, &md)?;
        if !opts.reveal_cards {
            prop_assert!(!md.contains("revealed for review"));
            check_hidden_cards(hand, &md)?;
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    #[test]
    fn exports_match_the_hand(seed in any::<u64>(), players in prop_oneof![Just(2usize), Just(3), Just(6), Just(9)]) {
        let cfg = config(seed, players);
        let mut session = Session::new(cfg.clone()).unwrap();
        let mut rng = StdRng::seed_from_u64(seed ^ 0x9e37);
        let start_net = session.stats().net_chips;
        let mut hero_net = 0;
        for k in 0..3 {
            let mut hand = session.new_hand();
            while hand.run_until_hero() == StepResult::HeroToAct {
                check(&hand, &cfg)?;
                let acts = hand.hero_actions();
                // Mostly check or call, sometimes raise (up to all-in) or fold.
                let passive = acts.iter().copied().find(|a| matches!(a, Action::Check | Action::Call));
                let roll = rng.random_range(0..100);
                let a = match passive {
                    Some(p) if roll < 70 => p,
                    _ if roll < 92 => acts[acts.len() - 1 - rng.random_range(0..acts.len().min(3))],
                    _ => acts[0],
                };
                hand.hero_act(a).unwrap();
            }
            check(&hand, &cfg)?;
            // The last hand: export once its review is done too.
            if k == 2 {
                if let Some(r) = hand.review() {
                    let t = Instant::now();
                    while !r.is_finished() {
                        prop_assert!(t.elapsed() < Duration::from_secs(300), "review timed out");
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    check(&hand, &cfg)?;
                    let md = hand_markdown(&hand, &cfg);
                    let streets = hand.streets().unwrap();
                    prop_assert!(!md.contains("still running"), "{}", md);
                    for s in &streets {
                        prop_assert!(s.street != Street::Preflop);
                        prop_assert!(md.contains(&format!("## Solver review — {}", s.variant.label())), "{}", md);
                        prop_assert_eq!(json_streets(&hand, &cfg), streets.len());
                    }
                }
            }
            hero_net += hand.hero_net().unwrap();
            session.finish_hand(hand);
        }
        prop_assert_eq!(session.stats().net_chips - start_net, hero_net, "exports' results add up to the session's");
    }
}

fn json_streets(hand: &LiveHand, cfg: &TrainerConfig) -> usize {
    hand_json(hand, cfg)["streets"].as_array().map_or(0, |a| a.len())
}

/// With the solver off, the export of a hand that saw a flop says so (it
/// used to say the hand ended preflop).
#[test]
fn a_hand_without_a_solver_says_why() {
    let mut cfg = config(4, 6);
    cfg.solver.enabled = false;
    let mut session = Session::new(cfg.clone()).unwrap();
    let (mut flops, mut without) = (0, 0);
    for k in 0..30 {
        let mut hand = session.new_hand();
        while hand.run_until_hero() == StepResult::HeroToAct {
            let acts = hand.hero_actions();
            let call = acts.iter().copied().find(|a| matches!(a, Action::Check | Action::Call));
            hand.hero_act(call.filter(|_| k % 2 == 0).unwrap_or(acts[0])).unwrap();
        }
        let md = hand_markdown(&hand, &cfg);
        let folded_early = hand
            .state
            .history
            .iter()
            .any(|r| r.player == hand.hero && r.street == Street::Preflop && r.action == Action::Fold);
        let flop = !hand.state.board.is_empty() && !folded_early;
        assert_eq!(md.contains("The solver review was off"), flop, "{md}");
        assert_eq!(md.contains("No postflop play to review"), !flop, "{md}");
        flops += flop as usize;
        without += !flop as usize;
        session.finish_hand(hand);
    }
    assert!(flops > 3 && without > 3, "{flops} {without}");
}

/// Hands whose charts changed since they were graded (here: the charts are
/// gone) say so, in both formats, and keep the grades and the hand's mix.
#[test]
fn changed_charts_are_said() {
    let mut cfg = config(4, 6);
    cfg.solver.enabled = false;
    let mut session = Session::new(cfg.clone()).unwrap();
    let mut changed = 0;
    for _ in 0..12 {
        let mut hand = session.new_hand();
        while hand.run_until_hero() == StepResult::HeroToAct {
            let acts = hand.hero_actions();
            hand.hero_act(acts[0]).unwrap();
        }
        let none = Arc::new(ChartSet { charts: Default::default(), players: 6 });
        let hand = LiveHand::from_saved(hand.to_saved(), hand.menu().clone(), none, None);
        let (json, md) = (hand_json(&hand, &cfg), hand_markdown(&hand, &cfg));
        check_preflop(&hand, &json, &md).unwrap();
        let graded = hand.preflop_grades().iter().filter(|g| g.verdict.is_some()).count();
        let flags = json["preflop"].as_array().unwrap().iter().filter(|r| r["charts_changed"] == true);
        assert_eq!(flags.count(), graded);
        assert_eq!(md.matches("The chart this was graded with is gone").count(), graded, "{md}");
        changed += graded;
        session.finish_hand(hand);
    }
    assert!(changed > 3, "{changed}");
}
