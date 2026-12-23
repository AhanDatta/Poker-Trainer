use super::*;
use crate::preflop::{chart_policy, line_range, ChartSet, PreAction};
use crate::study::{PreflopNav, StudySettings};
use crate::{Session, StepResult, TrainerConfig};
use holdem::combo::NUM_CLASSES;
use holdem::Action;
use proptest::prelude::*;
use std::sync::Arc;

#[test]
fn lines_in_words() {
    assert_eq!(line_words(">UTG"), None);
    assert_eq!(line_words("weird"), None);
    let words = |k: &str| line_words(k).unwrap();
    assert_eq!(words("UTG:R HJ:C>BTN"), "UTG raises · HJ calls");
    assert_eq!(words("SB:R BB:A SB:F>BB"), "SB raises · BB goes all-in · SB folds");
    assert_eq!(words("X:Q>Y"), "X acts");
    assert_eq!(words("SB:C>BB"), "SB limps");
    assert_eq!(words("UTG:C HJ:R UTG:C>CO"), "UTG limps · HJ raises · UTG calls");
}

#[test]
fn rare_frequencies_dont_read_as_zero() {
    assert_eq!(freq_text(0.0), "0%");
    assert_eq!(freq_text(5.96e-8), "0%", "a rounding error isn't a rare action");
    assert_eq!(freq_text(0.002), "under 1%");
    assert_eq!(freq_text(0.0077), "under 1%");
    assert_eq!(freq_text(0.3), "30%");
    assert_eq!(freq_text(0.29), "29%");
    assert_eq!(freq_text(1.0), "100%");
    // Just under a limit doesn't read as reaching it; at it (with rounding
    // in the last bit) it does.
    assert_eq!(freq_text(0.146), "14.6%");
    assert_eq!(freq_text(0.1496), "14.9%");
    assert_eq!(freq_text(0.048), "4.8%");
    assert_eq!(freq_text(0.0259), "2.6%", "as the tables round it");
    assert_eq!(freq_text(0.9998), "99.9%", "not always");
    assert_eq!(freq_text(0.498), "49.8%");
    assert_eq!(freq_text(0.149_999_99), "15%");
    assert_eq!(freq_text(0.049_999_95), "5%");
}

/// Plays hands without the solver; the hero's preflop action is `pick` of
/// (hand, decision) modulo the number of actions, and it checks or calls
/// after the flop.
fn play(players: usize, seed: u64, hands: usize, pick: impl Fn(usize, usize) -> usize) -> Session {
    let mut cfg = TrainerConfig { seed: Some(seed), players, ..TrainerConfig::default() };
    cfg.solver.enabled = false;
    let mut session = Session::new(cfg).unwrap();
    for h in 0..hands {
        let mut hand = session.new_hand();
        let mut k = 0;
        while hand.run_until_hero() == StepResult::HeroToAct {
            let acts = hand.hero_actions();
            let a = if hand.state.street == Street::Preflop {
                k += 1;
                acts[pick(h, k) % acts.len()]
            } else {
                acts.iter().copied().find(|a| matches!(a, Action::Check | Action::Call)).unwrap_or(acts[0])
            };
            hand.hero_act(a).unwrap();
        }
        session.finish_hand(hand);
    }
    session
}

/// A decision of UTG opening with `hole` and doing `action`.
fn first_in(hole: &str, action: PreAction) -> LineDecision {
    for seed in 0..200 {
        let session = play(6, seed, 1, |_, _| 0);
        let hand = &session.history[0];
        if hand.preflop[0].seat != hand.hero {
            continue;
        }
        let mut saved = hand.to_saved();
        let cards = holdem::card::parse_cards(hole).unwrap();
        saved.state.hole[saved.hero] = [cards[0], cards[1]];
        saved.preflop[0].action = action;
        saved.preflop_grades = None;
        let hand = LiveHand::from_saved(saved, hand.menu().clone(), Arc::clone(hand.charts()), None);
        return preflop_line(&hand).remove(0);
    }
    panic!("the hero never opened");
}

#[test]
fn grade_texts_say_how_often_the_chart_does_it() {
    let aa = first_in("AhAs", PreAction::Raise);
    assert_eq!(aa.verdict(), Some(Verdict::Best));
    assert_eq!(aa.label(), "Raise to 2.5bb");
    assert_eq!(aa.grade_text(), "the chart always does this here");
    // The first to act: nobody folded to them.
    assert_eq!(aa.before("you"), "first to act");
    let trash = first_in("7h2c", PreAction::Raise);
    assert_eq!(trash.verdict(), Some(Verdict::Blunder));
    assert_eq!(trash.grade_text(), "the chart never does this here (Fold instead)");
    let with = |chart: [f32; 4]| {
        let mut d = first_in("AhAs", PreAction::Raise);
        d.mix = class_mix(&chart, &d.node.choices);
        d.grade.as_mut().unwrap().chart = Some(chart);
        d.grade_text()
    };
    assert_eq!(with([0.6, 0.0, 0.4, 0.0]), "the chart does this 40% of the time here (mostly: Fold)");
    assert_eq!(with([0.3, 0.0, 0.7, 0.0]), "the chart does this 70% of the time here, its main action");
    assert_eq!(
        with([0.5, 0.0, 0.5, 0.0]),
        "the chart does this 50% of the time here, as often as anything else"
    );
    assert_eq!(
        with([0.996, 0.0, 0.004, 0.0]),
        "the chart does this under 1% of the time here (mostly: Fold)"
    );
    let mut none = first_in("AhAs", PreAction::Raise);
    none.grade.as_mut().unwrap().chart = None;
    assert!(none.charted);
    assert_eq!(none.grade_text(), "not graded: no chart covered this spot when the hand was played");
    none.charted = false;
    assert_eq!(none.grade_text(), "not graded: no chart covers this spot (only rough fallback rules)");
    none.grade = None;
    assert_eq!(none.grade_text(), "not graded (yet)");
    assert_eq!(with([1.0 - 5.96e-8, 0.0, 5.96e-8, 0.0]), "the chart never does this here (Fold instead)");
    assert_eq!(with([0.003, 0.0, 0.997, 0.0]), "the chart does this 99.7% of the time here, its main action");
}

/// The charts can change between the hand and its review (a new chart file):
/// the grade keeps the frequencies it was given with, and says so.
#[test]
fn saved_grades_keep_their_frequencies_when_the_charts_change() {
    let session = play(6, 3, 6, |h, k| h + k);
    for hand in &session.history {
        assert!(preflop_line(hand).iter().all(|d| !d.charts_changed));
        let none = Arc::new(ChartSet { charts: Default::default(), players: 6 });
        let moved = LiveHand::from_saved(hand.to_saved(), hand.menu().clone(), none, None);
        for (now, then) in preflop_line(&moved).iter().zip(preflop_line(hand)) {
            assert!(!now.charted);
            assert_eq!(now.grade, then.grade);
            if then.grade.is_some() {
                assert_eq!(now.mix, then.mix);
                assert_eq!(now.charts_changed, then.charted, "{}", now.key);
                assert_eq!(now.charts_note().is_some_and(|n| n.contains("is gone")), then.charted);
            }
        }
    }
}

/// Verdicts saved before grades had a tolerance are worked out again from
/// the saved frequencies when the hand is loaded.
#[test]
fn saved_verdicts_are_worked_out_again() {
    let session = play(6, 3, 6, |h, k| h + k);
    let mut graded = 0;
    for hand in &session.history {
        let mut saved = hand.to_saved();
        for g in saved.preflop_grades.iter_mut().flatten().filter(|g| g.verdict.is_some()) {
            g.verdict = Some(Verdict::Blunder);
            graded += 1;
        }
        let loaded = LiveHand::from_saved(saved, hand.menu().clone(), Arc::clone(hand.charts()), None);
        assert_eq!(loaded.preflop_grades(), hand.preflop_grades());
    }
    assert!(graded >= 3, "{graded} graded");
}

/// The same with charts that still cover the spots but play them another
/// way: flagged exactly where the hand's own mix differs.
#[test]
fn changed_frequencies_are_flagged() {
    let session = play(6, 3, 12, |h, k| h + k);
    let mut differ = 0;
    for hand in &session.history {
        let mut other = ChartSet { charts: hand.charts().charts.clone(), players: 6 };
        for chart in other.charts.values_mut() {
            for f in &mut chart.freqs {
                f.swap(0, 2);
            }
        }
        let other = Arc::new(other);
        let moved = LiveHand::from_saved(hand.to_saved(), hand.menu().clone(), Arc::clone(&other), None);
        for (now, then) in preflop_line(&moved).iter().zip(preflop_line(hand)) {
            if then.verdict().is_none() {
                assert!(!now.charts_changed && now.charts_note().is_none());
                continue;
            }
            let fresh = class_mix(
                &other.freqs(&now.key, now.class, &hand.preflop[now.index].avail).0,
                &now.node.choices,
            );
            let changed = fresh.iter().zip(&then.mix).any(|(a, b)| (a - b).abs() > 1e-3);
            assert_eq!(now.charts_changed, changed, "{}", now.key);
            assert_eq!(now.charts_note().is_some_and(|n| n.starts_with("The charts changed")), changed);
            assert_eq!((&now.mix, &now.grade), (&then.mix, &then.grade), "as it was graded");
            differ += changed as usize;
        }
    }
    assert!(differ >= 3, "{differ} changed");
}

/// A decision no chart covered when it was played stays ungraded when one
/// does now, and says that rather than "no chart covers this spot".
#[test]
fn a_chart_added_since_doesnt_grade_the_hand() {
    let session = play(6, 3, 6, |h, k| h + k);
    let none = Arc::new(ChartSet { charts: Default::default(), players: 6 });
    let mut covered = 0;
    for hand in &session.history {
        let mut saved = hand.to_saved();
        saved.preflop_grades = None;
        let ungraded = LiveHand::from_saved(saved, hand.menu().clone(), Arc::clone(&none), None);
        assert!(ungraded.preflop_grades().iter().all(|g| g.verdict.is_none()));
        let now =
            LiveHand::from_saved(ungraded.to_saved(), hand.menu().clone(), Arc::clone(hand.charts()), None);
        for d in preflop_line(&now).iter().filter(|d| d.seat() == now.hero) {
            assert_eq!(d.verdict(), None);
            assert_eq!(d.charts_changed, d.charted);
            assert_eq!(d.charts_note().is_some_and(|n| n.contains("covers this spot now")), d.charted);
            assert_eq!(d.grade_text().contains("when the hand was played"), d.charted);
            covered += d.charted as usize;
        }
    }
    assert!(covered >= 3, "{covered} covered now");
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

    /// For any table and any hero line, the preflop line lists the hand's
    /// preflop actions one for one, shows at each spot what study mode
    /// shows there, and gives the hero's decisions the hand's own grades.
    #[test]
    fn the_line_matches_the_hand_and_study_mode(
        players in 2usize..=9,
        seed in any::<u64>(),
        picks in proptest::collection::vec(0usize..4, 8),
    ) {
        let session = play(players, seed, 4, |h, k| picks[(3 * h + k) % picks.len()]);
        for hand in &session.history {
            let line = preflop_line(hand);
            let recs: Vec<_> =
                hand.state.history.iter().enumerate().filter(|(_, r)| r.street == Street::Preflop).collect();
            prop_assert_eq!(line.len(), recs.len());
            let settings = StudySettings::from_config(&session.config, Arc::clone(hand.charts()));
            let mut nav = PreflopNav::new(Arc::new(settings));
            for (d, (hi, rec)) in line.iter().zip(&recs) {
                prop_assert_eq!(d.history_index, *hi);
                prop_assert_eq!(d.seat(), rec.player);
                prop_assert_eq!((d.pot, d.to_call), (rec.pot_before, rec.to_call_before));
                let taken = d.taken.expect("table actions are on the menu");
                prop_assert_eq!(d.node.actions[taken], rec.action);
                // The hand is the acting player's own.
                let hole = hand.state.hole[d.seat()];
                prop_assert_eq!(d.class, HandClass::of_cards(hole[0], hole[1]).grid_index());
                prop_assert_eq!(d.taken_freq(), Some(d.mix[taken]));
                prop_assert_eq!(d.in_range(), d.node.grid[d.class].is_some());
                prop_assert!(d.mix.iter().all(|&x| x <= d.mix[d.main_action()]));
                let roll = hand.roll(d.history_index);
                // Low numbers pick the most aggressive action.
                let pick = d.rng_pick(roll);
                let above: f32 = d.mix[pick + 1..].iter().sum();
                prop_assert!(100.0 * above <= roll as f32 + 1.0, "{:?} at {}", d.mix, roll);
                prop_assert!(100.0 * (above + d.mix[pick]) >= roll as f32, "{:?} at {}", d.mix, roll);
                // The whole range's mix: its hands', by their combos in it.
                let mut total = vec![0f64; d.node.actions.len()];
                let mut mass = 0f64;
                for (g, c) in d.node.grid.iter().enumerate() {
                    let Some(c) = c else { continue };
                    let combos = HandClass::from_grid_index(g).num_combos() as f64 * c.weight as f64;
                    mass += combos;
                    for (t, &x) in total.iter_mut().zip(&c.strategy) {
                        *t += combos * x as f64;
                    }
                }
                for (t, r) in total.iter().zip(&d.node.range_strategy) {
                    prop_assert!((t / mass.max(1e-12) - r).abs() < 1e-6, "{} {:?}", d.key, d.node.range_strategy);
                }
                let study = nav.node().expect("the line goes on");
                prop_assert_eq!(&study.position, &d.node.position);
                prop_assert_eq!(&study.actions, &d.node.actions);
                prop_assert_eq!(&study.labels, &d.node.labels);
                prop_assert_eq!(&study.grid, &d.node.grid);
                prop_assert_eq!(&study.range_strategy, &d.node.range_strategy);
                nav.act(taken).unwrap();
                // Frequencies add up, for the hand and for the range.
                prop_assert!((d.mix.iter().sum::<f32>() - 1.0).abs() < 1e-3, "{:?}", d.mix);
                prop_assert_eq!(d.mix.len(), d.node.actions.len());
                if let Some(c) = &d.node.grid[d.class] {
                    for (a, b) in c.strategy.iter().zip(&d.mix) {
                        prop_assert!((a - b).abs() < 1e-3);
                    }
                }
                // The range is the acting player's own line under the charts.
                let (range, _) = line_range(&hand.preflop[..d.index], d.seat(), |x| chart_policy(hand.charts(), x));
                let w = range.class_weights();
                for g in 0..NUM_CLASSES {
                    prop_assert_eq!(d.node.grid[g].as_ref().map_or(0.0, |c| c.weight), w[g].max(0.0));
                }
                prop_assert_eq!(d.charted, hand.charts().get(&d.key).is_some());
                prop_assert_eq!(d.grade.is_some(), d.seat() == hand.hero);
                prop_assert!(!d.charts_changed);
                prop_assert!(!d.before("you").is_empty() && !d.grade_text().is_empty());
            }
            let grades: Vec<_> = line.iter().filter_map(|d| d.grade.clone()).collect();
            prop_assert_eq!(grades.as_slice(), hand.preflop_grades());
            for g in &grades {
                prop_assert_eq!(grade_label(hand, g), line[g.decision].label());
            }
        }
    }
}
