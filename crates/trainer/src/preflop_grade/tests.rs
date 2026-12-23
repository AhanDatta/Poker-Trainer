use super::*;
use crate::preflop::{Availability, ChartSet};
use holdem::Action;
use proptest::prelude::*;
use std::collections::HashMap;

fn cards(s: &str) -> [Card; 2] {
    let v: Vec<Card> = s.split_whitespace().map(|c| c.parse().unwrap()).collect();
    [v[0], v[1]]
}

/// Fold, limp, raise to 2.5bb or all-in: a first-in decision.
fn first_in() -> Availability {
    Availability {
        actions: [
            Some(Action::Fold),
            Some(Action::Call),
            Some(Action::Raise(250)),
            Some(Action::Raise(10_000)),
        ],
    }
}

fn decision(seat: usize, position: &str, key: &str, action: PreAction) -> PreDecision {
    PreDecision { seat, position: position.into(), key: key.into(), avail: first_in(), action }
}

#[test]
fn verdicts_follow_the_chart_frequency_of_the_chosen_action() {
    let f = |fold: f32, call: f32, raise: f32| [fold, call, raise, 1.0 - fold - call - raise];
    use PreAction::*;
    // The chart's main action, or one played at least half the time: Best.
    assert_eq!(verdict_of(&f(0.0, 0.0, 1.0), Raise), Verdict::Best);
    assert_eq!(verdict_of(&f(0.5, 0.0, 0.5), Fold), Verdict::Best);
    assert_eq!(verdict_of(&f(0.4, 0.3, 0.3), Fold), Verdict::Best);
    // Mixed in less often: by frequency.
    assert_eq!(verdict_of(&f(0.6, 0.0, 0.4), Raise), Verdict::Good);
    assert_eq!(verdict_of(&f(0.85, 0.0, 0.15), Raise), Verdict::Good);
    assert_eq!(verdict_of(&f(0.86, 0.0, 0.14), Raise), Verdict::Inaccuracy);
    assert_eq!(verdict_of(&f(0.95, 0.0, 0.05), Raise), Verdict::Inaccuracy);
    assert_eq!(verdict_of(&f(0.96, 0.0, 0.04), Raise), Verdict::Mistake);
    assert_eq!(verdict_of(&f(0.99, 0.0, 0.01), Raise), Verdict::Mistake);
    assert_eq!(verdict_of(&f(0.995, 0.0, 0.005), Raise), Verdict::Blunder);
    // Never played: Blunder, even next to an action the chart never plays either.
    assert_eq!(verdict_of(&f(1.0, 0.0, 0.0), Raise), Verdict::Blunder);
    assert_eq!(verdict_of(&f(1.0, 0.0, 0.0), AllIn), Verdict::Blunder);
}

#[test]
fn hero_decisions_are_graded_against_the_built_in_charts() {
    let charts = ChartSet::builtin(6);
    // UTG (seat 3) first in: aces raise, 72o folds.
    let raise_aa = [decision(3, "UTG", ">UTG", PreAction::Raise)];
    let g = grade(&charts, &raise_aa, 3, cards("Ah As"));
    assert_eq!(g.len(), 1);
    assert_eq!((g[0].decision, g[0].class, g[0].chosen), (0, 0, PreAction::Raise));
    assert_eq!(g[0].verdict, Some(Verdict::Best));
    assert_eq!(g[0].chart_action(), Some(PreAction::Raise));
    assert!(g[0].chosen_freq().unwrap() > 0.99);
    let raise_72 = grade(&charts, &raise_aa, 3, cards("7h 2c"));
    assert_eq!(raise_72[0].verdict, Some(Verdict::Blunder));
    assert_eq!(raise_72[0].chart_action(), Some(PreAction::Fold));
    let fold_72 = grade(&charts, &[decision(3, "UTG", ">UTG", PreAction::Fold)], 3, cards("7h 2c"));
    assert_eq!(fold_72[0].verdict, Some(Verdict::Best));
    // Only the hero's decisions, with their index in the hand.
    let line = [
        decision(3, "UTG", ">UTG", PreAction::Fold),
        decision(4, "HJ", ">HJ", PreAction::Raise),
        decision(0, "BTN", "HJ:R>BTN", PreAction::Fold),
    ];
    let g = grade(&charts, &line, 4, cards("Kd Kc"));
    assert_eq!(g.iter().map(|g| g.decision).collect::<Vec<_>>(), vec![1]);
    assert_eq!(g[0].verdict, Some(Verdict::Best));
    assert!(grade(&charts, &line, 2, cards("Kd Kc")).is_empty());
}

#[test]
fn spots_without_a_chart_are_not_graded() {
    let empty = ChartSet { charts: HashMap::new(), players: 6 };
    let g = grade(&empty, &[decision(3, "UTG", ">UTG", PreAction::Raise)], 3, cards("Ah As"));
    assert_eq!((g[0].chart, g[0].verdict, g[0].chosen_freq(), g[0].chart_action()), (None, None, None, None));
    // A chart set covers some spots and not others.
    let charts = ChartSet::builtin(6);
    let odd = decision(3, "UTG", "UTG:C HJ:C CO:C BTN:C SB:C>BB", PreAction::Passive);
    assert_eq!(grade(&charts, &[odd], 3, cards("Ah As"))[0].verdict, None);
}

/// The grade a frequency should get, on the chart's own four decimals.
fn by_decimals(freqs: &Freqs, chosen: PreAction) -> Verdict {
    let round = |f: f32| (f as f64 * 10_000.0).round() as i64;
    let (f, top) = (round(freqs[chosen.index()]), freqs.iter().copied().map(round).max().unwrap());
    match f {
        _ if f >= 5000 || (f > 0 && f == top) => Verdict::Best,
        1500.. => Verdict::Good,
        500.. => Verdict::Inaccuracy,
        100.. => Verdict::Mistake,
        _ => Verdict::Blunder,
    }
}

/// A frequency right at a limit reaches it, also after the chart arithmetic
/// (class averages, what's left over for folding, remapping), which leaves
/// 0.15 at 0.14999999: in a user's chart, and for every spot, hand and action
/// of the built-in ones.
#[test]
fn limits_hold_through_the_chart_arithmetic() {
    use PreAction::*;
    let text = "[>UTG]\nraise: 77:0.15, KJo:0.05, A7o:0.01, 66:0.85\ncall: KJo:0.8, A7o:0.98\n";
    let own = ChartSet::parse(text, 6).unwrap();
    let verdict = |charts: &ChartSet, hole: &str, a: PreAction| {
        grade(charts, &[decision(3, "UTG", ">UTG", a)], 3, cards(hole))[0].verdict.unwrap()
    };
    assert_eq!(verdict(&own, "7h 7c", Raise), Verdict::Good);
    assert_eq!(verdict(&own, "Kh Jc", Raise), Verdict::Inaccuracy);
    assert_eq!(verdict(&own, "Kh Jc", Fold), Verdict::Good);
    assert_eq!(verdict(&own, "Ah 7c", Raise), Verdict::Mistake);
    assert_eq!(verdict(&own, "Ah 7c", Fold), Verdict::Mistake);
    assert_eq!(verdict(&own, "6h 6c", Fold), Verdict::Good);
    let mut at_limits = 0;
    for players in [2, 6, 9] {
        let charts = ChartSet::builtin(players);
        for key in charts.charts.keys() {
            for class in 0..holdem::combo::NUM_CLASSES {
                let (f, _) = charts.freqs(key, class, &first_in());
                for a in PreAction::ALL {
                    let x = (f[a.index()] as f64 * 10_000.0).round() as i64;
                    at_limits += [100, 500, 1500].contains(&x) as usize;
                    assert_eq!(verdict_of(&f, a), by_decimals(&f, a), "{players} {key} {class} {a:?} {f:?}");
                    // What a chart never plays is 0, not a rounding error.
                    assert!(f[a.index()] == 0.0 || f[a.index()] > FREQ_EPS, "{players} {key} {class} {f:?}");
                }
            }
        }
    }
    assert!(at_limits > 500, "{at_limits} frequencies at a limit");
}

/// Grades saved one step too low at a limit are put right when read back;
/// the others don't change, and ungraded decisions stay so.
#[test]
fn saved_grades_get_the_verdict_of_their_frequencies() {
    let saved = |chart: Option<Freqs>, verdict| PreflopGrade {
        decision: 0,
        class: 0,
        chosen: PreAction::Raise,
        chart,
        verdict,
    };
    let old = saved(Some([0.85, 0.0, 0.149_999_99, 0.0]), Some(Verdict::Inaccuracy));
    assert_eq!(old.regraded().verdict, Some(Verdict::Good));
    let fine = saved(Some([0.86, 0.0, 0.14, 0.0]), Some(Verdict::Inaccuracy));
    assert_eq!(fine.clone().regraded(), fine);
    assert_eq!(saved(None, None).regraded(), saved(None, None));
}

/// Grades survive a save (JSON) unchanged.
#[test]
fn grades_round_trip_through_json() {
    let charts = ChartSet::builtin(6);
    let g = grade(&charts, &[decision(3, "UTG", ">UTG", PreAction::Passive)], 3, cards("Jh Td"));
    let text = serde_json::to_string(&g).unwrap();
    let back: Vec<PreflopGrade> = serde_json::from_str(&text).unwrap();
    assert_eq!(back, g);
}

proptest! {
    /// Choosing an action the chart plays more never grades worse, and any
    /// frequencies (even nonsense ones) give a verdict without panicking.
    #[test]
    fn more_frequent_actions_never_grade_worse(
        w in proptest::array::uniform4(0u32..1000),
        chosen in 0usize..4,
        boost in 0u32..1000,
    ) {
        let total: u32 = w.iter().sum::<u32>().max(1);
        let f: Freqs = std::array::from_fn(|a| w[a] as f32 / total as f32);
        let mut more = w;
        more[chosen] += boost;
        let total_more: u32 = more.iter().sum::<u32>().max(1);
        let g: Freqs = std::array::from_fn(|a| more[a] as f32 / total_more as f32);
        let a = PreAction::ALL[chosen];
        prop_assert!(verdict_of(&g, a) <= verdict_of(&f, a), "{:?} {:?} -> {:?} {:?}", f, g, verdict_of(&f, a), verdict_of(&g, a));
    }

    #[test]
    fn odd_frequencies_never_panic(f in proptest::array::uniform4(proptest::num::f32::ANY), chosen in 0usize..4) {
        let _ = verdict_of(&f, PreAction::ALL[chosen]);
    }
}
