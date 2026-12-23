//! A hand's preflop line, decision by decision, for reviews and exports:
//! what the charts do at each spot (for the whole range that gets there and
//! for the hand actually held), and the hero's grades.
//!
//! Everything comes from the hand itself and the charts it was played by, so
//! it needs no solver: it's there as soon as the hand is over, also for
//! hands that ended before the flop.

use crate::fmt::{action_label, ActionContext};
use crate::hand::LiveHand;
use crate::preflop_grade::PreflopGrade;
use crate::review::Verdict;
use crate::scoring::rng_action;
use crate::study::{class_mix, PreflopNode};
use holdem::game::ActionRecord;
use holdem::{Chips, HandClass, Street};

/// One preflop decision of a hand, by any player.
#[derive(Clone, Debug, PartialEq)]
pub struct LineDecision {
    /// Index in the hand's preflop decisions.
    pub index: usize,
    /// Index of the action in the hand's history (and of its random number).
    pub history_index: usize,
    /// The chart spot, e.g. `UTG:R HJ:C>BTN`.
    pub key: String,
    /// What the charts do here; where no chart covers the spot, the rules
    /// the table plays by instead.
    pub node: PreflopNode,
    /// Whether a chart covers the spot.
    pub charted: bool,
    /// The action taken (index into `node.actions`).
    pub taken: Option<usize>,
    /// Pot before the action, and what there was to call.
    pub pot: Chips,
    pub to_call: Chips,
    /// Class of the hand actually held (grid index).
    pub class: usize,
    /// The strategy for that hand over `node.actions`. For a graded
    /// decision, the frequencies it was graded with.
    pub mix: Vec<f32>,
    /// The hero's grade (`None` for the other players).
    pub grade: Option<PreflopGrade>,
    /// The hero's hand was graded with other frequencies than the charts
    /// have now (they were changed since).
    pub charts_changed: bool,
}

impl LineDecision {
    pub fn seat(&self) -> usize {
        self.node.seat
    }

    /// The action taken, e.g. "Raise to 2.5bb".
    pub fn label(&self) -> &str {
        self.taken.map_or("?", |t| &self.node.labels[t])
    }

    /// How often the strategy takes the action with the hand held.
    pub fn taken_freq(&self) -> Option<f32> {
        self.taken.map(|t| self.mix[t])
    }

    /// The strategy's most frequent action with the hand held.
    pub fn main_action(&self) -> usize {
        (0..self.mix.len()).max_by(|&a, &b| self.mix[a].total_cmp(&self.mix[b])).unwrap_or(0)
    }

    pub fn verdict(&self) -> Option<Verdict> {
        self.grade.as_ref()?.verdict
    }

    /// The action the hero's random number `roll` (0-99) picks from the mix.
    pub fn rng_pick(&self, roll: u8) -> usize {
        rng_action(&self.mix, roll)
    }

    /// Whether the hand held gets here when it's played by the charts.
    pub fn in_range(&self) -> bool {
        self.node.grid[self.class].is_some()
    }

    /// What came before, e.g. "UTG raises · HJ calls"; `actor` is who acts
    /// ("you", "BTN").
    pub fn before(&self, actor: &str) -> String {
        match line_words(&self.key) {
            Some(words) => words,
            None if self.index == 0 => "first to act".into(),
            None => format!("folded to {actor}"),
        }
    }

    /// What a grade says about the charts' frequency of the choice, e.g.
    /// "the chart does this 30% of the time here (mostly: Call 1.5bb)".
    pub fn grade_text(&self) -> String {
        let Some(f) = self.grade.as_ref().and_then(|g| g.chosen_freq()) else {
            return "not graded: no chart covers this spot (only rough fallback rules)".into();
        };
        let top = self.mix.iter().copied().fold(0.0f32, f32::max);
        let main = &self.node.labels[self.main_action()];
        if f <= 0.0 {
            format!("the chart never does this here ({main} instead)")
        } else if f >= 0.995 {
            "the chart always does this here".into()
        } else if f < top - 1e-6 {
            format!("the chart does this {} of the time here (mostly: {main})", freq_text(f))
        } else if self.mix.iter().filter(|&&x| x >= top - 1e-6).count() > 1 {
            format!("the chart does this {} of the time here, as often as anything else", freq_text(f))
        } else {
            format!("the chart does this {} of the time here, its main action", freq_text(f))
        }
    }
}

/// A frequency in whole percent, without rounding a rare action to 0%.
pub fn freq_text(f: f32) -> String {
    let p = 100.0 * f;
    if p > 0.0 && p < 0.5 {
        "under 1%".into()
    } else {
        format!("{p:.0}%")
    }
}

/// The line before a spot key's decision in words: `"UTG:R HJ:C>BTN"` gives
/// `"UTG raises · HJ calls"` (a call before any raise is a limp). `None`
/// when everyone before folded (keys leave those out), or nobody acted.
pub fn line_words(key: &str) -> Option<String> {
    let before = key.split_once('>').map_or("", |(b, _)| b);
    let mut raised = false;
    let words: Vec<String> = before
        .split_whitespace()
        .map(|t| {
            let (pos, code) = t.rsplit_once(':').unwrap_or((t, ""));
            let verb = match code {
                "R" => "raises",
                "C" if raised => "calls",
                "C" => "limps",
                "A" => "goes all-in",
                "F" => "folds",
                _ => "acts",
            };
            raised |= matches!(code, "R" | "A");
            format!("{pos} {verb}")
        })
        .collect();
    (!words.is_empty()).then(|| words.join(" · "))
}

/// The hand's preflop actions, with their index in its history: one for
/// each of its preflop decisions.
fn records(hand: &LiveHand) -> impl Iterator<Item = (usize, &ActionRecord)> {
    hand.state.history.iter().enumerate().filter(|(_, r)| r.street == Street::Preflop)
}

fn context(hand: &LiveHand, rec: &ActionRecord) -> ActionContext {
    ActionContext {
        to_call: rec.to_call_before,
        pot: rec.pot_before,
        all_in_to: hand.state.starting_stacks[rec.player],
        facing_bet: true,
        preflop: true,
    }
}

/// The action a preflop grade is for ("Raise to 2.5bb"), without working
/// out the whole line.
pub fn grade_label(hand: &LiveHand, g: &PreflopGrade) -> String {
    records(hand)
        .nth(g.decision)
        .map(|(_, rec)| action_label(rec.action, &context(hand, rec)))
        .unwrap_or_default()
}

/// Every preflop decision of the hand, in order.
pub fn preflop_line(hand: &LiveHand) -> Vec<LineDecision> {
    let charts = hand.charts();
    let st = &hand.state;
    let mut out = Vec::with_capacity(hand.preflop.len());
    for (i, (d, (history_index, rec))) in hand.preflop.iter().zip(records(hand)).enumerate() {
        let ctx = context(hand, rec);
        let node = PreflopNode::at(charts, &hand.preflop[..i], d, &ctx);
        let hole = st.hole[d.seat];
        let class = HandClass::of_cards(hole[0], hole[1]).grid_index();
        let (now, charted) = charts.freqs(&d.key, class, &d.avail);
        let now = class_mix(&now, &node.choices);
        let grade = hand.preflop_grades().iter().find(|g| g.decision == i).cloned();
        let graded = grade.as_ref().and_then(|g| g.chart).map(|f| class_mix(&f, &node.choices));
        let charts_changed = match (&grade, &graded) {
            (None, _) => false,
            (Some(_), None) => charted,
            (Some(_), Some(m)) => !charted || m.iter().zip(&now).any(|(a, b)| (a - b).abs() > 1e-3),
        };
        out.push(LineDecision {
            index: i,
            history_index,
            key: d.key.clone(),
            charted,
            taken: node.choices.iter().position(|&a| a == d.action),
            pot: rec.pot_before,
            to_call: rec.to_call_before,
            class,
            mix: graded.unwrap_or(now),
            grade,
            charts_changed,
            node,
        });
    }
    out
}

#[cfg(test)]
mod tests;
