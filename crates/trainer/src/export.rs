//! Exports a finished hand for sharing: the setup (table, stacks, rake,
//! bet sizes, solver settings), the hand history, what the charts say about
//! the preflop decisions, and what the solver says about every decision on
//! the hand's line after the flop.
//!
//! [`hand_markdown`] is meant to be pasted to a person or an AI for review;
//! [`hand_json`] carries the same plus the solver's per-combo data.

use crate::config::{FlopMode, SolverBackend, TrainerConfig, VillainRange};
use crate::fmt::{action_verb, bb, ActionContext, BB};
use crate::hand::LiveHand;
use crate::nodes::{card_text, combo_text, range_notation, LineNode, StreetSolve};
use crate::preflop_line::{preflop_line, LineDecision};
use crate::review::{DecisionReview, Variant};
use holdem::combo::{combo_index, HandClass, COMBO_CLASS};
use holdem::{Action, BetMenu, Card, Chips, HandState, PostflopMenu, Street};
use serde_json::{json, Value};
use std::fmt::Write;
use std::sync::Arc;

/// What to put in a Markdown export.
#[derive(Clone, Copy, Debug)]
pub struct ExportOptions {
    /// Per hand class strategy of the acting player at each of the hero's
    /// decisions (long, but complete).
    pub class_strategies: bool,
    /// Reveal the opponents' hole cards (always shown when they reached
    /// showdown).
    pub reveal_cards: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        ExportOptions { class_strategies: false, reveal_cards: true }
    }
}

fn signed_bb(chips: Chips) -> String {
    if chips >= 0 {
        format!("+{}", bb(chips))
    } else {
        format!("−{}", bb(-chips))
    }
}

fn ev_bb(chips: f32) -> String {
    let v = chips / BB as f32;
    if v.abs() < 0.005 {
        "0.00bb".into()
    } else if v > 0.0 {
        format!("+{v:.2}bb")
    } else {
        format!("−{:.2}bb", -v)
    }
}

fn bb_abs(chips: f32) -> String {
    format!("{:.2}bb", chips.abs() / BB as f32)
}

fn combos_text(c: f32) -> String {
    if c < 0.995 {
        format!("{c:.2}")
    } else {
        format!("{c:.1}")
    }
}

fn pct(x: f64) -> String {
    format!("{:.1}%", 100.0 * x)
}

fn cards_text(cards: &[Card]) -> String {
    cards.iter().map(|&c| card_text(c)).collect::<Vec<_>>().join(" ")
}

fn table_name(n: usize) -> String {
    match n {
        2 => "Heads-up".into(),
        n => format!("{n}-max"),
    }
}

/// "BTN (Hero)" / "BB (Fish)".
fn who(hand: &LiveHand, seat: usize) -> String {
    let pos = hand.state.position_name(seat);
    if seat == hand.hero {
        format!("{pos} (Hero)")
    } else {
        match &hand.profiles[seat] {
            Some(p) => format!("{pos} ({})", p.name),
            None => pos.to_string(),
        }
    }
}

fn sizes(v: &[holdem::BetSize]) -> String {
    if v.is_empty() {
        "none".into()
    } else {
        v.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")
    }
}

fn postflop_sizes(m: &PostflopMenu) -> String {
    streets_sizes(m, &[Street::Flop, Street::Turn, Street::River])
}

fn streets_sizes(m: &PostflopMenu, streets: &[Street]) -> String {
    streets
        .iter()
        .map(|&s| {
            let z = m.street(s);
            format!("{} bet {} / raise {}", s.name(), sizes(&z.bet), sizes(&z.raise))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// One-paragraph description of the bet sizes.
pub fn menu_text(m: &BetMenu) -> String {
    let p = &m.preflop;
    let reraises: Vec<String> = p.reraise_mult.iter().map(|x| format!("{x}x")).collect();
    let mut s = format!(
        "Preflop: open {}, raise over a limper {}, re-raises {} (then all-in){}. Postflop: {}; at most {} bets + raises per street",
        bb((p.open_bb * BB as f64).round() as Chips),
        bb((p.iso_bb * BB as f64).round() as Chips),
        if reraises.is_empty() { "none".to_string() } else { reraises.join(", ") },
        if p.allow_limp { ", limping allowed" } else { ", no open-limping" },
        postflop_sizes(&m.postflop),
        m.postflop.max_raises,
    );
    if m.postflop.add_allin_threshold > 0.0 {
        let _ = write!(s, "; all-in offered when it's at most {}× the pot", m.postflop.add_allin_threshold);
    }
    s.push('.');
    s
}

/// The solver settings, in words.
pub fn solver_text(cfg: &TrainerConfig) -> String {
    let s = &cfg.solver;
    let flop = match s.flop_mode {
        FlopMode::Exact => "flop solves deal every turn and river card".to_string(),
        FlopMode::Fast => format!(
            "flop solves deal every turn card and sample {} river cards (fast mode, approximate)",
            s.flop_river_samples
        ),
    };
    let villain = match s.villain_range {
        VillainRange::Gto => "Opponents' ranges come from the GTO preflop charts for their line",
        VillainRange::Actual => "Opponents' ranges come from what their AI style actually plays preflop",
        VillainRange::Both => "Solved twice: with GTO chart ranges and with the AI styles' actual ranges",
    };
    format!(
        "Discounted CFR. Heads-up pots: full game tree, solved to {}% of the pot exploitability (max {} iterations); {flop}, with simplified later-street sizes inside flop solves ({}). Each street is re-solved when it's dealt, from the ranges the previous street narrowed to; rarely reached spots are re-solved with widened ranges. 3-way pots: approximate 3-player CFR ({} turn × {} river samples, {}). {villain}{}.",
        s.target_exploitability_pct,
        s.max_iterations,
        streets_sizes(&s.flop_future_menu, &[Street::Turn, Street::River]),
        s.multiway_turn_samples,
        s.multiway_river_samples,
        if s.multiway_exact_removal { "exact card removal between opponents" } else { "opponents treated as independent" },
        if s.backend == SolverBackend::Cpu { "" } else { "; GPU allowed" },
    )
}

/// Seats in the order they act preflop... listed from the button's left.
fn seat_order(st: &HandState) -> Vec<usize> {
    let n = st.num_players();
    (1..=n).map(|k| (st.button + k) % n).collect()
}

/// Pot and stacks at the start of `street`.
fn street_start(st: &HandState, street: Street) -> (Chips, Vec<Chips>) {
    crate::review::street_start(st, street)
}

/// The hand history in a plain, standard layout.
fn history_text(hand: &LiveHand, reveal: bool) -> String {
    let st = &hand.state;
    let mut out = String::new();
    let showdown = hand.settlement().filter(|s| s.showdown);
    for seat in seat_order(st) {
        let mut line = format!("{}: {} stack", who(hand, seat), bb(st.starting_stacks[seat]));
        if seat == hand.hero {
            let _ = write!(line, " — dealt {}", cards_text(&st.hole[seat]));
        }
        out.push_str(&line);
        out.push('\n');
    }
    let _ = writeln!(
        out,
        "Blinds: {} {} / {} {}",
        st.position_name(st.sb_seat()),
        bb(st.config.small_blind),
        st.position_name(st.bb_seat()),
        bb(st.config.big_blind)
    );
    let mut street = None;
    for rec in &st.history {
        if Some(rec.street) != street {
            street = Some(rec.street);
            let (pot, stacks) = street_start(st, rec.street);
            out.push('\n');
            if rec.street == Street::Preflop {
                let _ = writeln!(out, "*** PREFLOP *** (pot {})", bb(pot));
            } else {
                let board = &st.board[..rec.street.board_len()];
                let live: Vec<usize> = crate::review::in_hand_at(st, rec.street);
                let eff = effective(&live, &stacks);
                let _ = writeln!(
                    out,
                    "*** {} *** {} (pot {}, {} players, effective stack {}, SPR {:.1})",
                    rec.street.name().to_uppercase(),
                    cards_text(board),
                    bb(pot),
                    live.len(),
                    bb(eff),
                    eff as f64 / pot.max(1) as f64
                );
            }
        }
        let ctx = ActionContext {
            to_call: if rec.action == Action::Call { rec.put_in } else { rec.to_call_before },
            pot: rec.pot_before,
            all_in_to: if rec.all_in { 0 } else { Chips::MAX },
            facing_bet: rec.street == Street::Preflop || rec.to_call_before > 0,
            preflop: rec.street == Street::Preflop,
        };
        let _ = writeln!(out, "{} {}", who(hand, rec.player), action_verb(rec.action, &ctx));
    }
    // Board cards dealt after the betting ended (all-in runouts).
    let shown = street.map_or(0, |s| s.board_len());
    if st.board.len() > shown {
        let _ = writeln!(out, "\nBoard run out: {}", cards_text(&st.board));
    }
    out.push('\n');
    if let Some(sd) = &showdown {
        out.push_str("*** SHOWDOWN ***\n");
        for p in st.players_in_hand() {
            let cat = sd.hand_values[p].map(holdem::HandCategory::of).map(|c| c.name()).unwrap_or("");
            let _ = writeln!(out, "{} shows {} ({cat})", who(hand, p), cards_text(&st.hole[p]));
        }
    }
    if let Some(s) = hand.settlement() {
        for p in 0..st.num_players() {
            if s.payouts[p] > 0 {
                let _ = writeln!(out, "{} collects {}", who(hand, p), bb(s.payouts[p]));
            }
        }
        if s.rake > 0 {
            let _ = writeln!(out, "Rake: {}", bb(s.rake));
        }
        let _ = writeln!(out, "Result for Hero: {}", signed_bb(s.net[hand.hero]));
    }
    if reveal {
        let hidden: Vec<String> = (0..st.num_players())
            .filter(|&p| {
                p != hand.hero && showdown.as_ref().is_none_or(|_| !st.players_in_hand().contains(&p))
            })
            .filter(|&p| st.board.len() >= 3 && crate::review::in_hand_at(st, Street::Flop).contains(&p))
            .map(|p| format!("{} {}", who(hand, p), cards_text(&st.hole[p])))
            .collect();
        if !hidden.is_empty() {
            let _ = writeln!(
                out,
                "Opponents' cards (not shown at the table, revealed for review): {}",
                hidden.join(", ")
            );
        }
    }
    out
}

fn effective(live: &[usize], stacks: &[Chips]) -> Chips {
    let mut s: Vec<Chips> = live.iter().map(|&p| stacks[p]).collect();
    s.sort_unstable();
    if s.len() >= 2 {
        s[s.len() - 2]
    } else {
        s.first().copied().unwrap_or(0)
    }
}

fn mix_text(labels: &[String], freq: &[f64]) -> String {
    labels
        .iter()
        .zip(freq)
        .filter(|(_, &f)| f >= 0.0005)
        .map(|(l, &f)| format!("{l} {}", pct(f)))
        .collect::<Vec<_>>()
        .join(" · ")
}

/// Markdown for one decision node.
fn node_markdown(
    out: &mut String,
    hand: &LiveHand,
    s: &StreetSolve,
    node: &LineNode,
    decision: Option<&DecisionReview>,
    opts: ExportOptions,
) {
    let seat = node.seat;
    let hero = seat == hand.hero;
    let range = node.range_strategy();
    let hole = hand.state.hole[seat];
    let combo = combo_index(hole[0], hole[1]);
    let row = node.combo_row(combo);
    let taken = node.taken.map(|t| node.labels[t].clone()).unwrap_or_else(|| "?".into());
    let _ = writeln!(
        out,
        "\n#### {} to act — {}",
        who(hand, seat),
        if node.history.is_empty() {
            "first to act on this street".to_string()
        } else {
            format!("after {}", node.history)
        }
    );
    let _ = writeln!(
        out,
        "Pot {}{}.",
        bb(node.pot),
        if node.to_call > 0 { format!(", {} to call", bb(node.to_call)) } else { String::new() }
    );
    if hero {
        if let Some(d) = decision {
            let grade = format!("{} {}", d.verdict.symbol(), d.verdict.label());
            let loss = if d.ev_loss > 0.0 {
                format!(
                    "loses {} ({:.1}% of the pot) against {}",
                    bb_abs(d.ev_loss),
                    d.ev_loss_pct,
                    d.labels[d.best]
                )
            } else {
                "no EV lost".to_string()
            };
            let _ =
                writeln!(out, "Hero holds {} and chose **{}** — {grade}: {loss}.", combo_text(combo), taken);
        }
        let _ = writeln!(
            out,
            "\n| Action | Solver mix for {} | EV for {} | Whole range |",
            combo_text(combo),
            combo_text(combo)
        );
        out.push_str("|---|---|---|---|\n");
        for a in 0..node.actions.len() {
            let mut mark = String::new();
            if node.taken == Some(a) {
                mark.push_str(" ← chosen");
            }
            if let Some(d) = decision {
                if d.best == a {
                    mark.push_str(" ★ best");
                }
            }
            let (f, e) = row.as_ref().map_or((0.0, 0.0), |r| (r.mix[a] as f64, r.ev[a]));
            let _ =
                writeln!(out, "| {}{mark} | {} | {} | {} |", node.labels[a], pct(f), ev_bb(e), pct(range[a]));
        }
        if let Some(d) = decision {
            if d.spot.categories.len() == d.actions.len() {
                let roll = hand.roll(d.spot.history_index);
                let pick = crate::scoring::rng_action(&d.hero_strategy, roll);
                let _ = writeln!(
                    out,
                    "\nRandom number at this decision: {roll:02} → the solver's mix plays {}.",
                    d.labels[pick]
                );
            }
        }
    } else {
        let _ = writeln!(out, "{} chose **{taken}**.", who(hand, seat));
        let _ = writeln!(
            out,
            "Solver strategy for {}'s whole range: {}.",
            hand.state.position_name(seat),
            mix_text(&node.labels, &range)
        );
        if let Some(r) = row.as_ref().filter(|_| shows_cards(hand, seat, opts)) {
            let mix: Vec<f64> = r.mix.iter().map(|&x| x as f64).collect();
            let deviation = node.taken.is_some_and(|t| r.mix[t] < 0.1);
            let _ = writeln!(
                out,
                "Their actual hand {}: {} (EV {}){}.",
                combo_text(combo),
                mix_text(&node.labels, &mix),
                ev_bb(r.mixed_ev),
                if deviation {
                    " — the solver rarely takes the action they chose with it (a deviation)"
                } else {
                    ""
                }
            );
        }
    }
    let class = COMBO_CLASS[combo] as usize;
    let classes = node.class_strategies(&s.board);
    if let Some(c) = classes[class].as_ref().filter(|_| shows_cards(hand, seat, opts)) {
        let mix: Vec<f64> = c.freq.iter().map(|&x| x as f64).collect();
        let _ = writeln!(
            out,
            "Hand class {} ({} combos in range): {}.",
            HandClass::from_grid_index(class),
            combos_text(c.combos),
            mix_text(&node.labels, &mix)
        );
    }
    let fr: Vec<String> = node
        .reach_fraction
        .iter()
        .enumerate()
        .map(|(i, f)| format!("{} {:.0}%", s.names[i], 100.0 * f))
        .collect();
    let _ = writeln!(out, "Share of each street-start range reaching this point: {}.", fr.join(", "));
    if node.resolved {
        out.push_str("This spot was re-solved from here because the line is rarely reached.\n");
    }
    if hero && opts.class_strategies {
        out.push_str("\nStrategy by hand class (combos in range: mix):\n```\n");
        for (g, c) in classes.iter().enumerate() {
            let Some(c) = c else { continue };
            let parts: Vec<String> = node
                .labels
                .iter()
                .zip(&c.freq)
                .filter(|(_, &f)| f >= 0.005)
                .map(|(l, &f)| format!("{l} {:.0}%", 100.0 * f))
                .collect();
            let _ = writeln!(
                out,
                "{:<4} {:>5.2}: {}",
                HandClass::from_grid_index(g).to_string(),
                c.combos,
                parts.join(", ")
            );
        }
        out.push_str("```\n");
    }
}

fn street_markdown(
    out: &mut String,
    hand: &LiveHand,
    s: &StreetSolve,
    decisions: &[DecisionReview],
    opts: ExportOptions,
) {
    let players: Vec<String> = s.seats.iter().map(|&p| who(hand, p)).collect();
    let _ = writeln!(
        out,
        "\n### {} {} — pot {}, {}",
        s.street.name(),
        cards_text(&s.board),
        bb(s.pot),
        players.join(" vs ")
    );
    let stacks: Vec<String> = s.names.iter().zip(&s.stacks).map(|(n, &c)| format!("{n} {}", bb(c))).collect();
    let _ = writeln!(
        out,
        "Stacks behind: {}. Solve {}: {:.2}% of the pot.",
        stacks.join(", "),
        if s.multiway { "convergence (3-way, approximate)" } else { "exploitability" },
        s.exploitability_pct
    );
    out.push_str("Ranges at the start of the street, as solved (players in acting order):\n");
    for (i, r) in s.ranges.iter().enumerate() {
        let w = r.to_dense();
        let _ = writeln!(
            out,
            "- {} ({} combos): `{}`",
            who(hand, s.seats[i]),
            combos_text(r.total()),
            range_notation(&w, &s.board)
        );
    }
    for n in &s.notes {
        let _ = writeln!(out, "- Note: {n}");
    }
    for node in &s.nodes {
        let d =
            decisions.iter().find(|d| d.variant == s.variant && d.spot.history_index == node.history_index);
        node_markdown(out, hand, s, node, d, opts);
    }
}

/// Whether an export shows a player's cards: the hero's, those shown down,
/// and with `reveal_cards` everyone's.
fn shows_cards(hand: &LiveHand, seat: usize, opts: ExportOptions) -> bool {
    seat == hand.hero
        || opts.reveal_cards
        || hand.settlement().is_some_and(|s| s.showdown) && !hand.state.folded[seat]
}

/// The preflop decisions against the charts: the hero's in full, and what
/// the opponents who entered the pot did.
fn preflop_markdown(out: &mut String, hand: &LiveHand, opts: ExportOptions) {
    let line = preflop_line(hand);
    let shown: Vec<&LineDecision> = line
        .iter()
        .filter(|d| d.seat() == hand.hero || d.taken.is_some_and(|t| d.node.actions[t] != Action::Fold))
        .collect();
    if shown.is_empty() {
        return;
    }
    out.push_str("\n## Preflop — against the charts\n\n");
    out.push_str("Preflop grades say how often the chart plays Hero's action with this hand (Best: its main action or at least half the time; Good ≥ 15%; Inaccuracy ≥ 5%; Mistake ≥ 1%; Blunder below). Charts have no EVs.\n");
    for d in shown {
        let hero = d.seat() == hand.hero;
        let class = HandClass::from_grid_index(d.class);
        let _ = writeln!(
            out,
            "\n#### {} to act — {}\nPot {}{}.",
            who(hand, d.seat()),
            d.before(&d.node.position),
            bb(d.pot),
            if d.to_call > 0 { format!(", {} to call", bb(d.to_call)) } else { String::new() }
        );
        if !d.charted && d.verdict().is_none() {
            out.push_str(
                "No chart covers this spot; the frequencies below are the rough rules the table plays by.\n",
            );
        }
        if hero {
            let _ = writeln!(
                out,
                "Hero holds {} ({class}) and chose **{}** — {}.",
                cards_text(&hand.state.hole[hand.hero]),
                d.label(),
                match d.verdict() {
                    Some(v) => format!("{} {}: {}", v.symbol(), v.label(), d.grade_text()),
                    None => d.grade_text(),
                }
            );
            let _ = writeln!(out, "\n| Action | Chart mix for {class} | Whole range |\n|---|---|---|");
            for (a, l) in d.node.labels.iter().enumerate() {
                let mark = if d.taken == Some(a) { " ← chosen" } else { "" };
                let _ = writeln!(
                    out,
                    "| {l}{mark} | {} | {} |",
                    pct(d.mix[a] as f64),
                    pct(d.node.range_strategy[a])
                );
            }
            if d.verdict().is_some() {
                let roll = hand.roll(d.history_index);
                let _ = writeln!(
                    out,
                    "\nRandom number at this decision: {roll:02} → the chart's mix plays {}.",
                    d.node.labels[d.rng_pick(roll)]
                );
            }
            if let Some(note) = d.charts_note() {
                let _ = writeln!(out, "\n{note}");
            }
            if opts.class_strategies {
                chart_classes(out, d);
            }
        } else {
            let _ = writeln!(out, "{} chose **{}**.", who(hand, d.seat()), d.label());
            let _ = writeln!(
                out,
                "Chart strategy for {}'s whole range: {}.",
                d.node.position,
                mix_text(&d.node.labels, &d.node.range_strategy)
            );
            if shows_cards(hand, d.seat(), opts) {
                let mix: Vec<f64> = d.mix.iter().map(|&x| x as f64).collect();
                let _ = writeln!(
                    out,
                    "Their actual hand {} ({class}): {}{}.",
                    cards_text(&hand.state.hole[d.seat()]),
                    mix_text(&d.node.labels, &mix),
                    if d.charted && d.taken_freq().is_some_and(|f| f < 0.1) {
                        " — the chart rarely takes the action they chose with it (a deviation)"
                    } else {
                        ""
                    }
                );
            }
        }
    }
}

/// Every hand's mix at a preflop decision.
fn chart_classes(out: &mut String, d: &LineDecision) {
    out.push_str("\nStrategy by hand (share in range: mix):\n```\n");
    for (g, c) in d.node.grid.iter().enumerate() {
        let Some(c) = c else { continue };
        let mix: Vec<String> = d
            .node
            .labels
            .iter()
            .zip(&c.strategy)
            .filter(|(_, &f)| f >= 0.005)
            .map(|(l, &f)| format!("{l} {:.0}%", 100.0 * f))
            .collect();
        let _ = writeln!(
            out,
            "{:<4} {:>3.0}%: {}",
            HandClass::from_grid_index(g).to_string(),
            100.0 * c.weight,
            mix.join(", ")
        );
    }
    out.push_str("```\n");
}

/// Decisions from a review that has no line data (hands saved by older
/// versions).
fn decision_markdown(out: &mut String, d: &DecisionReview) {
    let _ = writeln!(
        out,
        "\n#### {} — Hero to act{}",
        d.street,
        if d.history.is_empty() { String::new() } else { format!(" after {}", d.history) }
    );
    let _ = writeln!(
        out,
        "Board {}, pot {}. Hero holds {} and chose **{}** — {} {}.",
        cards_text(&d.board),
        bb(d.pot),
        combo_text(d.hero_combo),
        d.labels[d.chosen],
        d.verdict.symbol(),
        d.verdict.label()
    );
    out.push_str("\n| Action | Solver mix (Hero's hand) | EV | Whole range |\n|---|---|---|---|\n");
    for a in 0..d.actions.len() {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            d.labels[a],
            pct(d.hero_strategy[a] as f64),
            ev_bb(d.hero_ev[a]),
            pct(d.range_strategy[a])
        );
    }
}

/// The hand as Markdown, with the default options.
pub fn hand_markdown(hand: &LiveHand, cfg: &TrainerConfig) -> String {
    hand_markdown_with(hand, cfg, ExportOptions::default())
}

pub fn hand_markdown_with(hand: &LiveHand, cfg: &TrainerConfig, opts: ExportOptions) -> String {
    let st = &hand.state;
    let mut out = String::new();
    let _ = writeln!(out, "# Hand #{} — No-Limit Hold'em, review export\n", hand.id);
    out.push_str("Exported from Poker Trainer. Amounts are in big blinds (bb); EVs are measured from each decision on (folding = 0).\n\n");
    out.push_str("## Setup\n\n");
    let n = st.num_players();
    let _ = writeln!(
        out,
        "- **Game:** {} No-Limit Hold'em, blinds {}/{}{}",
        table_name(n),
        bb(st.config.small_blind),
        bb(st.config.big_blind),
        if st.config.ante > 0 { format!(", ante {}", bb(st.config.ante)) } else { String::new() }
    );
    let stacks: Vec<Chips> = st.starting_stacks.clone();
    let same = stacks.iter().all(|&s| s == stacks[0]);
    let _ = writeln!(
        out,
        "- **Stacks (depth):** {}",
        if same {
            format!("{} each", bb(stacks[0]))
        } else {
            seat_order(st)
                .iter()
                .map(|&p| format!("{} {}", who(hand, p), bb(stacks[p])))
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    let rake = if st.config.rake_rate > 0.0 {
        format!("{}% capped at {} (no flop, no drop)", 100.0 * st.config.rake_rate, bb(st.config.rake_cap))
    } else {
        "none".into()
    };
    let _ = writeln!(out, "- **Rake:** {rake}");
    let _ = writeln!(out, "- **Hero:** {} with {}", who(hand, hand.hero), cards_text(&st.hole[hand.hero]));
    let opps: Vec<String> =
        seat_order(st).into_iter().filter(|&p| p != hand.hero).map(|p| who(hand, p)).collect();
    let _ = writeln!(out, "- **Opponents (AI styles):** {}", opps.join(", "));
    let _ = writeln!(out, "- **Bet sizes:** {}", menu_text(hand.menu()));
    let _ = writeln!(out, "- **Solver:** {}", solver_text(cfg));
    out.push_str("\n## Hand history\n\n```\n");
    out.push_str(&history_text(hand, opts.reveal_cards));
    out.push_str("```\n");

    preflop_markdown(&mut out, hand, opts);

    let status = hand.review().map(|r| r.status());
    let streets: Vec<Arc<StreetSolve>> = hand.streets().unwrap_or_default();
    let Some(status) = status else {
        let _ = writeln!(
            out,
            "\n## Solver review\n\n{}",
            if hand.hero_saw_flop() {
                "The solver review was off for this hand."
            } else {
                "No postflop play to review (the hand ended preflop or without the hero)."
            }
        );
        return out;
    };
    // Summary of the hero's graded decisions.
    let variants: Vec<Variant> = {
        let mut v: Vec<Variant> =
            status.decisions.iter().map(|d| d.variant).chain(streets.iter().map(|s| s.variant)).collect();
        v.sort_by_key(|x| *x as u8);
        v.dedup();
        v
    };
    if !status.finished {
        let _ = writeln!(out, "\n(The review was still running: {}.)", status.stage);
    } else if status.cancelled {
        out.push_str("\n(The review was cut short before it finished.)\n");
    }
    if let Some(e) = &status.error {
        let _ = writeln!(out, "\nReview error: {e}");
    }
    for v in variants {
        let _ = writeln!(out, "\n## Solver review — {}\n", v.label());
        let ds: Vec<&DecisionReview> = status.decisions.iter().filter(|d| d.variant == v).collect();
        if !ds.is_empty() {
            out.push_str("Hero's decisions: ");
            let parts: Vec<String> = ds
                .iter()
                .map(|d| {
                    format!(
                        "{} {} ({} {}, −{})",
                        d.street,
                        d.labels[d.chosen],
                        d.verdict.symbol(),
                        d.verdict.label(),
                        bb_abs(d.ev_loss)
                    )
                })
                .collect();
            out.push_str(&parts.join("; "));
            out.push_str(".\n");
        }
        let vs: Vec<&Arc<StreetSolve>> = streets.iter().filter(|s| s.variant == v).collect();
        if vs.is_empty() {
            for d in ds {
                decision_markdown(&mut out, d);
            }
        } else {
            for s in vs {
                street_markdown(&mut out, hand, s, &status.decisions, opts);
            }
        }
    }
    let notes: Vec<&String> = status.notes.iter().collect();
    if !notes.is_empty() {
        out.push_str("\n## Notes\n\n");
        for n in notes {
            let _ = writeln!(out, "- {n}");
        }
    }
    out.push_str("\nPostflop grades: Best ≤ 1% of the pot lost · Good ≤ 3% · Inaccuracy ≤ 6% · Mistake ≤ 12% · Blunder > 12%.\n");
    out
}

fn action_json(a: Action) -> Value {
    match a {
        Action::Fold => json!("fold"),
        Action::Check => json!("check"),
        Action::Call => json!("call"),
        Action::Raise(to) => json!({ "raise_to_bb": to as f64 / BB as f64 }),
    }
}

fn node_json(hand: &LiveHand, s: &StreetSolve, node: &LineNode) -> Value {
    let hands: Vec<Value> = (0..node.hands.len())
        .map(|h| {
            let c = node.hands.combos[h] as usize;
            let mix: serde_json::Map<String, Value> =
                node.labels.iter().enumerate().map(|(a, l)| (l.clone(), json!((node.hands.freq(h, a) * 10000.0).round() / 10000.0))).collect();
            let ev: serde_json::Map<String, Value> = node
                .labels
                .iter()
                .enumerate()
                .map(|(a, l)| (l.clone(), json!(((node.hands.ev(h, a) / BB as f32) * 1000.0).round() / 1000.0)))
                .collect();
            json!({ "combo": combo_text(c).replace(['♣', '♦', '♥', '♠'], ""), "cards": holdem::combo::combo_to_string(c), "reach": node.hands.reach[h], "mix": mix, "ev_bb": ev })
        })
        .collect();
    let classes: Vec<Value> = node
        .class_strategies(&s.board)
        .into_iter()
        .enumerate()
        .filter_map(|(g, c)| {
            let c = c?;
            let mix: serde_json::Map<String, Value> =
                node.labels.iter().zip(&c.freq).map(|(l, &f)| (l.clone(), json!((f * 10000.0).round() / 10000.0))).collect();
            Some(json!({ "class": HandClass::from_grid_index(g).to_string(), "combos": c.combos, "mix": mix, "ev_bb": c.mixed_ev / BB as f32 }))
        })
        .collect();
    json!({
        "seat": node.seat,
        "player": who(hand, node.seat),
        "history_index": node.history_index,
        "line_before": node.history,
        "pot_bb": node.pot as f64 / BB as f64,
        "to_call_bb": node.to_call as f64 / BB as f64,
        "actions": node.labels,
        "taken": node.taken.map(|t| node.labels[t].clone()),
        "range_strategy": node.labels.iter().zip(node.range_strategy()).map(|(l, f)| (l.clone(), json!(f))).collect::<serde_json::Map<_, _>>(),
        "reach_fraction": node.reach_fraction,
        "resolved": node.resolved,
        "ranges": node.ranges.iter().map(|r| range_notation(&r.to_dense(), &s.board)).collect::<Vec<_>>(),
        "classes": classes,
        "hands": hands,
    })
}

/// A preflop decision against the charts.
fn preflop_json(hand: &LiveHand, d: &LineDecision) -> Value {
    let by_label = |f: &dyn Fn(usize) -> f64| -> serde_json::Map<String, Value> {
        let round = |x: f64| (x * 10000.0).round() / 10000.0;
        d.node.labels.iter().enumerate().map(|(a, l)| (l.clone(), json!(round(f(a))))).collect()
    };
    json!({
        "seat": d.seat(),
        "player": who(hand, d.seat()),
        "history_index": d.history_index,
        "spot": d.key,
        "charted": d.charted,
        // (Only known where the charts were saved with a grade.)
        "charts_changed": d.grade.as_ref().map(|_| d.charts_changed),
        "line_before": d.before(&d.node.position),
        "pot_bb": d.pot as f64 / BB as f64,
        "to_call_bb": d.to_call as f64 / BB as f64,
        "actions": d.node.labels,
        "taken": d.taken.map(|t| d.node.labels[t].clone()),
        "class": HandClass::from_grid_index(d.class).to_string(),
        "mix": by_label(&|a| d.mix[a] as f64),
        "range_strategy": by_label(&|a| d.node.range_strategy[a]),
        "grade": d.grade.as_ref().map(|g| json!({
            "verdict": g.verdict,
            "chosen_freq": g.chosen_freq(),
        })),
    })
}

/// The hand as JSON: setup, history, the preflop decisions against the
/// charts, graded decisions and the solver's per-combo data at every
/// decision on the line.
pub fn hand_json(hand: &LiveHand, cfg: &TrainerConfig) -> Value {
    let st = &hand.state;
    let status = hand.review().map(|r| r.status());
    let streets = hand.streets().unwrap_or_default();
    let history: Vec<Value> = st
        .history
        .iter()
        .map(|r| {
            json!({
                "street": r.street.name(),
                "seat": r.player,
                "player": who(hand, r.player),
                "action": action_json(r.action),
                "put_in_bb": r.put_in as f64 / BB as f64,
                "pot_before_bb": r.pot_before as f64 / BB as f64,
                "all_in": r.all_in,
            })
        })
        .collect();
    let seats: Vec<Value> = (0..st.num_players())
        .map(|p| {
            json!({
                "seat": p,
                "position": st.position_name(p),
                "hero": p == hand.hero,
                "style": hand.profiles[p].as_ref().map(|x| x.name.clone()),
                "stack_bb": st.starting_stacks[p] as f64 / BB as f64,
                "cards": cards_text(&st.hole[p]),
            })
        })
        .collect();
    json!({
        "format": "poker-trainer-hand/1",
        "hand": hand.id,
        "setup": {
            "players": st.num_players(),
            "small_blind_bb": st.config.small_blind as f64 / BB as f64,
            "big_blind_bb": 1.0,
            "rake_pct": 100.0 * st.config.rake_rate,
            "rake_cap_bb": st.config.rake_cap as f64 / BB as f64,
            "bet_sizes": menu_text(hand.menu()),
            "menu": hand.menu(),
            "solver": solver_text(cfg),
            "solver_settings": cfg.solver,
        },
        "seats": seats,
        "board": cards_text(&st.board),
        "history": history,
        "result_bb": hand.hero_net().map(|n| n as f64 / BB as f64),
        "history_text": history_text(hand, true),
        "preflop": preflop_line(hand).iter().map(|d| preflop_json(hand, d)).collect::<Vec<_>>(),
        "decisions": status.as_ref().map(|s| s.decisions.clone()).unwrap_or_default(),
        "notes": status.as_ref().map(|s| s.notes.clone()).unwrap_or_default(),
        "streets": streets.iter().map(|s| json!({
            "variant": s.variant.label(),
            "street": s.street.name(),
            "board": cards_text(&s.board),
            "players": s.seats.iter().map(|&p| who(hand, p)).collect::<Vec<_>>(),
            "pot_bb": s.pot as f64 / BB as f64,
            "stacks_bb": s.stacks.iter().map(|&c| c as f64 / BB as f64).collect::<Vec<_>>(),
            "ranges": s.ranges.iter().map(|r| range_notation(&r.to_dense(), &s.board)).collect::<Vec<_>>(),
            "exploitability_pct": s.exploitability_pct,
            "multiway": s.multiway,
            "notes": s.notes,
            "nodes": s.nodes.iter().map(|n| node_json(hand, s, n)).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    })
}

/// A file name for an export, e.g. `hand-0012.md`.
pub fn file_name(hand: &LiveHand, ext: &str) -> String {
    format!("hand-{:04}.{ext}", hand.id)
}
