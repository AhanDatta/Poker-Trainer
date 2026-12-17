//! Bet-size editor (from the setup screen's "Bet sizes" row).
//!
//! Edits the menu the table, the AI and every solve use, plus the simplified
//! turn/river sizes used inside flop solves. "Save settings" writes them to
//! the config file.

use crate::app::{App, Screen};
use crate::{theme, widgets};
use egui::{Key, RichText};
use holdem::menu::postflop_actions;
use holdem::{Action, BetMenu, BetSize, PostflopMenu, Range, Situation, Street};
use solver::{BettingState, ChanceMode, SolveConfig, Solver};
use trainer::fmt::{action_label, ActionContext, BB};
use trainer::TrainerConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Row {
    Open,
    Iso,
    Reraises,
    Limp,
    Bet(Street),
    Raise(Street),
    MaxRaises,
    AddAllin,
    FutureBet(Street),
}

pub const ROWS: [Row; 14] = [
    Row::Open,
    Row::Iso,
    Row::Reraises,
    Row::Limp,
    Row::Bet(Street::Flop),
    Row::Raise(Street::Flop),
    Row::Bet(Street::Turn),
    Row::Raise(Street::Turn),
    Row::Bet(Street::River),
    Row::Raise(Street::River),
    Row::MaxRaises,
    Row::AddAllin,
    Row::FutureBet(Street::Turn),
    Row::FutureBet(Street::River),
];

const ADD_ALLIN: [f64; 5] = [0.0, 1.0, 1.5, 2.0, 3.0];

/// Sizes of a reference heads-up single-raised pot's trees.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cost {
    turn_nodes: u64,
    flop_gb: f64,
}

pub struct SizesEditor {
    pub focus: Row,
    /// Text of each row's field (refreshed from the config unless edited).
    texts: Vec<String>,
    pub error: Option<String>,
    cost: Option<(String, Cost)>,
    default_cost: Option<Cost>,
}

impl Default for SizesEditor {
    fn default() -> Self {
        Self::new()
    }
}

fn sizes_text(v: &[BetSize]) -> String {
    if v.is_empty() {
        "none".into()
    } else {
        v.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")
    }
}

fn num(v: f64) -> String {
    let s = format!("{v:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Parses "33%, 75%, allin" (a plain number is a % of the pot for bets and
/// a multiple for raises).
pub fn parse_sizes(text: &str, raises: bool) -> Result<Vec<BetSize>, String> {
    let t = text.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("none") {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in t.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()) {
        let tok = if tok.parse::<f64>().is_ok() {
            if raises {
                format!("{tok}x")
            } else {
                format!("{tok}%")
            }
        } else {
            tok.to_string()
        };
        let size: BetSize = tok.parse().map_err(|e: holdem::ParseError| e.to_string())?;
        if !raises && matches!(size, BetSize::Mult(_)) {
            return Err("bets are a % of the pot (e.g. 75%) or allin; multiples (3x) are for raises".into());
        }
        out.push(size);
    }
    Ok(out)
}

impl SizesEditor {
    pub fn new() -> SizesEditor {
        SizesEditor {
            focus: Row::Open,
            texts: vec![String::new(); ROWS.len()],
            error: None,
            cost: None,
            default_cost: None,
        }
    }

    /// Current text of a text row (`None` for steppers).
    pub fn text(cfg: &TrainerConfig, row: Row) -> Option<String> {
        let m = &cfg.menu;
        Some(match row {
            Row::Open => num(m.preflop.open_bb),
            Row::Iso => num(m.preflop.iso_bb),
            Row::Reraises => {
                m.preflop.reraise_mult.iter().map(|x| format!("{}x", num(*x))).collect::<Vec<_>>().join(", ")
            }
            Row::Bet(s) => sizes_text(&m.postflop.street(s).bet),
            Row::Raise(s) => sizes_text(&m.postflop.street(s).raise),
            Row::FutureBet(s) => sizes_text(&cfg.solver.flop_future_menu.street(s).bet),
            _ => return None,
        })
    }

    /// Applies an edited text; `Err` keeps the old value.
    pub fn apply(cfg: &mut TrainerConfig, row: Row, text: &str) -> Result<(), String> {
        let bb = |t: &str, min: f64| -> Result<f64, String> {
            let v: f64 = t
                .trim()
                .trim_end_matches("bb")
                .trim()
                .parse()
                .map_err(|_| "enter a number of big blinds".to_string())?;
            if v < min || v > 50.0 {
                return Err(format!("must be between {min} and 50 big blinds"));
            }
            Ok(v)
        };
        let m = &mut cfg.menu;
        match row {
            Row::Open => m.preflop.open_bb = bb(text, 2.0)?,
            Row::Iso => m.preflop.iso_bb = bb(text, 2.0)?,
            Row::Reraises => {
                let mut v = Vec::new();
                for tok in text.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()) {
                    let x: f64 = tok
                        .trim_end_matches('x')
                        .parse()
                        .map_err(|_| format!("{tok:?}: use multiples like 3x"))?;
                    if !(1.5..=10.0).contains(&x) {
                        return Err("re-raise multiples must be between 1.5x and 10x".into());
                    }
                    v.push(x);
                }
                m.preflop.reraise_mult = v;
            }
            Row::Bet(s) => m.postflop.street_mut(s).bet = parse_sizes(text, false)?,
            Row::Raise(s) => m.postflop.street_mut(s).raise = parse_sizes(text, true)?,
            Row::FutureBet(s) => cfg.solver.flop_future_menu.street_mut(s).bet = parse_sizes(text, false)?,
            _ => {}
        }
        Ok(())
    }

    fn help(row: Row) -> &'static str {
        match row {
            Row::Open => "First raise when nobody has limped. The built-in preflop charts were solved with 2.5bb opens; with other sizes the AI and the review still use the charts' frequencies.",
            Row::Iso => "Raise over one limper; each extra limper adds 1bb.",
            Row::Reraises => "Re-raise sizes as multiples of the current bet: the 3-bet, then the 4-bet. Beyond the listed levels only all-in remains.",
            Row::Limp => "Whether players may open by calling the big blind.",
            Row::Bet(_) => "Bet sizes when nobody has bet yet on this street, as % of the pot (e.g. 33%, 75%, 150% for an overbet), or allin. Separate several with commas.",
            Row::Raise(_) => "Raise sizes facing a bet: multiples of the bet (3x), % of the pot after calling (100%), or allin.",
            Row::MaxRaises => "Bets plus raises allowed on one street; after that only fold or call remain.",
            Row::AddAllin => "Also offer all-in when it's at most this many times the pot.",
            Row::FutureBet(_) => "Flop solves use one bet size (plus all-in) on the turn and river to stay in memory. Reviews and study mode re-solve the turn and river with the full sizes above.",
        }
    }

    fn cost(&mut self, cfg: &TrainerConfig) -> (Cost, Cost) {
        let key = format!("{:?}{:?}", cfg.menu, cfg.solver.flop_future_menu);
        if self.cost.as_ref().is_none_or(|(k, _)| *k != key) {
            self.cost = Some((key, cost(&cfg.menu, &cfg.solver.flop_future_menu)));
        }
        let d = *self.default_cost.get_or_insert_with(|| {
            cost(&BetMenu::default(), &trainer::SolverSettings::default().flop_future_menu)
        });
        (self.cost.as_ref().unwrap().1, d)
    }
}

fn row_label(row: Row) -> String {
    match row {
        Row::Open => "Open raise (bb)".into(),
        Row::Iso => "Raise over a limper (bb)".into(),
        Row::Reraises => "3-bet, 4-bet (x the bet)".into(),
        Row::Limp => "Open-limping".into(),
        Row::Bet(s) => format!("{} bets", s.name()),
        Row::Raise(s) => format!("{} raises", s.name()),
        Row::MaxRaises => "Max bets + raises / street".into(),
        Row::AddAllin => "Add all-in as an option".into(),
        Row::FutureBet(s) => format!("{} bet", s.name()),
    }
}

pub fn show(app: &mut App, ctx: &egui::Context) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.horizontal(|ui| {
            if ui.button("◀ Back").clicked() {
                app.screen = Screen::Setup;
            }
            ui.heading("Bet sizes");
            ui.label(widgets::weak("Used at the table, by the AI and by every solve."));
        });
        ui.add_space(6.0);
        ui.columns(2, |cols| {
            form(app, &mut cols[0]);
            info(app, &mut cols[1]);
        });
    });
    if app.pressed(Key::Escape) {
        app.screen = Screen::Setup;
    }
}

fn form(app: &mut App, ui: &mut egui::Ui) {
    let ed = &mut app.sizes;
    let cfg = &mut app.session.config;
    let mut section = "";
    egui::ScrollArea::vertical().id_salt("sizes-form").show(ui, |ui| {
        egui::Grid::new("sizes").num_columns(2).spacing([16.0, 7.0]).show(ui, |ui| {
            for (i, &row) in ROWS.iter().enumerate() {
                let head = match row {
                    Row::Open => "Preflop",
                    Row::Bet(Street::Flop) => "Postflop",
                    Row::FutureBet(Street::Turn) => "Inside flop solves (later streets, simplified)",
                    _ => section,
                };
                if head != section {
                    section = head;
                    ui.label(RichText::new(head).color(theme::WARN).strong());
                    ui.end_row();
                }
                let l = ui.label(row_label(row));
                let r = match row {
                    Row::Limp => {
                        let mut v = cfg.menu.preflop.allow_limp;
                        let r = ui.checkbox(&mut v, "allowed");
                        cfg.menu.preflop.allow_limp = v;
                        r
                    }
                    Row::MaxRaises => {
                        let mut v = cfg.menu.postflop.max_raises;
                        let r = ui.add(egui::DragValue::new(&mut v).range(1..=6));
                        cfg.menu.postflop.max_raises = v;
                        r
                    }
                    Row::AddAllin => {
                        let cur = ADD_ALLIN
                            .iter()
                            .position(|&x| (x - cfg.menu.postflop.add_allin_threshold).abs() < 1e-9)
                            .unwrap_or(2);
                        let text = |x: f64| {
                            if x <= 0.0 {
                                "never".to_string()
                            } else {
                                format!("if ≤ {}× the pot", num(x))
                            }
                        };
                        let mut chosen = None;
                        let r = egui::ComboBox::from_id_salt("allin")
                            .selected_text(text(ADD_ALLIN[cur]))
                            .show_ui(ui, |ui| {
                                for (k, &x) in ADD_ALLIN.iter().enumerate() {
                                    if ui.selectable_label(k == cur, text(x)).clicked() {
                                        chosen = Some(x);
                                    }
                                }
                            })
                            .response;
                        if let Some(x) = chosen {
                            cfg.menu.postflop.add_allin_threshold = x;
                        }
                        r
                    }
                    _ => {
                        let r = ui.add(egui::TextEdit::singleline(&mut ed.texts[i]).desired_width(220.0));
                        if r.lost_focus() {
                            let text = ed.texts[i].clone();
                            match SizesEditor::apply(cfg, row, &text) {
                                Ok(()) => ed.error = None,
                                Err(e) => ed.error = Some(format!("{}: {e}", row_label(row))),
                            }
                            ed.texts[i] = SizesEditor::text(cfg, row).unwrap_or_default();
                        } else if !r.has_focus() {
                            ed.texts[i] = SizesEditor::text(cfg, row).unwrap_or_default();
                        }
                        r
                    }
                };
                if l.hovered() || r.hovered() || r.has_focus() {
                    ed.focus = row;
                }
                ui.end_row();
            }
        });
        ui.add_space(8.0);
        if let Some(e) = &ed.error {
            ui.label(RichText::new(e).color(theme::BAD));
        }
        ui.horizontal(|ui| {
            if ui.button("Reset to defaults").clicked() {
                cfg.menu = BetMenu::default();
                cfg.solver.flop_future_menu = trainer::SolverSettings::default().flop_future_menu;
                ed.error = None;
            }
            ui.label(widgets::weak("Enter or click away applies a field."));
        });
    });
}

fn info(app: &mut App, ui: &mut egui::Ui) {
    let row = app.sizes.focus;
    widgets::section(ui, &row_label(row), |ui| {
        ui.label(SizesEditor::help(row));
        if let Some((title, labels)) = preview(&app.session.config, row) {
            ui.add_space(6.0);
            ui.label(widgets::weak(title));
            ui.label(RichText::new(labels).strong());
        }
    });
    ui.add_space(8.0);
    let (c, d) = app.sizes.cost(&app.session.config);
    let cfg = &app.session.config;
    widgets::section(ui, "Solve cost (reference heads-up single-raised pot)", |ui| {
        ui.label(format!(
            "Turn tree: {:.1}× the default sizes' ({} decisions)",
            c.turn_nodes as f64 / d.turn_nodes.max(1) as f64,
            c.turn_nodes
        ));
        ui.label(format!(
            "Exact flop: ~{:.1} GB ({:.1}× the default); fast flop is ~5× smaller",
            c.flop_gb,
            c.flop_gb / d.flop_gb.max(1e-9)
        ));
        if c.flop_gb > cfg.solver.max_memory_gb {
            ui.label(
                RichText::new(format!(
                    "Over the {} GB limit: exact flop solves will fall back to fast mode.",
                    num(cfg.solver.max_memory_gb)
                ))
                .color(theme::WARN),
            );
        }
    });
}

/// Options in a sample spot for the row: (title, labels).
fn preview(cfg: &TrainerConfig, row: Row) -> Option<(String, String)> {
    let (street, facing, menu) = match row {
        Row::Bet(s) => (s, false, cfg.menu.postflop.clone()),
        Row::Raise(s) => (s, true, cfg.menu.postflop.clone()),
        Row::MaxRaises | Row::AddAllin => (Street::Flop, false, cfg.menu.postflop.clone()),
        Row::FutureBet(s) => (s, false, cfg.solver.flop_future_menu.clone()),
        _ => return None,
    };
    let pot = 1000;
    let stack = 9000;
    let bet = if facing { 500 } else { 0 };
    let sit = Situation {
        street,
        pot: pot + bet,
        to_call: bet,
        current_bet: bet,
        max_to: stack,
        min_raise_to: if facing { 2 * bet } else { BB },
        num_raises: u32::from(facing),
        limpers: 0,
        big_blind: BB,
    };
    let ctx =
        ActionContext { to_call: bet, pot: pot + bet, all_in_to: stack, facing_bet: facing, preflop: false };
    let labels: Vec<String> = postflop_actions(&sit, &menu)
        .into_iter()
        .filter(|a| matches!(a, Action::Raise(_)))
        .map(|a| action_label(a, &ctx))
        .collect();
    let title = if facing {
        format!("Example: {street}, 10bb pot, facing a 5bb bet, 90bb behind")
    } else {
        format!("Example: {street}, 10bb pot, 90bb behind")
    };
    Some((title, if labels.is_empty() { "(no bets or raises)".to_string() } else { labels.join(" · ") }))
}

/// Tree sizes of a reference heads-up single-raised pot.
fn cost(menu: &BetMenu, future: &PostflopMenu) -> Cost {
    let ip =
        Range::parse("22+,A2s+,K2s+,Q5s+,J7s+,T7s+,96s+,85s+,75s+,64s+,54s,A2o+,K8o+,Q9o+,J9o+,T9o").unwrap();
    let oop = Range::parse(
        "22-99,A2s-AJs,K2s-KJs,Q6s+,J7s+,T7s+,96s+,85s+,74s+,63s+,53s+,43s,A8o-AJo,K9o+,QTo+,JTo",
    )
    .unwrap();
    let ranges = [oop.into_weights(), ip.into_weights()];
    let est = |board: &str, street: Street, future: Option<&PostflopMenu>| {
        let board = holdem::card::parse_cards(board).unwrap();
        let mut c = SolveConfig::new(
            board,
            ranges.clone(),
            BettingState::street_start(street, 550, [9725, 9725], BB),
            menu.postflop.clone(),
        );
        c.future_menu = future.cloned();
        c.chance = ChanceMode::Exact;
        c.max_memory_bytes = u64::MAX;
        Solver::estimate(&c).ok()
    };
    let turn = est("Ks7d2c9h", Street::Turn, None);
    let flop = est("Ks7d2c", Street::Flop, Some(future));
    Cost {
        turn_nodes: turn.map(|t| t.player_nodes).unwrap_or(0),
        flop_gb: flop.map(|t| t.memory_bytes() as f64 / 1e9).unwrap_or(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_parse() {
        assert_eq!(parse_sizes("33%, 75%", false).unwrap().len(), 2);
        assert_eq!(parse_sizes("50 150 allin", false).unwrap()[1], BetSize::Pot(1.5));
        assert_eq!(parse_sizes("3", true).unwrap()[0], BetSize::Mult(3.0));
        assert!(parse_sizes("3x", false).is_err());
        assert!(parse_sizes("none", false).unwrap().is_empty());
        assert!(parse_sizes("abc", false).is_err());
    }

    #[test]
    fn apply_validates() {
        let mut cfg = TrainerConfig::default();
        SizesEditor::apply(&mut cfg, Row::Bet(Street::River), "33%, 75%, 150%").unwrap();
        assert_eq!(cfg.menu.postflop.river.bet.len(), 3);
        assert!(SizesEditor::apply(&mut cfg, Row::Open, "x").is_err());
        assert_eq!(cfg.menu.preflop.open_bb, 2.5);
        assert!(SizesEditor::apply(&mut cfg, Row::Reraises, "20x").is_err());
    }
}
