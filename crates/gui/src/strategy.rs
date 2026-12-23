//! Strategy views shared by the review and study screens.
//!
//! Every number here — grid cells, the whole-range bar, a class's mix and
//! each combo's row — is derived from one per-combo table
//! ([`NodeHands`]), so they always agree: the whole-range frequency of an
//! action is the reach-weighted average of the cells, and a cell's colored
//! height is the share of its combos still in the range.

use crate::theme;
use crate::widgets::{self, ev_text, GridCell, Job};
use egui::{vec2, Color32, RichText};
use holdem::combo::{HandClass, NUM_CLASSES};
use holdem::{Action, Card};
use trainer::fmt::BB;
use trainer::nodes::{class_fill, ClassStrategy, ComboRow, NodeHands};
use trainer::study::PreflopNode;
use trainer::{LiveHand, TrainerConfig};

/// What the grid shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GridView {
    /// The acting player's strategy (mix per hand, weighted by range).
    #[default]
    Strategy,
    /// EV of each hand playing the mix.
    Ev,
    /// A player's range (index into the spot's players).
    Range(usize),
}

/// One decision's data for the views.
pub struct NodeData<'a> {
    pub hands: &'a NodeHands,
    pub actions: &'a [Action],
    pub labels: &'a [String],
    pub board: &'a [Card],
    pub pot: i64,
}

impl NodeData<'_> {
    pub fn classes(&self) -> Vec<Option<ClassStrategy>> {
        self.hands.class_strategies(self.board)
    }

    pub fn color(&self, a: usize) -> Color32 {
        theme::action_color(self.actions, a)
    }
}

pub fn strategy_cells(d: &NodeData, classes: &[Option<ClassStrategy>]) -> Vec<GridCell> {
    classes
        .iter()
        .map(|c| match c {
            Some(c) => GridCell {
                fill: c.fill(),
                mix: c.freq.iter().enumerate().map(|(a, &f)| (f, d.color(a))).collect(),
                solid: None,
                sub: None,
            },
            None => GridCell::default(),
        })
        .collect()
}

/// The range's average EV playing the mix (combo-weighted over classes)
/// and the largest distance of a class from it (at least 0.1bb).
pub fn ev_spread(classes: &[Option<ClassStrategy>]) -> (f32, f32) {
    let (mut w, mut sum) = (0f64, 0f64);
    for c in classes.iter().flatten() {
        w += c.combos as f64;
        sum += c.combos as f64 * c.mixed_ev as f64;
    }
    let mean = if w > 0.0 { (sum / w) as f32 } else { 0.0 };
    let spread = classes.iter().flatten().map(|c| (c.mixed_ev - mean).abs()).fold(0f32, f32::max);
    (mean, spread.max(0.1 * trainer::fmt::BB as f32))
}

/// EV per class, colored by how it compares with the range's average:
/// green above, red below, gray near it (so differences show even when
/// every hand is ahead or behind).
pub fn ev_cells(classes: &[Option<ClassStrategy>]) -> Vec<GridCell> {
    let (mean, spread) = ev_spread(classes);
    classes
        .iter()
        .map(|c| match c {
            Some(c) => GridCell {
                fill: 1.0,
                mix: Vec::new(),
                solid: Some(widgets::ev_color(c.mixed_ev - mean, spread)),
                sub: Some(short_bb(c.mixed_ev)),
            },
            None => GridCell::default(),
        })
        .collect()
}

/// Under the EV grid: what the colors mean.
pub fn ev_legend(ui: &mut egui::Ui, classes: &[Option<ClassStrategy>], width: f32) {
    let (mean, spread) = ev_spread(classes);
    let steps = 32;
    let segs: Vec<(f32, Color32)> = (0..steps)
        .map(|i| {
            let t = -1.0 + 2.0 * (i as f32 + 0.5) / steps as f32;
            (1.0, widgets::ev_color(t * spread, spread))
        })
        .collect();
    widgets::mix_bar(ui, &segs, vec2(width, 12.0));
    let (rect, _) = ui.allocate_exact_size(vec2(width, 18.0), egui::Sense::hover());
    let font = egui::FontId::proportional(12.5);
    let p = ui.painter();
    p.text(rect.left_center(), egui::Align2::LEFT_CENTER, "⬅ worse than average", font.clone(), theme::WEAK);
    p.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        format!("average {}", ev_text(mean)),
        font.clone(),
        theme::TEXT,
    );
    p.text(rect.right_center(), egui::Align2::RIGHT_CENTER, "better than average ➡", font, theme::WEAK);
    ui.label(widgets::small_weak("Each cell: the hand's EV playing the solver's mix, in bb."));
}

/// A range: each cell filled to the share of its live combos in range.
pub fn range_cells(weights: &[f32], board: &[Card], color: Color32) -> Vec<GridCell> {
    class_fill(weights, board)
        .into_iter()
        .map(|f| GridCell {
            fill: f,
            mix: if f > 0.0 { vec![(1.0, color)] } else { Vec::new() },
            solid: None,
            sub: None,
        })
        .collect()
}

/// "1.2" / "-12" (big blinds, compact for grid cells).
pub fn short_bb(chips: f32) -> String {
    let v = chips / trainer::fmt::BB as f32;
    if v.abs() >= 9.95 {
        format!("{v:.0}")
    } else {
        format!("{v:.1}")
    }
}

/// Grid tooltip for a class.
pub fn class_tooltip(ui: &mut egui::Ui, d: &NodeData, class: usize, c: Option<&ClassStrategy>) {
    let name = HandClass::from_grid_index(class).to_string();
    match c {
        Some(c) => {
            ui.label(
                RichText::new(format!("{name}: {:.2} of {} combos in range", c.combos, c.live)).strong(),
            );
            for (a, l) in d.labels.iter().enumerate() {
                ui.horizontal(|ui| {
                    widgets::swatch(ui, d.color(a));
                    ui.label(format!("{l}: {:.1}% · EV {}", 100.0 * c.freq[a], ev_text(c.ev[a])));
                });
            }
            ui.label(widgets::small_weak(format!(
                "EV playing the mix {} · click for each combo",
                ev_text(c.mixed_ev)
            )));
        }
        None => {
            ui.label(format!("{name} isn't in the range here."));
        }
    }
}

/// The whole range's mix: a wide bar and one row per action.
pub fn range_summary(ui: &mut egui::Ui, d: &NodeData, width: f32) {
    let freq = d.hands.range_strategy();
    let combos = d.hands.range_combos();
    let segs: Vec<(f32, Color32)> = freq.iter().enumerate().map(|(a, &f)| (f as f32, d.color(a))).collect();
    widgets::mix_bar(ui, &segs, vec2(width.min(ui.available_width()), 16.0));
    ui.horizontal_wrapped(|ui| {
        for (a, l) in d.labels.iter().enumerate() {
            widgets::swatch(ui, d.color(a));
            ui.label(RichText::new(format!("{l} {:.1}%", 100.0 * freq[a])).strong()).on_hover_text(format!(
                "{:.1} of {:.1} combos",
                freq[a] * combos as f64,
                combos
            ));
            ui.add_space(8.0);
        }
    });
    ui.label(widgets::small_weak(format!(
        "Whole range {combos:.1} combos · EV {} · a cell's colored height = share of its combos in range",
        ev_text(d.hands.range_ev())
    )));
}

/// Room to leave under a grid for [`range_summary`] (or [`ev_legend`])
/// and one more line of small text: each on one line.
pub fn summary_height(ui: &egui::Ui) -> f32 {
    let row = ui.text_style_height(&egui::TextStyle::Body).max(ui.spacing().interact_size.y);
    let small = ui.text_style_height(&egui::TextStyle::Small);
    let gap = ui.spacing().item_spacing.y;
    // Space, bar, legend row, two lines, and the panel's bottom margin.
    4.0 + 16.0 + row + 2.0 * small + 4.0 * gap + 10.0
}

/// Rows of action | bar | frequency | EV, the best EV starred. `marks`
/// flag actions (the one taken): gold, with an arrow, and the mark's text
/// on hover. Narrow enough for the review's side panel.
pub fn action_table(
    ui: &mut egui::Ui,
    id: &str,
    d: &NodeData,
    freq: &[f32],
    ev: &[f32],
    marks: &[(usize, &str)],
) {
    let best = (0..ev.len()).max_by(|&a, &b| ev[a].total_cmp(&ev[b]));
    egui::Grid::new(id).num_columns(4).spacing([10.0, 3.0]).show(ui, |ui| {
        ui.label("");
        ui.label("");
        ui.label(widgets::small_weak("freq"));
        ui.label(widgets::small_weak("EV"));
        ui.end_row();
        for (a, l) in d.labels.iter().enumerate() {
            let mark = marks.iter().find(|m| m.0 == a).map(|m| m.1);
            let color = if mark.is_some() { theme::GOLD } else { theme::TEXT };
            let row = ui.horizontal(|ui| {
                widgets::swatch(ui, d.color(a));
                let text = RichText::new(l).color(color);
                ui.label(if mark.is_some() { text.strong() } else { text });
            });
            if let Some(m) = mark {
                row.response.on_hover_text(m);
            }
            widgets::frac_bar(ui, freq[a], d.color(a), vec2(64.0, 12.0));
            ui.label(RichText::new(format!("{:5.1}%", 100.0 * freq[a])).monospace());
            // The number in the table's monospace font, the marks in the
            // text font (it has the arrow).
            let mut marks = String::new();
            if Some(a) == best && ev.len() > 1 {
                marks.push_str(" ★");
            }
            if mark.is_some() {
                marks.push_str(" ⬅");
            }
            let mono = egui::TextStyle::Monospace.resolve(ui.style());
            let mut job = egui::text::LayoutJob::default();
            job.append(&ev_text(ev[a]), 0.0, egui::TextFormat { font_id: mono, color, ..Default::default() });
            let body = egui::TextStyle::Body.resolve(ui.style());
            job.append(&marks, 0.0, egui::TextFormat { font_id: body, color, ..Default::default() });
            ui.label(job);
            ui.end_row();
        }
    });
}

/// The selected class: its mix, then each combo (click one for details).
/// `actual` is the actor's real hand (marked); returns a clicked combo.
pub fn class_panel(
    ui: &mut egui::Ui,
    d: &NodeData,
    classes: &[Option<ClassStrategy>],
    class: usize,
    actual: Option<(usize, &str)>,
    selected_combo: Option<usize>,
) -> Option<usize> {
    let name = HandClass::from_grid_index(class).to_string();
    let mut clicked = None;
    let Some(c) = classes.get(class).and_then(|c| c.as_ref()) else {
        ui.label(RichText::new(format!("{name} isn't in the range here.")).color(theme::WEAK));
        // The actor's own hand can still be listed (out of range).
        if let Some((combo, who)) = actual {
            if HandClass::of_combo(combo).grid_index() == class {
                if let Some(row) = d.hands.combo_row(combo) {
                    ui.label(format!("{who} is out of the solver's range here; its strategy if it were in:"));
                    combo_detail(ui, d, &row, "ooc");
                }
            }
        }
        return None;
    };
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(&name).size(18.0).strong());
        ui.label(widgets::weak(format!(
            "{:.2} of {} combos in range ({}) · class average",
            c.combos,
            c.live,
            widgets::share_pct(c.fill() as f64)
        )));
    });
    action_table(ui, &format!("class-{class}"), d, &c.freq, &c.ev, &[]);
    ui.label(widgets::small_weak(format!("EV playing the mix {}", ev_text(c.mixed_ev))));
    ui.add_space(6.0);
    ui.label(RichText::new("Combos").color(theme::ACCENT));
    let rows = d.hands.combo_rows(class);
    egui::Grid::new(format!("combos-{class}")).num_columns(4).spacing([10.0, 3.0]).striped(true).show(
        ui,
        |ui| {
            for r in &rows {
                let is_actual = actual.is_some_and(|(a, _)| a == r.combo);
                let selected = selected_combo == Some(r.combo);
                let job = Job::new(15.0).combo(r.combo).build();
                let resp = ui.selectable_label(selected, job);
                if resp.clicked() {
                    clicked = Some(r.combo);
                }
                let segs: Vec<(f32, Color32)> =
                    r.mix.iter().enumerate().map(|(a, &f)| (f, d.color(a))).collect();
                let bar = widgets::mix_bar(ui, &segs, vec2(84.0, 14.0));
                bar.on_hover_ui(|ui| {
                    for (a, l) in d.labels.iter().enumerate() {
                        ui.label(format!("{l}: {:.1}% · EV {}", 100.0 * r.mix[a], ev_text(r.ev[a])));
                    }
                });
                let reach = if r.reach <= 0.0 {
                    "not in range".to_string()
                } else {
                    format!("{} in range", widgets::share_pct(r.reach as f64))
                };
                ui.label(widgets::small_weak(reach));
                let mut ev = format!("EV {}", ev_text(r.mixed_ev));
                if is_actual {
                    ev.push_str(" ⬅");
                }
                let ev = ui.label(RichText::new(ev).color(if is_actual { theme::GOLD } else { theme::TEXT }));
                if let Some((_, who)) = actual.filter(|_| is_actual) {
                    ev.on_hover_text(who);
                }
                ui.end_row();
            }
        },
    );
    if let Some(row) = selected_combo.and_then(|c| rows.iter().find(|r| r.combo == c)) {
        ui.add_space(6.0);
        combo_detail(ui, d, row, "sel");
    }
    clicked
}

/// One combo's strategy: mix and EV of every action.
pub fn combo_detail(ui: &mut egui::Ui, d: &NodeData, row: &ComboRow, id: &str) {
    widgets::section(ui, "", |ui| {
        ui.horizontal_wrapped(|ui| {
            Job::new(17.0).combo(row.combo).show(ui);
            ui.label(widgets::weak(if row.reach > 0.0 {
                format!("{:.0}% of this combo reaches here · EV {}", 100.0 * row.reach, ev_text(row.mixed_ev))
            } else {
                format!("not in the range here · EV {}", ev_text(row.mixed_ev))
            }));
        });
        action_table(ui, &format!("combo-{id}-{}", row.combo), d, &row.mix, &row.ev, &[]);
    });
}

// ---------------------------------------------------------------------------
// Preflop charts: frequencies per hand class, no EVs

pub fn chart_color(n: &PreflopNode, a: usize) -> Color32 {
    theme::action_color(&n.actions, a)
}

/// A chart decision's grid: each hand's mix, as high as the share of it
/// still in the range.
pub fn chart_cells(n: &PreflopNode) -> Vec<GridCell> {
    n.grid
        .iter()
        .map(|c| match c {
            Some(c) => GridCell {
                fill: c.weight,
                mix: c.strategy.iter().enumerate().map(|(a, &f)| (f, chart_color(n, a))).collect(),
                solid: None,
                sub: None,
            },
            None => GridCell::default(),
        })
        .collect()
}

/// Number of combos in a chart decision's range.
pub fn chart_combos(n: &PreflopNode) -> f64 {
    n.grid
        .iter()
        .enumerate()
        .filter_map(|(g, c)| {
            Some(c.as_ref()?.weight as f64 * HandClass::from_grid_index(g).num_combos() as f64)
        })
        .sum()
}

/// Grid tooltip for a hand at a chart decision.
pub fn chart_tooltip(ui: &mut egui::Ui, n: &PreflopNode, class: usize) {
    let name = HandClass::from_grid_index(class).to_string();
    match &n.grid[class] {
        Some(c) => {
            ui.label(
                RichText::new(format!("{name}: {} in range", widgets::share_pct(c.weight as f64))).strong(),
            );
            for (a, l) in n.labels.iter().enumerate() {
                ui.horizontal(|ui| {
                    widgets::swatch(ui, chart_color(n, a));
                    ui.label(format!("{l}: {:.0}%", 100.0 * c.strategy[a]));
                });
            }
        }
        None => {
            ui.label(format!("{name} isn't in the range here."));
        }
    }
}

/// Under a chart decision's grid: the whole range's mix, as
/// [`range_summary`] shows a solved one.
pub fn chart_summary(ui: &mut egui::Ui, n: &PreflopNode, width: f32) {
    let segs: Vec<(f32, Color32)> =
        n.range_strategy.iter().enumerate().map(|(a, &f)| (f as f32, chart_color(n, a))).collect();
    widgets::mix_bar(ui, &segs, vec2(width.min(ui.available_width()), 16.0));
    ui.horizontal_wrapped(|ui| {
        for (a, l) in n.labels.iter().enumerate() {
            widgets::swatch(ui, chart_color(n, a));
            ui.label(RichText::new(format!("{l} {:.1}%", 100.0 * n.range_strategy[a])).strong());
            ui.add_space(8.0);
        }
    });
    let combos = chart_combos(n);
    ui.label(widgets::small_weak(format!(
        "Whole range {combos:.0} combos ({:.1}% of hands) · a cell's colored height = share of the hand in range",
        100.0 * combos / holdem::combo::NUM_COMBOS as f64
    )));
}

/// Rows of action | bar | frequency for one hand at a chart decision:
/// the main action starred, `taken` in gold with an arrow.
pub fn chart_table(ui: &mut egui::Ui, id: &str, n: &PreflopNode, mix: &[f32], taken: Option<(usize, &str)>) {
    let top = mix.iter().copied().fold(0.0f32, f32::max);
    egui::Grid::new(id).num_columns(4).spacing([10.0, 3.0]).show(ui, |ui| {
        for (a, l) in n.labels.iter().enumerate() {
            let mark = taken.filter(|t| t.0 == a).map(|t| t.1);
            let color = if mark.is_some() { theme::GOLD } else { theme::TEXT };
            let row = ui.horizontal(|ui| {
                widgets::swatch(ui, chart_color(n, a));
                let text = RichText::new(l).color(color);
                ui.label(if mark.is_some() { text.strong() } else { text });
            });
            if let Some(m) = mark {
                row.response.on_hover_text(m);
            }
            widgets::frac_bar(ui, mix[a], chart_color(n, a), vec2(64.0, 12.0));
            ui.label(RichText::new(format!("{:5.1}%", 100.0 * mix[a])).monospace().color(color));
            let mut marks = String::new();
            if mix[a] >= top - 1e-6 {
                marks.push('★');
            }
            if mark.is_some() {
                marks.push_str(" ⬅");
            }
            ui.label(RichText::new(marks).color(color));
            ui.end_row();
        }
    });
}

/// Whether the hand was played at stacks its charts aren't made for: the
/// built-in ones are for 100bb (the user's own are taken to fit).
pub fn rough_charts(hand: &LiveHand, cfg: &TrainerConfig) -> bool {
    hand.state.starting_stacks[hand.hero] != 100 * BB && cfg.charts_for(hand.state.num_players()).is_none()
}

/// The selected hand at a chart decision (charts play every combo of a
/// hand alike).
pub fn chart_class_panel(ui: &mut egui::Ui, n: &PreflopNode, class: usize) {
    let hand = HandClass::from_grid_index(class);
    let Some(c) = &n.grid[class] else {
        ui.label(widgets::weak(format!("{hand} isn't in {}'s range here.", n.position)));
        return;
    };
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(hand.to_string()).size(18.0).strong());
        ui.label(widgets::weak(format!(
            "{} of its {} combos in {}'s range",
            widgets::share_pct(c.weight as f64),
            hand.num_combos(),
            n.position
        )));
    });
    chart_table(ui, &format!("chart-class-{class}"), n, &c.strategy, None);
}

/// Legend for a strategy grid.
pub fn legend(ui: &mut egui::Ui, d: &NodeData) {
    let entries: Vec<(Color32, String)> =
        d.labels.iter().enumerate().map(|(a, l)| (d.color(a), l.clone())).collect();
    widgets::legend(ui, &entries);
}

/// Grid index of a combo's class.
pub fn class_of(combo: usize) -> usize {
    HandClass::of_combo(combo).grid_index()
}

pub fn valid_class(c: usize) -> bool {
    c < NUM_CLASSES
}
