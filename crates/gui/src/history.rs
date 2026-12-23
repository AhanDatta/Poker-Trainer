//! Finished hands: results, grades, open the review, export.

use crate::app::{App, Screen};
use crate::review::reviewable;
use crate::{theme, widgets};
use egui::{vec2, Color32, Key, RichText, Sense, UiBuilder};
use holdem::Street;
use trainer::{LiveHand, Variant, Verdict};

/// Which finished hands the history lists.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HistoryFilter {
    /// Only hands with a decision graded Inaccuracy or worse.
    pub mistakes_only: bool,
    /// Only hands played from this position ("BTN").
    pub position: Option<String>,
}

impl HistoryFilter {
    pub fn keeps(&self, h: &LiveHand) -> bool {
        if self.position.as_deref().is_some_and(|p| p != h.state.position_name(h.hero)) {
            return false;
        }
        let bad = |v: Verdict| v >= Verdict::Inaccuracy;
        !self.mistakes_only
            || h.preflop_grades().iter().filter_map(|g| g.verdict).any(bad)
            || solver_grades(h).iter().any(|g| bad(g.verdict))
    }
}

/// One graded hero decision of a hand.
#[derive(Clone, Debug, PartialEq)]
pub struct Grade {
    pub street: Street,
    pub label: String,
    pub verdict: Verdict,
    /// EV given up (chips) and as a share of the pot (%); 0 for preflop
    /// decisions, whose grades have no EV.
    pub loss: f32,
    pub loss_pct: f32,
    /// Preflop decisions: how often the chart plays the hero's action.
    pub chart: Option<f32>,
}

/// The hero's preflop grades, against the charts (spots without a chart
/// have none).
pub fn preflop_grades(h: &LiveHand) -> Vec<Grade> {
    h.preflop_grades()
        .iter()
        .filter_map(|g| {
            Some(Grade {
                street: Street::Preflop,
                label: trainer::preflop_line::grade_label(h, g),
                verdict: g.verdict?,
                loss: 0.0,
                loss_pct: 0.0,
                chart: Some(g.chosen_freq()?),
            })
        })
        .collect()
}

/// The hero's grades in a hand, in line order: preflop against the charts,
/// then [`solver_grades`].
pub fn hand_grades(h: &LiveHand) -> Vec<Grade> {
    let mut v = preflop_grades(h);
    v.extend(solver_grades(h));
    v
}

/// The hero's postflop grades: the GTO solve's when there is one (as the
/// session stats count them), else the other.
pub fn solver_grades(h: &LiveHand) -> Vec<Grade> {
    let Some(r) = h.review() else { return Vec::new() };
    r.with_status(|st| {
        let v = if st.decisions.iter().any(|d| d.variant == Variant::Gto) {
            Some(Variant::Gto)
        } else {
            st.decisions.first().map(|d| d.variant)
        };
        st.decisions
            .iter()
            .filter(|d| Some(d.variant) == v)
            .map(|d| Grade {
                street: d.street,
                label: d.labels[d.chosen].clone(),
                verdict: d.verdict,
                loss: d.ev_loss.max(0.0),
                loss_pct: d.ev_loss_pct.max(0.0),
                chart: None,
            })
            .collect()
    })
}

/// The hands listed, newest first (indices into the history).
pub fn listed(history: &[LiveHand], f: &HistoryFilter) -> Vec<usize> {
    (0..history.len()).rev().filter(|&i| f.keeps(&history[i])).collect()
}

/// A verdict as a small colored pill (✔, ?!, ?, ??).
pub fn grade_pill(ui: &mut egui::Ui, g: &Grade) -> egui::Response {
    let why = if let Some(f) = g.chart {
        format!(", the chart plays it {} of the time", trainer::preflop_line::freq_text(f))
    } else if g.verdict > Verdict::Best && g.loss >= 0.5 {
        format!(", gave up {} ({:.1}% of the pot)", widgets::bb(g.loss.round() as i64), g.loss_pct)
    } else {
        String::new()
    };
    widgets::pill(ui, g.verdict.symbol(), Color32::BLACK, theme::verdict_color(g.verdict))
        .on_hover_text(format!("{} · {}: {}{why}", g.street.name(), g.label, g.verdict.label()))
}

fn grade_words(g: &Grade) -> String {
    format!("{} · {}: {} {}", g.street.name(), g.label, g.verdict.symbol(), g.verdict.label())
}

/// A hand's grades as pills, in the room there is: those that don't fit are
/// counted ("+3") and listed on hover.
fn pills(ui: &mut egui::Ui, grades: &[Grade]) {
    // The widest pill ("??") with its gap, and room for the "|" and "+n".
    const PILL: f32 = 40.0;
    const REST: f32 = 40.0;
    let all = grades.len();
    let room = ui.available_width() - REST;
    let fit = if all as f32 * PILL <= room { all } else { (room / PILL).max(0.0) as usize };
    for (k, g) in grades[..fit].iter().enumerate() {
        // Preflop grades and the solver's are apart.
        if k > 0 && g.chart.is_none() && grades[k - 1].chart.is_some() {
            ui.label(widgets::small_weak("|"));
        }
        grade_pill(ui, g);
    }
    if fit < all {
        let rest: Vec<String> = grades[fit..].iter().map(grade_words).collect();
        ui.label(widgets::small_weak(format!("+{}", all - fit))).on_hover_text(rest.join("\n"));
    }
}

const COLS: [(&str, f32); 6] =
    [("#", 50.0), ("Pos", 50.0), ("Hand", 64.0), ("Board", 150.0), ("Against", 190.0), ("Result", 86.0)];

pub fn show(app: &mut App, ctx: &egui::Context) {
    let n = app.session.history.len();
    let rows = listed(&app.session.history, &app.history_filter);
    let mut open = None;
    let mut export_md = None;
    let mut filter = app.history_filter.clone();
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.heading(format!("Finished hands ({n})"));
            ui.label(widgets::weak("Click a hand to open its review."));
        });
        ui.add_space(4.0);
        if n == 0 {
            ui.label("No finished hands yet: play a few and they show up here with their grades.");
            return;
        }
        // Filters.
        ui.horizontal(|ui| {
            ui.label(widgets::weak("Show"));
            ui.selectable_value(&mut filter.mistakes_only, false, "All hands");
            ui.selectable_value(&mut filter.mistakes_only, true, "With mistakes")
                .on_hover_text("Hands with a decision graded Inaccuracy or worse");
            ui.add_space(10.0);
            let mut positions: Vec<&str> =
                app.session.history.iter().map(|h| h.state.position_name(h.hero)).collect();
            positions.sort();
            positions.dedup();
            egui::ComboBox::from_id_salt("history-pos")
                .selected_text(filter.position.clone().unwrap_or_else(|| "Any position".into()))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut filter.position, None, "Any position");
                    for p in positions {
                        ui.selectable_value(&mut filter.position, Some(p.to_string()), p);
                    }
                });
            ui.add_space(10.0);
            let net: i64 = rows.iter().filter_map(|&i| app.session.history[i].hero_net()).sum();
            ui.label(widgets::weak(format!("{} of {n} hands · net", rows.len())));
            ui.label(RichText::new(widgets::signed_bb(net)).color(theme::net_color(net)));
        });
        ui.add_space(4.0);
        if rows.is_empty() {
            ui.add_space(12.0);
            ui.label("No hands match these filters.");
            if ui.button("Show all hands").clicked() {
                filter = HistoryFilter::default();
            }
            return;
        }
        ui.horizontal(|ui| {
            for (t, w) in COLS {
                ui.add_sized([w, 18.0], egui::Label::new(widgets::small_weak(t)));
            }
            ui.label(widgets::small_weak("Your decisions"));
        });
        ui.separator();
        let row_h = 34.0;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show_rows(
            ui,
            row_h,
            rows.len(),
            |ui, range| {
                for k in range {
                    let i = rows[k];
                    let h = &app.session.history[i];
                    // The whole row is one button; the export button sits on top.
                    let (rect, row) =
                        ui.allocate_exact_size(vec2(ui.available_width(), row_h), Sense::click());
                    let selected = app.history_selected == Some(i);
                    if row.hovered() || selected {
                        let fill = if selected { Color32::from_rgb(34, 52, 70) } else { theme::CARD_BG };
                        ui.painter().rect_filled(rect, 4.0, fill);
                    }
                    if row.clicked() {
                        open = Some(i);
                    }
                    let mut cell = ui.new_child(
                        UiBuilder::new()
                            .max_rect(rect.shrink2(vec2(0.0, 4.0)))
                            .layout(egui::Layout::left_to_right(egui::Align::Center)),
                    );
                    let ui = &mut cell;
                    let w = |k: usize| [COLS[k].1, 20.0];
                    ui.add_sized(w(0), egui::Label::new(format!("#{}", h.id)).selectable(false));
                    ui.add_sized(
                        w(1),
                        egui::Label::new(RichText::new(h.state.position_name(h.hero)).color(theme::GOLD))
                            .selectable(false),
                    );
                    ui.add_sized(
                        w(2),
                        egui::Label::new(widgets::Job::new(14.5).cards(&h.state.hole[h.hero]).build())
                            .selectable(false),
                    );
                    let board = if h.state.board.is_empty() {
                        widgets::Job::new(14.0).text("—", theme::WEAK).build()
                    } else {
                        widgets::Job::new(14.0).cards(&h.state.board).build()
                    };
                    ui.add_sized(w(3), egui::Label::new(board).selectable(false));
                    ui.add_sized(w(4), egui::Label::new(h.opponents_label()).truncate().selectable(false));
                    let net = h.hero_net().unwrap_or(0);
                    ui.add_sized(
                        w(5),
                        egui::Label::new(
                            RichText::new(widgets::signed_bb(net)).color(theme::net_color(net)).strong(),
                        )
                        .selectable(false),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("Copy export")
                            .on_hover_text("Copy the hand and its review as Markdown")
                            .clicked()
                        {
                            export_md = Some(i);
                        }
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            // No solver review: the hand ended preflop.
                            let (finished, cancelled) = h
                                .review()
                                .map_or((true, false), |r| r.with_status(|st| (st.finished, st.cancelled)));
                            if !finished {
                                ui.spinner();
                                ui.label(RichText::new("solving…").color(theme::WARN).small());
                            } else if cancelled {
                                ui.label(widgets::small_weak("cancelled"));
                            }
                            let grades = hand_grades(h);
                            if !reviewable(h) {
                                ui.label(widgets::small_weak("no decisions: nothing to review"));
                            } else if finished && grades.is_empty() {
                                ui.label(widgets::small_weak("no graded decisions"));
                            }
                            pills(ui, &grades);
                        });
                    });
                }
            },
        );
    });
    if filter != app.history_filter {
        app.history_filter = filter;
    }
    // Keys: ↑/↓ select, Enter open, Esc back.
    if !rows.is_empty() {
        let pos = app.history_selected.and_then(|s| rows.iter().position(|&i| i == s));
        if app.pressed(Key::ArrowUp) {
            app.history_selected = Some(rows[pos.map_or(0, |p| p.saturating_sub(1))]);
        } else if app.pressed(Key::ArrowDown) {
            app.history_selected = Some(rows[pos.map_or(0, |p| (p + 1).min(rows.len() - 1))]);
        } else if app.pressed(Key::Enter) {
            open = Some(rows[pos.unwrap_or(0)]);
        }
    }
    if app.pressed(Key::Escape) {
        app.screen = if app.current().is_some() { Screen::Table } else { Screen::Setup };
    }
    if let Some(i) = export_md {
        if let Some(h) = app.session.history.get(i) {
            let text = trainer::export::hand_markdown(h, &app.session.config);
            ctx.copy_text(text);
            app.flash(format!("Hand #{} copied as Markdown.", h.id));
        }
    }
    if let Some(i) = open {
        app.history_selected = Some(i);
        app.open_review(Some(i));
    }
}
