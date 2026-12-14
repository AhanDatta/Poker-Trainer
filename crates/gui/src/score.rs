//! The frequency score and the saved-sessions screens.

use crate::app::{App, Screen};
use crate::{theme, widgets};
use egui::{Color32, Key, RichText};
use trainer::config::GameType;
use trainer::save;
use trainer::scoring::{CategoryCell, FrequencyReport, Measure, SpotRow};

fn z_text(z: f64) -> String {
    if z.is_infinite() {
        "z ∞".into()
    } else {
        format!("z {z:+.1}")
    }
}

fn aggression_words(m: &Measure) -> &'static str {
    if m.z.abs() < 2.0 {
        "balanced: no clear lean either way"
    } else if m.value > 0.0 {
        "too aggressive: you pick the more aggressive options more than the mixes do"
    } else {
        "too passive: you pick the more passive options more than the mixes do"
    }
}

fn mixing_words(m: &Measure) -> &'static str {
    if m.z.abs() < 2.0 {
        "mixes like the solver"
    } else if m.value < 1.0 {
        "too pure: you take the solver's main option more often than its mix says"
    } else {
        "too loose: you take the solver's rare options more often than its mix says"
    }
}

/// Color and arrow of a category: too often / too rarely (|z| ≥ 2).
fn cell_style(c: &CategoryCell) -> (Color32, &'static str) {
    if c.z >= 2.0 {
        (Color32::from_rgb(244, 120, 110), "⬆")
    } else if c.z <= -2.0 {
        (Color32::from_rgb(110, 170, 250), "⬇")
    } else {
        (theme::TEXT, "")
    }
}

fn decisions(n: usize) -> String {
    format!("{n} decision{}", if n == 1 { "" } else { "s" })
}

fn p_text(p: f64) -> String {
    if p < 0.001 {
        "< 0.001".into()
    } else {
        format!("{p:.3}")
    }
}

fn pct(x: f64) -> String {
    format!("{:.0}", 100.0 * x)
}

fn leak_row(ui: &mut egui::Ui, row: &SpotRow) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(row.spot.label()).color(theme::ACCENT));
        if let Some(c) = row.worst() {
            let (color, arrow) = cell_style(c);
            ui.label(
                RichText::new(format!(
                    "{} {}% vs solver {}% {arrow}",
                    row.spot.category_label(&c.category),
                    pct(c.observed),
                    pct(c.expected)
                ))
                .color(color)
                .strong(),
            );
            ui.label(widgets::weak(format!("({}, {})", z_text(c.z), decisions(row.decisions))));
        }
    });
}

fn report(ui: &mut egui::Ui, r: &FrequencyReport, pot_weighted: bool) {
    let c = &r.calibration;
    widgets::section(ui, "", |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Frequency score").size(18.0).color(theme::ACCENT).strong());
            ui.label(RichText::new(format!("{:.0}", c.score())).size(26.0).strong());
            ui.label(format!("± {:.0}", c.uncertainty()));
        });
        ui.label(widgets::weak(
            "100 = your frequencies differ from the solver's no more than luck explains.",
        ));
        ui.label(format!(
            "Your choices deviate {:.1}% from the solver's mixes for your hands; a player sampling from those mixes would show {:.1}% on these decisions by luck alone (95% of the time under {:.1}%).",
            100.0 * c.deviation,
            100.0 * c.noise,
            100.0 * c.noise_hi
        ));
        if c.p_value < 0.05 {
            ui.label(
                RichText::new(format!(
                    "p {}: more than luck explains — see the leaks below.",
                    p_text(c.p_value)
                ))
                .color(theme::WARN),
            );
        } else {
            ui.label(
                RichText::new(format!(
                    "p {}: consistent with the solver's frequencies so far.",
                    p_text(c.p_value)
                ))
                .color(theme::GOOD),
            );
        }
    });
    ui.add_space(8.0);
    widgets::section(ui, "Tendencies", |ui| {
        egui::Grid::new("tendencies").num_columns(3).spacing([14.0, 6.0]).show(ui, |ui| {
            ui.label(RichText::new("Aggression").color(theme::ACCENT));
            ui.label(
                RichText::new(format!("{:+.3}  ({})", r.aggression.value, z_text(r.aggression.z))).strong(),
            );
            ui.label(aggression_words(&r.aggression));
            ui.end_row();
            ui.label(RichText::new("Mixing").color(theme::ACCENT));
            ui.label(RichText::new(format!("{:.2}  ({})", r.mixing.value, z_text(r.mixing.z))).strong());
            ui.label(mixing_words(&r.mixing));
            ui.end_row();
        });
        ui.label(widgets::weak(format!(
            "{} heads-up decisions{} · EV grades still flag actions the solver doesn't take at all.",
            r.decisions,
            if pot_weighted { ", weighted by pot size" } else { ", weighted equally" }
        )));
    });
    ui.add_space(8.0);
    let leaks = r.leaks();
    widgets::section(ui, if leaks.is_empty() { "No significant leaks yet" } else { "Biggest leaks" }, |ui| {
        for row in leaks.iter().take(5) {
            leak_row(ui, row);
        }
    });
    ui.add_space(8.0);
    widgets::section(ui, "By spot", |ui| {
        ui.horizontal(|ui| {
            ui.label(widgets::weak("you % / solver %"));
            ui.label(RichText::new("⬆ too often").color(Color32::from_rgb(244, 120, 110)));
            ui.label(RichText::new("⬇ too rarely").color(Color32::from_rgb(110, 170, 250)));
            ui.label(widgets::weak("(|z| ≥ 2)"));
        });
        ui.separator();
        for row in &r.rows {
            let flag = row.p_value < 0.05;
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(row.spot.label())
                        .color(if flag { theme::WARN } else { theme::ACCENT })
                        .strong(),
                );
                ui.label(widgets::weak(format!(
                    "{} · deviation {:.0}% (luck {:.0}%) · p {}{}",
                    decisions(row.decisions),
                    100.0 * row.deviation,
                    100.0 * row.noise,
                    p_text(row.p_value),
                    if flag { "  !" } else { "" }
                )));
            });
            ui.horizontal_wrapped(|ui| {
                ui.add_space(14.0);
                for c in &row.cells {
                    let (color, arrow) = cell_style(c);
                    ui.label(
                        RichText::new(format!(
                            "{} {}/{}{arrow}",
                            row.spot.category_label(&c.category),
                            pct(c.observed),
                            pct(c.expected)
                        ))
                        .color(color),
                    );
                    ui.add_space(8.0);
                }
            });
            ui.add_space(4.0);
        }
    });
}

pub fn show_score(app: &mut App, ctx: &egui::Context) {
    egui::CentralPanel::default().show(ctx, |ui| {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.heading("How you mix");
            ui.add_space(6.0);
            match app.session.report() {
                Some(r) => report(ui, r, app.session.config.scoring.pot_weighted),
                None => {
                    widgets::section(ui, "No scored decisions yet", |ui| {
                        ui.label("Your heads-up postflop decisions are scored once their reviews finish: the score compares how often you take each option (fold, check, call, each bet size, all-in) with the solver's mixes for the hands you held, spot by spot, and tells leaks from luck.");
                        ui.label(widgets::weak("Tip: the RNG number at each decision helps you play mixes (e.g. bet 30%: bet on 0-29)."));
                    });
                }
            }
        });
    });
    if app.pressed(Key::Escape) {
        app.screen = if app.prev_screen == Screen::Score { Screen::Setup } else { app.prev_screen };
    }
}

fn table_label(players: usize) -> String {
    match players {
        2 => "Heads-up".into(),
        n => format!("{n}-max"),
    }
}

pub fn show_sessions(app: &mut App, ctx: &egui::Context) {
    let mut cont = None;
    let mut delete = None;
    let mut new = false;
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.heading("Sessions");
        let root = app.sessions_root.as_ref().map(|r| r.display().to_string()).unwrap_or_default();
        ui.label(widgets::weak(format!(
            "Hands are saved as you play (once their review is done), so a session can be continued later with its stats, reviews and frequency score. Saved in {root}"
        )));
        ui.add_space(8.0);
        if ui
            .add(egui::Button::new(RichText::new("+  Start a new session").strong()).min_size(egui::vec2(220.0, 34.0)))
            .on_hover_text("With the current settings")
            .clicked()
        {
            new = true;
        }
        ui.add_space(8.0);
        let now = save::now_secs();
        let current = app.session.save_id().map(str::to_string);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for m in &app.sessions {
                let s = &m.summary;
                let game = if m.config.opponent.eq_ignore_ascii_case("random") {
                    if m.config.game == GameType::Custom {
                        "custom table".to_string()
                    } else {
                        m.config.game.label().to_lowercase()
                    }
                } else {
                    format!("all {}", m.config.opponent)
                };
                let playing = current.as_deref() == Some(m.id.as_str());
                widgets::section(ui, "", |ui| {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(format!("{} UTC", save::format_time(m.created))).strong());
                                ui.label(widgets::weak(format!("played {}", save::format_age(m.updated, now))));
                                if playing {
                                    widgets::pill(ui, "playing now", Color32::BLACK, theme::ACCENT);
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(format!("{} · {game} · {} hands ·", table_label(m.config.players), s.hands));
                                ui.label(RichText::new(widgets::signed_bb(s.net_chips)).color(theme::net_color(s.net_chips)));
                                ui.label(format!("· {} graded", s.decisions));
                                if let Some(sc) = s.score {
                                    ui.label(format!("· freq score {sc:.0}"));
                                }
                            });
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if app.confirm_delete.as_deref() == Some(m.id.as_str()) {
                                if ui.button(RichText::new("Delete it").color(theme::BAD)).clicked() {
                                    delete = Some(m.id.clone());
                                }
                                if ui.button("Keep").clicked() {
                                    app.confirm_delete = None;
                                }
                                ui.label(RichText::new("Delete this session and all its hands?").color(theme::WARN));
                            } else {
                                let del = ui.add_enabled(!playing, egui::Button::new("Delete"));
                                if del.on_disabled_hover_text("Start a new session first to delete this one.").clicked() {
                                    app.confirm_delete = Some(m.id.clone());
                                }
                                if ui.add_enabled(!playing, egui::Button::new(RichText::new("Continue").strong())).clicked() {
                                    cont = Some(m.id.clone());
                                }
                            }
                        });
                    });
                });
                ui.add_space(4.0);
            }
            if app.sessions.is_empty() {
                ui.label(widgets::weak("No saved sessions yet."));
            }
        });
    });
    if new {
        app.new_session();
    }
    if let Some(id) = cont {
        app.continue_session(&id);
    }
    if let Some(id) = delete {
        app.delete_session(&id);
    }
    if app.pressed(Key::Escape) {
        app.screen = Screen::Setup;
    }
}
