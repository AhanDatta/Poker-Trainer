//! The frequency score and the saved-sessions screens.

use crate::app::{App, Screen};
use crate::{strategy, theme, widgets};
use egui::{Color32, Key, RichText};
use trainer::config::GameType;
use trainer::save;
use trainer::scoring::{CategoryCell, FrequencyReport, Measure, SpotRow};
use trainer::{LiveHand, Stats, Verdict};

/// Graded decisions before the frequency score is shown as a number.
pub const MIN_SCORE_DECISIONS: usize = 20;
/// Graded decisions before the top bar shows percentages.
pub const MIN_TOPBAR_DECISIONS: usize = 5;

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

/// The score in words.
pub fn score_words(score: f64) -> &'static str {
    if score >= 90.0 {
        "your frequencies match the solver's"
    } else if score >= 75.0 {
        "close to the solver's frequencies, with some leaks"
    } else if score >= 50.0 {
        "noticeable leaks in how often you take each option"
    } else {
        "far from the solver's frequencies"
    }
}

const VERDICTS: [Verdict; 5] =
    [Verdict::Best, Verdict::Good, Verdict::Inaccuracy, Verdict::Mistake, Verdict::Blunder];

/// Grade counts: a bar and a legend.
fn verdict_counts(ui: &mut egui::Ui, count: impl Fn(Verdict) -> usize) {
    let segs: Vec<(f32, Color32)> =
        VERDICTS.iter().map(|&v| (count(v) as f32, theme::verdict_color(v))).filter(|s| s.0 > 0.0).collect();
    let w = ui.available_width().min(620.0);
    widgets::mix_bar(ui, &segs, egui::vec2(w, 16.0));
    ui.horizontal_wrapped(|ui| {
        for v in VERDICTS {
            ui.label(
                RichText::new(format!("{} {} {}", v.symbol(), v.label(), count(v)))
                    .color(theme::verdict_color(v)),
            );
            ui.add_space(6.0);
        }
    });
}

/// The preflop grades: against the charts, so without EV, and apart from
/// the solver's. `rough`: the charts are for other stacks than some hands'.
fn preflop(ui: &mut egui::Ui, st: &Stats, rough: bool) {
    widgets::section(ui, "Your preflop grades (against the charts)", |ui| {
        ui.set_width(ui.available_width());
        if st.preflop_decisions == 0 {
            ui.label("No graded decisions yet.");
            ui.label(widgets::weak(
                "Every preflop decision at a spot the charts cover is graded when the hand is over, by how often the chart plays your action with your hand: Best (its main action, or at least 50%), Good (≥15%), Inaccuracy (≥5%), Mistake (≥1%), Blunder (less).",
            ));
            return;
        }
        verdict_counts(ui, |v| st.preflop_verdicts.get(&v).copied().unwrap_or(0));
        ui.label(format!(
            "{} · {:.0}% Best or Good.",
            decisions(st.preflop_decisions),
            100.0 * st.preflop_accuracy()
        ));
        ui.label(widgets::weak(
            "Frequencies, not EV: these don't count in the average loss or the frequency score.",
        ));
        if rough {
            ui.label(widgets::weak(
                "The built-in charts are for 100bb stacks: some of these hands were played at others, where the grades are a rough guide.",
            ));
        }
    });
}

/// The solver's grades.
fn postflop(ui: &mut egui::Ui, st: &Stats) {
    widgets::section(ui, "Your postflop grades (against the solver)", |ui| {
        ui.set_width(ui.available_width());
        if st.decisions == 0 {
            ui.label("No graded decisions yet.");
            ui.label(widgets::weak(
                "Every postflop decision of a hand that reaches the flop is graded by EV once its review finishes: Best (gave up ≤1% of the pot), Good (≤3%), Inaccuracy (≤6%), Mistake (≤12%), Blunder (more).",
            ));
            return;
        }
        verdict_counts(ui, |v| st.verdicts.get(&v).copied().unwrap_or(0));
        ui.label(format!(
            "{} in {} hand{} · {:.0}% Best or Good · on average you gave up {:.1}% of the pot per decision.",
            decisions(st.decisions),
            st.hands,
            if st.hands == 1 { "" } else { "s" },
            100.0 * st.accuracy(),
            st.avg_loss_pct()
        ));
        if st.decisions < MIN_SCORE_DECISIONS {
            ui.label(widgets::weak(
                "A handful of decisions says little: the picture firms up after a few dozen.",
            ));
        }
        if st.reviews_pending > 0 {
            ui.label(
                RichText::new(format!(
                    "{} review(s) still solving: their grades come in when done (dealing the next hand stops them).",
                    st.reviews_pending
                ))
                .color(theme::WARN),
            );
        }
    });
}

fn report(ui: &mut egui::Ui, r: &FrequencyReport, pot_weighted: bool) {
    let c = &r.calibration;
    widgets::section(ui, "", |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new("Frequency score").size(18.0).color(theme::ACCENT).strong());
            ui.label(RichText::new(format!("{:.0}", c.score())).size(26.0).strong());
            ui.label(widgets::weak(format!("/ 100 · ± {:.0} from luck", c.uncertainty())));
        });
        ui.label(RichText::new(format!("{}.", widgets::capitalize(score_words(c.score())))).strong());
        if c.p_value < 0.05 {
            ui.label(RichText::new("More than luck explains: see the leaks below.").color(theme::WARN));
        } else {
            ui.label(RichText::new("Consistent with the solver's frequencies so far.").color(theme::GOOD));
        }
        ui.label(widgets::weak(format!(
            "From {} heads-up decisions{}: 100 means your choices differ from the solver's mixes no more than luck explains.",
            r.decisions,
            if pot_weighted { ", weighted by pot size" } else { "" }
        )));
    });
    ui.add_space(8.0);
    widgets::section(ui, "Tendencies", |ui| {
        ui.set_width(ui.available_width());
        egui::Grid::new("tendencies").num_columns(3).spacing([14.0, 6.0]).show(ui, |ui| {
            ui.label(RichText::new("Aggression").color(theme::ACCENT));
            ui.label(aggression_words(&r.aggression));
            ui.label(widgets::small_weak(format!("{:+.3}, {}", r.aggression.value, z_text(r.aggression.z))));
            ui.end_row();
            ui.label(RichText::new("Mixing").color(theme::ACCENT));
            ui.label(mixing_words(&r.mixing));
            ui.label(widgets::small_weak(format!("{:.2}, {}", r.mixing.value, z_text(r.mixing.z))));
            ui.end_row();
        });
    });
    ui.add_space(8.0);
    let leaks = r.leaks();
    widgets::section(ui, if leaks.is_empty() { "No significant leaks yet" } else { "Biggest leaks" }, |ui| {
        ui.set_width(ui.available_width());
        if leaks.is_empty() {
            ui.label(widgets::weak("No spot differs from the solver by more than luck explains."));
        }
        for row in leaks.iter().take(5) {
            leak_row(ui, row);
        }
    });
    ui.add_space(8.0);
    egui::CollapsingHeader::new(RichText::new("Details: every spot and the statistics").color(theme::ACCENT))
        .id_salt("score-details")
        .show(ui, |ui| {
            ui.label(widgets::weak(format!(
                "Your choices deviate {:.1}% from the solver's mixes for your hands; a player sampling from those mixes would show {:.1}% on these decisions by luck alone (95% of the time under {:.1}%). p {}.",
                100.0 * c.deviation,
                100.0 * c.noise,
                100.0 * c.noise_hi,
                p_text(c.p_value)
            )));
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
                        RichText::new(row.spot.label()).color(if flag { theme::WARN } else { theme::ACCENT }).strong(),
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

/// Before the frequency score means anything.
fn not_enough(ui: &mut egui::Ui, scored: usize) {
    widgets::section(ui, "Frequency score: not enough data yet", |ui| {
        ui.set_width(ui.available_width());
        let w = ui.available_width().min(620.0);
        ui.add(
            egui::ProgressBar::new(scored as f32 / MIN_SCORE_DECISIONS as f32)
                .desired_width(w)
                .text(format!("{scored} of {MIN_SCORE_DECISIONS} heads-up decisions scored")),
        );
        ui.label("The score compares how often you take each option (fold, check, call, each bet size, all-in) with the solver's mixes for the hands you held, spot by spot, and tells leaks from luck. It needs a few dozen decisions to say anything.");
        ui.label(widgets::weak(
            "Tip: the RNG number at each decision helps you play mixes (e.g. bet 30%: bet on 0-29).",
        ));
    });
}

pub fn show_score(app: &mut App, ctx: &egui::Context) {
    egui::CentralPanel::default().show(ctx, |ui| {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let w = ui.available_width().min(900.0);
            ui.allocate_ui(egui::vec2(w, 0.0), |ui| score_body(app, ui));
        });
    });
    if app.pressed(Key::Escape) {
        app.screen = if app.prev_screen == Screen::Score { Screen::Setup } else { app.prev_screen };
    }
}

fn score_body(app: &App, ui: &mut egui::Ui) {
    ui.heading("How you're doing");
    ui.add_space(6.0);
    let st = app.session.stats();
    let cfg = &app.session.config;
    let graded = |h: &LiveHand| h.preflop_grades().iter().any(|g| g.verdict.is_some());
    let rough = app.session.history.iter().any(|h| graded(h) && strategy::rough_charts(h, cfg));
    preflop(ui, &st, rough);
    ui.add_space(8.0);
    postflop(ui, &st);
    ui.add_space(8.0);
    match app.session.report() {
        Some(r) if r.decisions >= MIN_SCORE_DECISIONS => {
            report(ui, r, app.session.config.scoring.pot_weighted)
        }
        r => not_enough(ui, r.map_or(0, |r| r.decisions)),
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
                                ui.label(format!("· {} graded postflop", decisions(s.decisions)));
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
