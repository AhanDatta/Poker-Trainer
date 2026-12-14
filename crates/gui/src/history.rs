//! Finished hands: results, grades, open the review, export.

use crate::app::{App, Screen};
use crate::{theme, widgets};
use egui::{Key, RichText};

pub fn show(app: &mut App, ctx: &egui::Context) {
    let n = app.session.history.len();
    let mut open = None;
    let mut export_md = None;
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.horizontal(|ui| {
            ui.heading(format!("Finished hands ({n})"));
            ui.label(widgets::weak("Click a hand to open its solver review."));
        });
        ui.add_space(4.0);
        if n == 0 {
            ui.label("No finished hands yet.");
            return;
        }
        let row_h = 30.0;
        let header = |ui: &mut egui::Ui| {
            ui.horizontal(|ui| {
                for (t, w) in [
                    ("#", 56.0),
                    ("Pos", 46.0),
                    ("Hand", 70.0),
                    ("Against", 230.0),
                    ("Result", 90.0),
                    ("Review", 260.0),
                ] {
                    ui.add_sized([w, 18.0], egui::Label::new(widgets::small_weak(t)));
                }
            });
        };
        header(ui);
        ui.separator();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, row_h, n, |ui, range| {
            for k in range {
                // Newest first.
                let i = n - 1 - k;
                let h = &app.session.history[i];
                let selected = app.history_selected == Some(i);
                let resp = ui
                    .horizontal(|ui| {
                        ui.set_height(row_h - 4.0);
                        ui.add_sized([56.0, 20.0], egui::Label::new(format!("#{}", h.id)));
                        ui.add_sized(
                            [46.0, 20.0],
                            egui::Label::new(RichText::new(h.state.position_name(h.hero)).color(theme::GOLD)),
                        );
                        ui.add_sized(
                            [70.0, 20.0],
                            egui::Label::new(widgets::Job::new(14.5).cards(&h.state.hole[h.hero]).build()),
                        );
                        ui.add_sized([230.0, 20.0], egui::Label::new(h.opponents_label()).truncate());
                        let net = h.hero_net().unwrap_or(0);
                        ui.add_sized(
                            [90.0, 20.0],
                            egui::Label::new(
                                RichText::new(widgets::signed_bb(net)).color(theme::net_color(net)).strong(),
                            ),
                        );
                        ui.allocate_ui(egui::vec2(260.0, 20.0), |ui| {
                            ui.horizontal(|ui| match h.review() {
                                None => {
                                    ui.label(widgets::small_weak("no postflop"));
                                }
                                Some(r) => r.with_status(|st| {
                                    if !st.finished {
                                        ui.spinner();
                                        ui.label(RichText::new("solving…").color(theme::WARN).small());
                                    } else if st.cancelled {
                                        ui.label(widgets::small_weak("cancelled"));
                                    }
                                    let first = st.decisions.first().map(|d| d.variant);
                                    for d in st.decisions.iter().filter(|d| Some(d.variant) == first) {
                                        ui.label(
                                            RichText::new(d.verdict.symbol())
                                                .color(theme::verdict_color(d.verdict))
                                                .strong(),
                                        )
                                        .on_hover_text(format!(
                                            "{} {}: {}",
                                            d.street,
                                            d.labels[d.chosen],
                                            d.verdict.label()
                                        ));
                                    }
                                }),
                            });
                        });
                        if h.review().is_some() && ui.small_button("Review").clicked() {
                            open = Some(i);
                        }
                        if ui
                            .small_button("Copy export")
                            .on_hover_text("Copy the hand and the solver's review as Markdown")
                            .clicked()
                        {
                            export_md = Some(i);
                        }
                    })
                    .response;
                let resp = resp.interact(egui::Sense::click());
                if selected {
                    ui.painter().rect_stroke(
                        resp.rect.expand(1.0),
                        4.0,
                        egui::Stroke::new(1.0_f32, theme::ACCENT),
                        egui::StrokeKind::Outside,
                    );
                }
                if resp.clicked() {
                    app.history_selected = Some(i);
                    if h.review().is_some() {
                        open = Some(i);
                    }
                }
            }
        });
    });
    // Keys: ↑/↓ select, Enter open, Esc back.
    let sel = app.history_selected.unwrap_or(n.saturating_sub(1));
    if n > 0 {
        if app.pressed(Key::ArrowUp) {
            app.history_selected = Some((sel + 1).min(n - 1));
        } else if app.pressed(Key::ArrowDown) {
            app.history_selected = Some(sel.saturating_sub(1));
        } else if app.pressed(Key::Enter) {
            open = Some(sel);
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
        if app.session.history[i].review().is_some() {
            app.open_review(Some(i));
        } else {
            app.flash("That hand has no solver review (it ended preflop).");
        }
    }
}
