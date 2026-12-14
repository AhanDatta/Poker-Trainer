//! The table: seats around the felt, the board, the hand log and the
//! action buttons.

use crate::app::{App, Screen};
use crate::theme;
use crate::widgets::{self, bb, paint_card};
use egui::{pos2, vec2, Align2, Color32, FontId, Key, Pos2, Rect, RichText, Stroke, StrokeKind};
use holdem::{Action, Street};
use trainer::LiveHand;

pub fn show(app: &mut App, ctx: &egui::Context) {
    if app.current().is_none() {
        app.start_hand();
    }
    keys(app);
    egui::SidePanel::right("log").default_width(310.0).min_width(220.0).show(ctx, |ui| {
        if let Some(hand) = app.current() {
            log_panel(ui, hand);
        }
    });
    egui::TopBottomPanel::bottom("actions")
        .frame(egui::Frame::new().fill(theme::PANEL).inner_margin(egui::Margin::symmetric(14, 10)))
        .show(ctx, |ui| actions_panel(app, ui));
    egui::CentralPanel::default().frame(egui::Frame::new().fill(theme::BG)).show(ctx, |ui| {
        if let Some(hand) = app.current() {
            felt(ui, hand, app.session.config.show_opponent_style);
        }
    });
}

fn keys(app: &mut App) {
    let finished = app.hand_finished();
    for k in app.keys.clone() {
        let ch = match k.key {
            Key::F => Some('F'),
            Key::C | Key::X | Key::K => Some('C'),
            Key::Num1 => Some('1'),
            Key::Num2 => Some('2'),
            Key::Num3 => Some('3'),
            Key::Num4 => Some('4'),
            Key::Num5 => Some('5'),
            Key::Num6 => Some('6'),
            Key::Num7 => Some('7'),
            Key::Num8 => Some('8'),
            Key::Num9 => Some('9'),
            Key::A => Some('A'),
            _ => None,
        };
        if let Some(ch) = ch {
            let acts = app.action_keys();
            let pick = if ch == 'A' {
                acts.iter().rev().find(|(_, a)| matches!(a, Action::Raise(_)))
            } else {
                acts.iter().find(|(c, _)| *c == ch)
            };
            if let Some(&(_, a)) = pick {
                app.hero_act(a);
                continue;
            }
        }
        match k.key {
            Key::N | Key::Enter if finished => app.start_hand(),
            Key::R if finished => app.open_review(None),
            Key::R => app.flash("Finish the hand first, then open the solver review."),
            Key::H => app.goto(Screen::History),
            Key::G => app.goto(Screen::Score),
            Key::S | Key::Escape => {
                if finished {
                    app.goto(Screen::Setup);
                } else {
                    app.flash("Finish this hand before changing settings.");
                }
            }
            _ => {}
        }
    }
}

fn seat_name(hand: &LiveHand, seat: usize, show_style: bool) -> String {
    if seat == hand.hero {
        return "You".into();
    }
    let st = &hand.state;
    let who = if st.num_players() == 2 { "Villain".to_string() } else { format!("Player {}", seat + 1) };
    match hand.profiles[seat].as_ref() {
        Some(p) if show_style || hand.is_finished() => format!("{who} · {}", p.name),
        _ => who,
    }
}

/// Seats around an oval felt, the board and the pot in the middle.
fn felt(ui: &mut egui::Ui, hand: &LiveHand, show_style: bool) {
    let full = ui.available_rect_before_wrap();
    let rect = full.shrink2(vec2(100.0, 84.0));
    let painter = ui.painter_at(full);
    let st = &hand.state;
    let n = st.num_players();
    // The table.
    let radius = (rect.height() / 2.0).min(255.0);
    painter.rect_filled(rect.expand(12.0), radius + 12.0, theme::FELT_EDGE);
    painter.rect_filled(rect, radius, theme::FELT);
    painter.rect_stroke(
        rect.shrink(10.0),
        radius - 10.0,
        Stroke::new(1.5_f32, Color32::from_white_alpha(18)),
        StrokeKind::Inside,
    );
    let center = rect.center();
    let (rx, ry) = (rect.width() / 2.0, rect.height() / 2.0);
    let seat_pos = |k: usize| -> Pos2 {
        // Hero at the bottom, then clockwise (to the hero's left first).
        let a = std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::TAU / n as f32;
        pos2(center.x + rx * a.cos(), center.y + ry * a.sin())
    };
    let showdown = hand.is_finished() && hand.settlement().is_some_and(|s| s.showdown);
    // Board and pot.
    let ch = (rect.height() * 0.2).clamp(46.0, 92.0);
    let cw = ch * 0.72;
    let gap = ch * 0.1;
    let total_w = 5.0 * cw + 4.0 * gap;
    let top = center.y - ch * 0.45;
    for i in 0..5 {
        let r =
            Rect::from_min_size(pos2(center.x - total_w / 2.0 + i as f32 * (cw + gap), top), vec2(cw, ch));
        paint_card(&painter, r, st.board.get(i).copied(), false);
    }
    painter.text(
        pos2(center.x, top - 10.0),
        Align2::CENTER_BOTTOM,
        format!("Pot {}", bb(st.pot())),
        FontId::proportional(18.0),
        Color32::from_rgb(250, 230, 160),
    );
    painter.text(
        pos2(center.x, top + ch + 8.0),
        Align2::CENTER_TOP,
        if hand.is_finished() { "Hand over".to_string() } else { st.street.to_string() },
        FontId::proportional(13.0),
        Color32::from_white_alpha(150),
    );
    for k in 0..n {
        let seat = (hand.hero + k) % n;
        let p = seat_pos(k);
        let is_hero = seat == hand.hero;
        let w = if is_hero { 190.0 } else { 170.0 };
        let box_rect = Rect::from_center_size(p, vec2(w, 56.0));
        let folded = st.folded[seat];
        let to_act = st.to_act == Some(seat) && !hand.is_finished();
        // Hole cards above the box.
        let hc = if is_hero { 74.0 } else { 46.0 };
        let hw = hc * 0.72;
        let show = is_hero || (showdown && !folded);
        if !folded || is_hero {
            for (i, c) in st.hole[seat].iter().enumerate() {
                let x = p.x - hw - 2.0 + i as f32 * (hw + 4.0);
                let r = Rect::from_min_size(pos2(x, box_rect.top() - hc * 0.78), vec2(hw, hc));
                if show {
                    paint_card(&painter, r, Some(*c), false);
                } else {
                    paint_card(&painter, r, None, true);
                }
            }
        }
        let fill = if folded { Color32::from_rgb(30, 33, 40) } else { theme::CARD_BG };
        painter.rect_filled(box_rect, 8.0, fill);
        let stroke = if to_act {
            Stroke::new(2.5_f32, theme::GOLD)
        } else if is_hero {
            Stroke::new(1.5_f32, theme::ACCENT)
        } else {
            Stroke::new(1.0_f32, theme::BORDER)
        };
        painter.rect_stroke(box_rect, 8.0, stroke, StrokeKind::Inside);
        let alpha = if folded { 0.45 } else { 1.0 };
        let name_color = if is_hero { theme::ACCENT } else { theme::TEXT };
        painter.text(
            box_rect.left_top() + vec2(10.0, 7.0),
            Align2::LEFT_TOP,
            seat_name(hand, seat, show_style),
            FontId::proportional(14.0),
            name_color.gamma_multiply(alpha),
        );
        painter.text(
            box_rect.right_top() + vec2(-10.0, 7.0),
            Align2::RIGHT_TOP,
            st.position_name(seat),
            FontId::proportional(13.0),
            theme::GOLD.gamma_multiply(alpha),
        );
        let status = if folded {
            "Folded".to_string()
        } else if st.is_all_in(seat) {
            format!("{} · ALL-IN", bb(st.stacks[seat]))
        } else {
            bb(st.stacks[seat])
        };
        painter.text(
            box_rect.left_bottom() + vec2(10.0, -7.0),
            Align2::LEFT_BOTTOM,
            status,
            FontId::proportional(15.0),
            if st.is_all_in(seat) && !folded { theme::BAD } else { theme::TEXT.gamma_multiply(alpha) },
        );
        if let Some(s) = hand.settlement().filter(|_| hand.is_finished()) {
            let net = s.net[seat];
            if net != 0 {
                painter.text(
                    box_rect.right_bottom() + vec2(-10.0, -7.0),
                    Align2::RIGHT_BOTTOM,
                    widgets::signed_bb(net),
                    FontId::proportional(14.0),
                    theme::net_color(net),
                );
            }
        }
        // Bet in front of the seat.
        let commit = st.street_commit[seat];
        if commit > 0 {
            let bp = p + (center - p) * 0.42;
            painter.circle_filled(bp - vec2(18.0, 0.0), 8.0, Color32::from_rgb(220, 70, 70));
            painter.circle_stroke(bp - vec2(18.0, 0.0), 8.0, Stroke::new(1.5_f32, Color32::WHITE));
            painter.text(
                bp - vec2(6.0, 0.0),
                Align2::LEFT_CENTER,
                bb(commit),
                FontId::proportional(14.0),
                Color32::WHITE,
            );
        }
        if seat == st.button {
            let dp = p + (center - p) * 0.22 + vec2(w * 0.42, 0.0);
            painter.circle_filled(dp, 11.0, Color32::from_rgb(245, 245, 240));
            painter.text(dp, Align2::CENTER_CENTER, "D", FontId::proportional(12.0), Color32::BLACK);
        }
    }
}

fn log_panel(ui: &mut egui::Ui, hand: &LiveHand) {
    ui.add_space(6.0);
    ui.label(RichText::new(format!("Hand #{}", hand.id)).strong().color(theme::ACCENT));
    ui.separator();
    egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
        let mut street = None;
        for e in &hand.log {
            if street != Some(e.street) && e.seat.is_some() {
                street = Some(e.street);
            }
            let color = match e.seat {
                Some(s) if s == hand.hero => theme::ACCENT,
                Some(_) => theme::TEXT,
                None => theme::WARN,
            };
            ui.label(RichText::new(&e.text).color(color));
        }
    });
}

fn actions_panel(app: &mut App, ui: &mut egui::Ui) {
    let Some(hand) = app.current() else { return };
    let mut act = None;
    let mut cmd = None;
    ui.horizontal(|ui| {
        if hand.hero_to_act() {
            if let Some(roll) = hand.current_roll().filter(|_| app.session.config.show_rng) {
                widgets::pill(ui, format!("RNG {roll:02}"), Color32::BLACK, Color32::from_rgb(250, 225, 120))
                    .on_hover_text("A random number 0-99 for mixing: with a 30% bet, bet on 0-29.");
                ui.add_space(6.0);
            }
            let ctx = hand.action_context().unwrap();
            let acts = hand.hero_actions();
            let keys = widgets::action_keys(&acts);
            for (i, &a) in acts.iter().enumerate() {
                let label = trainer::fmt::action_label(a, &ctx);
                if widgets::action_button(ui, &label, keys[i], theme::action_color(&acts, i), 110.0).clicked()
                {
                    act = Some(a);
                }
            }
            ui.add_space(10.0);
            let mut info = format!("To call {} · pot {}", bb(ctx.to_call), bb(ctx.pot));
            if hand.state.street == Street::Preflop {
                info.push_str(" · A = largest raise");
            }
            ui.label(widgets::weak(info));
        } else if hand.is_finished() {
            let net = hand.hero_net().unwrap_or(0);
            let text =
                if net >= 0 { format!("You won {}", bb(net)) } else { format!("You lost {}", bb(-net)) };
            ui.label(RichText::new(text).size(20.0).strong().color(theme::net_color(net)));
            ui.add_space(16.0);
            let next = ui.add(
                egui::Button::new(RichText::new("Next hand  [N]").strong().color(Color32::BLACK))
                    .fill(theme::ACCENT)
                    .min_size(vec2(140.0, 36.0)),
            );
            if next.clicked() {
                cmd = Some('n');
            }
            let has_review = hand.review().is_some();
            let review = ui
                .add_enabled(has_review, egui::Button::new("Solver review  [R]").min_size(vec2(150.0, 36.0)));
            if review.on_disabled_hover_text("The hand ended before the flop: nothing to review.").clicked() {
                cmd = Some('r');
            }
            if ui.add(egui::Button::new("History  [H]").min_size(vec2(110.0, 36.0))).clicked() {
                cmd = Some('h');
            }
            if ui.add(egui::Button::new("Settings  [S]").min_size(vec2(110.0, 36.0))).clicked() {
                cmd = Some('s');
            }
        } else {
            let who = hand.state.to_act.map(|s| hand.state.position_name(s)).unwrap_or("Dealer");
            ui.spinner();
            ui.label(widgets::weak(format!("{who} is thinking…")));
        }
    });
    ui.add_space(4.0);
    ui.horizontal(|ui| solver_status(ui, hand));
    if let Some(a) = act {
        app.hero_act(a);
    }
    match cmd {
        Some('n') => app.start_hand(),
        Some('r') => app.open_review(None),
        Some('h') => app.goto(Screen::History),
        Some('s') => app.goto(Screen::Setup),
        _ => {}
    }
}

/// " · 1:23" for a running solve stage.
pub fn elapsed(s: &trainer::ReviewStatus) -> String {
    match s.stage_since {
        Some(t) if !s.finished && s.stage.contains("solving") => {
            let secs = t.elapsed().as_secs();
            format!(" · {}:{:02}", secs / 60, secs % 60)
        }
        _ => String::new(),
    }
}

fn solver_status(ui: &mut egui::Ui, hand: &LiveHand) {
    let color = Color32::from_rgb(200, 150, 240);
    match hand.review() {
        None => {
            ui.label(widgets::small_weak(if hand.is_finished() {
                "No postflop decisions to review in this hand."
            } else if hand.hero_folded() {
                "You folded: nothing to review."
            } else {
                "The solver review starts when the flop is dealt."
            }));
        }
        Some(r) => {
            let (text, running) = r.with_status(|s| {
                if s.finished && s.error.is_none() {
                    return (
                        if s.cancelled {
                            "Solver: review cancelled.".to_string()
                        } else {
                            format!("Solver: review ready ({} decisions graded).", s.decisions.len())
                        },
                        false,
                    );
                }
                if let Some(e) = &s.error {
                    return (format!("Solver error: {e}"), false);
                }
                let mut text = format!("Solver: {}", s.stage);
                if let Some(p) = s.progress {
                    text.push_str(&format!(
                        " — iteration {} · exploitability {:.2}% pot",
                        p.iteration, p.exploitability_pct
                    ));
                }
                text.push_str(&elapsed(s));
                (text, true)
            });
            if running {
                ui.spinner();
            }
            ui.label(RichText::new(text).color(color).small());
        }
    }
}
