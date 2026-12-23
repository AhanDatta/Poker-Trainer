//! The table: seats around the felt, the board, the hand log and the
//! action buttons.

use crate::app::{App, Screen};
use crate::history::{grade_pill, preflop_grades, solver_grades};
use crate::review::reviewable;
use crate::theme;
use crate::widgets::{self, bb, paint_card, Job};
use egui::{pos2, vec2, Align2, Color32, FontId, Key, Pos2, Rect, RichText, Stroke, StrokeKind, Vec2};
use holdem::{Action, Street};
use trainer::LiveHand;

pub fn show(app: &mut App, ctx: &egui::Context) {
    if app.current().is_none() {
        app.start_hand();
    }
    keys(app);
    let mut cmd = None;
    let side = log_width(ctx.content_rect().width());
    egui::SidePanel::right("log").default_width(side).min_width(240.0).show(ctx, |ui| {
        if let Some(hand) = app.current() {
            cmd = log_panel(ui, hand, app.session.config.solver.enabled);
        }
    });
    if cmd == Some('r') {
        app.open_review(None);
    }
    egui::TopBottomPanel::bottom("actions")
        .frame(egui::Frame::new().fill(theme::PANEL).inner_margin(egui::Margin::symmetric(14, 12)))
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
            Key::R => app.flash("Finish the hand first, then open its review."),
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

/// Width of the hand log beside the table for a window `width` wide.
pub fn log_width(width: f32) -> f32 {
    (width * 0.22).clamp(250.0, 360.0)
}

/// Room around the felt for the seats that stick out of it: heads-up has
/// seats only at the top and bottom, so the felt can use nearly the whole
/// width; with more players the side seats need room too.
pub fn felt_margins(full: Rect, n: usize) -> Vec2 {
    let side = if n == 2 { 36.0f32.max(full.width() * 0.03) } else { 110.0f32.max(full.width() * 0.11) };
    vec2(side, 48.0f32.max(full.height() * 0.075))
}

/// Where the felt goes in `full`: a stadium of fixed proportions, centered,
/// leaving room around it for the seats.
pub fn felt_rect(full: Rect, n: usize) -> Rect {
    let avail = full.shrink2(felt_margins(full, n));
    let w = avail.width().min(avail.height() * 1.8).clamp(320.0, 1500.0);
    // Taller than 1.8:1 on a narrow area: the seats need the height.
    let h = (w / 1.8).max(avail.height().min(310.0)).min(avail.height()).max(160.0);
    Rect::from_center_size(full.center(), vec2(w, h))
}

/// Seat centers on the felt's rail: the hero (k = 0) at the bottom, then
/// clockwise.
pub fn seat_points(rect: Rect, n: usize) -> Vec<Pos2> {
    let center = rect.center();
    let (rx, ry) = (rect.width() / 2.0, rect.height() / 2.0);
    (0..n)
        .map(|k| {
            let a = std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::TAU / n as f32;
            pos2(center.x + rx * a.cos(), center.y + ry * a.sin())
        })
        .collect()
}

/// Room above the board for the street and pot line (at full scale).
pub const POT_LABEL: Vec2 = vec2(220.0, 30.0);

/// The five board cards, centered on the felt.
pub fn board_cards(rect: Rect) -> [Rect; 5] {
    let ch = (rect.height() * 0.22).clamp(44.0, 132.0);
    let cw = ch * 0.72;
    let gap = ch * 0.1;
    let total_w = 5.0 * cw + 4.0 * gap;
    let c = rect.center();
    std::array::from_fn(|i| {
        Rect::from_min_size(pos2(c.x - total_w / 2.0 + i as f32 * (cw + gap), c.y - ch / 2.0), vec2(cw, ch))
    })
}

/// The point where a ray from `p` (inside `r`) in direction `d` leaves `r`.
pub fn exit_point(r: Rect, p: Pos2, d: Vec2) -> Pos2 {
    let t = |lo: f32, hi: f32, from: f32, dir: f32| {
        if dir > 1e-6 {
            (hi - from) / dir
        } else if dir < -1e-6 {
            (lo - from) / dir
        } else {
            f32::INFINITY
        }
    };
    let s = t(r.left(), r.right(), p.x, d.x).min(t(r.top(), r.bottom(), p.y, d.y)).max(0.0);
    if s.is_finite() {
        p + d * s
    } else {
        p
    }
}

/// One seat's layout: the nameplate, the hole cards (on the side facing
/// the middle of the table) and the bet (in front of both).
/// Room a bet label (chip and amount) takes at full scale.
pub const BET_SIZE: Vec2 = vec2(90.0, 26.0);
/// Room the dealer button takes at full scale.
pub const DEALER_SIZE: Vec2 = vec2(24.0, 24.0);

/// One seat's layout: the nameplate, the hole cards (on the side facing
/// the middle of the table) and the bet (in front of both).
pub struct SeatLayout {
    pub plate: Rect,
    pub cards: [Rect; 2],
    pub bet: Pos2,
    pub dealer: Pos2,
}

/// The whole table in `full`: the felt, how big the seats are drawn, and
/// every seat (the hero first, then clockwise).
pub struct TableLayout {
    pub felt: Rect,
    pub scale: f32,
    pub seats: Vec<SeatLayout>,
}

/// How big the seats are drawn (1 = full size): with the felt, so a big
/// window gets big seats; smaller on a full table.
pub fn seat_scale(felt: Rect, n: usize) -> f32 {
    let s = (felt.height() / 420.0).min(felt.width() / 760.0);
    if n > 6 {
        (s * 0.88).clamp(0.66, 1.2)
    } else {
        s.clamp(0.72, 1.4)
    }
}

fn rotate(v: Vec2, deg: f32) -> Vec2 {
    let (sn, cs) = deg.to_radians().sin_cos();
    vec2(v.x * cs - v.y * sn, v.x * sn + v.y * cs)
}

pub fn table_layout(full: Rect, n: usize) -> TableLayout {
    let felt = felt_rect(full, n);
    let s = seat_scale(felt, n);
    let center = felt.center();
    let board = board_cards(felt);
    let label = pot_label(felt, s);
    // Plates and cards.
    let mut seats: Vec<(Pos2, Rect, [Rect; 2], Vec2)> = Vec::new();
    for (k, p) in seat_points(felt, n).into_iter().enumerate() {
        let is_hero = k == 0;
        let plate =
            Rect::from_center_size(p, if is_hero { vec2(214.0, 60.0) } else { vec2(180.0, 54.0) } * s);
        let ch = if is_hero { 96.0 } else { 56.0 } * s;
        let cw = ch * 0.72;
        let gap = 4.0 * s;
        let to_mid = center - p;
        let (x0, y) = if !is_hero && to_mid.y.abs() < 0.3 * felt.height() / 2.0 {
            // Level with the middle: cards beside the plate, toward the middle.
            let x0 = if to_mid.x > 0.0 { plate.right() + gap } else { plate.left() - 2.0 * (cw + gap) };
            (x0, p.y - ch / 2.0)
        } else {
            // Cards above the plate on the lower half, below it on the upper.
            (p.x - cw - gap / 2.0, if to_mid.y < 0.0 { plate.top() - gap - ch } else { plate.bottom() + gap })
        };
        let cards = [
            Rect::from_min_size(pos2(x0, y), vec2(cw, ch)),
            Rect::from_min_size(pos2(x0 + cw + gap, y), vec2(cw, ch)),
        ];
        // Bets go toward the middle: straight in from the sides, mostly
        // vertically from the others (clear of the board).
        let side = to_mid.x.abs() > 0.8 * felt.width() / 2.0;
        let d = vec2(to_mid.x * if side { 1.0 } else { 0.35 }, to_mid.y).normalized();
        seats.push((p, plate, cards, if d.is_finite() { d } else { vec2(0.0, -1.0) }));
    }
    let mut taken: Vec<Rect> = board.iter().copied().chain([label]).collect();
    for (_, plate, cards, _) in &seats {
        taken.extend([*plate, cards[0], cards[1]]);
    }
    let free =
        |r: Rect, taken: &[Rect], area: Rect| area.contains_rect(r) && !taken.iter().any(|t| t.intersects(r));
    let bet_size = BET_SIZE * s;
    let plates: Vec<Rect> = seats.iter().map(|x| x.1).collect();
    // A bet reads as a seat's when no other plate is nearer.
    let nearest = |c: Pos2, own: Rect| {
        let d = own.distance_to_pos(c);
        plates.iter().all(|q| *q == own || q.distance_to_pos(c) > d)
    };
    let mut out = Vec::new();
    for (p, plate, cards, d) in &seats {
        let all = plate.union(cards[0]).union(cards[1]);
        // The first free spot near the seat, trying straight in first.
        let mut bet = None;
        'search: for extra in [0.0, 14.0, 28.0, 42.0] {
            for deg in [0.0, 25.0, -25.0, 50.0, -50.0, 75.0, -75.0, 100.0, -100.0, 125.0, -125.0] {
                let dr = rotate(*d, deg);
                let c = exit_point(all.expand2(bet_size / 2.0 + vec2(6.0, 6.0)), *p, dr) + dr * extra;
                let r = Rect::from_center_size(c, bet_size);
                if free(r, &taken, felt.shrink(6.0)) && nearest(c, *plate) {
                    bet = Some(c);
                    break 'search;
                }
            }
        }
        let bet = bet.unwrap_or_else(|| exit_point(all.expand2(bet_size / 2.0 + vec2(6.0, 6.0)), *p, *d));
        taken.push(Rect::from_center_size(bet, bet_size));
        // The dealer button: outer side of the plate, else the inner side,
        // else above or below it.
        let outer = if p.x < center.x - 1.0 { -1.0 } else { 1.0 };
        let dealer_size = DEALER_SIZE * s;
        let half = plate.width() / 2.0 + dealer_size.x * 0.7;
        let tries = [
            *p + vec2(outer * half, 0.0),
            *p - vec2(outer * half, 0.0),
            plate.center_top() + vec2(plate.width() * 0.35, -dealer_size.y * 0.65),
            plate.center_bottom() + vec2(plate.width() * 0.35, dealer_size.y * 0.65),
        ];
        let dealer = tries
            .into_iter()
            .find(|&c| free(Rect::from_center_size(c, dealer_size), &taken, full))
            .unwrap_or(tries[0]);
        taken.push(Rect::from_center_size(dealer, dealer_size));
        out.push(SeatLayout { plate: *plate, cards: *cards, bet, dealer });
    }
    TableLayout { felt, scale: s, seats: out }
}

/// The street and pot line above the board.
pub fn pot_label(felt: Rect, scale: f32) -> Rect {
    let board = board_cards(felt);
    let size = POT_LABEL * scale;
    Rect::from_center_size(pos2(felt.center().x, board[0].top() - size.y / 2.0), size)
}

/// Seats around the felt, the board and the pot in the middle.
fn felt(ui: &mut egui::Ui, hand: &LiveHand, show_style: bool) {
    let full = ui.available_rect_before_wrap();
    let painter = ui.painter_at(full);
    let st = &hand.state;
    let n = st.num_players();
    let layout = table_layout(full, n);
    let rect = layout.felt;
    let radius = rect.height() / 2.0;
    painter.rect_filled(rect.expand(12.0), radius + 12.0, theme::FELT_EDGE);
    painter.rect_filled(rect, radius, theme::FELT);
    painter.rect_stroke(
        rect.shrink(10.0),
        radius - 10.0,
        Stroke::new(1.5_f32, Color32::from_white_alpha(18)),
        StrokeKind::Inside,
    );
    let center = rect.center();
    let scale = layout.scale;
    let font = |px: f32| FontId::proportional((px * scale).max(11.0));
    let showdown = hand.is_finished() && hand.settlement().is_some_and(|s| s.showdown);
    // Board and pot.
    let board = board_cards(rect);
    for (i, r) in board.iter().enumerate() {
        paint_card(&painter, *r, st.board.get(i).copied(), false);
    }
    // Above the board, centered: the street and the pot.
    let top = board[0].top();
    let street = if hand.is_finished() { "Hand over".to_string() } else { st.street.to_string() };
    let street = painter.layout_no_wrap(street, font(15.0), Color32::from_white_alpha(160));
    let pot =
        painter.layout_no_wrap(format!("Pot {}", bb(st.pot())), font(22.0), Color32::from_rgb(250, 230, 160));
    let x = center.x - (street.size().x + 10.0 + pot.size().x) / 2.0;
    let y = top - 4.0;
    painter.galley(pos2(x, y - street.size().y - 2.0), street.clone(), Color32::WHITE);
    painter.galley(pos2(x + street.size().x + 10.0, y - pot.size().y), pot, Color32::WHITE);
    for k in 0..n {
        let seat = (hand.hero + k) % n;
        let is_hero = seat == hand.hero;
        let lay = &layout.seats[k];
        let folded = st.folded[seat];
        let to_act = st.to_act == Some(seat) && !hand.is_finished();
        let show = is_hero || (showdown && !folded);
        if !folded || is_hero {
            for (r, c) in lay.cards.iter().zip(st.hole[seat]) {
                if show {
                    paint_card(&painter, *r, Some(c), false);
                } else {
                    paint_card(&painter, *r, None, true);
                }
            }
            if folded {
                // The hero's folded cards stay visible, dimmed.
                for r in &lay.cards {
                    painter.rect_filled(*r, 6.0, Color32::from_black_alpha(140));
                }
            }
        }
        let box_rect = lay.plate;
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
            box_rect.left_top() + vec2(10.0, 6.0) * scale,
            Align2::LEFT_TOP,
            seat_name(hand, seat, show_style),
            font(16.0),
            name_color.gamma_multiply(alpha),
        );
        painter.text(
            box_rect.right_top() + vec2(-10.0, 6.0) * scale,
            Align2::RIGHT_TOP,
            st.position_name(seat),
            font(15.0),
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
            box_rect.left_bottom() + vec2(10.0, -6.0) * scale,
            Align2::LEFT_BOTTOM,
            status,
            font(18.0),
            if st.is_all_in(seat) && !folded { theme::BAD } else { theme::TEXT.gamma_multiply(alpha) },
        );
        if let Some(s) = hand.settlement().filter(|_| hand.is_finished()) {
            let net = s.net[seat];
            if net != 0 {
                painter.text(
                    box_rect.right_bottom() + vec2(-10.0, -6.0) * scale,
                    Align2::RIGHT_BOTTOM,
                    widgets::signed_bb(net),
                    font(18.0),
                    theme::net_color(net),
                );
            }
        }
        // The bet in front of the seat: a chip and the amount, centered.
        let commit = st.street_commit[seat];
        if commit > 0 {
            let text = painter.layout_no_wrap(bb(commit), font(16.0), Color32::WHITE);
            let r = 9.0 * scale;
            let w = 2.0 * r + 6.0 * scale + text.size().x;
            let left = lay.bet.x - w / 2.0;
            let h = BET_SIZE.y * scale;
            let pill = Rect::from_min_size(pos2(left - 4.0, lay.bet.y - h / 2.0), vec2(w + 10.0, h));
            painter.rect_filled(pill, h / 2.0, Color32::from_black_alpha(110));
            let chip = pos2(left + r + 1.0, lay.bet.y);
            painter.circle_filled(chip, r, Color32::from_rgb(220, 70, 70));
            painter.circle_stroke(chip, r, Stroke::new(1.5_f32, Color32::WHITE));
            painter.galley(
                pos2(left + 2.0 * r + 6.0 * scale, lay.bet.y - text.size().y / 2.0),
                text,
                Color32::WHITE,
            );
        }
        if seat == st.button {
            painter.circle_filled(lay.dealer, DEALER_SIZE.x / 2.0 * scale, Color32::from_rgb(245, 245, 240));
            painter.text(lay.dealer, Align2::CENTER_CENTER, "D", font(13.0), Color32::BLACK);
        }
    }
}

fn log_panel(ui: &mut egui::Ui, hand: &LiveHand, solver_on: bool) -> Option<char> {
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("Hand #{}", hand.id)).strong().size(18.0).color(theme::ACCENT));
        let n = hand.state.num_players();
        ui.label(widgets::small_weak(if n == 2 { "Heads-up".to_string() } else { format!("{n}-handed") }));
    });
    ui.add_space(4.0);
    let cmd = solver_box(ui, hand, solver_on);
    ui.add_space(6.0);
    ui.label(RichText::new("Hand log").strong().size(16.0));
    ui.separator();
    let prefix = format!("Hand #{}: ", hand.id);
    egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
        for e in &hand.log {
            match e.seat {
                None if is_street_line(&e.text) => {
                    ui.add_space(4.0);
                    egui::Frame::new()
                        .fill(theme::CARD_BG)
                        .corner_radius(4.0)
                        .inner_margin(egui::Margin::symmetric(6, 3))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            Job::new(16.5).rich(&e.text, theme::GOLD).show(ui);
                        });
                }
                None => {
                    let text = e.text.strip_prefix(&prefix).unwrap_or(&e.text);
                    Job::new(14.5).rich(text, theme::WEAK).show(ui);
                }
                Some(s) => {
                    let color = if s == hand.hero { theme::ACCENT } else { theme::TEXT };
                    Job::new(16.0).rich(&e.text, color).show(ui);
                }
            }
        }
    });
    cmd
}

/// "Flop: Ah 3s 5d  (pot 5bb)" and the like.
fn is_street_line(text: &str) -> bool {
    ["Flop:", "Turn:", "River:"].iter().any(|s| text.starts_with(s))
}

fn actions_panel(app: &mut App, ui: &mut egui::Ui) {
    let Some(hand) = app.current() else { return };
    let mut act = None;
    let mut cmd = None;
    ui.horizontal(|ui| {
        if hand.hero_to_act() {
            if let Some(roll) = hand.current_roll().filter(|_| app.session.config.show_rng) {
                let text = RichText::new(format!("RNG {roll:02}"))
                    .size(widgets::BIG_TEXT)
                    .color(Color32::BLACK)
                    .strong();
                widgets::pill_text(ui, text, Color32::from_rgb(250, 225, 120))
                    .on_hover_text("A random number 0-99 for mixing: with a 30% bet, bet on 0-29.");
                ui.add_space(6.0);
            }
            let ctx = hand.action_context().unwrap();
            let acts = hand.hero_actions();
            let keys = widgets::action_keys(&acts);
            for (i, &a) in acts.iter().enumerate() {
                let label = trainer::fmt::action_label(a, &ctx);
                if widgets::action_button(ui, &label, keys[i], theme::action_color(&acts, i), 130.0).clicked()
                {
                    act = Some(a);
                }
            }
            ui.add_space(10.0);
            let mut info = if ctx.to_call > 0 {
                format!("To call {} · pot {}", bb(ctx.to_call), bb(ctx.pot))
            } else {
                format!("Pot {}", bb(ctx.pot))
            };
            if hand.state.street == Street::Preflop {
                info.push_str(" · A = largest raise");
            }
            ui.label(widgets::weak(info).size(16.0));
        } else if hand.is_finished() {
            let net = hand.hero_net().unwrap_or(0);
            let text =
                if net >= 0 { format!("You won {}", bb(net)) } else { format!("You lost {}", bb(-net)) };
            ui.label(RichText::new(text).size(22.0).strong().color(theme::net_color(net)));
            ui.add_space(16.0);
            let next = RichText::new("Next hand  [N]").strong().color(Color32::BLACK);
            if ui.add(widgets::big_button(next, Some(theme::ACCENT), 160.0)).clicked() {
                cmd = Some('n');
            }
            let review = ui.add_enabled(
                reviewable(hand),
                widgets::big_button(RichText::new("Review  [R]"), None, 170.0),
            );
            if review
                .on_disabled_hover_text("You made no decisions in this hand: nothing to review.")
                .clicked()
            {
                cmd = Some('r');
            }
            if ui.add(widgets::big_button(RichText::new("History  [H]"), None, 120.0)).clicked() {
                cmd = Some('h');
            }
            if ui.add(widgets::big_button(RichText::new("Settings  [S]"), None, 120.0)).clicked() {
                cmd = Some('s');
            }
        } else {
            let who = hand.state.to_act.map(|s| hand.state.position_name(s)).unwrap_or("Dealer");
            // As tall as the buttons, so the table doesn't jump.
            ui.allocate_exact_size(vec2(0.0, widgets::BIG_BUTTON), egui::Sense::hover());
            ui.spinner();
            ui.label(widgets::weak(format!("{who} is thinking…")).size(16.0));
        }
    });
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

/// The review of this hand: the preflop grades (once it's over), what the
/// solver is doing and how far along it is, and a button to open it when
/// ready. Returns 'r' when clicked.
fn solver_box(ui: &mut egui::Ui, hand: &LiveHand, solver_on: bool) -> Option<char> {
    let purple = Color32::from_rgb(200, 150, 240);
    let mut cmd = None;
    egui::Frame::new()
        .fill(theme::CARD_BG)
        .stroke(Stroke::new(1.0_f32, theme::BORDER))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Review").strong().color(purple));
            let grades = preflop_grades(hand);
            if !grades.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Preflop");
                    for g in &grades {
                        grade_pill(ui, g);
                        ui.label(widgets::small_weak(&g.label));
                    }
                });
            }
            let Some(r) = hand.review() else {
                ui.label(widgets::small_weak(if hand.is_finished() {
                    if !reviewable(hand) {
                        "You made no decisions in this hand: nothing to review."
                    } else if grades.is_empty() {
                        "No chart covers your preflop spots, so they aren't graded."
                    } else if hand.hero_saw_flop() {
                        "Graded against the charts. The solver is off, so nothing after the flop is graded."
                    } else {
                        "Graded against the charts. No postflop decisions."
                    }
                } else if hand.hero_folded() {
                    "You folded: your preflop decisions are graded when the hand is over."
                } else if !solver_on {
                    "The charts grade your preflop decisions when the hand is over. The solver is off, so nothing after the flop is graded."
                } else {
                    "The charts grade your preflop decisions when the hand is over; the solver starts when the flop is dealt and grades the rest."
                }));
                return;
            };
            enum State {
                Running { stage: String, frac: Option<f32>, detail: String },
                Ready,
                Cancelled,
                Failed(String),
            }
            let state = r.with_status(|s| {
                if let Some(e) = &s.error {
                    State::Failed(e.clone())
                } else if s.finished && s.cancelled {
                    State::Cancelled
                } else if s.finished {
                    State::Ready
                } else {
                    let mut parts = Vec::new();
                    let frac = s.progress.map(|p| {
                        parts.push(format!("iteration {}", p.iteration));
                        parts.push(format!("exploitability {:.2}% pot", p.exploitability_pct));
                        p.iteration as f32 / p.max_iterations.max(1) as f32
                    });
                    if let Some(t) = s.stage_since.filter(|_| s.stage.contains("solving")) {
                        let secs = t.elapsed().as_secs();
                        parts.push(format!("{}:{:02} elapsed", secs / 60, secs % 60));
                    }
                    let detail = parts.join(" · ");
                    State::Running { stage: s.stage.clone(), frac, detail }
                }
            });
            match state {
                State::Running { stage, frac, detail } => {
                    ui.horizontal_top(|ui| {
                        ui.spinner();
                        ui.vertical(|ui| {
                            ui.label(RichText::new(stage).color(purple));
                            if !detail.is_empty() {
                                ui.label(widgets::small_weak(detail));
                            }
                        });
                    });
                    if let Some(f) = frac {
                        ui.add(egui::ProgressBar::new(f.clamp(0.0, 1.0)).desired_height(6.0));
                    }
                    ui.label(widgets::small_weak(if hand.is_finished() {
                        "Dealing the next hand stops this review: streets not solved by then stay ungraded."
                    } else {
                        "Keep playing: the review goes on in the background."
                    }));
                }
                State::Ready => {
                    // (Counted here: `solver_grades` locks the status too.)
                    let text = match solver_grades(hand).len() {
                        0 => "✔ Ready: no graded postflop decisions".to_string(),
                        1 => "✔ Ready: 1 postflop decision graded".to_string(),
                        n => format!("✔ Ready: {n} postflop decisions graded"),
                    };
                    ui.label(RichText::new(text).color(theme::GOOD));
                    if hand.is_finished() {
                        let b = egui::Button::new(RichText::new("Open review  [R]").color(Color32::BLACK))
                            .fill(purple);
                        if ui.add(b).clicked() {
                            cmd = Some('r');
                        }
                    } else {
                        ui.label(widgets::small_weak("Opens when the hand is over."));
                    }
                }
                State::Cancelled => {
                    ui.label(widgets::small_weak("Cancelled before it finished."));
                }
                State::Failed(e) => {
                    ui.label(RichText::new(format!("Solver error: {e}")).color(theme::BAD));
                }
            }
        });
    cmd
}
