//! Drawing helpers shared by the screens: cards, colored text, mix bars and
//! the 13x13 hand grid.

use crate::theme;
use egui::text::{LayoutJob, TextFormat};
use egui::{
    pos2, vec2, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Response, RichText, Sense, Stroke,
    StrokeKind, Ui,
};
use holdem::combo::{combo_cards, HandClass, NUM_CLASSES};
use holdem::{Action, Card};
use trainer::fmt::BB;

/// Builder for one line of colored text.
pub struct Job {
    job: LayoutJob,
    size: f32,
}

impl Job {
    pub fn new(size: f32) -> Job {
        Job { job: LayoutJob::default(), size }
    }

    pub fn text(mut self, s: impl AsRef<str>, color: Color32) -> Job {
        self.job.append(
            s.as_ref(),
            0.0,
            TextFormat { font_id: FontId::proportional(self.size), color, ..Default::default() },
        );
        self
    }

    pub fn card(mut self, c: Card) -> Job {
        let s = format!("{}{}", c.rank_char(), theme::suit_symbol(c.suit()));
        self.job.append(
            &s,
            0.0,
            TextFormat {
                font_id: FontId::proportional(self.size),
                color: theme::card_color(c),
                ..Default::default()
            },
        );
        self
    }

    pub fn cards(mut self, cards: &[Card]) -> Job {
        for (i, &c) in cards.iter().enumerate() {
            if i > 0 {
                self = self.text(" ", theme::TEXT);
            }
            self = self.card(c);
        }
        self
    }

    /// Text in which card names ("Ah", "Td") are drawn as colored cards
    /// (A♥, T♦); everything else in `color`.
    pub fn rich(mut self, s: &str, color: Color32) -> Job {
        let mut plain = String::new();
        let mut rest = s;
        while !rest.is_empty() {
            match card_token(rest) {
                Some((c, len)) if word_start(s, rest) => {
                    if !plain.is_empty() {
                        self = self.text(std::mem::take(&mut plain), color);
                    }
                    self = self.card(c);
                    rest = &rest[len..];
                }
                _ => {
                    let ch = rest.chars().next().unwrap();
                    plain.push(ch);
                    rest = &rest[ch.len_utf8()..];
                }
            }
        }
        if !plain.is_empty() {
            self = self.text(plain, color);
        }
        self
    }

    /// A combo, high card first.
    pub fn combo(self, combo: usize) -> Job {
        let (a, b) = combo_cards(combo);
        let (hi, lo) = if a.rank() >= b.rank() { (a, b) } else { (b, a) };
        self.card(hi).card(lo)
    }

    pub fn build(self) -> LayoutJob {
        self.job
    }

    pub fn show(self, ui: &mut Ui) -> Response {
        ui.label(self.build())
    }
}

/// A card name ("Ah") at the start of `s`, standing alone as a word (what
/// follows is the end, a space or punctuation), and its length in bytes.
pub fn card_token(s: &str) -> Option<(Card, usize)> {
    let b = s.as_bytes();
    if b.len() < 2 || !b"23456789TJQKA".contains(&b[0]) || !b"cdhs".contains(&b[1]) {
        return None;
    }
    if b.get(2).is_some_and(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    s[..2].parse().ok().map(|c| (c, 2))
}

/// Whether `rest` (a suffix of `whole`) starts a word.
fn word_start(whole: &str, rest: &str) -> bool {
    let at = whole.len() - rest.len();
    whole[..at].chars().next_back().is_none_or(|c| !c.is_alphanumeric())
}

pub fn cards_label(ui: &mut Ui, cards: &[Card], size: f32) -> Response {
    Job::new(size).cards(cards).show(ui)
}

pub fn combo_label(ui: &mut Ui, combo: usize, size: f32) -> Response {
    Job::new(size).combo(combo).show(ui)
}

/// A share (0..=1) as a percentage that doesn't round small shares to 0:
/// "37%", "0.4%", "0.04%", "<0.01%" ("0%" only for nothing at all).
pub fn share_pct(x: f64) -> String {
    let p = 100.0 * x;
    if p <= 0.0 {
        "0%".into()
    } else if p < 0.01 {
        "<0.01%".into()
    } else if p >= 1.0 {
        format!("{p:.0}%")
    } else if p >= 0.1 {
        format!("{p:.1}%")
    } else {
        format!("{p:.2}%")
    }
}

/// The text with its first letter in upper case.
pub fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}

/// Text of a chip amount in big blinds ("2.5bb").
pub fn bb(chips: i64) -> String {
    trainer::fmt::bb(chips)
}

/// Signed big blinds with two decimals ("+1.25bb").
pub fn ev_text(chips: f32) -> String {
    let v = chips / BB as f32;
    if v.abs() < 0.005 {
        "0bb".into()
    } else {
        format!("{v:+.2}bb")
    }
}

pub fn signed_bb(chips: i64) -> String {
    format!("{}{}", if chips >= 0 { "+" } else { "" }, bb(chips))
}

pub fn pct(x: f64) -> String {
    format!("{:.1}%", 100.0 * x)
}

/// Draws a playing card (face down when `card` is `None` and `back`).
pub fn paint_card(painter: &egui::Painter, rect: Rect, card: Option<Card>, back: bool) {
    let r = CornerRadius::same((rect.height() * 0.09).clamp(2.0, 8.0) as u8);
    match card {
        Some(c) => {
            painter.rect_filled(rect, r, Color32::from_rgb(246, 246, 242));
            painter.rect_stroke(
                rect,
                r,
                Stroke::new(1.0_f32, Color32::from_rgb(160, 160, 160)),
                StrokeKind::Inside,
            );
            let color = theme::suit_card_color(c.suit());
            let h = rect.height();
            painter.text(
                rect.left_top() + vec2(h * 0.08, h * 0.02),
                Align2::LEFT_TOP,
                c.rank_char().to_string(),
                FontId::proportional(h * 0.42),
                color,
            );
            painter.text(
                rect.center_bottom() + vec2(h * 0.1, -h * 0.04),
                Align2::CENTER_BOTTOM,
                theme::suit_symbol(c.suit()).to_string(),
                FontId::proportional(h * 0.5),
                color,
            );
        }
        None if back => {
            painter.rect_filled(rect, r, Color32::from_rgb(40, 70, 140));
            painter.rect_stroke(
                rect.shrink(rect.width() * 0.1),
                r,
                Stroke::new(1.5_f32, Color32::from_rgb(110, 150, 220)),
                StrokeKind::Inside,
            );
            painter.rect_stroke(
                rect,
                r,
                Stroke::new(1.0_f32, Color32::from_rgb(20, 30, 60)),
                StrokeKind::Inside,
            );
        }
        None => {
            painter.rect_stroke(
                rect,
                r,
                Stroke::new(1.0_f32, Color32::from_white_alpha(40)),
                StrokeKind::Inside,
            );
        }
    }
}

/// A card of the given height (width 0.72x).
pub fn card(ui: &mut Ui, c: Option<Card>, height: f32, back: bool) -> Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(height * 0.72, height), Sense::hover());
    paint_card(ui.painter(), rect, c, back);
    resp
}

/// Horizontal bar split into colored segments in proportion to their weights.
pub fn mix_bar(ui: &mut Ui, segments: &[(f32, Color32)], size: egui::Vec2) -> Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    paint_mix(ui.painter(), rect, segments);
    resp
}

pub fn paint_mix(painter: &egui::Painter, rect: Rect, segments: &[(f32, Color32)]) {
    painter.rect_filled(rect, 3.0, theme::EMPTY);
    let total: f32 = segments.iter().map(|s| s.0.max(0.0)).sum();
    if total <= 0.0 {
        return;
    }
    let mut x = rect.left();
    for &(w, c) in segments {
        let w = w.max(0.0) / total * rect.width();
        if w > 0.0 {
            painter.rect_filled(Rect::from_min_max(pos2(x, rect.top()), pos2(x + w, rect.bottom())), 0.0, c);
        }
        x += w;
    }
}

/// A filled fraction bar (0..1) in one color.
pub fn frac_bar(ui: &mut Ui, frac: f32, color: Color32, size: egui::Vec2) -> Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect_filled(rect, 3.0, theme::EMPTY);
    let w = rect.width() * frac.clamp(0.0, 1.0);
    if w > 0.0 {
        ui.painter().rect_filled(Rect::from_min_size(rect.min, vec2(w, rect.height())), 3.0, color);
    }
    resp
}

/// A small colored square (legend swatch).
pub fn swatch(ui: &mut Ui, color: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
    ui.painter().rect_filled(rect, 2.0, color);
    resp
}

/// Text on a colored rounded background.
pub fn pill(ui: &mut Ui, text: impl Into<String>, fg: Color32, bg: Color32) -> Response {
    pill_text(ui, RichText::new(text.into()).color(fg).strong(), bg)
}

/// [`pill`] with styled text (e.g. a bigger size).
pub fn pill_text(ui: &mut Ui, text: RichText, bg: Color32) -> Response {
    egui::Frame::new()
        .fill(bg)
        .corner_radius(10.0)
        .inner_margin(egui::Margin::symmetric(8, 2))
        .show(ui, |ui| ui.label(text))
        .response
}

/// A row of content that wraps, with a button kept at its right end; the
/// content wraps in the width left of the button instead of running under
/// it. Returns the button's response.
pub fn wrapped_with_button(ui: &mut Ui, button: &str, add: impl FnOnce(&mut Ui)) -> Response {
    let font = egui::TextStyle::Button.resolve(ui.style());
    let text_w = ui.painter().layout_no_wrap(button.to_string(), font, Color32::WHITE).size().x;
    let button_w = text_w + 2.0 * ui.spacing().button_padding.x;
    ui.horizontal_top(|ui| {
        let w = (ui.available_width() - button_w - 2.0 * ui.spacing().item_spacing.x).max(80.0);
        let layout = egui::Layout::left_to_right(egui::Align::Center).with_main_wrap(true);
        ui.allocate_ui_with_layout(vec2(w, ui.spacing().interact_size.y), layout, add);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| ui.button(button)).inner
    })
    .inner
}

/// A framed block with a title.
pub fn section<R>(ui: &mut Ui, title: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    section_with(ui, title, false, add)
}

/// [`section`] as wide as the space it's in (blocks stacked in a panel
/// line up and use its width).
pub fn full_section<R>(ui: &mut Ui, title: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    section_with(ui, title, true, add)
}

fn section_with<R>(ui: &mut Ui, title: &str, full: bool, add: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Frame::new()
        .fill(theme::CARD_BG)
        .stroke(Stroke::new(1.0_f32, theme::BORDER))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            if full {
                ui.set_min_width(ui.available_width());
            }
            if !title.is_empty() {
                ui.label(RichText::new(title).color(theme::ACCENT).strong());
                ui.add_space(2.0);
            }
            add(ui)
        })
        .inner
}

pub fn weak(text: impl Into<String>) -> RichText {
    RichText::new(text.into()).color(theme::WEAK)
}

pub fn small_weak(text: impl Into<String>) -> RichText {
    RichText::new(text.into()).color(theme::WEAK).small()
}

/// One cell of the hand grid.
#[derive(Clone, Debug, Default)]
pub struct GridCell {
    /// Share of the class's combos in range (0..=1): the height of the
    /// colored part, so the picture is weighted like the range.
    pub fill: f32,
    /// Action mix (weight, color): split left to right.
    pub mix: Vec<(f32, Color32)>,
    /// Whole-cell color instead of a mix (EV view).
    pub solid: Option<Color32>,
    /// Second line of text (e.g. EV).
    pub sub: Option<String>,
}

/// Below this, a range's fullest hand is drawn at full height and the
/// others in proportion: a thin range (after a line the solver rarely
/// takes) would otherwise look empty.
pub const THIN_RANGE: f32 = 0.25;

/// When every hand is only thinly in range, scales the cells' colored
/// heights so the fullest hand fills its cell. Returns the factor (1 =
/// unchanged). Solid (EV) cells are left alone.
pub fn scale_thin(cells: &mut [GridCell]) -> f32 {
    let max = cells.iter().filter(|c| c.solid.is_none()).map(|c| c.fill).fold(0f32, f32::max);
    if !(max > 0.0 && max < THIN_RANGE) {
        return 1.0;
    }
    let k = 1.0 / max;
    for c in cells.iter_mut().filter(|c| c.solid.is_none()) {
        c.fill = (c.fill * k).min(1.0);
    }
    k
}

/// What a grid's title adds when [`scale_thin`] scaled it by `k`.
pub fn thin_note(k: f32) -> String {
    if k <= 1.0 {
        return String::new();
    }
    let p = 100.0 / k;
    let p = if p < 1.0 { format!("{p:.1}%") } else { format!("{p:.0}%") };
    format!(" · thin range: heights scaled ×{k:.0} (the fullest hand is {p} in range)")
}

/// What happened on the grid this frame.
pub struct GridOutput {
    pub response: Response,
    pub hovered: Option<usize>,
    pub clicked: Option<usize>,
}

/// The grid cell (`row * 13 + col`) under a point of a hand grid drawn in
/// `rect` (13 x 13 cells of equal size).
pub fn grid_index_at(rect: Rect, p: Pos2) -> Option<usize> {
    if !rect.contains(p) || rect.width() <= 0.0 || rect.height() <= 0.0 {
        return None;
    }
    let col = (((p.x - rect.left()) / (rect.width() / 13.0)) as usize).min(12);
    let row = (((p.y - rect.top()) / (rect.height() / 13.0)) as usize).min(12);
    Some(row * 13 + col)
}

/// How much wider than tall a grid cell may get.
pub const GRID_CELL_ASPECT: f32 = 1.6;

/// Size of a hand grid in the space available: at most `max_height` tall,
/// cells up to [`GRID_CELL_ASPECT`] times as wide as tall so the grid uses
/// the width it has, and never taller than wide.
pub fn grid_size(avail: egui::Vec2, max_height: f32) -> egui::Vec2 {
    let h = avail.y.min(max_height).max(240.0);
    let w = avail.x.min(h * GRID_CELL_ASPECT).max(240.0);
    vec2(w, h.min(w))
}

/// Font sizes of a grid cell's hand label and its second line, for cells
/// `cw` x `ch`: as big as fits ("AKo" across a cell, two lines down it).
pub fn grid_fonts(cw: f32, ch: f32) -> (f32, f32) {
    let label = (ch * 0.42).min(cw * 0.3).clamp(8.0, 19.0);
    (label, (label * 0.85).clamp(7.0, 16.0))
}

/// The 13x13 hand grid: suited hands above the diagonal, offsuit below.
/// `marks` outline cells (e.g. the hero's hand); `selected` gets a white
/// frame. The grid is at most `max_height` tall (see [`grid_size`]).
pub fn hand_grid(
    ui: &mut Ui,
    cells: &[GridCell],
    selected: Option<usize>,
    marks: &[(usize, Color32)],
    max_height: f32,
) -> GridOutput {
    let size = grid_size(ui.available_size(), max_height);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter_at(rect.expand(2.0));
    let (cw, ch) = (size.x / 13.0, size.y / 13.0);
    let cell = cw.min(ch);
    let (label_size, sub_size) = grid_fonts(cw, ch);
    let label_font = FontId::proportional(label_size);
    let sub_font = FontId::proportional(sub_size);
    let idx_at = |p: Pos2| grid_index_at(rect, p);
    let cell_rect = |g: usize| {
        let (row, col) = (g / 13, g % 13);
        Rect::from_min_size(rect.min + vec2(col as f32 * cw, row as f32 * ch), vec2(cw, ch))
    };
    for (g, c) in cells.iter().enumerate().take(NUM_CLASSES) {
        let r = cell_rect(g).shrink(0.75);
        painter.rect_filled(r, 2.0, theme::EMPTY);
        let mut in_range = false;
        if let Some(color) = c.solid {
            painter.rect_filled(r, 2.0, color);
            in_range = true;
        } else {
            let total: f32 = c.mix.iter().map(|m| m.0.max(0.0)).sum();
            if c.fill > 0.0 && total > 0.0 {
                in_range = true;
                let h = (r.height() * c.fill.clamp(0.0, 1.0)).max(2.0);
                let top = r.bottom() - h;
                let mut x = r.left();
                for &(w, color) in &c.mix {
                    let w = w.max(0.0) / total * r.width();
                    if w > 0.0 {
                        painter.rect_filled(
                            Rect::from_min_max(pos2(x, top), pos2((x + w).min(r.right()), r.bottom())),
                            0.0,
                            color,
                        );
                    }
                    x += w;
                }
            }
        }
        let label = HandClass::from_grid_index(g).to_string();
        let color = if in_range { Color32::WHITE } else { Color32::from_gray(105) };
        let pos = r.left_top() + vec2(cell * 0.07, cell * 0.04);
        if in_range {
            painter.text(
                pos + vec2(1.0, 1.0),
                Align2::LEFT_TOP,
                &label,
                label_font.clone(),
                Color32::from_black_alpha(170),
            );
        }
        painter.text(pos, Align2::LEFT_TOP, &label, label_font.clone(), color);
        if let Some(sub) = &c.sub {
            let p = r.center_bottom() - vec2(0.0, cell * 0.06);
            painter.text(
                p + vec2(1.0, 1.0),
                Align2::CENTER_BOTTOM,
                sub,
                sub_font.clone(),
                Color32::from_black_alpha(170),
            );
            painter.text(p, Align2::CENTER_BOTTOM, sub, sub_font.clone(), Color32::from_gray(235));
        }
    }
    for &(g, color) in marks {
        if g < NUM_CLASSES {
            painter.rect_stroke(
                cell_rect(g).shrink(1.0),
                3.0,
                Stroke::new(2.5_f32, color),
                StrokeKind::Inside,
            );
        }
    }
    let hovered = response.hover_pos().and_then(idx_at);
    for g in [selected, hovered].into_iter().flatten().filter(|&g| g < NUM_CLASSES) {
        let r = cell_rect(g);
        let w = if Some(g) == selected { 2.0 } else { 1.0 };
        painter.rect_stroke(r.expand(0.5), 3.0, Stroke::new(w as f32, Color32::WHITE), StrokeKind::Outside);
    }
    let clicked = if response.clicked() { response.interact_pointer_pos().and_then(idx_at) } else { None };
    GridOutput { response, hovered, clicked }
}

/// Legend entries (color, label) laid out left to right.
pub fn legend(ui: &mut Ui, entries: &[(Color32, String)]) {
    ui.horizontal_wrapped(|ui| {
        for (c, l) in entries {
            swatch(ui, *c);
            ui.label(RichText::new(l).small());
            ui.add_space(6.0);
        }
    });
}

/// Keyboard key of each action: F fold, C check/call, 1-9 bets and raises.
pub fn action_keys(actions: &[Action]) -> Vec<char> {
    let mut n = 0;
    actions
        .iter()
        .map(|a| match a {
            Action::Fold => 'F',
            Action::Check | Action::Call => 'C',
            Action::Raise(_) => {
                n += 1;
                char::from_digit(n, 10).unwrap_or('9')
            }
        })
        .collect()
}

/// Height of the big buttons under the table and in study mode.
pub const BIG_BUTTON: f32 = 46.0;
/// Text size on them.
pub const BIG_TEXT: f32 = 17.0;

/// A big action button in the action's color, with its key.
pub fn action_button(ui: &mut Ui, label: &str, key: char, color: Color32, min_width: f32) -> Response {
    let text = RichText::new(format!("{label}  [{key}]")).size(BIG_TEXT).color(Color32::WHITE).strong();
    ui.add(
        egui::Button::new(text)
            .fill(color.gamma_multiply(0.85))
            .stroke(Stroke::new(1.0_f32, color))
            .corner_radius(6.0)
            .min_size(vec2(min_width, BIG_BUTTON)),
    )
}

/// A big plain button (next to the action buttons).
pub fn big_button(text: RichText, fill: Option<Color32>, min_width: f32) -> egui::Button<'static> {
    let b = egui::Button::new(text.size(BIG_TEXT)).corner_radius(6.0).min_size(vec2(min_width, BIG_BUTTON));
    match fill {
        Some(c) => b.fill(c),
        None => b,
    }
}

/// EV heat color: green for positive, red for negative, by size relative to `scale`.
pub fn ev_color(ev: f32, scale: f32) -> Color32 {
    let t = (ev / scale.max(1.0)).clamp(-1.0, 1.0);
    let base = Color32::from_rgb(52, 58, 70);
    let target = if t >= 0.0 { Color32::from_rgb(60, 190, 100) } else { Color32::from_rgb(220, 70, 70) };
    lerp_color(base, target, t.abs().sqrt())
}

pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgb(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()))
}
