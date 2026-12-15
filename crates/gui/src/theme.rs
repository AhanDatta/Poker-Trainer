//! Colors and the app's visual style (dark, solver-tool look).

use egui::{Color32, CornerRadius, Stroke, Visuals};
use holdem::{Action, Card};
use trainer::Verdict;

pub const BG: Color32 = Color32::from_rgb(20, 22, 27);
pub const PANEL: Color32 = Color32::from_rgb(28, 31, 38);
pub const CARD_BG: Color32 = Color32::from_rgb(36, 40, 49);
pub const WIDGET: Color32 = Color32::from_rgb(44, 49, 60);
pub const BORDER: Color32 = Color32::from_rgb(58, 64, 78);
pub const TEXT: Color32 = Color32::from_rgb(222, 226, 233);
pub const WEAK: Color32 = Color32::from_rgb(140, 148, 162);
pub const ACCENT: Color32 = Color32::from_rgb(72, 190, 255);
pub const GOLD: Color32 = Color32::from_rgb(250, 204, 70);
pub const GOOD: Color32 = Color32::from_rgb(92, 200, 120);
pub const BAD: Color32 = Color32::from_rgb(235, 85, 85);
pub const WARN: Color32 = Color32::from_rgb(240, 190, 80);
/// Grid cell background where nothing is in range.
pub const EMPTY: Color32 = Color32::from_rgb(40, 44, 53);
pub const FELT: Color32 = Color32::from_rgb(22, 92, 62);
pub const FELT_EDGE: Color32 = Color32::from_rgb(60, 44, 32);

pub const FOLD: Color32 = Color32::from_rgb(78, 128, 200);
pub const CALL: Color32 = Color32::from_rgb(86, 178, 92);
/// Bets and raises, smallest first.
pub const RAISES: [Color32; 5] = [
    Color32::from_rgb(242, 168, 64),
    Color32::from_rgb(234, 118, 66),
    Color32::from_rgb(214, 70, 64),
    Color32::from_rgb(170, 40, 58),
    Color32::from_rgb(128, 30, 88),
];

/// Colors of the players in a spot (ranges, names).
pub const PLAYERS: [Color32; 3] =
    [Color32::from_rgb(72, 190, 255), Color32::from_rgb(232, 120, 210), Color32::from_rgb(240, 200, 90)];

pub fn player_color(i: usize) -> Color32 {
    PLAYERS[i % PLAYERS.len()]
}

/// Color of the `i`-th action of a node: fold blue, check/call green, bets
/// and raises from orange (small) to dark red (largest).
pub fn action_color(actions: &[Action], i: usize) -> Color32 {
    match actions.get(i) {
        Some(Action::Fold) => FOLD,
        Some(Action::Check | Action::Call) => CALL,
        Some(Action::Raise(_)) => {
            let raises: Vec<usize> =
                (0..actions.len()).filter(|&j| matches!(actions[j], Action::Raise(_))).collect();
            let k = raises.iter().position(|&j| j == i).unwrap_or(0);
            let n = raises.len();
            if n <= 1 {
                RAISES[1]
            } else {
                // Spread over the palette so the largest is always the darkest.
                let idx = (k as f32 * (RAISES.len() - 1) as f32 / (n - 1) as f32).round() as usize;
                RAISES[idx.min(RAISES.len() - 1)]
            }
        }
        None => WEAK,
    }
}

/// Suit color for text on a dark background (four-color deck).
pub fn suit_text_color(suit: u8) -> Color32 {
    match suit {
        0 => Color32::from_rgb(98, 204, 118),
        1 => Color32::from_rgb(96, 166, 255),
        2 => Color32::from_rgb(244, 96, 96),
        _ => Color32::from_rgb(226, 228, 234),
    }
}

/// Suit color on a white card face.
pub fn suit_card_color(suit: u8) -> Color32 {
    match suit {
        0 => Color32::from_rgb(24, 140, 56),
        1 => Color32::from_rgb(32, 102, 214),
        2 => Color32::from_rgb(208, 36, 48),
        _ => Color32::from_rgb(28, 30, 36),
    }
}

pub fn suit_symbol(suit: u8) -> char {
    match suit {
        0 => '♣',
        1 => '♦',
        2 => '♥',
        _ => '♠',
    }
}

pub fn card_color(c: Card) -> Color32 {
    suit_text_color(c.suit())
}

pub fn verdict_color(v: Verdict) -> Color32 {
    match v {
        Verdict::Best => Color32::from_rgb(80, 205, 120),
        Verdict::Good => Color32::from_rgb(160, 216, 110),
        Verdict::Inaccuracy => Color32::from_rgb(238, 204, 80),
        Verdict::Mistake => Color32::from_rgb(242, 142, 70),
        Verdict::Blunder => Color32::from_rgb(236, 76, 76),
    }
}

pub fn net_color(chips: i64) -> Color32 {
    if chips >= 0 {
        GOOD
    } else {
        BAD
    }
}

/// Applies the dark theme.
pub fn apply(ctx: &egui::Context) {
    let mut v = Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = BG;
    v.faint_bg_color = CARD_BG;
    v.override_text_color = Some(TEXT);
    v.hyperlink_color = ACCENT;
    v.selection.bg_fill = Color32::from_rgb(38, 92, 128);
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    v.window_corner_radius = CornerRadius::same(8);
    v.window_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.noninteractive.bg_fill = PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    // bg_fill draws checkboxes, radio buttons and slider rails: lighter
    // than buttons (weak_bg_fill), with an outline, so they read as controls.
    v.widgets.inactive.bg_fill = Color32::from_rgb(60, 67, 82);
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(92, 100, 118));
    v.widgets.inactive.fg_stroke = Stroke::new(1.5_f32, TEXT);
    v.widgets.inactive.weak_bg_fill = WIDGET;
    v.widgets.inactive.corner_radius = CornerRadius::same(5);
    v.widgets.hovered.bg_fill = Color32::from_rgb(56, 63, 78);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(56, 63, 78);
    v.widgets.hovered.corner_radius = CornerRadius::same(5);
    v.widgets.active.bg_fill = Color32::from_rgb(64, 74, 92);
    v.widgets.active.weak_bg_fill = Color32::from_rgb(64, 74, 92);
    v.widgets.active.corner_radius = CornerRadius::same(5);
    v.widgets.open.corner_radius = CornerRadius::same(5);
    ctx.set_visuals(v);
    ctx.style_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 6.0);
        s.spacing.button_padding = egui::vec2(10.0, 5.0);
        s.spacing.interact_size.y = 26.0;
        use egui::{FontFamily, FontId, TextStyle};
        s.text_styles.insert(TextStyle::Body, FontId::new(14.5, FontFamily::Proportional));
        s.text_styles.insert(TextStyle::Button, FontId::new(14.5, FontFamily::Proportional));
        s.text_styles.insert(TextStyle::Small, FontId::new(12.0, FontFamily::Proportional));
        s.text_styles.insert(TextStyle::Heading, FontId::new(20.0, FontFamily::Proportional));
        s.text_styles.insert(TextStyle::Monospace, FontId::new(13.5, FontFamily::Monospace));
    });
}
