//! The preflop part of a hand's review: each decision on the preflop line
//! against the charts, with the hero's graded.
//!
//! Charts give frequencies, not EVs, so nothing here shows a cost.

use super::{possessive, short_who, who, Cmd, ReviewState, Sel};
use crate::strategy;
use crate::{theme, widgets};
use egui::{vec2, Color32, RichText};
use holdem::Action;
use trainer::preflop_grade::FREQ_EPS;
use trainer::preflop_line::{freq_text, LineDecision};
use trainer::{LiveHand, TrainerConfig};

/// Whether the timeline lists a decision on its own row: the hero's, and
/// every action of the others but folding.
pub fn listed(hand: &LiveHand, d: &LineDecision) -> bool {
    d.seat() == hand.hero || !folds(d)
}

fn folds(d: &LineDecision) -> bool {
    d.taken.is_some_and(|t| d.node.actions[t] == Action::Fold)
}

/// Decisions with a row in the timeline, in line order.
pub fn selectable(hand: &LiveHand, line: &[LineDecision]) -> Vec<Sel> {
    line.iter().enumerate().filter(|(_, d)| listed(hand, d)).map(|(i, _)| Sel::Preflop(i)).collect()
}

/// An opponent's action the charts rarely take with the hand they held, for
/// flags: its frequency. Nothing where no chart covers the spot.
fn rare(d: &LineDecision) -> Option<f32> {
    d.taken_freq().filter(|&f| d.charted && f < 0.1)
}

/// The preflop section of the timeline; `scroll` brings the selected row
/// into view.
pub(super) fn timeline(
    ui: &mut egui::Ui,
    hand: &LiveHand,
    line: &[LineDecision],
    rs: &mut ReviewState,
    scroll: bool,
) {
    ui.label(RichText::new("Preflop").color(theme::GOLD).strong());
    if line.is_empty() {
        ui.label(widgets::small_weak("—"));
    }
    let mut folded: Vec<&str> = Vec::new();
    let flush = |ui: &mut egui::Ui, folded: &mut Vec<&str>| {
        if !folded.is_empty() {
            let s = if folded.len() == 1 { "s" } else { "" };
            ui.label(widgets::small_weak(format!("{} fold{s}", folded.join(", "))));
            folded.clear();
        }
    };
    for (i, d) in line.iter().enumerate() {
        if !listed(hand, d) {
            folded.push(&d.node.position);
            continue;
        }
        flush(ui, &mut folded);
        let sel = Sel::Preflop(i);
        let hero = d.seat() == hand.hero;
        let mut job = widgets::Job::new(14.0)
            .text(
                format!("{:<4} ", short_who(hand, d.seat())),
                if hero { theme::ACCENT } else { theme::WEAK },
            )
            .text(d.label(), theme::TEXT);
        if hero {
            job = match d.verdict() {
                Some(v) => job.text(format!("   {} {}", v.symbol(), v.label()), theme::verdict_color(v)),
                None => job.text("   no chart", theme::WEAK),
            };
        } else if !d.in_range() {
            job = job.text("   off-range hand", theme::WEAK);
        } else if let Some(f) = rare(d) {
            job = job.text(format!("   ⚠ {} for their hand", freq_text(f)), theme::WARN);
        }
        let r = ui.add(
            egui::Button::selectable(rs.sel == Some(sel), job.build())
                .min_size(vec2(ui.available_width(), 24.0)),
        );
        if scroll && rs.sel == Some(sel) {
            r.scroll_to_me(None);
        }
        if r.clicked() {
            rs.select(sel);
        }
    }
    flush(ui, &mut folded);
}

/// The selected preflop decision: its details on the right, the acting
/// player's range in the middle.
pub(super) fn view(
    ctx: &egui::Context,
    hand: &LiveHand,
    d: &LineDecision,
    rs: &mut ReviewState,
    cfg: &TrainerConfig,
    cmds: &mut Vec<Cmd>,
) {
    let class = rs.class.unwrap_or(d.class);
    let hero = d.seat() == hand.hero;
    let width = ctx.content_rect().width();
    egui::SidePanel::right("review-detail").default_width(super::detail_width(width)).min_width(360.0).show(
        ctx,
        |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.add_space(6.0);
                if hero {
                    hero_box(ui, hand, d, cfg);
                } else {
                    villain_box(ui, hand, d);
                }
                ui.add_space(8.0);
                widgets::full_section(ui, "Selected hand", |ui| {
                    strategy::chart_class_panel(ui, &d.node, class);
                    ui.label(widgets::small_weak("Click a hand in the grid to inspect it."));
                });
                ui.add_space(8.0);
                widgets::full_section(ui, "Chart", |ui| {
                    ui.label(widgets::small_weak(format!("Spot [{}]", d.key)));
                    for n in notes(hand, d, cfg) {
                        ui.label(widgets::small_weak(format!("• {n}")));
                    }
                });
            });
        },
    );
    egui::CentralPanel::default().show(ctx, |ui| {
        let view_h = ui.available_height();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let start = ui.cursor().top();
            let explore = widgets::wrapped_with_button(ui, "Explore in Study ↗", |ui| {
                ui.label(RichText::new("Preflop").size(20.0).strong().color(theme::GOLD));
                ui.label(RichText::new(format!("· {} to act", who(hand, d.seat()))).size(17.0).strong());
                ui.label(widgets::weak(format!(
                    "· pot {}{} · {}",
                    widgets::bb(d.pot),
                    if d.to_call > 0 {
                        format!(" · to call {}", widgets::bb(d.to_call))
                    } else {
                        String::new()
                    },
                    d.before(if hero { "you" } else { &d.node.position })
                )));
            });
            if explore
                .on_hover_text("Open the charts in study mode at this decision, to try other preflop lines")
                .clicked()
            {
                cmds.push(Cmd::ExplorePreflop(d.index));
            }
            let mut cells = strategy::chart_cells(&d.node);
            let thin = widgets::scale_thin(&mut cells);
            ui.horizontal_wrapped(|ui| {
                let source =
                    if d.charted { "strategy, from the charts" } else { "strategy (rules, no chart)" };
                ui.label(RichText::new(possessive(hand, d.seat(), source)).size(16.0));
                if thin > 1.0 {
                    ui.label(RichText::new(format!("thin range: heights ×{thin:.0}")).color(theme::WARN))
                        .on_hover_text(widgets::capitalize(
                            widgets::thin_note(thin).trim_start_matches(" · "),
                        ));
                }
            });
            let mark = if hero { theme::GOLD } else { super::VILLAIN_MARK };
            let used = ui.cursor().top() - start;
            let max_h = (view_h - used - strategy::summary_height(ui)).clamp(260.0, 900.0);
            let out = widgets::hand_grid(ui, &cells, Some(class), &[(d.class, mark)], max_h);
            let width = out.response.rect.width();
            if let Some(g) = out.hovered {
                out.response.on_hover_ui_at_pointer(|ui| strategy::chart_tooltip(ui, &d.node, g));
            }
            if let Some(g) = out.clicked {
                rs.class = Some(g);
            }
            ui.add_space(4.0);
            strategy::chart_summary(ui, &d.node, width);
            ui.label(widgets::small_weak(
                "Outlined: the actual hand (gold: yours) · ⬆/⬇ decisions · M next mistake",
            ));
        });
    });
}

/// What to know about the charts at a decision.
fn notes(hand: &LiveHand, d: &LineDecision, cfg: &TrainerConfig) -> Vec<String> {
    let mut out = Vec::new();
    if !d.charted && d.verdict().is_none() {
        out.push("No chart covers this spot: the grid shows the rough rules the table plays by here.".into());
    }
    out.extend(d.charts_note().map(String::from));
    if d.charted && strategy::rough_charts(hand, cfg) {
        out.push(format!(
            "The built-in charts are for 100bb stacks and this hand was played at {}: here they're only a rough guide, and so are the grades.",
            widgets::bb(hand.state.starting_stacks[hand.hero])
        ));
    }
    if !d.in_range() {
        let whose = if d.seat() == hand.hero { "Your" } else { "Their" };
        out.push(format!(
            "{whose} hand never gets here when it's played by the charts (an earlier action was off chart)."
        ));
    }
    if d.seat() == hand.hero {
        out.push(
            "Preflop grades say how often the chart plays your action with your hand (Best: its main action or at least half the time; Good 15%+; ?! 5%+; ? 1%+; ?? less), not EV lost.".into(),
        );
    }
    out
}

fn range_mix(ui: &mut egui::Ui, d: &LineDecision) {
    let n = &d.node;
    let segs: Vec<(f32, Color32)> =
        n.range_strategy.iter().enumerate().map(|(a, &f)| (f as f32, strategy::chart_color(n, a))).collect();
    widgets::mix_bar(ui, &segs, vec2(ui.available_width().min(380.0), 12.0));
    let text: Vec<String> =
        n.labels.iter().zip(&n.range_strategy).map(|(l, f)| format!("{l} {:.1}%", 100.0 * f)).collect();
    ui.label(widgets::small_weak(text.join(" · ")));
}

/// "Chart" or, where none covers the spot, the rules it falls back on.
fn source(charted: bool) -> &'static str {
    if charted {
        "Chart"
    } else {
        "Fallback rules (no chart)"
    }
}

fn hero_box(ui: &mut egui::Ui, hand: &LiveHand, d: &LineDecision, cfg: &TrainerConfig) {
    let graded = d.verdict().is_some();
    widgets::full_section(ui, "Your decision", |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("You held");
            widgets::cards_label(ui, &hand.state.hole[hand.hero], 16.0);
            ui.label("and chose");
            ui.label(RichText::new(d.label()).strong());
        });
        match d.verdict() {
            Some(v) => {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("{} {}", v.symbol(), v.label()))
                            .size(17.0)
                            .strong()
                            .color(theme::verdict_color(v)),
                    );
                    ui.label(d.grade_text());
                });
            }
            None => {
                ui.label(widgets::weak(format!("{}.", widgets::capitalize(&d.grade_text()))));
            }
        }
        if cfg.show_rng && graded {
            let roll = hand.roll(d.history_index);
            let pick = d.rng_pick(roll);
            ui.horizontal_wrapped(|ui| {
                widgets::pill(ui, format!("RNG {roll:02}"), Color32::BLACK, Color32::from_rgb(250, 225, 120));
                ui.label(format!("➡ the chart's mix plays {}", d.node.labels[pick]));
                if Some(pick) == d.taken {
                    ui.label(widgets::weak("(as you did)"));
                }
            });
        }
        ui.add_space(4.0);
        // A graded decision always shows the chart it was graded with.
        let title = format!("{}, your hand ({}):", source(graded || d.charted), class_name(d));
        ui.label(RichText::new(title).color(theme::ACCENT));
        strategy::chart_table(ui, "hero-chart", &d.node, &d.mix, d.taken.map(|t| (t, "Your action")));
        ui.add_space(4.0);
        ui.label(RichText::new("Whole range:").color(theme::ACCENT));
        range_mix(ui, d);
    });
}

fn class_name(d: &LineDecision) -> String {
    holdem::HandClass::from_grid_index(d.class).to_string()
}

fn villain_box(ui: &mut egui::Ui, hand: &LiveHand, d: &LineDecision) {
    let seat = d.seat();
    widgets::full_section(ui, &format!("{}'s decision", who(hand, seat)), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(who(hand, seat)).strong());
            ui.label("chose");
            ui.label(RichText::new(d.label()).strong());
        });
        ui.label(RichText::new(format!("{}, their whole range:", source(d.charted))).color(theme::ACCENT));
        range_mix(ui, d);
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label("Their actual hand:");
            widgets::cards_label(ui, &hand.state.hole[seat], 16.0);
        });
        if let Some(f) = d.taken_freq().filter(|_| d.charted) {
            let (text, color) = if f < 0.1 {
                let often =
                    if f < FREQ_EPS { "never".into() } else { format!("only {} of the time", freq_text(f)) };
                (format!("Deviation: the chart plays {} with this hand {often}.", d.label()), theme::WARN)
            } else if f < 0.5 {
                (
                    format!("A mixed play: the chart does this {} of the time with this hand.", freq_text(f)),
                    theme::TEXT,
                )
            } else {
                (format!("In line with the chart ({} with this hand).", freq_text(f)), theme::GOOD)
            };
            ui.label(RichText::new(text).color(color));
        }
        strategy::chart_table(ui, "villain-chart", &d.node, &d.mix, d.taken.map(|t| (t, "The action taken")));
        let shown = hand.settlement().is_some_and(|s| s.showdown) && !hand.state.folded[seat];
        if !shown {
            ui.label(widgets::small_weak("Revealed for training: these cards weren't shown down."));
        }
    });
}
