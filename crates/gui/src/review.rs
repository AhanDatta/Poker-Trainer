//! The review of a hand: every decision on the hand's line (the hero's and
//! the opponents'), preflop against the charts and postflop against the
//! solver, with an interactive strategy grid, per-combo details, export and
//! "explore in study".

mod preflop;

use crate::app::{App, Screen};
use crate::strategy::{self, GridView, NodeData};
use crate::{theme, widgets};
use egui::{vec2, Color32, Key, RichText, Stroke};
use holdem::combo::{combo_index, HandClass};
use holdem::Street;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use trainer::nodes::{LineNode, StreetSolve};
use trainer::preflop_line::{preflop_line, LineDecision};
use trainer::{DecisionReview, LiveHand, ReviewStatus, Session, TrainerConfig, Variant, Verdict};

/// Outline of an opponent's actual hand in the grid.
const VILLAIN_MARK: Color32 = Color32::from_rgb(240, 120, 220);

/// A decision on the hand's line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Sel {
    /// A preflop decision (index into the hand's preflop line).
    Preflop(usize),
    /// A decision in a solved street: (street index within the variant,
    /// node index).
    /// (In an old save without line data: 0, and the graded decision.)
    Street(usize, usize),
}

/// Whether a hand has anything to review: a solver review, or a graded (or
/// at least gradable) preflop decision of the hero's.
pub fn reviewable(h: &LiveHand) -> bool {
    h.is_finished() && (h.review().is_some() || !h.preflop_grades().is_empty())
}

/// Selection and view state of the review screen.
#[derive(Default)]
pub struct ReviewState {
    /// Which hand: `None` = the hand on the table, else a history index.
    pub target: Option<usize>,
    pub hand_id: Option<u64>,
    pub variant: Option<Variant>,
    /// Selected decision.
    pub sel: Option<Sel>,
    pub class: Option<usize>,
    pub combo: Option<usize>,
    pub view: GridView,
    /// The selection changed: bring its row into view.
    scroll: bool,
    /// The hand's preflop line (made when the hand is opened).
    line: Option<Arc<Vec<LineDecision>>>,
}

impl ReviewState {
    pub fn open(&mut self, target: Option<usize>, id: u64) {
        let variant = self.variant;
        *self = ReviewState { target, hand_id: Some(id), variant, ..Default::default() };
    }

    fn select(&mut self, sel: Sel) {
        if self.sel != Some(sel) {
            self.sel = Some(sel);
            self.scroll = true;
            self.class = None;
            self.combo = None;
            if let GridView::Range(_) = self.view {
                self.view = GridView::Strategy;
            }
        }
    }

    /// Shows the other solve. A preflop decision stays selected: it's the
    /// same for both.
    fn set_variant(&mut self, v: Variant) {
        self.variant = Some(v);
        if !matches!(self.sel, Some(Sel::Preflop(_))) {
            self.sel = None;
            self.class = None;
            self.combo = None;
        }
    }
}

enum Cmd {
    Flash(String),
    Copy(String),
    Explore(Arc<StreetSolve>, usize),
    ExplorePreflop(usize),
    Save(&'static str),
    OpenFolder,
    NextHand,
    Back,
}

/// The hand the review was opened on: a history entry, or (`target` =
/// `None`) the hand that was on the table then, found by its id, so the
/// screen never switches to a hand dealt since (which may still be in play).
pub(crate) fn hand_of<'a>(
    hand: &'a Option<LiveHand>,
    session: &'a Session,
    target: Option<usize>,
    hand_id: Option<u64>,
) -> Option<&'a LiveHand> {
    match target {
        Some(i) => session.history.get(i),
        None => {
            let id = hand_id?;
            hand.as_ref().filter(|h| h.id == id).or_else(|| session.history.iter().rev().find(|h| h.id == id))
        }
    }
}

/// Who a seat is, for labels ("You", "BB · Calling Station").
fn who(hand: &LiveHand, seat: usize) -> String {
    if seat == hand.hero {
        "You".into()
    } else {
        let pos = hand.state.position_name(seat);
        match &hand.profiles[seat] {
            Some(p) => format!("{pos} · {}", p.name),
            None => pos.to_string(),
        }
    }
}

fn short_who(hand: &LiveHand, seat: usize) -> String {
    if seat == hand.hero {
        "You".into()
    } else {
        hand.state.position_name(seat).to_string()
    }
}

/// "Your strategy" for the hero, "BTN's strategy" for anyone else.
fn possessive(hand: &LiveHand, seat: usize, what: &str) -> String {
    if seat == hand.hero {
        format!("Your {what}")
    } else {
        format!("{}'s {what}", hand.state.position_name(seat))
    }
}

fn actual_combo(hand: &LiveHand, seat: usize) -> usize {
    let h = hand.state.hole[seat];
    combo_index(h[0], h[1])
}

fn decision_for<'a>(
    decisions: &'a [DecisionReview],
    s: &StreetSolve,
    node: &LineNode,
) -> Option<&'a DecisionReview> {
    decisions.iter().find(|d| d.variant == s.variant && d.spot.history_index == node.history_index)
}

/// The hero's actual combo kept in the data even when off-range: is it a
/// deviation for an opponent (the action they took is rare for their hand)?
fn deviation(node: &LineNode, combo: usize) -> Option<f32> {
    let row = node.combo_row(combo)?;
    let t = node.taken?;
    (row.reach > 0.0).then_some(row.mix[t])
}

/// One of the hero's graded decisions, for the coach strip.
#[derive(Clone, Debug, PartialEq)]
pub struct CoachItem {
    pub sel: Sel,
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

/// The hero's graded decisions on the line, worst first: by grade, then the
/// largest share of the pot given up (postflop) and the action the chart
/// plays least (preflop); line order on ties.
pub fn coach_items(
    hero: usize,
    line: &[LineDecision],
    streets: &[&Arc<StreetSolve>],
    decisions: &[DecisionReview],
) -> Vec<CoachItem> {
    let mut items = preflop_items(line);
    for (si, s) in streets.iter().enumerate() {
        for (ni, node) in s.nodes.iter().enumerate().filter(|(_, n)| n.seat == hero) {
            if let Some(d) = decision_for(decisions, s, node) {
                let label = node.taken.map(|t| node.labels[t].clone());
                items.push(solver_item(Sel::Street(si, ni), label, d));
            }
        }
    }
    worst_first(&mut items);
    items
}

fn preflop_items(line: &[LineDecision]) -> Vec<CoachItem> {
    let item = |(i, d): (usize, &LineDecision)| {
        let g = d.grade.as_ref()?;
        Some(CoachItem {
            sel: Sel::Preflop(i),
            street: Street::Preflop,
            label: d.label().to_string(),
            verdict: g.verdict?,
            loss: 0.0,
            loss_pct: 0.0,
            chart: Some(g.chosen_freq()?),
        })
    };
    line.iter().enumerate().filter_map(item).collect()
}

fn solver_item(sel: Sel, label: Option<String>, d: &DecisionReview) -> CoachItem {
    CoachItem {
        sel,
        street: d.street,
        label: label.unwrap_or_else(|| d.labels[d.chosen].clone()),
        verdict: d.verdict,
        loss: d.ev_loss.max(0.0),
        loss_pct: d.ev_loss_pct.max(0.0),
        chart: None,
    }
}

/// Stable: ties keep line order.
fn worst_first(items: &mut [CoachItem]) {
    items.sort_by(|a, b| {
        let freq = |i: &CoachItem| i.chart.unwrap_or(0.0);
        (b.verdict.cmp(&a.verdict)).then(b.loss_pct.total_cmp(&a.loss_pct)).then(freq(a).total_cmp(&freq(b)))
    });
}

/// The mistake to show after `cur` (worst first, wrapping around): the
/// decisions graded Inaccuracy or worse.
pub fn next_mistake(items: &[CoachItem], cur: Option<Sel>) -> Option<Sel> {
    let bad: Vec<&CoachItem> = items.iter().filter(|i| i.verdict >= Verdict::Inaccuracy).collect();
    let at = bad.iter().position(|i| Some(i.sel) == cur);
    match at {
        Some(k) => bad.get((k + 1) % bad.len()).map(|i| i.sel),
        None => bad.first().map(|i| i.sel),
    }
}

/// Above the review: the hero's decisions, worst first, one click away.
fn coach_strip(
    ctx: &egui::Context,
    hand: &LiveHand,
    items: &[CoachItem],
    rs: &mut ReviewState,
    finished: bool,
) {
    // Not every decision is graded: streets not solved (yet) or not
    // analyzed, and preflop spots without a chart.
    let made = hand.state.history.iter().filter(|r| r.player == hand.hero).count();
    egui::TopBottomPanel::top("review-coach")
        .frame(
            egui::Frame::new()
                .fill(theme::BG)
                .inner_margin(egui::Margin::symmetric(12, 6))
                .stroke(Stroke::new(1.0_f32, theme::BORDER)),
        )
        .show(ctx, |ui| {
            // Compact: a long hand has eight decisions or more, and every row
            // here is taken from the grid's height.
            ui.spacing_mut().button_padding = vec2(6.0, 3.0);
            ui.spacing_mut().item_spacing = vec2(6.0, 2.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Your decisions").strong().color(theme::ACCENT));
                if items.is_empty() {
                    ui.label(widgets::weak(if finished {
                        "None graded on this line."
                    } else {
                        "Graded as the solver finishes each street…"
                    }));
                    return;
                }
                let lost: f32 = items.iter().map(|i| i.loss).sum();
                let mistakes = |pre: bool| {
                    items
                        .iter()
                        .filter(|i| i.chart.is_some() == pre && i.verdict >= Verdict::Inaccuracy)
                        .count()
                };
                let (pre, post) = (mistakes(true), mistakes(false));
                let bad = pre + post;
                // Preflop grades have no EV: counted, not added to the loss.
                let mut parts = Vec::new();
                if post > 0 {
                    parts.push(format!("{} given up", widgets::bb(lost.round() as i64)));
                }
                if pre > 0 {
                    parts.push(format!("{pre} off the chart"));
                }
                if bad == 0 {
                    parts.push("all Best or Good".to_string());
                }
                let mut summary = parts.join(" · ");
                if items.len() < made {
                    let so_far = if finished { "" } else { " so far" };
                    summary = format!("{} of {made} graded{so_far}: {summary}", items.len());
                }
                ui.label(widgets::weak(summary)).on_hover_text(format!(
                    "{} of your {made} decisions graded, {bad} graded Inaccuracy or worse",
                    items.len()
                ));
                ui.add_space(6.0);
                for it in items {
                    let selected = rs.sel == Some(it.sel);
                    let job = widgets::Job::new(14.5)
                        .text(format!("{} ", it.verdict.symbol()), theme::verdict_color(it.verdict))
                        .text(format!("{} {}", it.street.name(), it.label), theme::TEXT)
                        .text(
                            // A Best grade gave up (next to) nothing: no cost shown.
                            if it.verdict > Verdict::Best && it.loss >= 0.5 {
                                format!("  −{}", widgets::bb(it.loss.round() as i64))
                            } else {
                                String::new()
                            },
                            theme::WEAK,
                        );
                    let why = match it.chart {
                        Some(f) => {
                            format!("the chart plays it {} of the time", trainer::preflop_line::freq_text(f))
                        }
                        None => format!("gave up {:.1}% of the pot", it.loss_pct),
                    };
                    let r = ui
                        .add(egui::Button::selectable(selected, job.build()))
                        .on_hover_text(format!("{}: {why}", it.verdict.label()));
                    if r.clicked() {
                        rs.select(it.sel);
                    }
                }
                if bad > 0 {
                    ui.add_space(8.0);
                    if ui.button("Next mistake  [M]").clicked() {
                        if let Some(sel) = next_mistake(items, rs.sel) {
                            rs.select(sel);
                        }
                    }
                }
            });
        });
}

pub fn show(app: &mut App, ctx: &egui::Context) {
    let mut cmds = Vec::new();
    {
        let Some(hand) = hand_of(&app.hand, &app.session, app.review.target, app.review.hand_id) else {
            app.screen = Screen::Table;
            return;
        };
        if app.review.hand_id != Some(hand.id) {
            app.review.open(app.review.target, hand.id);
        }
        // Without a solver review (the hand ended preflop) there's nothing
        // to wait for.
        let status = hand
            .review()
            .map(|r| r.status())
            .unwrap_or_else(|| ReviewStatus { finished: true, ..Default::default() });
        let streets = hand.streets();
        let cfg = &app.session.config;
        let rs = &mut app.review;
        let line = Arc::clone(rs.line.get_or_insert_with(|| Arc::new(preflop_line(hand))));
        header(ctx, hand, &status, &streets, rs, cfg, &mut cmds);
        let all: &[Arc<StreetSolve>] = streets.as_deref().unwrap_or(&[]);
        if !all.is_empty() || status.decisions.is_empty() {
            line_view(ctx, hand, &status, &line, all, rs, cfg, &mut cmds);
        } else {
            if let Err(e) = &streets {
                cmds.push(Cmd::Flash(format!(
                    "Couldn't read this hand's solver details ({e}); showing your graded decisions."
                )));
            }
            legacy_view(ctx, hand, &status, &line, rs, cfg, &mut cmds);
        }
    }
    if app.pressed(Key::N) {
        cmds.push(Cmd::NextHand);
    }
    if app.pressed(Key::Escape) {
        cmds.push(Cmd::Back);
    }
    for c in cmds {
        match c {
            Cmd::Flash(m) => {
                if app.toast.as_ref().is_none_or(|(t, _)| *t != m) {
                    app.flash(m)
                }
            }
            Cmd::Copy(text) => {
                ctx.copy_text(text);
                app.flash("Copied to the clipboard: paste it into a message or an AI chat.");
            }
            Cmd::Explore(street, node) => explore(app, &street, node),
            Cmd::ExplorePreflop(index) => explore_preflop(app, index),
            Cmd::Save(ext) => save_export(app, ext),
            Cmd::OpenFolder => {
                let _ = std::fs::create_dir_all(&app.export_dir);
                let path = app.export_dir.canonicalize().unwrap_or(app.export_dir.clone());
                ctx.open_url(egui::OpenUrl::new_tab(format!("file://{}", path.display())));
            }
            Cmd::NextHand => app.play(),
            Cmd::Back => {
                app.screen = if app.review.target.is_some() { Screen::History } else { Screen::Table };
            }
        }
    }
}

fn waiting(ctx: &egui::Context, status: &ReviewStatus) {
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.add_space(30.0);
        ui.vertical_centered(|ui| {
            if status.finished {
                ui.label(RichText::new("No postflop decisions to show.").size(18.0));
            } else {
                ui.spinner();
                ui.label(RichText::new("The solver is working on this hand…").size(18.0));
                ui.label(widgets::weak(status.stage.clone()));
            }
            for n in &status.notes {
                ui.label(widgets::weak(format!("• {n}")));
            }
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn header(
    ctx: &egui::Context,
    hand: &LiveHand,
    status: &ReviewStatus,
    streets: &Result<Vec<Arc<StreetSolve>>, String>,
    rs: &mut ReviewState,
    cfg: &TrainerConfig,
    cmds: &mut Vec<Cmd>,
) {
    egui::TopBottomPanel::top("review-head")
        .frame(egui::Frame::new().fill(theme::PANEL).inner_margin(egui::Margin::symmetric(12, 8)))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button("◀ Back").on_hover_text("Esc").clicked() {
                    cmds.push(Cmd::Back);
                }
                ui.label(RichText::new(format!("Hand #{}", hand.id)).size(17.0).strong());
                ui.label("You held");
                widgets::cards_label(ui, &hand.state.hole[hand.hero], 16.0);
                let net = hand.hero_net().unwrap_or(0);
                ui.label(format!(
                    "as {} vs {} ·",
                    hand.state.position_name(hand.hero),
                    hand.opponents_label()
                ));
                ui.label(RichText::new(widgets::signed_bb(net)).color(theme::net_color(net)).strong());
                // Variants.
                let variants = match streets {
                    Ok(s) if !s.is_empty() => variants(s.iter().map(|s| s.variant)),
                    _ => variants(status.decisions.iter().map(|d| d.variant)),
                };
                if variants.len() > 1 {
                    ui.add_space(10.0);
                    let cur = rs.variant.filter(|v| variants.contains(v)).unwrap_or(variants[0]);
                    for v in &variants {
                        if ui.selectable_label(*v == cur, v.label()).on_hover_text("V switches").clicked()
                            && *v != cur
                        {
                            rs.set_variant(*v);
                        }
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Next hand  [N]").strong().color(Color32::BLACK))
                                .fill(theme::ACCENT),
                        )
                        .clicked()
                    {
                        cmds.push(Cmd::NextHand);
                    }
                    ui.menu_button(RichText::new("⬇ Export").strong(), |ui| {
                        ui.label(widgets::small_weak(
                            "Hand history, setup and the solver's view of every decision",
                        ));
                        if ui.button("Copy as Markdown").clicked() {
                            cmds.push(Cmd::Copy(trainer::export::hand_markdown(hand, cfg)));
                            ui.close();
                        }
                        if ui
                            .button("Copy as Markdown, with per-hand strategies")
                            .on_hover_text("Adds every hand class's mix at each decision (long)")
                            .clicked()
                        {
                            let opts = trainer::export::ExportOptions {
                                class_strategies: true,
                                ..Default::default()
                            };
                            cmds.push(Cmd::Copy(trainer::export::hand_markdown_with(hand, cfg, opts)));
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Save Markdown file (.md)").clicked() {
                            cmds.push(Cmd::Save("md"));
                            ui.close();
                        }
                        if ui.button("Save JSON file (.json, every combo)").clicked() {
                            cmds.push(Cmd::Save("json"));
                            ui.close();
                        }
                        if ui.button("Open the exports folder").clicked() {
                            cmds.push(Cmd::OpenFolder);
                            ui.close();
                        }
                    });
                });
            });
            if !status.finished {
                ui.horizontal(|ui| {
                    ui.spinner();
                    let mut s = format!("Solving… {}", status.stage);
                    if let Some(p) = status.progress {
                        s.push_str(&format!(
                            " (iteration {}, {:.2}% pot)",
                            p.iteration, p.exploitability_pct
                        ));
                    }
                    s.push_str(&crate::table::elapsed(status));
                    ui.label(RichText::new(s).color(theme::WARN));
                });
            } else if let Some(e) = &status.error {
                ui.label(RichText::new(format!("Review error: {e}")).color(theme::BAD));
            } else if status.cancelled {
                ui.label(
                    RichText::new("Review cancelled: you moved on before it finished.").color(theme::WARN),
                );
            }
        });
}

/// The solves there are, GTO ranges first.
fn variants(of: impl Iterator<Item = Variant>) -> Vec<Variant> {
    let mut v: Vec<Variant> = of.collect();
    v.sort_by_key(|v| *v as u8);
    v.dedup();
    v
}

/// Keyboard: the solve with the other ranges.
fn variant_key(ctx: &egui::Context, rs: &mut ReviewState, all: &[Variant], shown: Variant) {
    if ctx.input(|i| i.key_pressed(Key::V)) && !ctx.wants_keyboard_input() {
        if let Some(&other) = all.iter().find(|&&v| v != shown) {
            rs.set_variant(other);
        }
    }
}

/// Keyboard: previous / next decision on the line, next mistake.
fn selection_keys(ctx: &egui::Context, rs: &mut ReviewState, flat: &[Sel], items: &[CoachItem]) {
    if ctx.wants_keyboard_input() {
        return;
    }
    let pos = flat.iter().position(|&x| Some(x) == rs.sel).unwrap_or(0);
    let (up, down, mistake) = ctx.input(|i| {
        (
            i.key_pressed(Key::ArrowUp) || i.key_pressed(Key::K),
            i.key_pressed(Key::ArrowDown) || i.key_pressed(Key::J),
            i.key_pressed(Key::M),
        )
    });
    if up && pos > 0 {
        rs.select(flat[pos - 1]);
    } else if down && pos + 1 < flat.len() {
        rs.select(flat[pos + 1]);
    }
    if let Some(sel) = next_mistake(items, rs.sel).filter(|_| mistake) {
        rs.select(sel);
    }
}

/// The hand's line: the preflop decisions, then every solved street's
/// (none for a hand that ended preflop, or before the first solve is done).
#[allow(clippy::too_many_arguments)]
fn line_view(
    ctx: &egui::Context,
    hand: &LiveHand,
    status: &ReviewStatus,
    line: &[LineDecision],
    all: &[Arc<StreetSolve>],
    rs: &mut ReviewState,
    cfg: &TrainerConfig,
    cmds: &mut Vec<Cmd>,
) {
    // The same default as the header's buttons: the first variant in order.
    let first = all.iter().map(|s| s.variant).min_by_key(|v| *v as u8).unwrap_or(Variant::Gto);
    let variant = rs.variant.filter(|v| all.iter().any(|s| s.variant == *v)).unwrap_or(first);
    let streets: Vec<&Arc<StreetSolve>> = all.iter().filter(|s| s.variant == variant).collect();
    // Default selection: the first hero decision after the flop, or (when
    // there is none, or not yet) before it.
    let valid = |sel: Sel| match sel {
        Sel::Preflop(i) => i < line.len(),
        Sel::Street(si, ni) => streets.get(si).is_some_and(|s| ni < s.nodes.len()),
    };
    if !rs.sel.is_some_and(valid) {
        let first_hero = streets.iter().enumerate().find_map(|(si, s)| {
            s.nodes.iter().position(|n| n.seat == hand.hero).map(|ni| Sel::Street(si, ni))
        });
        let hero_preflop = line.iter().position(|d| d.seat() == hand.hero).map(Sel::Preflop);
        let first = streets
            .iter()
            .enumerate()
            .find_map(|(si, s)| (!s.nodes.is_empty()).then_some(Sel::Street(si, 0)));
        match first_hero.or(hero_preflop).or(first) {
            Some(sel) => rs.select(sel),
            None => {
                waiting(ctx, status);
                return;
            }
        }
    }
    let mut flat = preflop::selectable(hand, line);
    flat.extend(
        streets.iter().enumerate().flat_map(|(si, s)| (0..s.nodes.len()).map(move |ni| Sel::Street(si, ni))),
    );
    let items = coach_items(hand.hero, line, &streets, &status.decisions);
    selection_keys(ctx, rs, &flat, &items);
    variant_key(ctx, rs, &variants(all.iter().map(|s| s.variant)), variant);
    coach_strip(ctx, hand, &items, rs, status.finished);
    timeline(ctx, hand, status, line, &streets, rs);
    let (si, ni) = match rs.sel.filter(|&s| valid(s)) {
        Some(Sel::Street(si, ni)) => (si, ni),
        Some(Sel::Preflop(i)) => return preflop::view(ctx, hand, &line[i], rs, cfg, cmds),
        None => return,
    };
    let street = streets[si];
    let node = &street.nodes[ni];
    let data = NodeData {
        hands: &node.hands,
        actions: &node.actions,
        labels: &node.labels,
        board: &street.board,
        pot: node.pot,
    };
    let classes = data.classes();
    let actual = actual_combo(hand, node.seat);
    let class = rs.class.unwrap_or_else(|| strategy::class_of(actual));
    let width = ctx.content_rect().width();
    egui::SidePanel::right("review-detail").default_width(detail_width(width)).min_width(360.0).show(
        ctx,
        |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.add_space(6.0);
                let d = decision_for(&status.decisions, street, node);
                if node.seat == hand.hero {
                    hero_box(ui, hand, node, d, &data, cfg);
                } else {
                    villain_box(ui, hand, node, &data);
                }
                ui.add_space(8.0);
                widgets::full_section(ui, "Selected hand", |ui| {
                    let who_label = if node.seat == hand.hero { "your hand" } else { "their hand" };
                    if let Some(c) =
                        strategy::class_panel(ui, &data, &classes, class, Some((actual, who_label)), rs.combo)
                    {
                        rs.combo = if rs.combo == Some(c) { None } else { Some(c) };
                    }
                    ui.label(widgets::small_weak(
                        "Click a hand in the grid to inspect it; click a combo for its full strategy.",
                    ));
                });
                ui.add_space(8.0);
                notes_block(ui, street, node, status);
            });
        },
    );
    egui::CentralPanel::default().show(ctx, |ui| {
        // Everything fits the panel at the usual sizes; on a short window
        // the text under the grid scrolls rather than being cut off.
        let view_h = ui.available_height();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        let start = ui.cursor().top();
        // Title: the street, who acts, the pot and what came before; the
        // button keeps its place on the right and the title wraps beside it.
        let explore = widgets::wrapped_with_button(ui, "Explore in Study ↗", |ui| {
            ui.label(RichText::new(street.street.name()).size(20.0).strong().color(theme::GOLD));
            widgets::cards_label(ui, &street.board, 20.0);
            ui.label(RichText::new(format!("· {} to act", who(hand, node.seat))).size(17.0).strong());
            ui.label(widgets::weak(format!(
                "· pot {}{} · {}",
                widgets::bb(node.pot),
                if node.to_call > 0 { format!(" · to call {}", widgets::bb(node.to_call)) } else { String::new() },
                if node.history.is_empty() {
                    "first to act".to_string()
                } else {
                    format!("after {}", node.history)
                }
            )));
        });
        if explore
            .on_hover_text("Open this street's solve in study mode at this decision, to try lines the hand didn't take")
            .clicked()
        {
            cmds.push(Cmd::Explore(Arc::clone(street), ni));
        }
        let actor_player = node.player;
        let mut range_note = String::new();
        let (mut cells, title) = match rs.view {
            GridView::Strategy => (strategy::strategy_cells(&data, &classes), possessive(hand, node.seat, "strategy")),
            GridView::Ev => (strategy::ev_cells(&classes), possessive(hand, node.seat, "EV per hand")),
            GridView::Range(p) => {
                let w = node.ranges.get(p).map(|r| r.to_dense()).unwrap_or_else(|| vec![0.0; 1326]);
                let total: f32 = node.ranges.get(p).map(|r| r.total()).unwrap_or(0.0);
                let frac = node.reach_fraction.get(p).copied().unwrap_or(1.0);
                range_note = format!(
                    "{}'s range here: {:.1} combos, {} of their range at the start of the street.",
                    street.names.get(p).cloned().unwrap_or_default(),
                    total,
                    widgets::share_pct(frac)
                );
                (strategy::range_cells(&w, &street.board, theme::player_color(p)), format!("{total:.1} combos"))
            }
        };
        let thin = widgets::scale_thin(&mut cells);
        // View tabs, with what the grid shows beside them.
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut rs.view, GridView::Strategy, RichText::new("Strategy").size(16.0));
            ui.selectable_value(&mut rs.view, GridView::Ev, RichText::new("EV").size(16.0));
            for (p, name) in street.names.iter().enumerate() {
                let seat = street.seats[p];
                let label = if seat == hand.hero { "Your range".to_string() } else { format!("{name}'s range") };
                let text = RichText::new(label).size(16.0).color(theme::player_color(p));
                ui.selectable_value(&mut rs.view, GridView::Range(p), text);
            }
            ui.add_space(6.0);
            // Whole, on the next row when it doesn't fit.
            ui.add(egui::Label::new(widgets::weak(title)).wrap_mode(egui::TextWrapMode::Extend));
            if thin > 1.0 {
                let short = format!("thin range: heights ×{thin:.0}");
                ui.add(egui::Label::new(RichText::new(short).color(theme::WARN)).wrap_mode(egui::TextWrapMode::Extend))
                    .on_hover_text(widgets::capitalize(widgets::thin_note(thin).trim_start_matches(" · ")));
            }
        });
        let mut marks = vec![];
        let mark_player = match rs.view {
            GridView::Range(p) => p,
            _ => actor_player,
        };
        if let Some(&seat) = street.seats.get(mark_player) {
            let color = if seat == hand.hero { theme::GOLD } else { VILLAIN_MARK };
            marks.push((strategy::class_of(actual_combo(hand, seat)), color));
        }
        let used = ui.cursor().top() - start;
        let max_h = (view_h - used - strategy::summary_height(ui)).clamp(260.0, 900.0);
        let out = widgets::hand_grid(ui, &cells, Some(class), &marks, max_h);
        let width = out.response.rect.width();
        if let Some(g) = out.hovered {
            out.response.on_hover_ui_at_pointer(|ui| {
                strategy::class_tooltip(ui, &data, g, classes[g].as_ref());
            });
        }
        if let Some(g) = out.clicked {
            rs.class = Some(g);
            rs.combo = None;
        }
        ui.add_space(4.0);
        match rs.view {
            GridView::Strategy => strategy::range_summary(ui, &data, width),
            GridView::Ev => strategy::ev_legend(ui, &classes, width),
            GridView::Range(_) => {
                ui.label(widgets::weak(range_note));
            }
        }
        ui.label(widgets::small_weak(
            "Outlined: the actual hand (gold: yours) · ⬆/⬇ decisions · M next mistake · V other solve",
        ));
        });
    });
}

/// Width of the decision panel on the right for a window `width` wide.
pub fn detail_width(width: f32) -> f32 {
    (width * 0.34).clamp(400.0, 560.0)
}

/// Width of the line on the left for a window `width` wide.
pub fn timeline_width(width: f32) -> f32 {
    (width * 0.21).clamp(260.0, 320.0)
}

fn timeline(
    ctx: &egui::Context,
    hand: &LiveHand,
    status: &ReviewStatus,
    line: &[LineDecision],
    streets: &[&Arc<StreetSolve>],
    rs: &mut ReviewState,
) {
    let width = ctx.content_rect().width();
    let scroll = std::mem::take(&mut rs.scroll);
    egui::SidePanel::left("timeline").default_width(timeline_width(width)).min_width(220.0).show(ctx, |ui| {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.add_space(6.0);
            preflop::timeline(ui, hand, line, rs, scroll);
            if streets.is_empty() && status.finished {
                // Why there's nothing after the flop (e.g. a 4-way pot).
                for n in &status.notes {
                    ui.label(widgets::small_weak(format!("• {n}")));
                }
            }
            for (si, s) in streets.iter().enumerate() {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(s.street.name()).color(theme::GOLD).strong());
                    widgets::cards_label(
                        ui,
                        &s.board
                            [s.board.len().saturating_sub(if s.street == Street::Flop { 3 } else { 1 })..],
                        14.0,
                    );
                    ui.label(widgets::small_weak(format!("pot {}", widgets::bb(s.pot))));
                });
                for (ni, node) in s.nodes.iter().enumerate() {
                    let sel = Sel::Street(si, ni);
                    let selected = rs.sel == Some(sel);
                    let label = node.taken.map(|t| node.labels[t].clone()).unwrap_or_else(|| "?".into());
                    let hero = node.seat == hand.hero;
                    let mut job = widgets::Job::new(14.0)
                        .text(
                            format!("{:<4} ", short_who(hand, node.seat)),
                            if hero { theme::ACCENT } else { theme::WEAK },
                        )
                        .text(&label, theme::TEXT);
                    if hero {
                        if let Some(d) = decision_for(&status.decisions, s, node) {
                            job = job.text(
                                format!("   {} {}", d.verdict.symbol(), d.verdict.label()),
                                theme::verdict_color(d.verdict),
                            );
                        }
                    } else {
                        match deviation(node, actual_combo(hand, node.seat)) {
                            Some(f) if f < 0.1 => {
                                job = job.text(format!("   ⚠ {:.0}% for their hand", 100.0 * f), theme::WARN);
                            }
                            None => job = job.text("   off-range hand", theme::WEAK),
                            _ => {}
                        }
                    }
                    let r = ui.add(
                        egui::Button::selectable(selected, job.build())
                            .min_size(vec2(ui.available_width(), 24.0)),
                    );
                    if selected && scroll {
                        r.scroll_to_me(None);
                    }
                    if r.clicked() {
                        rs.select(sel);
                    }
                }
            }
            let reached = hand.state.board.len();
            let solved = streets.last().map(|s| s.board.len()).unwrap_or(0);
            if !status.finished && solved < reached {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(widgets::small_weak("Next street solving…"));
                });
            }
            if let Some(s) = hand.settlement().filter(|_| hand.is_finished()) {
                ui.add_space(10.0);
                ui.label(RichText::new("Result").color(theme::GOLD).strong());
                for seat in 0..hand.state.num_players() {
                    if s.net[seat] != 0 {
                        ui.horizontal(|ui| {
                            ui.label(who(hand, seat));
                            ui.label(
                                RichText::new(widgets::signed_bb(s.net[seat]))
                                    .color(theme::net_color(s.net[seat])),
                            );
                        });
                    }
                }
                let opp: Vec<usize> = (0..hand.state.num_players())
                    .filter(|&p| p != hand.hero && in_the_pot(line, streets, p))
                    .collect();
                for p in opp {
                    ui.horizontal(|ui| {
                        ui.label(widgets::small_weak(format!("{} held", hand.state.position_name(p))));
                        widgets::cards_label(ui, &hand.state.hole[p], 14.0);
                        let shown = s.showdown && !hand.state.folded[p];
                        if !shown {
                            ui.label(widgets::small_weak("(not shown down)"));
                        }
                    });
                }
            }
        });
    });
}

/// Whether a player is one to look at: in a solved street or, in a hand
/// without any, in the pot by choice.
fn in_the_pot(line: &[LineDecision], streets: &[&Arc<StreetSolve>], seat: usize) -> bool {
    if streets.is_empty() {
        line.iter()
            .any(|d| d.seat() == seat && d.taken.is_some_and(|t| d.node.actions[t] != holdem::Action::Fold))
    } else {
        streets.iter().any(|s| s.seats.contains(&seat))
    }
}

/// The preflop line in one sentence.
fn preflop_words(hand: &LiveHand) -> String {
    let st = &hand.state;
    st.history
        .iter()
        .filter(|r| r.street == Street::Preflop)
        .map(|r| {
            let name = short_who(hand, r.player);
            // "You call", "BTN calls".
            let s = if r.player == hand.hero { "" } else { "s" };
            let verb = match r.action {
                holdem::Action::Fold => format!("fold{s}"),
                holdem::Action::Check => format!("check{s}"),
                holdem::Action::Call => format!("call{s} {}", widgets::bb(r.put_in)),
                holdem::Action::Raise(to) => format!("raise{s} to {}", widgets::bb(to)),
            };
            format!("{name} {verb}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn hero_box(
    ui: &mut egui::Ui,
    hand: &LiveHand,
    node: &LineNode,
    d: Option<&DecisionReview>,
    data: &NodeData,
    cfg: &TrainerConfig,
) {
    let combo = actual_combo(hand, hand.hero);
    let row = node.combo_row(combo);
    widgets::full_section(ui, "Your decision", |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("You held");
            widgets::combo_label(ui, combo, 16.0);
            ui.label("and chose");
            let taken = node.taken.map(|t| node.labels[t].clone()).unwrap_or_default();
            ui.label(RichText::new(taken).strong());
        });
        if let Some(d) = d {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("{} {}", d.verdict.symbol(), d.verdict.label()))
                        .size(17.0)
                        .strong()
                        .color(theme::verdict_color(d.verdict)),
                );
                if d.ev_loss > 0.0 {
                    ui.label(format!(
                        "−{} ({:.1}% of the pot) vs. {}",
                        widgets::bb(d.ev_loss.round() as i64),
                        d.ev_loss_pct,
                        d.labels[d.best]
                    ));
                } else {
                    ui.label("no EV lost");
                }
            });
            if cfg.show_rng && d.spot.categories.len() == d.actions.len() {
                let roll = hand.roll(d.spot.history_index);
                let pick = trainer::scoring::rng_action(&d.hero_strategy, roll);
                ui.horizontal_wrapped(|ui| {
                    widgets::pill(
                        ui,
                        format!("RNG {roll:02}"),
                        Color32::BLACK,
                        Color32::from_rgb(250, 225, 120),
                    );
                    ui.label(format!("➡ the solver's mix plays {}", d.labels[pick]));
                    if Some(pick) == node.taken {
                        ui.label(widgets::weak("(as you did)"));
                    }
                });
            }
        } else {
            ui.label(widgets::weak("Not graded (the grade comes with the review's re-solve)."));
        }
        ui.add_space(4.0);
        match &row {
            Some(r) => {
                ui.label(RichText::new("Solver, your exact combo:").color(theme::ACCENT));
                let mut marks = Vec::new();
                if let Some(t) = node.taken {
                    marks.push((t, "Your action"));
                }
                strategy::action_table(ui, "hero-combo", data, &r.mix, &r.ev, &marks);
            }
            None => {
                ui.label(widgets::weak("Your combo isn't in the solved range here."));
            }
        }
        ui.add_space(4.0);
        ui.label(RichText::new("Whole range:").color(theme::ACCENT));
        let freq = node.range_strategy();
        let segs: Vec<(f32, Color32)> =
            freq.iter().enumerate().map(|(a, &f)| (f as f32, data.color(a))).collect();
        widgets::mix_bar(ui, &segs, vec2(ui.available_width().min(380.0), 12.0));
        ui.label(widgets::small_weak(
            node.labels
                .iter()
                .zip(&freq)
                .map(|(l, f)| format!("{l} {:.1}%", 100.0 * f))
                .collect::<Vec<_>>()
                .join(" · "),
        ));
    });
}

fn villain_box(ui: &mut egui::Ui, hand: &LiveHand, node: &LineNode, data: &NodeData) {
    let seat = node.seat;
    let combo = actual_combo(hand, seat);
    let row = node.combo_row(combo);
    let taken = node.taken.map(|t| node.labels[t].clone()).unwrap_or_default();
    widgets::full_section(ui, &format!("{}'s decision", who(hand, seat)), |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(who(hand, seat)).strong());
            ui.label("chose");
            ui.label(RichText::new(&taken).strong());
        });
        let freq = node.range_strategy();
        ui.label(RichText::new("The solver's strategy for their whole range:").color(theme::ACCENT));
        let segs: Vec<(f32, Color32)> =
            freq.iter().enumerate().map(|(a, &f)| (f as f32, data.color(a))).collect();
        widgets::mix_bar(ui, &segs, vec2(ui.available_width().min(380.0), 12.0));
        ui.label(widgets::small_weak(
            node.labels
                .iter()
                .zip(&freq)
                .map(|(l, f)| format!("{l} {:.1}%", 100.0 * f))
                .collect::<Vec<_>>()
                .join(" · "),
        ));
        if let Some(t) = node.taken {
            ui.label(widgets::weak(format!(
                "A GTO player takes this line {:.1}% of the time here.",
                100.0 * freq[t]
            )));
        }
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label("Their actual hand:");
            widgets::combo_label(ui, combo, 16.0);
        });
        match (&row, node.taken) {
            (Some(r), Some(t)) if r.reach > 0.0 => {
                let f = r.mix[t];
                let (text, color) = if f < 0.1 {
                    (
                        format!(
                            "Deviation: the solver plays {taken} with this hand only {:.1}% of the time.",
                            100.0 * f
                        ),
                        theme::WARN,
                    )
                } else if f < 0.5 {
                    (
                        format!(
                            "A mixed play: the solver does this {:.0}% of the time with this hand.",
                            100.0 * f
                        ),
                        theme::TEXT,
                    )
                } else {
                    (format!("In line with the solver ({:.0}% with this hand).", 100.0 * f), theme::GOOD)
                };
                ui.label(RichText::new(text).color(color));
                let marks = [(t, "The action taken")];
                strategy::action_table(ui, "villain-combo", data, &r.mix, &r.ev, &marks);
            }
            _ => {
                ui.label(RichText::new(
                    "This hand isn't in the solver's range here: a GTO player wouldn't hold it after this line (the opponent reached this spot by deviating earlier).",
                ).color(theme::WARN));
            }
        }
        let shown = hand.settlement().is_some_and(|s| s.showdown) && !hand.state.folded[seat];
        if !shown {
            ui.label(widgets::small_weak("Revealed for training: these cards weren't shown down."));
        }
    });
}

fn notes_block(ui: &mut egui::Ui, street: &StreetSolve, node: &LineNode, status: &ReviewStatus) {
    widgets::full_section(ui, "Solve", |ui| {
        let what = if street.multiway { "convergence (3-way, approximate)" } else { "exploitability" };
        ui.label(widgets::small_weak(format!(
            "{} solve{} · {what}: {:.2}% of the pot",
            street.street.name(),
            node.solver.as_ref().map(|s| format!(" on {}", s.describe())).unwrap_or_default(),
            node.exploitability_pct
        )));
        if node.resolved {
            ui.label(widgets::small_weak(
                "Re-solved from this decision with the full bet sizes (ranges as they arrived here).",
            ));
        }
        let shares: Vec<String> = street
            .names
            .iter()
            .zip(&node.reach_fraction)
            .map(|(n, f)| format!("{n} {:.0}%", 100.0 * f))
            .collect();
        ui.label(widgets::small_weak(format!(
            "Share of each range at the street's start still here: {}",
            shares.join(", ")
        )));
        for n in node.notes.iter().chain(&street.notes).chain(&status.notes) {
            ui.label(widgets::small_weak(format!("• {n}")));
        }
    });
}

/// Hands saved before line data existed: the graded decisions only.
fn legacy_view(
    ctx: &egui::Context,
    hand: &LiveHand,
    status: &ReviewStatus,
    line: &[LineDecision],
    rs: &mut ReviewState,
    cfg: &TrainerConfig,
    cmds: &mut Vec<Cmd>,
) {
    let solves = variants(status.decisions.iter().map(|d| d.variant));
    let current = |rs: &ReviewState| rs.variant.filter(|v| solves.contains(v)).unwrap_or(solves[0]);
    variant_key(ctx, rs, &solves, current(rs));
    let variant = current(rs);
    let decisions: Vec<&DecisionReview> = status.decisions.iter().filter(|d| d.variant == variant).collect();
    if !rs.sel.is_some_and(|s| match s {
        Sel::Preflop(i) => i < line.len(),
        Sel::Street(_, i) => i < decisions.len(),
    }) {
        rs.select(Sel::Street(0, 0));
    }
    let mut flat = preflop::selectable(hand, line);
    flat.extend((0..decisions.len()).map(|i| Sel::Street(0, i)));
    let mut items = preflop_items(line);
    items.extend(decisions.iter().enumerate().map(|(i, d)| solver_item(Sel::Street(0, i), None, d)));
    worst_first(&mut items);
    selection_keys(ctx, rs, &flat, &items);
    coach_strip(ctx, hand, &items, rs, status.finished);
    let scroll = std::mem::take(&mut rs.scroll);
    egui::SidePanel::left("legacy-list").default_width(260.0).show(ctx, |ui| {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.add_space(6.0);
            preflop::timeline(ui, hand, line, rs, scroll);
            ui.add_space(6.0);
            ui.label(RichText::new("After the flop").color(theme::GOLD).strong());
            for (i, d) in decisions.iter().enumerate() {
                let sel = Sel::Street(0, i);
                let selected = rs.sel == Some(sel);
                let job = widgets::Job::new(14.0)
                    .text(format!("{} ", d.street.name()), theme::GOLD)
                    .text(&d.labels[d.chosen], theme::TEXT)
                    .text(
                        format!("  {} {}", d.verdict.symbol(), d.verdict.label()),
                        theme::verdict_color(d.verdict),
                    );
                let r = ui.add(egui::Button::selectable(selected, job.build()));
                if selected && scroll {
                    r.scroll_to_me(None);
                }
                if r.clicked() {
                    rs.select(sel);
                }
            }
            ui.add_space(8.0);
            ui.label(widgets::small_weak(if hand.has_line_data() {
                "This hand's per-combo solver data couldn't be read, so only your graded decisions are shown."
            } else {
                "This hand was saved by an older version: after the flop, only your graded decisions were kept (no per-combo data or opponents' decisions)."
            }));
        });
    });
    let d = match rs.sel {
        Some(Sel::Preflop(i)) => return preflop::view(ctx, hand, &line[i], rs, cfg, cmds),
        Some(Sel::Street(_, i)) => decisions[i],
        None => return,
    };
    egui::CentralPanel::default().show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(d.street.name()).size(18.0).strong().color(theme::GOLD));
            widgets::cards_label(ui, &d.board, 18.0);
            ui.label(widgets::weak(format!("· pot {}", widgets::bb(d.pot))));
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("You held");
            widgets::combo_label(ui, d.hero_combo, 16.0);
            ui.label("and chose");
            ui.label(RichText::new(&d.labels[d.chosen]).strong());
            ui.label(
                RichText::new(format!("{} {}", d.verdict.symbol(), d.verdict.label()))
                    .color(theme::verdict_color(d.verdict))
                    .strong(),
            );
        });
        let mut cells: Vec<widgets::GridCell> = d
            .grid
            .iter()
            .enumerate()
            .map(|(g, c)| match c {
                Some(c) => widgets::GridCell {
                    fill: (c.weight / trainer::nodes::live_combos(g, &d.board).max(1) as f32).clamp(0.0, 1.0),
                    mix: c
                        .strategy
                        .iter()
                        .enumerate()
                        .map(|(a, &f)| (f, theme::action_color(&d.actions, a)))
                        .collect(),
                    solid: None,
                    sub: None,
                },
                None => widgets::GridCell::default(),
            })
            .collect();
        let k = widgets::scale_thin(&mut cells);
        if k > 1.0 {
            ui.label(widgets::small_weak(widgets::thin_note(k).trim_start_matches(" · ")));
        }
        let hero_class = HandClass::of_combo(d.hero_combo).grid_index();
        let avail = ui.available_height() - 160.0;
        widgets::hand_grid(ui, &cells, None, &[(hero_class, theme::GOLD)], avail.clamp(260.0, 600.0));
        let entries: Vec<(Color32, String)> = d
            .labels
            .iter()
            .enumerate()
            .map(|(a, l)| {
                (
                    theme::action_color(&d.actions, a),
                    format!(
                        "{l} {:.1}% of the range · your hand {:.1}% · EV {}",
                        100.0 * d.range_strategy[a],
                        100.0 * d.hero_strategy[a],
                        widgets::ev_text(d.hero_ev[a])
                    ),
                )
            })
            .collect();
        for (c, l) in entries {
            ui.horizontal(|ui| {
                widgets::swatch(ui, c);
                ui.label(l);
            });
        }
        ui.label(widgets::small_weak(format!(
            "Solved on {} · exploitability {:.2}% of the pot",
            d.solver.describe(),
            d.exploitability_pct
        )));
        for n in d.notes.iter().chain(&status.notes) {
            ui.label(widgets::small_weak(format!("• {n}")));
        }
    });
}

/// Opens the street's solve in study mode at the selected decision.
fn explore(app: &mut App, street: &StreetSolve, node: usize) {
    let Some(hand) = hand_of(&app.hand, &app.session, app.review.target, app.review.hand_id) else { return };
    let mut settings = (*app.study_settings()).clone();
    settings.menu = hand.menu().clone();
    let settings = Arc::new(settings);
    let spot = trainer::study::Spot {
        names: street.names.clone(),
        ranges: street.ranges.iter().map(|r| r.to_dense()).collect(),
        pot: street.pot,
        stacks: street.stacks.clone(),
        board: street.board.clone(),
        preflop: preflop_words(hand),
    };
    let actions: Vec<holdem::Action> =
        street.nodes[..node].iter().filter_map(|n| n.taken.map(|t| n.actions[t])).collect();
    app.free_solver_for_study();
    match crate::study::StudyState::from_spot(settings, spot, &actions) {
        Ok((st, warning)) => {
            app.study = Some(st);
            app.goto(Screen::Study);
            if let Some(w) = warning {
                app.flash(w);
            } else {
                app.flash("Solving this street in study mode: click any action to explore lines the hand didn't take.");
            }
        }
        Err(e) => app.flash(format!("Couldn't open it in study mode: {e}")),
    }
}

/// Opens the charts in study mode at a preflop decision of the hand (its
/// table, stacks and charts), after the hand's own line.
fn explore_preflop(app: &mut App, index: usize) {
    let Some(hand) = hand_of(&app.hand, &app.session, app.review.target, app.review.hand_id) else { return };
    let line = preflop_line(hand);
    let mut settings = (*app.study_settings()).clone();
    settings.players = hand.state.num_players();
    settings.stack_bb = hand.state.starting_stacks[hand.hero] as f64 / trainer::fmt::BB as f64;
    settings.menu = hand.menu().clone();
    settings.charts = Arc::clone(hand.charts());
    let actions: Vec<holdem::Action> =
        line[..index].iter().filter_map(|d| Some(d.node.actions[d.taken?])).collect();
    let (st, warning) =
        crate::study::StudyState::from_preflop(Arc::new(settings), line[index].class, &actions);
    app.study = Some(st);
    app.goto(Screen::Study);
    app.flash(warning.unwrap_or_else(|| {
        "The charts at this decision: click any action to try other lines, up to a flop you choose.".into()
    }));
}

fn save_export(app: &mut App, ext: &str) {
    let Some(hand) = hand_of(&app.hand, &app.session, app.review.target, app.review.hand_id) else { return };
    match write_export(hand, &app.session.config, &app.export_dir, ext) {
        Ok(path) => app.flash(format!("Saved {}", path.display())),
        Err(e) => app.flash(format!("Couldn't save the export: {e}")),
    }
}

/// Writes a hand's export (`md` or `json`) into `dir`; returns the file.
pub fn write_export(hand: &LiveHand, cfg: &TrainerConfig, dir: &Path, ext: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(trainer::export::file_name(hand, ext));
    let text = match ext {
        "json" => serde_json::to_string_pretty(&trainer::export::hand_json(hand, cfg)).unwrap_or_default(),
        _ => trainer::export::hand_markdown(hand, cfg),
    };
    std::fs::write(&path, text)?;
    Ok(path)
}
