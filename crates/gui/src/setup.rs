//! The setup screen: game and solver settings, mode, session.

use crate::app::{App, Mode, Screen};
use crate::{theme, widgets};
use egui::{Key, RichText};
use trainer::config::{FlopMode, GameType, HeroPosition, SolverBackend, VillainRange};

/// Rows of the settings form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupItem {
    Session,
    Mode,
    Table,
    Opponent,
    /// Custom table: how many players of style `i` sit down.
    Count(usize),
    SeatChanges,
    Position,
    Stack,
    Rake,
    FlopSolve,
    SolveOn,
    ThreeWay,
    BetSizes,
    VillainRange,
    RevealStyle,
    Rng,
    ScoreWeight,
}

/// Rake presets: (percent, cap in big blinds).
pub const RAKE_PRESETS: [(f64, f64); 5] = [(0.0, 3.0), (2.5, 1.0), (5.0, 1.0), (5.0, 3.0), (5.0, 5.0)];

/// Seat-change presets: (percent chance per opponent and hand, label).
pub const SEAT_CHANGE_PRESETS: [(f64, &str); 5] = [
    (0.0, "Never: same players all session"),
    (0.5, "Rarely: a new player every ~40 hands (6-max)"),
    (2.0, "Sometimes: a new player every ~10 hands (6-max)"),
    (5.0, "Often: a new player every ~4 hands (6-max)"),
    (100.0, "Every hand: a whole new lineup"),
];

/// What the opponents row can be set to.
#[derive(Clone, Debug, PartialEq)]
pub enum OpponentChoice {
    Game(GameType),
    Style(String),
}

pub fn opponent_choices(app: &App) -> Vec<OpponentChoice> {
    let mut v: Vec<OpponentChoice> = GameType::ALL.into_iter().map(OpponentChoice::Game).collect();
    v.extend(app.session.config.profiles().into_iter().map(|p| OpponentChoice::Style(p.name)));
    v
}

pub fn current_opponent(app: &App) -> OpponentChoice {
    let cfg = &app.session.config;
    if cfg.opponent.eq_ignore_ascii_case("random") {
        OpponentChoice::Game(cfg.game)
    } else {
        OpponentChoice::Style(cfg.opponent.clone())
    }
}

fn opponent_label(c: &OpponentChoice) -> String {
    match c {
        OpponentChoice::Game(g) => g.label().to_string(),
        OpponentChoice::Style(s) => format!("All {s}"),
    }
}

pub fn label(app: &App, item: SetupItem) -> String {
    let cfg = &app.session.config;
    match item {
        SetupItem::Session => "Session",
        SetupItem::Mode => "Mode",
        SetupItem::Table => "Table",
        SetupItem::Opponent => {
            if cfg.players == 2 {
                "Opponent"
            } else {
                "Opponents"
            }
        }
        SetupItem::Count(i) => {
            return format!("   {}", cfg.profiles().get(i).map(|p| p.name.clone()).unwrap_or_default())
        }
        SetupItem::SeatChanges => "New players sit down",
        SetupItem::Position => "Your position",
        SetupItem::Stack => "Stacks",
        SetupItem::Rake => "Rake",
        SetupItem::FlopSolve => "Flop solving",
        SetupItem::SolveOn => "Solve on",
        SetupItem::ThreeWay => "3-way pots",
        SetupItem::BetSizes => "Bet sizes",
        SetupItem::VillainRange => "Villain range in review",
        SetupItem::RevealStyle => "Reveal styles during hand",
        SetupItem::Rng => "Random number",
        SetupItem::ScoreWeight => "Frequency score weighting",
    }
    .to_string()
}

/// The setting's current value (short) and an explanation.
pub fn value(app: &App, item: SetupItem) -> (String, String) {
    let cfg = &app.session.config;
    let s = |a: &str, b: &str| (a.to_string(), b.to_string());
    match item {
        SetupItem::Session => {
            let hands = app.session.history.len();
            match (&app.sessions_root, app.session.save_id()) {
                (None, _) => s("Not saved", "Saving is off (save_sessions = false in the config)."),
                (Some(root), Some(id)) => (
                    format!("Saved · {hands} hands"),
                    format!("Saved as {} after every hand.", root.join(id).display()),
                ),
                (Some(root), None) if hands > 0 => (
                    format!("Saving · {hands} hands"),
                    format!("Hands are saved in {} as their reviews finish.", root.display()),
                ),
                (Some(root), None) => (
                    if app.sessions.is_empty() {
                        "New".into()
                    } else {
                        format!("New ({} saved)", app.sessions.len())
                    },
                    format!("Saved in {} once a hand is finished.", root.display()),
                ),
            }
        }
        SetupItem::Mode => match app.mode {
            Mode::Play => s(
                "Play hands",
                "Play against the AI; after each hand the charts grade your preflop decisions and the solver the postflop ones.",
            ),
            Mode::Study => {
                s("Solver study", "Browse the preflop charts and the solver's postflop strategy in any spot.")
            }
        },
        SetupItem::Table => match cfg.players {
            2 => s("Heads-up", "Two players; preflop from solver charts for the first decisions, hand-made approximations from 3-bets on."),
            6 => s("6-max", "Six players; preflop from the 6-max solver charts."),
            9 => s("9-max", "Full ring; preflop from the 9-max model charts (approximate, no solver set exists)."),
            n => (format!("{n} players"), String::new()),
        },
        SetupItem::Opponent => match current_opponent(app) {
            OpponentChoice::Game(g) if cfg.players == 2 => {
                (g.label().to_string(), format!("Your opponent is drawn from: {}.", g.description()))
            }
            OpponentChoice::Game(g) => {
                (g.label().to_string(), format!("Seats are filled with {}.", g.description()))
            }
            OpponentChoice::Style(name) => {
                let d = cfg.profile_by_name(&name).map(|p| p.description).unwrap_or_default();
                (format!("All {name}"), d)
            }
        },
        SetupItem::Count(i) => {
            let name = cfg.profiles().get(i).map(|p| p.name.clone()).unwrap_or_default();
            let n = cfg.custom_table.get(&name).copied().unwrap_or(0);
            let d = cfg.profile_by_name(&name).map(|p| p.description).unwrap_or_default();
            (format!("{n} at the table"), format!("{name}: {d}"))
        }
        SetupItem::SeatChanges => {
            let label = SEAT_CHANGE_PRESETS
                .iter()
                .find(|&&(p, _)| (p - cfg.seat_change_pct).abs() < 1e-9)
                .map(|&(_, l)| l.to_string())
                .unwrap_or_else(|| format!("{}% chance per player and hand", cfg.seat_change_pct));
            match label.split_once(": ") {
                Some((a, b)) => (a.to_string(), format!("{b}.")),
                None => (label, String::new()),
            }
        }
        SetupItem::Position => match (&cfg.hero_position, cfg.players) {
            (HeroPosition::Alternate, 2) => s("Alternate", "Alternate between SB (button) and BB."),
            (HeroPosition::Alternate, _) => s("Rotate", "The button moves every hand."),
            (HeroPosition::Random, _) => s("Random", "A random seat every hand."),
            (chosen @ HeroPosition::Seats(_), n) => {
                let seats = ticked(chosen, n);
                (
                    format!("Only {}", seats.join(", ")),
                    match seats.as_slice() {
                        [one] => {
                            format!("You always play the {one}; the other players keep their seats around you.")
                        }
                        _ => "You play only the ticked positions, in rotation order (the button skips the others)."
                            .into(),
                    },
                )
            }
        },
        SetupItem::Stack => (
            format!("{}bb", cfg.stack_bb),
            if (cfg.stack_bb - 100.0).abs() <= 1e-9 {
                "Starting stacks.".into()
            } else if cfg.charts_for(cfg.players).is_some() {
                "Starting stacks. Your own preflop charts should be made for them.".into()
            } else {
                "The built-in preflop charts assume 100bb stacks: at other depths they (and your preflop grades) are a rough guide.".into()
            },
        ),
        SetupItem::Rake => {
            if cfg.rake_pct <= 0.0 {
                s("None", "No rake.")
            } else {
                (
                    format!("{}%, cap {}bb", cfg.rake_pct, cfg.rake_cap_bb),
                    format!(
                        "{}% of the pot, capped at {}bb (no flop, no drop).",
                        cfg.rake_pct, cfg.rake_cap_bb
                    ),
                )
            }
        }
        SetupItem::FlopSolve => match cfg.solver.flop_mode {
            FlopMode::Fast => (
                "Fast".into(),
                format!(
                    "Every turn card and {} sampled river cards per turn: ~4x faster, close to exact.",
                    cfg.solver.flop_river_samples
                ),
            ),
            FlopMode::Exact => (
                "Exact".into(),
                format!("Every runout: up to {} GB of RAM and minutes per flop.", cfg.solver.max_memory_gb),
            ),
        },
        SetupItem::SolveOn => match cfg.solver.backend {
            SolverBackend::Cpu => s("CPU", "Solves run on the processor."),
            SolverBackend::Auto => s(
                "Auto",
                if solver::GPU_SUPPORT {
                    "Turn and flop solves (heads-up and 3-way) run on the NVIDIA GPU when one is free (several times faster heads-up, about 2-3x for 3-way), otherwise on the CPU."
                } else {
                    "This build has no GPU support (build with --features gpu), so solves run on the CPU."
                },
            ),
            SolverBackend::Gpu => s(
                "GPU",
                if solver::GPU_SUPPORT {
                    "Solves (heads-up and 3-way) run on the NVIDIA GPU; if it can't be used, on the CPU (with a note)."
                } else {
                    "This build has no GPU support (build with --features gpu), so solves run on the CPU."
                },
            ),
        },
        SetupItem::ThreeWay => {
            if cfg.solver.multiway_exact_removal {
                s(
                    "Exact card removal",
                    "3-way pots account for the two opponents blocking each other's cards (about 2.5x slower than approximate).",
                )
            } else {
                s(
                    "Approximate",
                    "3-way pots treat the two opponents' hands as independent: close with wide ranges, but off by several % of the pot when narrow ranges overlap (squeeze pots).",
                )
            }
        }
        SetupItem::BetSizes => {
            let p = &cfg.menu.postflop;
            let st =
                |s: &holdem::StreetSizes| s.bet.iter().map(|b| b.to_string()).collect::<Vec<_>>().join("/");
            (
                if cfg.menu == holdem::BetMenu::default() { "Default".into() } else { "Custom".into() },
                format!(
                    "Open {}bb · flop {} · turn {} · river {}.",
                    cfg.menu.preflop.open_bb,
                    st(&p.flop),
                    st(&p.turn),
                    st(&p.river)
                ),
            )
        }
        SetupItem::VillainRange => match cfg.solver.villain_range {
            VillainRange::Gto => s("GTO ranges", "The review assumes villains play the charts preflop."),
            VillainRange::Actual => {
                s("Actual range", "The review uses each villain style's own preflop range.")
            }
            VillainRange::Both => s("Both", "Both solves side by side (twice the solving time)."),
        },
        SetupItem::RevealStyle => {
            if cfg.show_opponent_style {
                s("On", "Opponents' styles are shown during the hand.")
            } else {
                s("Off", "Opponents' styles are shown after the hand and in the review.")
            }
        }
        SetupItem::Rng => {
            if cfg.show_rng {
                s(
                    "Shown",
                    "A random number 0-99 at each of your decisions, to play mixes: with a 30% bet, bet on 0-29. The review shows what the solver's mix makes of it.",
                )
            } else {
                s("Hidden", "No random number at your decisions.")
            }
        }
        SetupItem::ScoreWeight => {
            if cfg.scoring.pot_weighted {
                s("By pot size", "Frequency score: decisions count in proportion to the pot, so leaks in big pots weigh more.")
            } else {
                s("Equal", "Frequency score: every decision counts the same.")
            }
        }
    }
}

/// Rows shown for the current mode, grouped under headings.
pub fn groups(app: &App) -> Vec<(&'static str, Vec<SetupItem>)> {
    if app.mode == Mode::Study {
        return vec![
            ("Game", vec![SetupItem::Table, SetupItem::Stack, SetupItem::Rake]),
            (
                "Solver",
                vec![SetupItem::FlopSolve, SetupItem::SolveOn, SetupItem::ThreeWay, SetupItem::BetSizes],
            ),
        ];
    }
    let mut table = vec![SetupItem::Table, SetupItem::Opponent];
    if current_opponent(app) == OpponentChoice::Game(GameType::Custom) {
        table.extend((0..app.session.config.profiles().len()).map(SetupItem::Count));
    }
    table.extend([SetupItem::SeatChanges, SetupItem::Position, SetupItem::Stack, SetupItem::Rake]);
    vec![
        ("Game", table),
        (
            "Solver",
            vec![
                SetupItem::FlopSolve,
                SetupItem::SolveOn,
                SetupItem::ThreeWay,
                SetupItem::BetSizes,
                SetupItem::VillainRange,
            ],
        ),
        ("Training", vec![SetupItem::RevealStyle, SetupItem::Rng, SetupItem::ScoreWeight]),
    ]
}

fn set_players(app: &mut App, n: usize) {
    let before = app.session.config.hero_position.clone();
    if let Err(e) = app.session.set_players(n) {
        app.flash(e);
    } else if app.session.config.hero_position != before {
        app.flash(match app.session.config.hero_position {
            HeroPosition::Seats(_) => "Positions this table doesn't have were unticked.",
            _ if n == 2 => "This table has none of your chosen positions, so you alternate.",
            _ => "This table has none of your chosen positions, so you rotate.",
        });
    }
}

/// A dropdown of `options`; returns the chosen index when it changes.
fn combo(
    ui: &mut egui::Ui,
    id: &str,
    current: usize,
    options: &[String],
    width: f32,
) -> (egui::Response, Option<usize>) {
    let mut chosen = None;
    let r = egui::ComboBox::from_id_salt(id)
        .width(width)
        .selected_text(options.get(current).cloned().unwrap_or_default())
        .show_ui(ui, |ui| {
            for (i, o) in options.iter().enumerate() {
                if ui.selectable_label(i == current, o).clicked() && i != current {
                    chosen = Some(i);
                }
            }
        });
    (r.response, chosen)
}

/// The chosen positions by this table's names (a button kept from a bigger
/// table is the small blind heads-up).
fn ticked(chosen: &HeroPosition, players: usize) -> Vec<&'static str> {
    let on =
        |name: &&str| holdem::game::position_offset(players, name).is_some_and(|o| chosen.allows(players, o));
    holdem::game::positions(players).into_iter().filter(on).collect()
}

/// A checkbox per position of the table (with chosen positions).
fn position_boxes(app: &mut App, ui: &mut egui::Ui) -> egui::Response {
    let players = app.session.config.players;
    let now = ticked(&app.session.config.hero_position, players);
    let mut clicked = None;
    let r = ui
        .horizontal_wrapped(|ui| {
            for name in holdem::game::positions(players) {
                let mut on = now.contains(&name);
                if ui.checkbox(&mut on, name).clicked() {
                    clicked = Some(name);
                }
            }
        })
        .response;
    if let Some(name) = clicked {
        match app.session.config.hero_position.toggled(players, name) {
            Ok(p) => app.session.config.hero_position = p,
            Err(e) => app.flash(e),
        }
    }
    r
}

/// The control for one row; returns its response (for focus tracking).
fn control(app: &mut App, ui: &mut egui::Ui, item: SetupItem) -> egui::Response {
    const W: f32 = 230.0;
    match item {
        SetupItem::Session => {
            let (v, _) = value(app, item);
            ui.horizontal(|ui| {
                ui.label(RichText::new(v).strong());
                if ui.button("Sessions…").clicked() {
                    app.open_sessions();
                }
            })
            .response
        }
        SetupItem::Mode => ui.label(value(app, item).0),
        SetupItem::Table => {
            let sizes = [2usize, 6, 9];
            let cur = sizes.iter().position(|&n| n == app.session.config.players).unwrap_or(0);
            let opts: Vec<String> = ["Heads-up", "6-max", "9-max"].iter().map(|s| s.to_string()).collect();
            let (r, ch) = combo(ui, "table", cur, &opts, W);
            if let Some(i) = ch {
                set_players(app, sizes[i]);
            }
            r
        }
        SetupItem::Opponent => {
            let choices = opponent_choices(app);
            let cur = choices.iter().position(|c| *c == current_opponent(app)).unwrap_or(0);
            let opts: Vec<String> = choices.iter().map(opponent_label).collect();
            let (r, ch) = combo(ui, "opponent", cur, &opts, W);
            if let Some(i) = ch {
                match choices[i].clone() {
                    OpponentChoice::Game(g) => app.session.set_game(g),
                    OpponentChoice::Style(name) => {
                        if let Err(e) = app.session.set_opponent(&name) {
                            app.flash(e);
                        }
                    }
                }
            }
            r
        }
        SetupItem::Count(i) => {
            let Some(style) = app.session.config.profiles().get(i).map(|p| p.name.clone()) else {
                return ui.label("");
            };
            let mut n = app.session.config.custom_table.get(&style).copied().unwrap_or(0);
            let max = app.session.config.players.saturating_sub(1);
            let r = ui.add(egui::DragValue::new(&mut n).range(0..=max).suffix(" at the table"));
            if r.changed() {
                app.session.set_custom_count(&style, n);
            }
            r
        }
        SetupItem::SeatChanges => {
            let cfg = &app.session.config;
            let cur = SEAT_CHANGE_PRESETS
                .iter()
                .position(|&(p, _)| (p - cfg.seat_change_pct).abs() < 1e-9)
                .unwrap_or(2);
            let opts: Vec<String> = SEAT_CHANGE_PRESETS
                .iter()
                .map(|(_, l)| l.split(": ").next().unwrap_or(l).to_string())
                .collect();
            let (r, ch) = combo(ui, "seats", cur, &opts, W);
            if let Some(i) = ch {
                app.session.config.seat_change_pct = SEAT_CHANGE_PRESETS[i].0;
            }
            r
        }
        SetupItem::Position => {
            let hu = app.session.config.players == 2;
            let cur = match app.session.config.hero_position {
                HeroPosition::Alternate => 0,
                HeroPosition::Random => 1,
                HeroPosition::Seats(_) => 2,
            };
            let opts: Vec<String> = [if hu { "Alternate" } else { "Rotate" }, "Random", "Chosen positions"]
                .iter()
                .map(|s| s.to_string())
                .collect();
            ui.vertical(|ui| {
                let (mut r, ch) = combo(ui, "position", cur, &opts, W);
                if let Some(i) = ch {
                    app.session.config.hero_position = match i {
                        0 => HeroPosition::Alternate,
                        1 => HeroPosition::Random,
                        // Starts from the button: the position most worth drilling.
                        _ => HeroPosition::seats([if hu { "SB" } else { "BTN" }]).expect("a table position"),
                    };
                }
                if matches!(app.session.config.hero_position, HeroPosition::Seats(_)) {
                    r = r.union(position_boxes(app, ui));
                }
                r
            })
            .inner
        }
        SetupItem::Stack => {
            let mut v = app.session.config.stack_bb;
            let r = ui.add(egui::Slider::new(&mut v, 20.0..=300.0).step_by(10.0).suffix("bb"));
            if r.changed() {
                app.session.config.stack_bb = v;
            }
            let cfg = &app.session.config;
            let rough = (v - 100.0).abs() > 1e-9 && cfg.charts_for(cfg.players).is_none();
            if rough && (r.drag_stopped() || (r.changed() && !r.dragged())) {
                app.flash(
                    "Note: the built-in preflop charts (and so your preflop grades) assume 100bb stacks.",
                );
            }
            r
        }
        SetupItem::Rake => {
            let cfg = &app.session.config;
            let cur = RAKE_PRESETS
                .iter()
                .position(|&(p, c)| (p - cfg.rake_pct).abs() < 1e-9 && (c - cfg.rake_cap_bb).abs() < 1e-9)
                .unwrap_or(0);
            let opts: Vec<String> = RAKE_PRESETS
                .iter()
                .map(|&(p, c)| if p <= 0.0 { "None".to_string() } else { format!("{p}%, cap {c}bb") })
                .collect();
            let (r, ch) = combo(ui, "rake", cur, &opts, W);
            if let Some(i) = ch {
                app.session.config.rake_pct = RAKE_PRESETS[i].0;
                app.session.config.rake_cap_bb = RAKE_PRESETS[i].1;
            }
            r
        }
        SetupItem::FlopSolve => {
            let mut mode = app.session.config.solver.flop_mode;
            let r = ui
                .horizontal(|ui| {
                    let a = ui.selectable_value(&mut mode, FlopMode::Fast, "Fast");
                    let b = ui.selectable_value(&mut mode, FlopMode::Exact, "Exact");
                    a.union(b)
                })
                .inner;
            if mode != app.session.config.solver.flop_mode {
                app.session.config.solver.flop_mode = mode;
                if mode == FlopMode::Exact {
                    app.flash("Exact flop solves need several GB of RAM and minutes per hand.");
                }
            }
            r
        }
        SetupItem::SolveOn => {
            let mut b = app.session.config.solver.backend;
            let r = ui
                .horizontal(|ui| {
                    let x = ui.selectable_value(&mut b, SolverBackend::Cpu, "CPU");
                    let y = ui.selectable_value(&mut b, SolverBackend::Auto, "Auto");
                    let z = ui.selectable_value(&mut b, SolverBackend::Gpu, "GPU");
                    x.union(y).union(z)
                })
                .inner;
            if b != app.session.config.solver.backend {
                app.session.config.solver.backend = b;
                if b != SolverBackend::Cpu && !solver::GPU_SUPPORT {
                    app.flash(
                        "This build has no GPU support (build with --features gpu); solves stay on the CPU.",
                    );
                }
            }
            r
        }
        SetupItem::ThreeWay => {
            let mut v = app.session.config.solver.multiway_exact_removal;
            let r = ui.checkbox(&mut v, "Exact card removal");
            app.session.config.solver.multiway_exact_removal = v;
            r
        }
        SetupItem::BetSizes => {
            let (v, _) = value(app, item);
            ui.horizontal(|ui| {
                ui.label(RichText::new(v).strong());
                if ui.button("Edit sizes…").clicked() {
                    app.goto(Screen::Sizes);
                }
            })
            .response
        }
        SetupItem::VillainRange => {
            let all = [VillainRange::Gto, VillainRange::Actual, VillainRange::Both];
            let cur = all.iter().position(|&p| p == app.session.config.solver.villain_range).unwrap_or(0);
            let opts: Vec<String> =
                ["GTO ranges", "Actual range", "Both"].iter().map(|s| s.to_string()).collect();
            let (r, ch) = combo(ui, "villain-range", cur, &opts, W);
            if let Some(i) = ch {
                app.session.config.solver.villain_range = all[i];
            }
            r
        }
        SetupItem::RevealStyle => {
            let mut v = app.session.config.show_opponent_style;
            let r = ui.checkbox(&mut v, "Show styles at the table");
            app.session.config.show_opponent_style = v;
            r
        }
        SetupItem::Rng => {
            let mut v = app.session.config.show_rng;
            let r = ui.checkbox(&mut v, "Show at each decision");
            app.session.config.show_rng = v;
            r
        }
        SetupItem::ScoreWeight => {
            let mut v = app.session.config.scoring.pot_weighted;
            let r = ui.checkbox(&mut v, "Weight by pot size");
            app.session.config.scoring.pot_weighted = v;
            r
        }
    }
}

pub fn show(app: &mut App, ctx: &egui::Context) {
    egui::CentralPanel::default().show(ctx, |ui| {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.add_space(4.0);
            mode_cards(app, ui);
            ui.add_space(10.0);
            let wide = ui.available_width() > 900.0;
            let form = |app: &mut App, ui: &mut egui::Ui| {
                // Settings apply between hands: the screen can be reached
                // mid-hand (Esc from study or sessions), so it's locked then.
                let locked = !app.hand_finished();
                if locked {
                    ui.label(
                        RichText::new("A hand is in progress: finish it to change settings.")
                            .color(theme::WARN),
                    );
                }
                ui.add_enabled_ui(!locked, |ui| {
                    for (title, items) in groups(app) {
                        widgets::section(ui, title, |ui| {
                            egui::Grid::new(title)
                                .num_columns(2)
                                .spacing([18.0, 8.0])
                                .min_col_width(190.0)
                                .show(ui, |ui| {
                                    for item in items {
                                        let l = ui.label(RichText::new(label(app, item)).color(theme::TEXT));
                                        let r = control(app, ui, item);
                                        if l.hovered() || r.hovered() || r.clicked() || r.changed() {
                                            app.setup_focus = item;
                                        }
                                        ui.end_row();
                                    }
                                });
                        });
                        ui.add_space(8.0);
                    }
                });
            };
            if wide {
                ui.columns(2, |cols| {
                    form(app, &mut cols[0]);
                    about(app, &mut cols[1]);
                });
            } else {
                form(app, ui);
                about(app, ui);
            }
        });
    });
    if app.pressed(Key::Enter) {
        match app.mode {
            Mode::Play => app.play(),
            Mode::Study => app.open_study(),
        }
    } else if app.pressed(Key::G) {
        app.goto(Screen::Score);
    } else if app.pressed(Key::O) {
        app.open_sessions();
    } else if app.pressed(Key::W) {
        app.save_settings();
    }
}

fn mode_cards(app: &mut App, ui: &mut egui::Ui) {
    ui.horizontal(|ui| {
        for (mode, title, text) in [
            (
                Mode::Play,
                "♣  Play hands",
                "Play against AI opponents; charts and solver review your decisions.",
            ),
            (
                Mode::Study,
                "🔍  Solver study",
                "Click through preflop charts and solver strategies in any spot.",
            ),
        ] {
            let selected = app.mode == mode;
            let fill = if selected { egui::Color32::from_rgb(30, 58, 78) } else { theme::CARD_BG };
            let stroke = if selected { theme::ACCENT } else { theme::BORDER };
            let r = egui::Frame::new()
                .fill(fill)
                .stroke(egui::Stroke::new(if selected { 2.0_f32 } else { 1.0 }, stroke))
                .corner_radius(8.0)
                .inner_margin(egui::Margin::same(12))
                .show(ui, |ui| {
                    // Stacked: side by side, the texts push the Play button
                    // off a laptop-size window.
                    ui.vertical(|ui| {
                        ui.set_width(300.0);
                        ui.label(RichText::new(title).size(17.0).strong());
                        ui.label(widgets::weak(text));
                    });
                })
                .response
                .interact(egui::Sense::click());
            if r.clicked() {
                app.mode = mode;
                app.setup_focus = SetupItem::Mode;
            }
        }
        ui.add_space(16.0);
        ui.vertical(|ui| {
            let label = match app.mode {
                Mode::Play if !app.hand_finished() => "▶  Back to the hand",
                Mode::Play => "▶  Play",
                Mode::Study => "▶  Open study",
            };
            let start = ui.add(
                egui::Button::new(RichText::new(label).size(18.0).strong().color(egui::Color32::BLACK))
                    .fill(theme::ACCENT)
                    .min_size(egui::vec2(190.0, 44.0)),
            );
            if start.on_hover_text("Enter").clicked() {
                match app.mode {
                    Mode::Play => app.play(),
                    Mode::Study => app.open_study(),
                }
            }
            ui.horizontal(|ui| {
                if ui
                    .button("Save settings")
                    .on_hover_text(format!("Write them to {} (W)", app.config_path))
                    .clicked()
                {
                    app.save_settings();
                }
                if app.mode == Mode::Play {
                    let (v, _) = value(app, SetupItem::Session);
                    if ui.button("Sessions…").on_hover_text(v).clicked() {
                        app.open_sessions();
                    }
                }
            });
        });
    });
}

fn about(app: &mut App, ui: &mut egui::Ui) {
    let item = app.setup_focus;
    let (v, detail) = value(app, item);
    widgets::section(ui, label(app, item).trim(), |ui| {
        ui.label(RichText::new(v).strong());
        if !detail.is_empty() {
            ui.label(detail);
        }
    });
    ui.add_space(8.0);
    if app.mode == Mode::Play {
        widgets::section(ui, "Session", |ui| {
            let (v, d) = value(app, SetupItem::Session);
            ui.label(RichText::new(v).strong());
            ui.label(widgets::weak(d));
        });
        ui.add_space(8.0);
    }
    widgets::section(ui, "How it works", |ui| match app.mode {
        Mode::Play => {
            ui.label(
                "Play NLHE hands (heads-up, 6-max or 9-max) from preflop to the river against AI opponents with different styles. After each hand, open the review: it grades your preflop decisions against the charts, and shows what the solver would do in every postflop spot of the hand — yours and your opponents' — with the mix and EV of every combo.",
            );
            ui.label(widgets::weak(
                "Preflop grades say how often the charts play your action with your hand; charts have no EVs. Hover a setting to see what it does.",
            ));
        }
        Mode::Study => {
            ui.label(
                "Click through a preflop line in the charts (seeing each player's range), deal a flop, and browse the solver's strategy: every hand's mix and EV, both ranges, any bet or raise. Turn and river are solved when you deal them. Or type your own ranges, pot and board.",
            );
            ui.label(widgets::weak(
                "Heads-up and 3-way pots (3-way solves sample runouts and have no equilibrium guarantee). Fast flop solving is recommended here.",
            ));
        }
    });
}
