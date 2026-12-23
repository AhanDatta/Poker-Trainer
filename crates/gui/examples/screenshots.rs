//! Plays scripted hands in a real window and saves screenshots of every
//! screen (used to check the GUI; run under a display, e.g. `xvfb-run`):
//!
//! `cargo run --release -p poker-trainer --example screenshots -- OUT_DIR [players] [seed] [width] [height]`
//!
//! The size is in points (the window is `points × display scale` pixels).

use egui::ViewportCommand;
use holdem::{Action, Street};
use poker_trainer::strategy::GridView;
use poker_trainer::{App, Screen};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use trainer::{Session, TrainerConfig};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Stage {
    Setup,
    Playing,
    ReviewHero,
    ReviewVillain,
    ReviewEv,
    ReviewPreflop,
    ReviewPreflopVillain,
    Explore,
    History,
    Score,
    StudyPreflop,
    HandOver,
    ReviewEndedPreflop,
    SetupPositions,
    Done,
}

struct Driver {
    app: App,
    out: PathBuf,
    stage: Stage,
    /// Screenshot requested, waiting for the image.
    pending: Option<String>,
    /// Frames to let the UI settle before the next step.
    settle: u32,
    table_shot: bool,
    started: Instant,
    /// Screenshot to take once the UI has settled.
    shot_after: Option<&'static str>,
}

impl Driver {
    fn shot(&mut self, ctx: &egui::Context, name: &str) {
        ctx.send_viewport_cmd(ViewportCommand::Screenshot(Default::default()));
        self.pending = Some(name.to_string());
    }

    fn step(&mut self, ctx: &egui::Context) {
        if self.settle > 0 {
            self.settle -= 1;
            return;
        }
        if self.started.elapsed() > Duration::from_secs(900) {
            eprintln!("timed out at {:?}", self.stage);
            std::process::exit(1);
        }
        let app = &mut self.app;
        match self.stage {
            Stage::Setup => {
                self.shot(ctx, "01-setup");
                self.stage = Stage::Playing;
                self.settle = 3;
            }
            Stage::Playing => {
                if app.screen != Screen::Table {
                    app.play();
                    self.settle = 2;
                    return;
                }
                let Some(hand) = app.current() else { return };
                if hand.hero_to_act() {
                    if !self.table_shot && hand.state.street != Street::Preflop {
                        self.table_shot = true;
                        self.shot(ctx, "02-table");
                        return;
                    }
                    let roll = hand.current_roll().unwrap_or(50);
                    let acts = hand.hero_actions();
                    let bet = hand.state.street != Street::Preflop && roll < 40;
                    let a = acts
                        .iter()
                        .copied()
                        .find(|a| bet && matches!(a, Action::Raise(_)))
                        .or_else(|| acts.iter().copied().find(|a| matches!(a, Action::Check | Action::Call)))
                        .unwrap_or(acts[0]);
                    app.hero_act(a);
                } else if hand.is_finished() {
                    let reviewed = hand.review().map(|r| {
                        (
                            r.is_finished(),
                            r.with_status(|s| {
                                !s.decisions.is_empty() && s.streets.iter().any(|st| st.nodes.len() >= 2)
                            }),
                        )
                    });
                    match reviewed {
                        Some((true, true)) => {
                            app.open_review(None);
                            self.stage = Stage::ReviewHero;
                            self.settle = 4;
                        }
                        Some((false, _)) => {}
                        _ => app.start_hand(),
                    }
                }
            }
            Stage::ReviewHero => {
                self.shot(ctx, "03-review-hero");
                self.stage = Stage::ReviewVillain;
            }
            Stage::ReviewVillain => {
                // Select an opponent's decision and one of its hands.
                let hand = app.review_hand().unwrap();
                let hero = hand.hero;
                let streets = hand.streets().unwrap_or_default();
                let variant = streets.first().map(|s| s.variant);
                let filtered: Vec<_> = streets.iter().filter(|s| Some(s.variant) == variant).collect();
                let found = filtered
                    .iter()
                    .enumerate()
                    .find_map(|(si, s)| s.nodes.iter().position(|n| n.seat != hero).map(|ni| (si, ni)));
                if let Some((si, ni)) = found {
                    app.review.sel = Some(poker_trainer::review::Sel::Street(si, ni));
                    app.review.class = None;
                    let node = &filtered[si].nodes[ni];
                    // A combo of the class with the most combos in range.
                    let classes = node.hands.class_strategies(&filtered[si].board);
                    let best = (0..classes.len())
                        .filter_map(|g| classes[g].as_ref().map(|c| (g, c.combos)))
                        .max_by(|a, b| a.1.total_cmp(&b.1));
                    if let Some((g, _)) = best {
                        app.review.class = Some(g);
                        app.review.combo = node.hands.combo_rows(g).first().map(|r| r.combo);
                    }
                }
                app.review.view = GridView::Strategy;
                self.settle = 3;
                self.stage = Stage::ReviewEv;
                self.shot_after = Some("04-review-villain");
            }
            Stage::ReviewEv => {
                self.app.review.view = GridView::Ev;
                self.settle = 3;
                self.shot_after = Some("05-review-ev");
                self.stage = Stage::ReviewPreflop;
            }
            Stage::ReviewPreflop | Stage::ReviewPreflopVillain => {
                // A preflop decision: the hero's last, then an opponent's.
                let hero_turn = self.stage == Stage::ReviewPreflop;
                let hand = app.review_hand().unwrap();
                let line = trainer::preflop_line::preflop_line(hand);
                let found = line.iter().rposition(|d| {
                    let folded = d.taken.is_some_and(|t| d.node.actions[t] == Action::Fold);
                    (d.seat() == hand.hero) == hero_turn && (hero_turn || !folded)
                });
                app.review.view = GridView::Strategy;
                app.review.class = None;
                if let Some(i) = found {
                    app.review.sel = Some(poker_trainer::review::Sel::Preflop(i));
                }
                self.settle = 3;
                (self.shot_after, self.stage) = if hero_turn {
                    (Some("10-review-preflop"), Stage::ReviewPreflopVillain)
                } else {
                    (Some("11-review-preflop-villain"), Stage::Explore)
                };
            }
            Stage::Explore => {
                if app.screen != Screen::Study {
                    app.review.view = GridView::Strategy;
                    // Open the hero's first decision in study mode.
                    app.review.sel = None;
                    self.settle = 3;
                    let hand = app.review_hand().unwrap();
                    let streets = hand.streets().unwrap_or_default();
                    if let Some(s) = streets.first() {
                        let n = s.nodes.len().min(1);
                        let mut settings = (*app.study_settings()).clone();
                        settings.menu = hand.menu().clone();
                        let spot = trainer::study::Spot {
                            names: s.names.clone(),
                            ranges: s.ranges.iter().map(|r| r.to_dense()).collect(),
                            pot: s.pot,
                            stacks: s.stacks.clone(),
                            board: s.board.clone(),
                            preflop: String::new(),
                        };
                        let acts: Vec<Action> =
                            s.nodes[..n].iter().filter_map(|x| x.taken.map(|t| x.actions[t])).collect();
                        let (st, _) = poker_trainer::study::StudyState::from_spot(
                            std::sync::Arc::new(settings),
                            spot,
                            &acts,
                        )
                        .unwrap();
                        app.study = Some(st);
                        app.screen = Screen::Study;
                    }
                    return;
                }
                if app.study.as_ref().is_some_and(|s| s.busy()) {
                    return;
                }
                if let Some(st) = &mut app.study {
                    st.cursor = 0;
                }
                self.settle = 4;
                self.shot_after = Some("06-study-postflop");
                self.stage = Stage::History;
            }
            Stage::History => {
                app.screen = Screen::History;
                self.settle = 3;
                self.shot_after = Some("07-history");
                self.stage = Stage::Score;
            }
            Stage::Score => {
                app.screen = Screen::Score;
                self.settle = 3;
                self.shot_after = Some("08-score");
                self.stage = Stage::StudyPreflop;
            }
            Stage::StudyPreflop => {
                app.study = None;
                app.open_study();
                self.settle = 4;
                self.shot_after = Some("09-study-preflop");
                self.stage = Stage::HandOver;
            }
            Stage::HandOver => {
                // Hands without a solver, until one ends preflop with a
                // grade: its grades on the table, then its review.
                app.session.config.solver.enabled = false;
                if app.hand_finished() && app.screen != Screen::Table {
                    app.play();
                }
                let done = |h: &trainer::LiveHand| {
                    h.is_finished() && h.state.board.is_empty() && !h.preflop_grades().is_empty()
                };
                while !app.current().is_some_and(done) {
                    let Some(hand) = app.current() else { return };
                    if hand.is_finished() {
                        app.start_hand();
                    } else if hand.hero_to_act() {
                        let acts = hand.hero_actions();
                        let raise = acts.iter().copied().find(|a| matches!(a, Action::Raise(_)));
                        let a = raise.filter(|_| hand.preflop_grades().is_empty()).unwrap_or(acts[0]);
                        app.hero_act(a);
                    } else {
                        app.tick();
                    }
                }
                self.settle = 3;
                self.shot_after = Some("12-table-hand-over");
                self.stage = Stage::ReviewEndedPreflop;
            }
            Stage::ReviewEndedPreflop => {
                app.open_review(None);
                self.settle = 3;
                self.shot_after = Some("13-review-ended-preflop");
                self.stage = Stage::SetupPositions;
            }
            Stage::SetupPositions => {
                app.session.config.hero_position = trainer::HeroPosition::seats(["SB", "BB"]).unwrap();
                app.screen = Screen::Setup;
                app.setup_focus = poker_trainer::setup::SetupItem::Position;
                self.settle = 3;
                self.shot_after = Some("14-setup-positions");
                self.stage = Stage::Done;
            }
            Stage::Done => {
                println!("done in {:?}", self.started.elapsed());
                std::process::exit(0);
            }
        }
    }
}

struct Runner {
    d: Driver,
}

impl eframe::App for Runner {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.d.app.ui(ctx);
        let mut got = None;
        ctx.input(|i| {
            for e in &i.events {
                if let egui::Event::Screenshot { image, .. } = e {
                    got = Some(image.clone());
                }
            }
        });
        if let Some(img) = got {
            if let Some(name) = self.d.pending.take() {
                let [w, h] = img.size;
                let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                let path = self.d.out.join(format!("{name}.png"));
                image::RgbaImage::from_raw(w as u32, h as u32, bytes).unwrap().save(&path).unwrap();
                println!("saved {}", path.display());
            }
        }
        if self.d.pending.is_none() {
            if self.d.settle == 0 {
                if let Some(name) = self.d.shot_after.take() {
                    self.d.shot(ctx, name);
                    ctx.request_repaint();
                    return;
                }
            }
            self.d.step(ctx);
        }
        ctx.request_repaint();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = PathBuf::from(args.get(1).cloned().unwrap_or_else(|| "screenshots".into()));
    std::fs::create_dir_all(&out).unwrap();
    let players: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2);
    let seed: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(7);
    let width: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1440.0);
    let height: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(900.0);
    let mut cfg = TrainerConfig {
        seed: Some(seed),
        players,
        ai_delay_ms: 0,
        opponent: "LAG".into(),
        show_rng: true,
        ..Default::default()
    };
    cfg.solver.flop_mode = trainer::FlopMode::Fast;
    cfg.solver.flop_turn_samples = 4;
    cfg.solver.flop_river_samples = 3;
    cfg.solver.max_iterations = 80;
    cfg.solver.target_exploitability_pct = 2.0;
    let app = App::new(Session::new(cfg).unwrap(), "/nonexistent/poker-trainer.toml".into());
    let d = Driver {
        app,
        out,
        stage: Stage::Setup,
        pending: None,
        settle: 5,
        table_shot: false,
        started: Instant::now(),
        shot_after: None,
    };
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([width, height]),
        ..Default::default()
    };
    eframe::run_native("Poker Trainer screenshots", opts, Box::new(|_cc| Ok(Box::new(Runner { d }))))
        .unwrap();
}
