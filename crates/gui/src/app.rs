//! Application state, navigation, the top bar and keyboard shortcuts.

use crate::review::{reviewable, ReviewState};
use crate::setup::SetupItem;
use crate::sizes::SizesEditor;
use crate::study::StudyState;
use crate::{history, review, score, setup, sizes, study, table, theme, widgets};
use egui::{Key, RichText};
use holdem::Action;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use trainer::save::{self, SessionMeta, SessionStore};
use trainer::study::StudySettings;
use trainer::{LiveHand, Session};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Setup,
    Table,
    Review,
    History,
    Score,
    Sessions,
    /// Bet-size editor.
    Sizes,
    Study,
    Help,
}

/// What the big start button on the setup screen does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Play,
    Study,
}

/// A key press this frame (when no text field has focus).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyPress {
    pub key: Key,
    pub shift: bool,
    pub ctrl: bool,
}

pub struct App {
    pub session: Session,
    pub screen: Screen,
    pub prev_screen: Screen,
    pub mode: Mode,
    /// The hand being played (moved to the history when finished).
    pub hand: Option<LiveHand>,
    /// The last finished hand (now in the history) is still on the table.
    pub showing_last: bool,
    last_step: Instant,
    pub config_path: String,
    /// Where sessions are saved (`None`: saving is off).
    pub sessions_root: Option<PathBuf>,
    pub sessions: Vec<SessionMeta>,
    /// A saved session waiting for confirmation to be deleted.
    pub confirm_delete: Option<String>,
    pub toast: Option<(String, Instant)>,
    /// Setup row whose explanation is shown.
    pub setup_focus: SetupItem,
    pub sizes: SizesEditor,
    pub review: ReviewState,
    pub study: Option<StudyState>,
    pub history_selected: Option<usize>,
    pub history_filter: crate::history::HistoryFilter,
    /// Where exported hands are written.
    pub export_dir: PathBuf,
    styled: bool,
    /// Keys pressed this frame (cleared when a text field has focus).
    pub keys: Vec<KeyPress>,
    /// Characters typed this frame (for `?`).
    pub typed: String,
}

impl App {
    pub fn new(session: Session, config_path: String) -> App {
        let export_dir = session
            .config
            .sessions_root()
            .and_then(|r| r.parent().map(|p| p.join("exports")))
            .unwrap_or_else(|| PathBuf::from("exports"));
        App {
            session,
            screen: Screen::Setup,
            prev_screen: Screen::Setup,
            mode: Mode::Play,
            hand: None,
            showing_last: false,
            last_step: Instant::now(),
            config_path,
            sessions_root: None,
            sessions: Vec::new(),
            confirm_delete: None,
            toast: None,
            setup_focus: SetupItem::Mode,
            sizes: SizesEditor::new(),
            review: ReviewState::default(),
            study: None,
            history_selected: None,
            history_filter: Default::default(),
            export_dir,
            styled: false,
            keys: Vec::new(),
            typed: String::new(),
        }
    }

    /// Saves finished hands under `root` and lists the saved sessions.
    pub fn enable_saving(&mut self, root: PathBuf) {
        self.session.start_saving(root.clone());
        self.sessions = save::list_sessions(&root);
        if let Some(parent) = root.parent() {
            self.export_dir = parent.join("exports");
        }
        self.sessions_root = Some(root);
    }

    pub fn flash(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    pub fn goto(&mut self, s: Screen) {
        if self.screen != s {
            self.prev_screen = self.screen;
            self.screen = s;
        }
    }

    /// The hand on the table: the live hand, or the just-finished one.
    pub fn current(&self) -> Option<&LiveHand> {
        match &self.hand {
            Some(h) => Some(h),
            None if self.showing_last => self.session.history.last(),
            None => None,
        }
    }

    pub fn hand_finished(&self) -> bool {
        self.hand.as_ref().is_none_or(|h| h.is_finished())
    }

    /// Moves a finished live hand into the session history.
    fn archive_if_finished(&mut self) {
        if self.hand.as_ref().is_some_and(|h| h.is_finished()) {
            let h = self.hand.take().unwrap();
            self.session.finish_hand(h);
            self.showing_last = true;
        }
    }

    /// Deals the next hand (an unfinished one's review is cancelled).
    pub fn start_hand(&mut self) {
        if let Some(h) = self.hand.take() {
            if h.is_finished() {
                self.session.finish_hand(h);
            } else if let Some(r) = h.review() {
                r.cancel();
            }
        }
        self.showing_last = false;
        self.hand = Some(self.session.new_hand());
        self.last_step = Instant::now();
    }

    /// Goes to the table, dealing a hand unless one is in progress.
    pub fn play(&mut self) {
        self.mode = Mode::Play;
        self.goto(Screen::Table);
        if self.hand_finished() {
            self.start_hand();
        }
    }

    /// Hero actions paired with their key.
    pub fn action_keys(&self) -> Vec<(char, Action)> {
        let Some(hand) = &self.hand else { return Vec::new() };
        let acts = hand.hero_actions();
        widgets::action_keys(&acts).into_iter().zip(acts).collect()
    }

    pub fn hero_act(&mut self, a: Action) {
        if let Some(hand) = &mut self.hand {
            if let Err(e) = hand.hero_act(a) {
                self.toast = Some((e.to_string(), Instant::now()));
            }
            self.last_step = Instant::now();
        }
        self.archive_if_finished();
    }

    /// Opens the review of the hand on the table (`None`) or of a history hand.
    pub fn open_review(&mut self, target: Option<usize>) {
        let hand = match target {
            None => self.current(),
            Some(i) => self.session.history.get(i),
        };
        match hand {
            Some(h) if !h.is_finished() => self.flash("Finish the hand first, then open its review."),
            Some(h) if reviewable(h) => {
                let id = h.id;
                self.review.open(target, id);
                self.goto(Screen::Review);
            }
            Some(_) => self.flash("Nothing to review: you made no decisions in this hand."),
            None => self.flash("No hand to review yet."),
        }
    }

    /// The hand shown on the review screen.
    pub fn review_hand(&self) -> Option<&LiveHand> {
        review::hand_of(&self.hand, &self.session, self.review.target, self.review.hand_id)
    }

    /// Opens study mode, resuming the last study unless its settings changed.
    pub fn open_study(&mut self) {
        let settings =
            Arc::new(StudySettings::from_config(&self.session.config, Arc::clone(self.session.charts())));
        let fresh = study::fingerprint(&settings);
        if self.study.as_ref().is_none_or(|s| s.fingerprint != fresh) {
            self.study = Some(StudyState::new(settings));
        }
        self.free_solver_for_study();
        self.mode = Mode::Study;
        self.goto(Screen::Study);
    }

    /// Study solves and hand reviews share the CPU: cancel pending reviews.
    pub fn free_solver_for_study(&mut self) {
        if self.session.stats().reviews_pending > 0 {
            self.session.cancel_pending_reviews();
            self.flash("Unfinished hand reviews were cancelled to free the solver for study mode.");
        }
    }

    pub fn study_settings(&self) -> Arc<StudySettings> {
        Arc::new(StudySettings::from_config(&self.session.config, Arc::clone(self.session.charts())))
    }

    /// Opens the saved-sessions screen (or explains why there is none).
    pub fn open_sessions(&mut self) {
        match &self.sessions_root {
            Some(root) => {
                self.sessions = save::list_sessions(root);
                self.confirm_delete = None;
                self.goto(Screen::Sessions);
            }
            None => self.flash(
                "Saving is off (save_sessions = false in the config), so there are no saved sessions.",
            ),
        }
    }

    /// Replaces the session (after saving the current one).
    fn switch_session(&mut self, s: Session) {
        self.session = s;
        self.hand = None;
        self.showing_last = false;
        self.review = ReviewState::default();
        self.history_selected = None;
        self.history_filter = Default::default();
        self.screen = Screen::Setup;
    }

    pub fn continue_session(&mut self, id: &str) {
        let Some(root) = self.sessions_root.clone() else { return };
        if !self.hand_finished() {
            return self.flash("Finish this hand before switching sessions.");
        }
        if self.session.save_id() == Some(id) {
            self.flash("That's the session you're playing.");
            return;
        }
        let loaded = match SessionStore::open(&root, id).map_err(|e| e.to_string()).and_then(|s| s.load()) {
            Ok(l) => l,
            Err(e) => return self.flash(format!("Couldn't read that session: {e}")),
        };
        let skipped = loaded.skipped;
        self.session.flush(Duration::from_secs(3));
        match Session::resume(loaded, root, &self.session.config) {
            Ok(s) => {
                let n = s.history.len();
                self.switch_session(s);
                let mut msg = format!("Continuing the session: {n} hands so far.");
                if skipped > 0 {
                    msg.push_str(&format!(" {skipped} damaged hand(s) couldn't be read."));
                }
                self.flash(msg);
            }
            Err(e) => self.flash(format!("Couldn't continue that session: {e}")),
        }
    }

    /// Starts a new session with the current settings.
    pub fn new_session(&mut self) {
        if !self.hand_finished() {
            return self.flash("Finish this hand before starting a new session.");
        }
        if self.session.history.is_empty() && self.session.save_id().is_none() {
            self.screen = Screen::Setup;
            return;
        }
        self.session.flush(Duration::from_secs(3));
        match Session::new(self.session.config.clone()) {
            Ok(mut s) => {
                if let Some(root) = &self.sessions_root {
                    s.start_saving(root.clone());
                }
                self.switch_session(s);
                self.flash("New session started.");
            }
            Err(e) => self.flash(e),
        }
    }

    pub fn delete_session(&mut self, id: &str) {
        if self.session.save_id() == Some(id) {
            return self.flash("That's the session you're playing: start a new one first to delete it.");
        }
        if let Some(root) = self.sessions_root.clone() {
            match save::delete_session(&root, id) {
                Ok(()) => self.flash("Session deleted."),
                Err(e) => self.flash(format!("Couldn't delete it: {e}")),
            }
            self.sessions = save::list_sessions(&root);
        }
        self.confirm_delete = None;
    }

    pub fn save_settings(&mut self) {
        let text = self.session.config.to_toml();
        match std::fs::write(&self.config_path, text) {
            Ok(()) => self.flash(format!("Saved settings to {}", self.config_path)),
            Err(e) => self.flash(format!("Couldn't save {}: {e}", self.config_path)),
        }
    }

    /// Advances AI actions at the configured pace and settles finished reviews.
    pub fn tick(&mut self) {
        if self.toast.as_ref().is_some_and(|(_, t)| t.elapsed() > Duration::from_secs(5)) {
            self.toast = None;
        }
        self.session.refresh();
        if let Some(e) = self.session.take_save_error() {
            self.flash(e);
        }
        if self.screen == Screen::Study {
            if let Some(st) = &mut self.study {
                st.tick();
            }
        }
        let delay = Duration::from_millis(self.session.config.ai_delay_ms);
        if let Some(hand) = &mut self.hand {
            // After the hero folds, play the rest of the hand out instantly.
            let delay = if hand.hero_folded() { Duration::ZERO } else { delay };
            if !hand.is_finished() && !hand.hero_to_act() && self.last_step.elapsed() >= delay {
                hand.step();
                self.last_step = Instant::now();
            }
        }
        self.archive_if_finished();
    }

    /// Whether something is moving (a hand, a solve): repaint often.
    fn busy(&self) -> bool {
        self.hand.as_ref().is_some_and(|h| !h.is_finished() && !h.hero_to_act())
            || self.session.stats().reviews_pending > 0
            || self.toast.is_some()
            || self.study.as_ref().is_some_and(|s| s.busy())
    }

    pub fn pressed(&self, key: Key) -> bool {
        self.keys.iter().any(|k| k.key == key && !k.ctrl)
    }

    fn read_input(&mut self, ctx: &egui::Context) {
        self.keys.clear();
        self.typed.clear();
        if ctx.wants_keyboard_input() {
            return;
        }
        ctx.input(|i| {
            for e in &i.events {
                match e {
                    egui::Event::Key { key, pressed: true, repeat, modifiers, .. } => {
                        let navigation = matches!(
                            key,
                            Key::ArrowUp | Key::ArrowDown | Key::ArrowLeft | Key::ArrowRight | Key::Backspace
                        );
                        if !*repeat || navigation {
                            self.keys.push(KeyPress {
                                key: *key,
                                shift: modifiers.shift,
                                ctrl: modifiers.command,
                            });
                        }
                    }
                    egui::Event::Text(t) => self.typed.push_str(t),
                    _ => {}
                }
            }
        });
    }

    /// Draws the whole app (also used by tests).
    pub fn ui(&mut self, ctx: &egui::Context) {
        if !self.styled {
            theme::apply(ctx);
            self.styled = true;
        }
        self.tick();
        self.read_input(ctx);
        if self.typed.contains('?') && self.screen != Screen::Help {
            self.goto(Screen::Help);
            self.keys.clear();
        }
        self.top_bar(ctx);
        match self.screen {
            Screen::Setup => setup::show(self, ctx),
            Screen::Table => table::show(self, ctx),
            Screen::Review => review::show(self, ctx),
            Screen::History => history::show(self, ctx),
            Screen::Score => score::show_score(self, ctx),
            Screen::Sessions => score::show_sessions(self, ctx),
            Screen::Sizes => sizes::show(self, ctx),
            Screen::Study => study::show(self, ctx),
            Screen::Help => show_help(self, ctx),
        }
        self.show_toast(ctx);
        ctx.request_repaint_after(if self.busy() {
            Duration::from_millis(40)
        } else {
            Duration::from_millis(400)
        });
    }

    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top")
            .frame(egui::Frame::new().fill(theme::BG).inner_margin(egui::Margin::symmetric(10, 6)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("♠ Poker Trainer").strong().size(17.0).color(theme::ACCENT));
                    ui.add_space(12.0);
                    let tabs = [
                        (Screen::Setup, "Setup"),
                        (Screen::Table, "Table"),
                        (Screen::Review, "Review"),
                        (Screen::History, "History"),
                        (Screen::Score, "Score"),
                        (Screen::Study, "Study"),
                        (Screen::Sessions, "Sessions"),
                    ];
                    for (s, label) in tabs {
                        let active = self.screen == s || (s == Screen::Setup && self.screen == Screen::Sizes);
                        if ui.selectable_label(active, label).clicked() && !active {
                            self.nav(s);
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("?").on_hover_text("Keys and grades (?)").clicked() {
                            self.goto(Screen::Help);
                        }
                        self.stats_line(ui);
                    });
                });
            });
    }

    /// Navigation from the top bar.
    fn nav(&mut self, s: Screen) {
        match s {
            Screen::Table => {
                if self.current().is_none() {
                    self.play();
                } else {
                    self.goto(Screen::Table);
                }
            }
            Screen::Review => {
                if self.review.hand_id.is_some() && self.review_hand().is_some() {
                    self.goto(Screen::Review);
                } else if self.current().is_some_and(reviewable) {
                    self.open_review(None);
                } else if let Some(i) = self.session.history.iter().rposition(reviewable) {
                    self.open_review(Some(i));
                } else {
                    self.flash("No finished hands to review yet: play one first.");
                }
            }
            Screen::Study => self.open_study(),
            Screen::Sessions => self.open_sessions(),
            Screen::Setup if !self.hand_finished() => {
                self.flash("Finish this hand before changing settings.");
            }
            s => self.goto(s),
        }
    }

    fn stats_line(&self, ui: &mut egui::Ui) {
        let st = self.session.stats();
        // Right-to-left layout: add items in reverse.
        if st.reviews_pending > 0 {
            ui.label(RichText::new(format!("{} review(s) solving", st.reviews_pending)).color(theme::WARN));
            ui.spinner();
        }
        let net = widgets::signed_bb(st.net_chips);
        let hands = format!("Hands {} · net", st.hands);
        // Percentages of a handful of decisions say little: show them once
        // there are a few, the frequency score once it means something.
        let solver_grades = if st.decisions >= crate::score::MIN_TOPBAR_DECISIONS {
            let short = format!("Graded {} · {:.0}% good", st.decisions, 100.0 * st.accuracy());
            vec![
                format!("{short} · avg loss {:.1}% pot", st.avg_loss_pct()),
                short,
                format!("Graded {}", st.decisions),
            ]
        } else if st.decisions > 0 {
            vec![format!("Graded {}", st.decisions)]
        } else {
            Vec::new()
        };
        // Preflop grades have no EV: they're counted apart.
        let preflop_grades = (st.preflop_decisions >= crate::score::MIN_TOPBAR_DECISIONS)
            .then(|| format!("Preflop {:.0}% good", 100.0 * st.preflop_accuracy()));
        let score = self
            .session
            .report()
            .filter(|r| r.decisions >= crate::score::MIN_SCORE_DECISIONS)
            .map(|r| format!("Freq score {:.0}", r.calibration.score()));
        // A narrow window has no room for all of it next to the tabs: what
        // doesn't fit stays in the Score tab.
        let gap = ui.spacing().item_spacing.x;
        let mut free = ui.available_width() - gap;
        let mut fits = |options: Vec<String>| -> Option<String> {
            options.into_iter().find(|t| {
                let font = egui::TextStyle::Body.resolve(ui.style());
                let w = ui.painter().layout_no_wrap(t.clone(), font, theme::TEXT).size().x + gap;
                let ok = w <= free;
                if ok {
                    free -= w;
                }
                ok
            })
        };
        fits(vec![net.clone()]);
        fits(vec![hands.clone()]);
        let solver_grades = fits(solver_grades);
        let dot = if solver_grades.is_some() { " ·" } else { "" };
        let preflop_grades = fits(Vec::from_iter(preflop_grades.map(|t| t + dot)));
        let score = fits(Vec::from_iter(score));
        if let Some(text) = score {
            ui.label(text)
                .on_hover_text("How closely your action frequencies match the solver's (Score tab).");
        }
        if let Some(text) = solver_grades {
            ui.label(widgets::weak(text)).on_hover_text(if st.decisions >= crate::score::MIN_TOPBAR_DECISIONS {
                "Your decisions graded by the solver. Good = graded Best or Good. Loss = EV given up versus the best action, in % of the pot."
            } else {
                "Accuracy shows after a few more graded decisions."
            });
        }
        // (Left of the solver's: this layout runs right to left.)
        if let Some(text) = preflop_grades {
            ui.label(widgets::weak(text)).on_hover_text(format!(
                "{} of your preflop decisions graded against the charts: good = Best or Good (the chart plays your action at least 15% of the time, or it's its main one).",
                st.preflop_decisions
            ));
        }
        ui.label(RichText::new(net).color(theme::net_color(st.net_chips)).strong());
        ui.label(widgets::weak(hands));
    }

    fn show_toast(&mut self, ctx: &egui::Context) {
        let Some((msg, _)) = self.toast.clone() else { return };
        egui::Area::new(egui::Id::new("toast"))
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -28.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(52, 46, 24))
                    .stroke(egui::Stroke::new(1.0_f32, theme::WARN))
                    .corner_radius(8.0)
                    .inner_margin(egui::Margin::symmetric(14, 8))
                    .show(ui, |ui| {
                        ui.set_max_width(640.0);
                        if ui
                            .add(
                                egui::Label::new(RichText::new(msg).color(theme::TEXT))
                                    .sense(egui::Sense::click()),
                            )
                            .clicked()
                        {
                            self.toast = None;
                        }
                    });
            });
    }

    /// Saves every finished hand (cutting running reviews short).
    pub fn on_exit(&mut self) {
        if self.session.is_saving() {
            self.session.flush(Duration::from_secs(3));
            if let Some(e) = self.session.take_save_error() {
                eprintln!("{e}");
            } else if let Some(id) = self.session.save_id() {
                eprintln!("Session saved ({id}): run poker-trainer again to continue it.");
            }
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.ui(ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        App::on_exit(self);
    }
}

fn show_help(app: &mut App, ctx: &egui::Context) {
    egui::CentralPanel::default().show(ctx, |ui| {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Keys and grades");
            ui.add_space(6.0);
            let block = |ui: &mut egui::Ui, title: &str, lines: &[&str]| {
                widgets::section(ui, title, |ui| {
                    for l in lines {
                        ui.label(*l);
                    }
                });
                ui.add_space(6.0);
            };
            block(
                ui,
                "At the table",
                &[
                    "F fold · C or X check/call · 1-9 bet/raise sizes from the menu · A largest raise (or click the buttons)",
                    "N or Enter next hand · R review (after the hand) · H history · G frequency score · S or Esc settings",
                    "RNG nn: a random number 0-99 for mixing (low numbers: the most aggressive option).",
                ],
            );
            block(
                ui,
                "Review",
                &[
                    "⬆/⬇ previous/next decision on the line (yours and your opponents') · M next mistake · V switch GTO / villain's-actual-range solves",
                    "Click a hand in the grid to see each of its combos: their mix and the EV of every action.",
                    "The grid, the whole-range bar and the combo table all come from the same solver numbers: a cell's colored height is the share of its combos still in the range, so the picture adds up to the range totals.",
                    "Preflop decisions come first on the line: the grid shows the chart's mix for the range that gets there. They're there as soon as the hand is over, also when it ended preflop.",
                    "Export copies or saves the hand history with the setup and the solver's view of every decision, to share with a coach or an AI.",
                    "Explore in Study opens the street's solve in study mode at that decision, to click through lines the hand didn't take.",
                ],
            );
            block(
                ui,
                "Postflop grades (EV lost vs. the best action, as % of the pot)",
                &[
                    "✔ Best ≤1% · ✔ Good ≤3% · ?! Inaccuracy ≤6% · ? Mistake ≤12% · ?? Blunder >12%",
                    "The frequency score (G) checks how often you take each option against the solver's mixes.",
                    "EV is measured from the decision onwards: folding is worth 0.",
                ],
            );
            block(
                ui,
                "Preflop grades (how often the chart plays your action with your hand)",
                &[
                    "✔ Best: its main action, or at least 50% · ✔ Good ≥15% · ?! Inaccuracy ≥5% · ? Mistake ≥1% · ?? Blunder <1%",
                    "Charts have no EVs, so these say nothing about cost and are counted apart from the solver's grades. Spots no chart covers aren't graded.",
                ],
            );
            block(
                ui,
                "Solver study",
                &[
                    "F / C / 1-9 take an action · arrow keys move the grid cursor (or click a hand) · Tab cycles strategy / ranges",
                    "Backspace goes back · Home back to the start · N new random board · E type a spot · P preflop · Esc setup",
                    "At the end of a street, pick the next card (or type it, e.g. 9h) or deal a random one.",
                ],
            );
            block(
                ui,
                "Sessions",
                &["Hands are saved as you play. The Sessions tab continues a session, starts a new one or deletes one."],
            );
            if ui.button("Back").clicked() {
                app.screen = app.prev_screen;
            }
        });
    });
    if app.pressed(Key::Escape) || app.pressed(Key::Enter) {
        app.screen = app.prev_screen;
    }
}
