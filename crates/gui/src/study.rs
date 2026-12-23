//! Solver study mode: preflop charts, then the solver's strategy in any
//! postflop spot (from a preflop line, a typed spot, or a reviewed hand).

use crate::app::{App, Screen};
use crate::strategy::{self, GridView, NodeData};
use crate::{theme, widgets};
use egui::{vec2, Color32, Key, RichText};
use holdem::card::parse_cards;
use holdem::combo::HandClass;
use holdem::{Action, Card, CardSet, Range, Street};
use rand::seq::SliceRandom;
use std::sync::Arc;
use trainer::fmt::BB;
use trainer::nodes::NodeHands;
use trainer::study::{LineItem, NodeView, PreflopNav, PreflopOutcome, Spot, Study, StudyPos, StudySettings};

pub enum Phase {
    Preflop(Box<PreflopNav>),
    Postflop(Box<Postflop>),
}

pub struct Postflop {
    pub study: Study,
    /// Position as of the last tick.
    pub pos: StudyPos,
    /// The preflop line that led here (`None` for typed spots).
    pub preflop: Option<PreflopNav>,
}

/// Typed-spot form.
#[derive(Clone, Debug)]
pub struct SpotEditor {
    pub names: Vec<String>,
    pub ranges: Vec<String>,
    pub pot: String,
    pub stack: String,
    pub board: String,
    /// Range shown in the preview grid.
    pub preview: usize,
    pub error: Option<String>,
}

/// Example ranges for a fresh editor: a button open called by the big blind.
const EXAMPLE_IP: &str = "22+,A2s+,K2s+,Q5s+,J7s+,T7s+,96s+,85s+,75s+,64s+,54s,A2o+,K8o+,Q9o+,J9o+,T9o";
const EXAMPLE_OOP: &str =
    "22-99,A2s-AJs,K2s-KJs,Q6s+,J7s+,T7s+,96s+,85s+,74s+,63s+,53s+,43s,A8o-AJo,K9o+,QTo+,JTo,T9o";

impl SpotEditor {
    pub fn example() -> SpotEditor {
        SpotEditor {
            names: Spot::default_names(2),
            ranges: vec![EXAMPLE_OOP.into(), EXAMPLE_IP.into()],
            pot: "5.5".into(),
            stack: "97.5".into(),
            board: String::new(),
            preview: 0,
            error: None,
        }
    }

    pub fn from_spot(spot: &Spot) -> SpotEditor {
        let num = |c: holdem::Chips| {
            let s = format!("{:.2}", c as f64 / BB as f64);
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        };
        SpotEditor {
            names: spot.names.clone(),
            ranges: spot.ranges.iter().map(|r| range_text(r)).collect(),
            pot: num(spot.pot),
            stack: num(spot.stacks.iter().copied().min().unwrap_or(0)),
            board: spot.board.iter().map(|c| c.to_string()).collect(),
            preview: 0,
            error: None,
        }
    }

    fn toggle_players(&mut self) {
        if self.names.len() == 2 {
            self.names = Spot::default_names(3);
            let first = self.ranges[0].clone();
            self.ranges.insert(1, first);
        } else {
            self.names = Spot::default_names(2);
            self.ranges.remove(1);
        }
        self.preview = 0;
    }

    /// Builds the spot (a random flop when the board is empty).
    fn spot(&self) -> Result<Spot, String> {
        let pot: f64 =
            self.pot.trim().parse().map_err(|_| "pot: enter a number of big blinds".to_string())?;
        let stack: f64 =
            self.stack.trim().parse().map_err(|_| "stacks: enter a number of big blinds".to_string())?;
        let board = if self.board.trim().is_empty() {
            random_cards(CardSet::EMPTY, 3).iter().map(|c| c.to_string()).collect()
        } else {
            self.board.clone()
        };
        Spot::from_text(self.names.clone(), &self.ranges, pot, stack, &board)
    }
}

/// A range in notation, per class (`AKo:0.5`), for editing.
pub fn range_text(weights: &[f32]) -> String {
    Range::from_weights(weights.to_vec()).to_class_string().replace(", ", ",")
}

pub(crate) fn random_cards(dead: CardSet, n: usize) -> Vec<Card> {
    let mut deck: Vec<Card> = Card::all().filter(|c| !dead.contains(*c)).collect();
    deck.shuffle(&mut rand::rng());
    deck.truncate(n);
    deck
}

pub fn fingerprint(s: &StudySettings) -> String {
    format!(
        "{}|{}|{}|{}|{:?}|{:?}|{:?}",
        s.players,
        s.stack_bb,
        s.rake_rate,
        s.rake_cap,
        s.solver,
        s.menu,
        Arc::as_ptr(&s.charts)
    )
}

pub struct StudyState {
    pub settings: Arc<StudySettings>,
    /// Settings the state was built with (a change starts over).
    pub fingerprint: String,
    pub phase: Phase,
    pub view: GridView,
    /// Selected hand class (grid index).
    pub cursor: usize,
    pub combo: Option<usize>,
    /// Card entry text (flop / next card).
    pub card_text: String,
    /// Cards picked so far for the flop.
    pub picked: Vec<Card>,
    pub editor: Option<SpotEditor>,
    /// Inline message (bad card, unsupported line…).
    pub message: Option<String>,
    /// Ranges (and board) from the last solved view, shown while the next solve runs.
    pub last_ranges: Option<(Vec<Vec<f32>>, Vec<Card>)>,
    /// Per-combo table of the shown decision (keyed by the view).
    hands: Option<(Arc<NodeView>, Arc<NodeHands>)>,
}

impl StudyState {
    pub fn new(settings: Arc<StudySettings>) -> StudyState {
        StudyState {
            fingerprint: fingerprint(&settings),
            phase: Phase::Preflop(Box::new(PreflopNav::new(Arc::clone(&settings)))),
            settings,
            view: GridView::Strategy,
            cursor: 0,
            combo: None,
            card_text: String::new(),
            picked: Vec::new(),
            editor: None,
            message: None,
            last_ranges: None,
            hands: None,
        }
    }

    /// Study of a spot, following `actions` from its root. A line that
    /// can't be followed stops early with a warning.
    pub fn from_spot(
        settings: Arc<StudySettings>,
        spot: Spot,
        actions: &[Action],
    ) -> Result<(StudyState, Option<String>), String> {
        let mut st = StudyState::new(settings);
        let mut study = Study::new(Arc::clone(&st.settings), spot)?;
        let mut warning = None;
        for (i, &a) in actions.iter().enumerate() {
            if let Err(e) = study.act(a) {
                warning =
                    Some(format!("Study mode couldn't follow the hand's line past action {} ({e}).", i + 1));
                break;
            }
        }
        st.last_ranges = Some((study.spot().ranges.clone(), study.spot().board.clone()));
        let pos = study.poll();
        st.phase = Phase::Postflop(Box::new(Postflop { study, pos, preflop: None }));
        Ok((st, warning))
    }

    /// The charts after `actions` from the start of the hand, with `class`
    /// selected. A line that can't be followed stops early with a warning.
    pub fn from_preflop(
        settings: Arc<StudySettings>,
        class: usize,
        actions: &[Action],
    ) -> (StudyState, Option<String>) {
        let mut st = StudyState::new(settings);
        st.cursor = class;
        for (i, a) in actions.iter().enumerate() {
            match st.actions().iter().position(|x| x == a) {
                Some(k) => st.take(k),
                None => {
                    let w =
                        format!("Study mode couldn't follow the hand's preflop line past action {}.", i + 1);
                    return (st, Some(w));
                }
            }
        }
        (st, None)
    }

    /// Whether a solve is running.
    pub fn busy(&self) -> bool {
        matches!(&self.phase, Phase::Postflop(p) if matches!(p.pos, StudyPos::Solving(_) | StudyPos::Loading))
    }

    pub fn tick(&mut self) {
        if let Phase::Postflop(p) = &mut self.phase {
            p.pos = p.study.poll();
            if let Some(v) = view_of(&p.pos) {
                self.last_ranges = Some((v.ranges.clone(), p.study.board()));
            }
        }
    }

    /// Cards the position needs: 3 for the flop, 1 for turn/river, 0 otherwise.
    pub fn cards_needed(&self) -> usize {
        if self.editor.is_some() {
            return 0;
        }
        match &self.phase {
            Phase::Preflop(nav) => match nav.outcome() {
                PreflopOutcome::Flop(seats) if (2..=3).contains(&seats.len()) => 3,
                _ => 0,
            },
            Phase::Postflop(p) => match &p.pos {
                StudyPos::NeedCard { .. } => 1,
                _ => 0,
            },
        }
    }

    /// Players whose ranges the grid can show: (index, name).
    pub fn range_players(&self) -> Vec<(usize, String)> {
        match &self.phase {
            Phase::Preflop(nav) => {
                let st = nav.state();
                st.players_in_hand().into_iter().map(|s| (s, st.position_name(s).to_string())).collect()
            }
            Phase::Postflop(p) => {
                let spot = p.study.spot();
                let folded = view_of(&p.pos)
                    .map(|v| v.folded.clone())
                    .unwrap_or_else(|| vec![false; spot.names.len()]);
                spot.names
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !folded[*i])
                    .map(|(i, n)| (i, n.clone()))
                    .collect()
            }
        }
    }

    fn cycle_view(&mut self, dir: i32) {
        let mut views = vec![GridView::Strategy];
        if matches!(self.phase, Phase::Postflop(_)) {
            views.push(GridView::Ev);
        }
        views.extend(self.range_players().iter().map(|&(i, _)| GridView::Range(i)));
        let cur = views.iter().position(|&v| v == self.view).unwrap_or(0) as i32;
        self.view = views[(cur + dir).rem_euclid(views.len() as i32) as usize];
    }

    /// Actions of the current decision.
    pub fn actions(&self) -> Vec<Action> {
        match &self.phase {
            Phase::Preflop(nav) => nav.node().map(|n| n.actions).unwrap_or_default(),
            Phase::Postflop(p) => match &p.pos {
                StudyPos::Decision(v) => v.actions.clone(),
                _ => Vec::new(),
            },
        }
    }

    pub fn take(&mut self, i: usize) {
        self.message = None;
        self.combo = None;
        match &mut self.phase {
            Phase::Preflop(nav) => {
                if let Err(e) = nav.act(i) {
                    self.message = Some(e);
                }
                self.check_preflop();
            }
            Phase::Postflop(p) => {
                let StudyPos::Decision(v) = &p.pos else { return };
                let Some(&a) = v.actions.get(i) else { return };
                if let Err(e) = p.study.act(a) {
                    self.message = Some(e);
                }
                p.pos = p.study.poll();
            }
        }
        if let GridView::Range(_) = self.view {
            if !self.range_players().iter().any(|&(i, _)| GridView::Range(i) == self.view) {
                self.view = GridView::Strategy;
            }
        }
    }

    fn check_preflop(&mut self) {
        let Phase::Preflop(nav) = &self.phase else { return };
        self.message = match nav.outcome() {
            PreflopOutcome::Won(s) => Some(format!(
                "{} wins the blinds. Go back to try another line.",
                nav.state().position_name(s)
            )),
            PreflopOutcome::AllIn => {
                Some("All-in preflop: nothing left to decide. Go back to try another line.".into())
            }
            PreflopOutcome::Flop(seats) if seats.len() > 3 => Some(format!(
                "{} players see the flop: study mode solves 2 or 3. Go back to try another line.",
                seats.len()
            )),
            _ => None,
        };
    }

    pub fn back(&mut self) {
        self.message = None;
        self.picked.clear();
        self.combo = None;
        let to_preflop = match &mut self.phase {
            Phase::Preflop(nav) => {
                nav.back();
                self.check_preflop();
                false
            }
            Phase::Postflop(p) => {
                if p.study.back() {
                    p.pos = p.study.poll();
                    false
                } else {
                    p.preflop.is_some()
                }
            }
        };
        if to_preflop {
            let old = std::mem::replace(
                &mut self.phase,
                Phase::Preflop(Box::new(PreflopNav::new(Arc::clone(&self.settings)))),
            );
            if let Phase::Postflop(p) = old {
                self.phase = Phase::Preflop(Box::new(p.preflop.expect("checked")));
            }
            self.view = GridView::Strategy;
        }
    }

    pub fn home(&mut self) {
        self.message = None;
        self.picked.clear();
        match &mut self.phase {
            Phase::Preflop(nav) => nav.reset(),
            Phase::Postflop(p) => {
                p.study.home();
                p.pos = p.study.poll();
            }
        }
    }

    pub fn to_preflop(&mut self) {
        let has_pre = matches!(&self.phase, Phase::Postflop(p) if p.preflop.is_some());
        if has_pre {
            while matches!(&self.phase, Phase::Postflop(_)) {
                self.back();
            }
        } else if let Phase::Postflop(_) = self.phase {
            self.phase = Phase::Preflop(Box::new(PreflopNav::new(Arc::clone(&self.settings))));
            self.view = GridView::Strategy;
        }
    }

    /// Starts browsing a spot.
    fn open(&mut self, spot: Spot, preflop: Option<PreflopNav>) {
        match Study::new(Arc::clone(&self.settings), spot) {
            Ok(mut study) => {
                self.last_ranges = Some((study.spot().ranges.clone(), study.spot().board.clone()));
                let pos = study.poll();
                self.phase = Phase::Postflop(Box::new(Postflop { study, pos, preflop }));
                self.view = GridView::Strategy;
                self.message = None;
                self.picked.clear();
                self.card_text.clear();
            }
            Err(e) => self.message = Some(e),
        }
    }

    fn board_now(&self) -> Vec<Card> {
        match &self.phase {
            Phase::Preflop(_) => Vec::new(),
            Phase::Postflop(p) => p.study.board(),
        }
    }

    /// Deals `cards` (the flop, or the next card).
    pub fn deal(&mut self, cards: Vec<Card>) {
        let need = self.cards_needed();
        if need == 0 {
            return;
        }
        if cards.len() != need || CardSet::from_cards(&cards).len() != need {
            self.message = Some(format!("Pick {need} different card{}.", if need == 1 { "" } else { "s" }));
            return;
        }
        let board = self.board_now();
        if let Some(c) = cards.iter().find(|c| board.contains(c)) {
            self.message = Some(format!("{c} is already on the board."));
            return;
        }
        self.message = None;
        self.picked.clear();
        self.card_text.clear();
        match &mut self.phase {
            Phase::Preflop(nav) => {
                let Some(mut spot) = nav.spot() else { return };
                spot.board = cards;
                let pre = (**nav).clone();
                self.open(spot, Some(pre));
            }
            Phase::Postflop(p) => {
                if let Err(e) = p.study.deal(cards[0]) {
                    self.message = Some(e);
                }
                p.pos = p.study.poll();
            }
        }
    }

    pub fn deal_text(&mut self) {
        let text = self.card_text.trim().to_string();
        if text.is_empty() {
            return self.deal_random();
        }
        match parse_cards(&text) {
            Ok(c) => self.deal(c),
            Err(e) => self.message = Some(e.to_string()),
        }
    }

    pub fn deal_random(&mut self) {
        let need = self.cards_needed();
        let cards = random_cards(CardSet::from_cards(&self.board_now()), need);
        self.deal(cards);
    }

    /// Picks a card from the card picker (deals once enough are picked).
    pub fn pick(&mut self, c: Card) {
        if let Some(i) = self.picked.iter().position(|&x| x == c) {
            self.picked.remove(i);
            return;
        }
        self.picked.push(c);
        if self.picked.len() >= self.cards_needed() {
            let cards = std::mem::take(&mut self.picked);
            self.deal(cards);
        }
    }

    /// A new random board for the current spot (same ranges and line).
    pub fn new_board(&mut self) {
        let Phase::Postflop(p) = &mut self.phase else {
            self.message = Some("Reach the flop first (or type a spot).".into());
            return;
        };
        let mut spot = p.study.spot().clone();
        spot.board = random_cards(CardSet::EMPTY, spot.board.len());
        let pre = p.preflop.clone();
        self.open(spot, pre);
    }

    pub fn open_editor(&mut self) {
        let ed = match &self.phase {
            Phase::Postflop(p) => SpotEditor::from_spot(p.study.spot()),
            Phase::Preflop(nav) => match nav.spot() {
                Some(spot) => SpotEditor::from_spot(&spot),
                None => SpotEditor::example(),
            },
        };
        self.editor = Some(ed);
    }

    fn solve_editor(&mut self) {
        let Some(ed) = &mut self.editor else { return };
        match ed.spot() {
            Ok(spot) => {
                self.editor = None;
                self.open(spot, None);
            }
            Err(e) => ed.error = Some(e),
        }
    }

    /// The per-combo table of a solved decision view (cached).
    fn hands_of(&mut self, v: &Arc<NodeView>) -> Option<Arc<NodeHands>> {
        // Keyed by the view itself (held, so its address can't be reused by
        // a later view while cached).
        if let Some((k, h)) = &self.hands {
            if Arc::ptr_eq(k, v) {
                return Some(Arc::clone(h));
            }
        }
        let info = v.info.as_ref()?;
        let h = Arc::new(NodeHands::from_info(info, &[]));
        self.hands = Some((Arc::clone(v), Arc::clone(&h)));
        Some(h)
    }
}

fn view_of(pos: &StudyPos) -> Option<&Arc<NodeView>> {
    match pos {
        StudyPos::Decision(v) => Some(v),
        StudyPos::NeedCard { view: Some(v), .. } | StudyPos::Over { view: Some(v), .. } => Some(v),
        _ => None,
    }
}

fn table_name(n: usize) -> String {
    match n {
        2 => "Heads-up".into(),
        n => format!("{n}-max"),
    }
}

pub fn show(app: &mut App, ctx: &egui::Context) {
    if app.study.is_none() {
        app.open_study();
    }
    let keys = app.keys.clone();
    let mut leave = false;
    let Some(st) = app.study.as_mut() else { return };
    st.tick();
    let charts = matches!(st.phase, Phase::Preflop(_));
    // Keys.
    let editing = st.editor.is_some();
    for k in &keys {
        if editing {
            if k.key == Key::Escape {
                st.editor = None;
            }
            continue;
        }
        match k.key {
            Key::ArrowUp => st.cursor = st.cursor.checked_sub(13).unwrap_or(st.cursor),
            Key::ArrowDown if st.cursor + 13 < 169 => st.cursor += 13,
            Key::ArrowLeft if !st.cursor.is_multiple_of(13) => st.cursor -= 1,
            Key::ArrowRight if st.cursor % 13 < 12 => st.cursor += 1,
            Key::Tab => st.cycle_view(if k.shift { -1 } else { 1 }),
            Key::Escape => leave = true,
            Key::Backspace | Key::B => st.back(),
            Key::Home => st.home(),
            Key::E => st.open_editor(),
            Key::N => st.new_board(),
            Key::P => st.to_preflop(),
            _ => {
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
                    let keys = widgets::action_keys(&st.actions());
                    let idx = if ch == 'A' {
                        keys.iter().rposition(|k| k.is_ascii_digit())
                    } else {
                        keys.iter().position(|&k| k == ch)
                    };
                    if let Some(i) = idx {
                        st.take(i);
                    }
                }
            }
        }
    }
    head(st, ctx);
    if st.editor.is_some() {
        editor(st, ctx);
    } else {
        match &st.phase {
            Phase::Preflop(_) => preflop(st, ctx),
            Phase::Postflop(_) => postflop(st, ctx),
        }
    }
    // Opened from a preflop decision of a hand, its reviews may still run
    // (the charts need no solver): from the first flop on, study goes first.
    if charts && matches!(st.phase, Phase::Postflop(_)) {
        app.free_solver_for_study();
    }
    if leave {
        app.screen = Screen::Setup;
    }
}

fn head(st: &mut StudyState, ctx: &egui::Context) {
    egui::TopBottomPanel::top("study-head")
        .frame(egui::Frame::new().fill(theme::PANEL).inner_margin(egui::Margin::symmetric(12, 8)))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button("◀ Back").on_hover_text("Backspace").clicked() {
                    st.back();
                }
                if ui.button("⟲ Start").on_hover_text("Back to the start of this browser (Home)").clicked()
                {
                    st.home();
                }
                if ui.button("Preflop").on_hover_text("P").clicked() {
                    st.to_preflop();
                }
                let post = matches!(st.phase, Phase::Postflop(_));
                if ui
                    .add_enabled(post, egui::Button::new("New board"))
                    .on_hover_text("N: same ranges, a random board")
                    .clicked()
                {
                    st.new_board();
                }
                if ui.button("Type a spot…").on_hover_text("E: your own ranges, pot and board").clicked() {
                    st.open_editor();
                }
                ui.separator();
                match &st.phase {
                    Phase::Preflop(nav) => {
                        let s = nav.state();
                        ui.label(format!(
                            "{} · {}bb stacks · pot {}",
                            table_name(st.settings.players),
                            st.settings.stack_bb,
                            widgets::bb(s.pot())
                        ));
                    }
                    Phase::Postflop(p) => {
                        let spot = p.study.spot();
                        ui.label("Board");
                        widgets::cards_label(ui, &p.study.board(), 16.0);
                        let (pot, stacks) = match view_of(&p.pos) {
                            Some(v) => (v.pot, v.stacks.clone()),
                            None => (spot.pot, spot.stacks.clone()),
                        };
                        ui.label(format!("· pot {}", widgets::bb(pot)));
                        for (i, n) in spot.names.iter().enumerate() {
                            ui.label(
                                RichText::new(format!("{n} {}", widgets::bb(stacks[i])))
                                    .color(theme::player_color(i)),
                            );
                        }
                    }
                }
            });
            // The line so far.
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Line:").color(theme::ACCENT));
                match &st.phase {
                    Phase::Preflop(nav) => {
                        let line = nav.line_text();
                        ui.label(if line.is_empty() { "(start)".to_string() } else { line });
                    }
                    Phase::Postflop(p) => {
                        let spot = p.study.spot();
                        if !spot.preflop.is_empty() {
                            ui.label(widgets::weak(format!("Preflop: {} ·", spot.preflop)));
                        }
                        for item in p.study.line() {
                            match item {
                                LineItem::Street(s, cards) => {
                                    ui.label(RichText::new(s.to_string()).color(theme::GOLD));
                                    widgets::cards_label(ui, &cards, 14.0);
                                }
                                LineItem::Action { player, label } => {
                                    ui.label(
                                        RichText::new(&spot.names[player]).color(theme::player_color(player)),
                                    );
                                    ui.label(label);
                                    ui.label(widgets::weak("·"));
                                }
                            }
                        }
                    }
                }
            });
            if let Some(m) = &st.message {
                ui.label(RichText::new(m).color(theme::WARN));
            }
        });
}

/// Action rows: click to take one; frequency over the range and for the selected hand.
fn action_rows(
    ui: &mut egui::Ui,
    actions: &[Action],
    labels: &[String],
    range: &[f64],
    class: Option<&[f32]>,
    class_ev: Option<&[f32]>,
) -> Option<usize> {
    let keys = widgets::action_keys(actions);
    let mut taken = None;
    egui::Grid::new("study-actions").num_columns(4).spacing([10.0, 5.0]).show(ui, |ui| {
        ui.label("");
        ui.label(widgets::small_weak("Range"));
        ui.label(widgets::small_weak("Selected hand"));
        ui.label("");
        ui.end_row();
        for (i, l) in labels.iter().enumerate() {
            let color = theme::action_color(actions, i);
            if widgets::action_button(ui, l, keys[i], color, 170.0).clicked() {
                taken = Some(i);
            }
            ui.label(RichText::new(format!("{:.1}%", 100.0 * range[i])).monospace());
            match class {
                Some(c) => {
                    ui.horizontal(|ui| {
                        widgets::frac_bar(ui, c[i], color, vec2(60.0, 10.0));
                        ui.label(RichText::new(format!("{:.0}%", 100.0 * c[i])).monospace());
                    });
                }
                None => {
                    ui.label("");
                }
            }
            match class_ev {
                Some(e) => ui.label(RichText::new(format!("EV {}", widgets::ev_text(e[i]))).monospace()),
                None => ui.label(""),
            };
            ui.end_row();
        }
    });
    taken
}

fn preflop(st: &mut StudyState, ctx: &egui::Context) {
    let Phase::Preflop(nav) = &st.phase else { return };
    let node = nav.node();
    let players = st.range_players();
    let need = st.cards_needed();
    let mut take = None;
    let mut pick = PickOut::default();
    egui::SidePanel::right("study-panel").default_width(430.0).min_width(330.0).show(ctx, |ui| {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.add_space(6.0);
            let class = HandClass::from_grid_index(st.cursor);
            match &node {
                Some(node) => {
                    let s = nav.state();
                    ui.label(RichText::new(format!("{} to act · pot {} · to call {}", node.position, widgets::bb(s.pot()), widgets::bb(s.to_call(node.seat)))).size(16.0).strong());
                    let cell = node.grid[st.cursor].as_ref();
                    take = action_rows(ui, &node.actions, &node.labels, &node.range_strategy, cell.map(|c| c.strategy.as_slice()), None);
                    ui.add_space(6.0);
                    match cell {
                        Some(c) => ui.label(format!("{class}: {:.0}% of its combos are in {}'s range here.", 100.0 * c.weight, node.position)),
                        None => ui.label(widgets::weak(format!("{class} isn't in {}'s range here.", node.position))),
                    };
                }
                None => {
                    ui.label(RichText::new("Preflop is over.").size(16.0).strong());
                }
            }
            if need == 3 {
                ui.add_space(8.0);
                pick = card_picker(ui, &st.picked, &mut st.card_text, 3, &[]);
            }
            ui.add_space(8.0);
            ui.label(widgets::small_weak(
                "Preflop strategies come from the charts (heads-up and 6-max: solver output; 9-max: a preflop model; other spots: position-aware rules).",
            ));
        });
    });
    egui::CentralPanel::default().show(ctx, |ui| {
        view_tabs(ui, &mut st.view, &players, false);
        let (mut cells, mut title) = match (st.view, &node) {
            (GridView::Strategy, Some(node)) => (
                strategy::chart_cells(node),
                format!(
                    "{} to act · chart mix per hand (colored height = share still in range)",
                    node.position
                ),
            ),
            (view, _) => {
                let (seat, name) = match view {
                    GridView::Range(s) => {
                        players.iter().find(|p| p.0 == s).cloned().unwrap_or((s, String::new()))
                    }
                    _ => players.first().cloned().unwrap_or((0, String::new())),
                };
                let k = players.iter().position(|p| p.0 == seat).unwrap_or(0);
                let r = nav.range_of(seat);
                (
                    strategy::range_cells(r.weights(), &[], theme::player_color(k)),
                    format!(
                        "{name}'s range ({:.0} combos, {:.1}% of hands)",
                        r.num_combos(),
                        100.0 * r.num_combos() / 1326.0
                    ),
                )
            }
        };
        title.push_str(&widgets::thin_note(widgets::scale_thin(&mut cells)));
        ui.label(widgets::small_weak(title));
        let avail = ui.available_height() - 60.0;
        let out = widgets::hand_grid(ui, &cells, Some(st.cursor), &[], avail.clamp(260.0, 660.0));
        if let Some(g) = out.clicked {
            st.cursor = g;
        }
        if let Some(node) = &node {
            if st.view == GridView::Strategy {
                let entries: Vec<(Color32, String)> = node
                    .labels
                    .iter()
                    .enumerate()
                    .map(|(i, l)| {
                        (
                            theme::action_color(&node.actions, i),
                            format!("{l} {:.1}%", 100.0 * node.range_strategy[i]),
                        )
                    })
                    .collect();
                widgets::legend(ui, &entries);
            }
        }
    });
    if let Some(i) = take {
        st.take(i);
    }
    apply_picks(st, pick);
}

/// Card-picker results this frame.
#[derive(Default)]
pub struct PickOut {
    pub picked: Option<Card>,
    pub deal_text: bool,
    pub random: bool,
}

fn apply_picks(st: &mut StudyState, p: PickOut) {
    if let Some(c) = p.picked {
        st.pick(c);
    } else if p.deal_text {
        st.deal_text();
    } else if p.random {
        st.deal_random();
    }
}

/// A 4x13 card picker with a text field and a random button.
fn card_picker(ui: &mut egui::Ui, picked: &[Card], text: &mut String, need: usize, dead: &[Card]) -> PickOut {
    let mut out = PickOut::default();
    let what = if need == 3 { "the flop".to_string() } else { "the next card".to_string() };
    widgets::section(ui, &format!("Deal {what}"), |ui| {
        ui.horizontal(|ui| {
            let r = ui.add(
                egui::TextEdit::singleline(text)
                    .hint_text(if need == 3 { "e.g. Ks7d2c" } else { "e.g. 9h" })
                    .desired_width(120.0),
            );
            if r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                out.deal_text = true;
            }
            if ui.button("Deal").clicked() {
                out.deal_text = true;
            }
            if ui.button("Random").clicked() {
                out.random = true;
            }
        });
        if need > 1 {
            ui.label(widgets::small_weak(format!("Or click {need} cards ({} picked).", picked.len())));
        } else {
            ui.label(widgets::small_weak("Or click a card."));
        }
        for suit in [3u8, 2, 1, 0] {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                for rank in (0..13u8).rev() {
                    let c = Card::new(rank, suit);
                    let is_dead = dead.contains(&c);
                    let sel = picked.contains(&c);
                    let txt = RichText::new(format!("{}{}", c.rank_char(), theme::suit_symbol(suit)))
                        .color(if is_dead { theme::WEAK } else { theme::suit_text_color(suit) })
                        .strong();
                    let b = egui::Button::new(txt).min_size(vec2(30.0, 26.0)).selected(sel);
                    if ui.add_enabled(!is_dead, b).clicked() {
                        out.picked = Some(c);
                    }
                }
            });
        }
    });
    out
}

fn view_tabs(ui: &mut egui::Ui, view: &mut GridView, players: &[(usize, String)], ev: bool) {
    ui.horizontal(|ui| {
        ui.selectable_value(view, GridView::Strategy, "Strategy");
        if ev {
            ui.selectable_value(view, GridView::Ev, "EV");
        }
        for (k, (i, name)) in players.iter().enumerate() {
            ui.selectable_value(
                view,
                GridView::Range(*i),
                RichText::new(format!("{name}'s range")).color(theme::player_color(k)),
            );
        }
        ui.label(widgets::small_weak("Tab cycles"));
    });
}

fn postflop(st: &mut StudyState, ctx: &egui::Context) {
    let players = st.range_players();
    let (pos, spot, board, status, notes) = {
        let Phase::Postflop(p) = &st.phase else { return };
        (p.pos.clone(), p.study.spot().clone(), p.study.board(), p.study.solve_status(), p.study.notes())
    };
    let view = view_of(&pos).cloned();
    let hands = view.as_ref().and_then(|v| st.hands_of(v));
    let decision = matches!(pos, StudyPos::Decision(_));
    let mut take = None;
    let mut clicked_combo = None;
    let mut pick = PickOut::default();
    egui::SidePanel::right("study-panel").default_width(440.0).min_width(330.0).show(ctx, |ui| {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.add_space(6.0);
            match &pos {
                StudyPos::Solving(s) => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(
                            RichText::new(format!("Solving the {}…", s.label.to_lowercase()))
                                .size(16.0)
                                .color(theme::WARN)
                                .strong(),
                        );
                    });
                    ui.label(&s.stage);
                    if let Some(pr) = s.progress {
                        ui.label(format!(
                            "Iteration {} · exploitability {:.2}% of the pot (target {:.2}%)",
                            pr.iteration, pr.exploitability_pct, st.settings.solver.target_exploitability_pct
                        ));
                    }
                    if let Some(t) = s.since {
                        let secs = t.elapsed().as_secs();
                        ui.label(widgets::weak(format!("Elapsed {}:{:02}", secs / 60, secs % 60)));
                    }
                    ui.label(widgets::small_weak(
                        "The range tabs show the ranges going into this street meanwhile.",
                    ));
                }
                StudyPos::Loading => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Reading the solution…");
                    });
                }
                StudyPos::Failed(e) => {
                    ui.label(RichText::new(format!("Solve failed: {e}")).color(theme::BAD));
                    ui.label("Go back, or type a spot.");
                }
                StudyPos::NeedCard { next, .. } => {
                    ui.label(
                        RichText::new(format!(
                            "The {} betting is over.",
                            Street::from_board_len(board.len())
                        ))
                        .size(16.0)
                        .strong(),
                    );
                    let _ = next;
                    pick = card_picker(ui, &st.picked, &mut st.card_text, 1, &board);
                }
                StudyPos::Over { text, .. } => {
                    ui.label(RichText::new(text).size(16.0).strong());
                    ui.label(widgets::weak(
                        "Go back to try another line; the range tabs show the final ranges.",
                    ));
                }
                StudyPos::Decision(v) => {
                    let actor = v.actor.unwrap_or(0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(&spot.names[actor])
                                .size(16.0)
                                .strong()
                                .color(theme::player_color(actor)),
                        );
                        ui.label(
                            RichText::new(format!(
                                "to act · pot {} · to call {}",
                                widgets::bb(v.pot),
                                widgets::bb(v.to_call)
                            ))
                            .size(16.0),
                        );
                    });
                    if let Some(h) = &hands {
                        let data = NodeData {
                            hands: h,
                            actions: &v.actions,
                            labels: &v.labels,
                            board: &board,
                            pot: v.pot,
                        };
                        let classes = data.classes();
                        let range = h.range_strategy();
                        let c = classes[st.cursor].as_ref();
                        take = action_rows(
                            ui,
                            &v.actions,
                            &v.labels,
                            &range,
                            c.map(|c| c.freq.as_slice()),
                            c.map(|c| c.ev.as_slice()),
                        );
                        ui.add_space(8.0);
                        widgets::section(ui, "Selected hand", |ui| {
                            clicked_combo =
                                strategy::class_panel(ui, &data, &classes, st.cursor, None, st.combo);
                        });
                    } else {
                        take = action_rows(ui, &v.actions, &v.labels, &v.range_strategy, None, None);
                    }
                }
            }
            ui.add_space(8.0);
            if status.done && status.error.is_none() {
                let what =
                    if view.as_ref().is_some_and(|v| v.multiway) { "convergence" } else { "exploitability" };
                ui.label(widgets::small_weak(format!(
                    "{} solved on {} · {what} {:.2}% of the pot",
                    status.label,
                    status.solver.describe(),
                    status.exploitability_pct
                )));
            }
            for n in &notes {
                ui.label(widgets::small_weak(format!("• {n}")));
            }
        });
    });
    egui::CentralPanel::default().show(ctx, |ui| {
        view_tabs(ui, &mut st.view, &players, true);
        let actor = view.as_ref().and_then(|v| v.actor).unwrap_or(0);
        let (mut cells, mut title, data_ok) = match (st.view, &view, &hands) {
            (GridView::Strategy | GridView::Ev, Some(v), Some(h)) if decision => {
                let data = NodeData { hands: h, actions: &v.actions, labels: &v.labels, board: &board, pot: v.pot };
                let classes = data.classes();
                if st.view == GridView::Ev {
                    (strategy::ev_cells(&classes), format!("{}: EV of each hand playing the mix (bb)", spot.names[actor]), true)
                } else {
                    (
                        strategy::strategy_cells(&data, &classes),
                        format!("{} to act · solver mix per hand (colored height = share of the hand's combos in range)", spot.names[actor]),
                        true,
                    )
                }
            }
            (view_kind, _, _) => {
                let who = match view_kind {
                    GridView::Range(i) => i,
                    _ => players.first().map(|p| p.0).unwrap_or(0),
                };
                let (ranges, rboard) = match (&view, &st.last_ranges) {
                    (Some(v), _) => (v.ranges.clone(), board.clone()),
                    (None, Some((r, b))) => (r.clone(), b.clone()),
                    (None, None) => (spot.ranges.clone(), spot.board.clone()),
                };
                let combos = trainer::study::range_combos(&ranges[who], &rboard);
                let start = trainer::study::range_combos(&spot.ranges[who], &spot.board);
                let mut title = format!(
                    "{}'s range ({combos:.1} combos, {:.0}% of the starting range)",
                    spot.names[who],
                    100.0 * combos / start.max(1e-9)
                );
                if view.is_none() {
                    title.push_str(" — solving…");
                }
                (strategy::range_cells(&ranges[who], &rboard, theme::player_color(who)), title, false)
            }
        };
        title.push_str(&widgets::thin_note(widgets::scale_thin(&mut cells)));
        ui.label(widgets::small_weak(title));
        let avail = ui.available_height() - 90.0;
        let out = widgets::hand_grid(ui, &cells, Some(st.cursor), &[], avail.clamp(260.0, 660.0));
        let width = out.response.rect.width();
        if let (true, Some(v), Some(h)) = (data_ok, &view, &hands) {
            let data = NodeData { hands: h, actions: &v.actions, labels: &v.labels, board: &board, pot: v.pot };
            if let Some(g) = out.hovered {
                let classes = data.classes();
                out.response.on_hover_ui_at_pointer(|ui| strategy::class_tooltip(ui, &data, g, classes[g].as_ref()));
            }
            if st.view == GridView::Ev {
                strategy::ev_legend(ui, &data.classes(), width);
            } else {
                strategy::range_summary(ui, &data, width);
            }
        }
        if let Some(g) = out.clicked {
            st.cursor = g;
            st.combo = None;
        }
    });
    if let Some(c) = clicked_combo {
        st.combo = if st.combo == Some(c) { None } else { Some(c) };
    }
    if let Some(i) = take {
        st.take(i);
    }
    apply_picks(st, pick);
}

fn editor(st: &mut StudyState, ctx: &egui::Context) {
    let mut solve = false;
    let mut cancel = false;
    let Some(ed) = st.editor.as_mut() else { return };
    egui::SidePanel::right("editor-preview").default_width(440.0).show(ctx, |ui| {
        ui.add_space(6.0);
        let i = ed.preview.min(ed.ranges.len() - 1);
        ui.label(RichText::new(format!("{}'s range", ed.names[i])).color(theme::player_color(i)).strong());
        match Range::parse(&ed.ranges[i]) {
            Ok(r) => {
                let cells = strategy::range_cells(r.weights(), &[], theme::player_color(i));
                widgets::hand_grid(ui, &cells, None, &[], 420.0);
                ui.label(widgets::weak(format!(
                    "{:.0} combos ({:.1}% of hands)",
                    r.num_combos(),
                    100.0 * r.num_combos() / 1326.0
                )));
            }
            Err(e) => {
                ui.label(RichText::new(format!("Can't read it yet: {e}")).color(theme::BAD));
            }
        }
    });
    egui::CentralPanel::default().show(ctx, |ui| {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Type a spot");
            ui.label(widgets::weak("Ranges in the usual notation (22+, A2s+, KTo+, AKo:0.5…), players in acting order (out of position first)."));
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Players");
                let two = ed.names.len() == 2;
                if ui.selectable_label(two, "2").clicked() && !two {
                    ed.toggle_players();
                }
                if ui.selectable_label(!two, "3").clicked() && two {
                    ed.toggle_players();
                }
            });
            for i in 0..ed.ranges.len() {
                ui.label(RichText::new(format!("{} range", ed.names[i])).color(theme::player_color(i)));
                let r = ui.add(egui::TextEdit::multiline(&mut ed.ranges[i]).desired_rows(3).desired_width(f32::INFINITY));
                if r.has_focus() || r.hovered() {
                    ed.preview = i;
                }
                if r.changed() {
                    ed.error = None;
                }
            }
            egui::Grid::new("spot-fields").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Pot (bb)");
                ui.add(egui::TextEdit::singleline(&mut ed.pot).desired_width(100.0));
                ui.end_row();
                ui.label("Stacks behind (bb)");
                ui.add(egui::TextEdit::singleline(&mut ed.stack).desired_width(100.0));
                ui.end_row();
                ui.label("Board");
                ui.add(egui::TextEdit::singleline(&mut ed.board).hint_text("e.g. Ks7d2c (empty: random flop)").desired_width(220.0));
                ui.end_row();
            });
            if let Some(e) = &ed.error {
                ui.label(RichText::new(e).color(theme::BAD));
            }
            ui.horizontal(|ui| {
                if ui.add(egui::Button::new(RichText::new("Solve").strong().color(Color32::BLACK)).fill(theme::ACCENT).min_size(vec2(110.0, 32.0))).clicked() {
                    solve = true;
                }
                if ui.button("Cancel").clicked() {
                    cancel = true;
                }
            });
        });
    });
    if solve {
        st.solve_editor();
    } else if cancel {
        st.editor = None;
    }
}
