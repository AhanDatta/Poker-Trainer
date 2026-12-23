//! One hand between the hero and AI opponents.

use crate::ai::{concrete_preflop, AiPlayer};
use crate::fmt::{action_verb, bb, ActionContext};
use crate::nodes::StreetSolve;
use crate::preflop::{availability, chart_policy, line_range, spot_key, ChartSet, PreDecision};
use crate::preflop_grade::{self, PreflopGrade};
use crate::profiles::Profile;
use crate::review::{Review, ReviewSetup, Snapshot};
use crate::save::{DetailsRef, SavedHand, SavedReview};
use holdem::game::{ActionRecord, Phase, Settlement};
use holdem::{Action, BetMenu, Card, CardSet, Chips, Deck, GameError, HandState, Street, TableConfig};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

/// A line of the hand log.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LogEntry {
    pub street: Street,
    pub seat: Option<usize>,
    pub text: String,
}

/// What [`LiveHand::step`] did.
#[derive(Clone, Debug, PartialEq)]
pub enum StepResult {
    /// The hero must act; call [`LiveHand::hero_act`].
    HeroToAct,
    AiActed {
        seat: usize,
        action: Action,
    },
    Dealt(Street),
    Finished,
}

/// Static parameters of a hand.
pub struct HandSetup {
    pub id: u64,
    pub table: TableConfig,
    pub button: usize,
    pub stacks: Vec<Chips>,
    pub hero: usize,
    /// Profile of each seat (`None` for the hero).
    pub profiles: Vec<Option<Profile>>,
    pub menu: BetMenu,
    pub charts: Arc<ChartSet>,
    /// Review settings (`None` disables the solver review).
    pub review: Option<crate::config::SolverSettings>,
}

pub struct LiveHand {
    pub id: u64,
    pub state: HandState,
    pub hero: usize,
    pub profiles: Vec<Option<Profile>>,
    pub preflop: Vec<PreDecision>,
    pub log: Vec<LogEntry>,
    ais: Vec<Option<AiPlayer>>,
    deck: Deck,
    menu: BetMenu,
    charts: Arc<ChartSet>,
    review_settings: Option<crate::config::SolverSettings>,
    review: Option<Review>,
    /// The hero's preflop decisions graded against the charts (once the
    /// hand is over).
    preflop_grades: Vec<PreflopGrade>,
    rng: StdRng,
    /// Seed of the hero's random numbers (see [`LiveHand::roll`]).
    roll_seed: u64,
    /// Where a saved hand's line data is (read when first needed).
    details: Option<(PathBuf, DetailsRef)>,
    loaded: OnceLock<Result<Vec<Arc<StreetSolve>>, String>>,
}

/// SplitMix64: a well-mixed 64-bit hash.
pub(crate) fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl LiveHand {
    pub fn new(setup: HandSetup, mut rng: StdRng) -> LiveHand {
        let n = setup.table.num_players;
        let mut deck = Deck::shuffled(&mut rng);
        let hole: Vec<[Card; 2]> = (0..n).map(|_| [deck.deal(), deck.deal()]).collect();
        let state = HandState::new(setup.table.clone(), setup.button, setup.stacks.clone(), hole);
        let ais = setup
            .profiles
            .iter()
            .enumerate()
            .map(|(seat, p)| p.as_ref().map(|p| AiPlayer::new(seat, p.clone(), n)))
            .collect();
        let mut hand = LiveHand {
            id: setup.id,
            state,
            hero: setup.hero,
            profiles: setup.profiles,
            preflop: Vec::new(),
            log: Vec::new(),
            ais,
            deck,
            menu: setup.menu,
            charts: setup.charts,
            review_settings: setup.review,
            review: None,
            preflop_grades: Vec::new(),
            rng,
            roll_seed: mix64(setup.id),
            details: None,
            loaded: OnceLock::new(),
        };
        let (sb, bb_seat) = (hand.state.sb_seat(), hand.state.bb_seat());
        hand.push_log(
            None,
            format!(
                "Hand #{}: {} posts {}, {} posts {}",
                hand.id,
                hand.seat_name(sb),
                bb(hand.state.config.small_blind),
                hand.seat_name(bb_seat),
                bb(hand.state.config.big_blind)
            ),
        );
        hand
    }

    /// The hand as saved to disk.
    pub fn to_saved(&self) -> SavedHand {
        SavedHand {
            id: self.id,
            hero: self.hero,
            state: self.state.clone(),
            profiles: self.profiles.clone(),
            preflop: self.preflop.clone(),
            log: self.log.clone(),
            roll_seed: self.roll_seed,
            review: self.review.as_ref().map(|r| r.with_status(SavedReview::from_status)),
            details: self.details.as_ref().map(|d| d.1),
            streets: self.review.as_ref().map(|r| r.with_status(|st| st.streets.clone())).unwrap_or_default(),
            preflop_grades: Some(self.preflop_grades.clone()),
        }
    }

    /// The solver's data along the hand's line (every solved street with
    /// each decision on it, by any player): from the running review, or
    /// read from the saved session the first time it's asked for. Empty for
    /// hands without a review and for hands saved before this data existed.
    pub fn streets(&self) -> Result<Vec<Arc<StreetSolve>>, String> {
        if let Some(r) = &self.review {
            let live = r.with_status(|st| st.streets.clone());
            if !live.is_empty() || self.details.is_none() {
                return Ok(live);
            }
        }
        let Some((path, at)) = &self.details else { return Ok(Vec::new()) };
        self.loaded
            .get_or_init(|| {
                crate::save::read_details(path, *at).map(|v| v.into_iter().map(Arc::new).collect())
            })
            .clone()
    }

    /// Whether the hand has (or had, when saved) line data to show.
    pub fn has_line_data(&self) -> bool {
        self.details.is_some()
            || self.review.as_ref().is_some_and(|r| r.with_status(|st| !st.streets.is_empty()))
    }

    /// A finished hand read back from a save (it can be reviewed, not
    /// played on). `details` is the session's `details.jsonl`.
    pub fn from_saved(
        h: SavedHand,
        menu: BetMenu,
        charts: Arc<ChartSet>,
        details: Option<PathBuf>,
    ) -> LiveHand {
        let n = h.state.num_players();
        let mut rng = StdRng::seed_from_u64(h.id);
        let deck = Deck::shuffled(&mut rng);
        let review = h.review.map(|r| {
            Review::finished(Snapshot { state: h.state.clone(), preflop: h.preflop.clone() }, r.into_status())
        });
        let preflop_grades = match h.preflop_grades {
            Some(grades) => grades.into_iter().map(PreflopGrade::regraded).collect(),
            None => {
                let hole = h.state.hole.get(h.hero).copied();
                hole.map_or_else(Vec::new, |hole| preflop_grade::grade(&charts, &h.preflop, h.hero, hole))
            }
        };
        LiveHand {
            id: h.id,
            state: h.state,
            hero: h.hero,
            profiles: h.profiles,
            preflop: h.preflop,
            log: h.log,
            ais: (0..n).map(|_| None).collect(),
            deck,
            menu,
            charts,
            review_settings: None,
            review,
            preflop_grades,
            rng,
            roll_seed: h.roll_seed,
            details: details.zip(h.details),
            loaded: OnceLock::new(),
        }
    }

    /// Adds a table note (not tied to a seat) to the hand log.
    pub fn note(&mut self, text: String) {
        self.push_log(None, text);
    }

    pub fn menu(&self) -> &BetMenu {
        &self.menu
    }

    /// The charts the hand was played by.
    pub fn charts(&self) -> &Arc<ChartSet> {
        &self.charts
    }

    /// Sets the seed of the hero's random numbers (separate from the deal,
    /// so showing them changes nothing else).
    pub fn set_roll_seed(&mut self, seed: u64) {
        self.roll_seed = seed;
    }

    pub fn roll_seed(&self) -> u64 {
        self.roll_seed
    }

    /// The random number (0-99) shown for the decision that becomes action
    /// `history_index` of the hand, to help play mixed strategies.
    pub fn roll(&self, history_index: usize) -> u8 {
        (mix64(self.roll_seed ^ mix64(history_index as u64)) % 100) as u8
    }

    /// The hero's random number for the decision at hand.
    pub fn current_roll(&self) -> Option<u8> {
        self.hero_to_act().then(|| self.roll(self.state.history.len()))
    }

    /// "SB (you)" / "BB (Villain)".
    pub fn seat_name(&self, seat: usize) -> String {
        let pos = self.state.position_name(seat);
        if seat == self.hero {
            format!("{pos} (you)")
        } else {
            format!("{pos} (villain)")
        }
    }

    fn push_log(&mut self, seat: Option<usize>, text: String) {
        self.log.push(LogEntry { street: self.state.street, seat, text });
    }

    pub fn is_finished(&self) -> bool {
        self.state.phase == Phase::Finished
    }

    pub fn hero_to_act(&self) -> bool {
        self.state.phase == Phase::Betting && self.state.to_act == Some(self.hero)
    }

    /// Menu actions available to the hero (empty when it's not their turn).
    pub fn hero_actions(&self) -> Vec<Action> {
        if self.hero_to_act() {
            self.state.legal_actions(&self.menu)
        } else {
            Vec::new()
        }
    }

    /// Labeling context for the player to act.
    pub fn action_context(&self) -> Option<ActionContext> {
        let p = self.state.to_act?;
        let sit = self.state.situation(p);
        Some(ActionContext {
            to_call: sit.to_call,
            pot: sit.pot,
            all_in_to: self.state.street_commit[p] + self.state.stacks[p],
            facing_bet: self.state.current_bet > 0,
            preflop: self.state.street == Street::Preflop,
        })
    }

    /// Advances the hand by one event: an AI action, a dealt street, or a
    /// stop because the hero must act / the hand is over.
    pub fn step(&mut self) -> StepResult {
        match self.state.phase {
            Phase::Finished => StepResult::Finished,
            Phase::AwaitingBoard => {
                let n = self.state.cards_needed();
                let cards = self.deck.deal_n(n);
                self.state.deal_board(&cards).expect("valid board");
                let street = self.state.street;
                let shown: String =
                    self.state.board.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" ");
                self.push_log(None, format!("{street}: {shown}  (pot {})", bb(self.state.pot())));
                if street == Street::Flop {
                    self.on_flop();
                }
                // An all-in runout ends with the last card, not an action.
                if self.state.phase == Phase::Finished {
                    self.on_finish();
                }
                self.after_change();
                StepResult::Dealt(street)
            }
            Phase::Betting => {
                let p = self.state.to_act.expect("someone to act");
                if p == self.hero {
                    return StepResult::HeroToAct;
                }
                let action = self.ai_decision(p);
                self.apply(p, action).expect("AI chose a legal action");
                StepResult::AiActed { seat: p, action }
            }
        }
    }

    /// Applies the hero's action.
    /// Lets an AI play the hero's seat (when the setup gave the hero a
    /// profile): used for all-AI simulations. Returns the action taken.
    pub fn autoplay_hero(&mut self) -> Result<Action, GameError> {
        if !self.hero_to_act() {
            return Err(GameError::NotBetting);
        }
        if self.ais[self.hero].is_none() {
            return Err(GameError::IllegalAction("the hero seat has no AI profile".into()));
        }
        let action = self.ai_decision(self.hero);
        self.apply(self.hero, action)?;
        Ok(action)
    }

    pub fn hero_act(&mut self, action: Action) -> Result<(), GameError> {
        if !self.hero_to_act() {
            return Err(GameError::NotBetting);
        }
        if !self.hero_actions().contains(&action) {
            return Err(GameError::IllegalAction(format!("{action:?} is not in the menu")));
        }
        self.apply(self.hero, action)
    }

    fn ai_decision(&mut self, p: usize) -> Action {
        let ai = self.ais[p].as_ref().expect("AI seat");
        if self.state.street == Street::Preflop {
            let avail = availability(&self.state, &self.menu).expect("decision");
            let position = self.state.position_name(p).to_string();
            let d = PreDecision {
                seat: p,
                key: spot_key(&self.preflop, &position),
                position,
                avail: avail.clone(),
                action: crate::preflop::PreAction::Fold,
            };
            let a = ai.decide_preflop(&self.charts, &d, self.state.hole[p], &mut self.rng);
            concrete_preflop(&avail, a)
        } else {
            ai.decide_postflop(&self.state, &self.menu, &mut self.rng)
        }
    }

    fn apply(&mut self, p: usize, action: Action) -> Result<(), GameError> {
        let before = self.state.clone();
        let ctx = self.action_context().expect("player to act");
        if before.street == Street::Preflop {
            if let Some(avail) = availability(&before, &self.menu) {
                if let Some(abs) = avail.classify(action) {
                    let position = before.position_name(p).to_string();
                    let key = spot_key(&self.preflop, &position);
                    self.preflop.push(PreDecision { seat: p, position, key, avail, action: abs });
                }
            }
        }
        let rec = self.state.apply(action)?;
        for ai in self.ais.iter_mut().flatten() {
            ai.observe(&before, &rec);
        }
        let verb = action_verb(action, &ctx);
        self.push_log(Some(p), format!("{} {verb}", self.seat_name(p)));
        if self.state.phase == Phase::Finished {
            self.on_finish();
        }
        self.after_change();
        Ok(())
    }

    fn on_flop(&mut self) {
        // AI reads start from the chart range of each opponent's preflop line.
        let live = self.state.players_in_hand();
        for ai_seat in 0..self.ais.len() {
            if self.ais[ai_seat].is_none() {
                continue;
            }
            for &q in &live {
                if q == ai_seat {
                    continue;
                }
                let (range, _) = line_range(&self.preflop, q, |d| chart_policy(&self.charts, d));
                let mut w = range.into_weights();
                let dead = CardSet::from_cards(&self.state.board)
                    .with(self.state.hole[ai_seat][0])
                    .with(self.state.hole[ai_seat][1]);
                for (c, x) in w.iter_mut().enumerate() {
                    if holdem::combo::combo_mask(c) & dead.0 != 0 {
                        *x = 0.0;
                    }
                }
                self.ais[ai_seat].as_mut().unwrap().set_read(q, w);
            }
        }
        // Start the solver review (heads-up pots only).
        if let Some(settings) = self.review_settings.clone() {
            if settings.enabled && live.len() >= 2 && live.contains(&self.hero) {
                let setup = ReviewSetup {
                    hand_id: self.id,
                    hero: self.hero,
                    profiles: self.profiles.clone(),
                    charts: Arc::clone(&self.charts),
                    menu: self.menu.clone(),
                    settings,
                    rake_rate: self.state.config.rake_rate,
                    rake_cap: self.state.config.rake_cap,
                };
                self.review = Some(Review::start(setup, self.snapshot()));
            }
        }
    }

    /// Once the hand is over (after the last action, or the last card of
    /// an all-in runout): grades the preflop decisions and logs the
    /// showdown and who wins what.
    fn on_finish(&mut self) {
        self.preflop_grades =
            preflop_grade::grade(&self.charts, &self.preflop, self.hero, self.state.hole[self.hero]);
        let st = self.state.settle();
        if st.showdown {
            for p in self.state.players_in_hand() {
                let h = self.state.hole[p];
                let cat = st.hand_values[p].map(holdem::HandCategory::of).map(|c| c.name()).unwrap_or("");
                let text = format!("{} shows {} {} ({cat})", self.seat_name(p), h[0], h[1]);
                self.push_log(Some(p), text);
            }
        }
        // The top contributor's chips beyond the second-highest commitment
        // were never called: they go back, and aren't part of what it won.
        let commits = self.state.total_commit.clone();
        let mut sorted = commits.clone();
        sorted.sort_unstable();
        let n = sorted.len();
        let (top, second) = (sorted[n - 1], if n > 1 { sorted[n - 2] } else { 0 });
        for p in 0..self.state.num_players() {
            let uncalled = if commits[p] == top && top > second { top - second } else { 0 };
            if uncalled > 0 {
                self.push_log(
                    Some(p),
                    format!("Uncalled {} returned to {}", bb(uncalled), self.seat_name(p)),
                );
            }
            let won = st.payouts[p] - uncalled.min(st.payouts[p]);
            if won > 0 {
                let text = format!("{} wins {}", self.seat_name(p), bb(won));
                self.push_log(Some(p), text);
            }
        }
    }

    fn after_change(&self) {
        if let Some(r) = &self.review {
            r.update(self.snapshot());
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot { state: self.state.clone(), preflop: self.preflop.clone() }
    }

    pub fn settlement(&self) -> Option<Settlement> {
        if self.is_finished() {
            Some(self.state.settle())
        } else {
            None
        }
    }

    /// Hero's net result in chips (once finished).
    pub fn hero_net(&self) -> Option<Chips> {
        self.settlement().map(|s| s.net[self.hero])
    }

    pub fn review(&self) -> Option<&Review> {
        self.review.as_ref()
    }

    /// The hero's preflop decisions graded against the charts (empty until
    /// the hand is over).
    pub fn preflop_grades(&self) -> &[PreflopGrade] {
        &self.preflop_grades
    }

    pub fn villain_profile(&self) -> Option<&Profile> {
        self.profiles.iter().flatten().next()
    }

    /// Whether the hero has folded (the rest of the hand can be skipped).
    pub fn hero_folded(&self) -> bool {
        self.state.folded[self.hero]
    }

    /// Whether the hero was still in the hand when the flop came (all-in
    /// counts).
    pub fn hero_saw_flop(&self) -> bool {
        let folded = |r: &ActionRecord| {
            r.street == Street::Preflop && r.player == self.hero && r.action == Action::Fold
        };
        !self.state.board.is_empty() && !self.state.history.iter().any(folded)
    }

    /// Short description of the opposition: the villain's style heads-up or
    /// in a heads-up pot, otherwise the number of opponents.
    pub fn opponents_label(&self) -> String {
        let n = self.state.num_players();
        let style = |s: usize| self.profiles[s].as_ref().map_or("?".to_string(), |p| p.name.clone());
        if n == 2 {
            return style(1 - self.hero);
        }
        // Name the opponents who saw the flop with the hero (whatever
        // happened later); otherwise count the table.
        let flop: Vec<usize> = if self.state.board.len() >= 3 {
            crate::review::in_hand_at(&self.state, Street::Flop)
        } else {
            Vec::new()
        };
        let opps: Vec<usize> = flop.iter().copied().filter(|&s| s != self.hero).collect();
        if flop.contains(&self.hero) && !opps.is_empty() && opps.len() <= 2 {
            opps.iter()
                .map(|&s| format!("{} {}", self.state.position_name(s), style(s)))
                .collect::<Vec<_>>()
                .join(" & ")
        } else {
            format!("{} opponents", n - 1)
        }
    }

    /// Runs AI actions and deals cards until the hero must act or the hand
    /// ends (no animation). Returns the last step result.
    pub fn run_until_hero(&mut self) -> StepResult {
        loop {
            match self.step() {
                StepResult::HeroToAct => return StepResult::HeroToAct,
                StepResult::Finished => return StepResult::Finished,
                _ => {}
            }
        }
    }
}
