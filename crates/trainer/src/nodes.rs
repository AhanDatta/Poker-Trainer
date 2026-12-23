//! Solver data along a hand's line, for interactive reviews and exports.
//!
//! A review keeps, for every street it solves, a [`StreetSolve`]: the
//! street's starting point (board, pot, stacks, both ranges as solved) and a
//! [`LineNode`] for every decision on the line the hand actually took, by
//! any player. Each node holds the acting player's per-combo strategy, EV
//! and reach, and every player's range at that point.
//!
//! Every number a front end shows for a node (the 13x13 grid, the
//! whole-range frequencies, a hand class's mix, each combo's mix and EV)
//! is derived here from that one per-combo table, so they always agree.

use holdem::combo::{combo_cards, combo_mask, HandClass, COMBO_CLASS, NUM_CLASSES, NUM_COMBOS};
use holdem::{Action, Card, CardSet, Chips, Street};
use serde::{Deserialize, Serialize};
use solver::NodeInfo;

use crate::review::Variant;
use crate::solver_tag::SolverTag;

// ---------------------------------------------------------------------------
// Compact storage

/// The acting player's hands at a node: combos, reach, strategy and EVs.
///
/// Strategies are stored in 1/65535ths and EVs as 16-bit integers with one
/// scale per node, which keeps saved hands small; every view derives from
/// these stored values, so they stay mutually consistent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeHands {
    pub num_actions: usize,
    /// Combo index (0..1326) of each hand.
    #[serde(with = "b64_u16")]
    pub combos: Vec<u16>,
    /// Reach weight of each hand at this node (0 = not in range).
    #[serde(with = "b64_f32")]
    pub reach: Vec<f32>,
    /// Action-major strategy: `strategy[a * n + h]` in 1/65535ths.
    #[serde(with = "b64_u16")]
    strategy: Vec<u16>,
    /// Action-major EVs: `ev[a * n + h] * ev_scale` chips.
    #[serde(with = "b64_i16")]
    ev: Vec<i16>,
    ev_scale: f32,
}

impl NodeHands {
    /// Hands in range (reach > 0) plus the combos in `keep` (the players'
    /// actual hands, which matter even when the solver never gets there
    /// with them).
    pub fn from_info(info: &NodeInfo, keep: &[usize]) -> NodeHands {
        let n = info.num_hands();
        let na = info.actions.len();
        let picked: Vec<usize> =
            (0..n).filter(|&h| info.reach[h] > 0.0 || keep.contains(&(info.combos[h] as usize))).collect();
        let max_ev = picked
            .iter()
            .flat_map(|&h| (0..na).map(move |a| info.ev[a * n + h].abs()))
            .filter(|v| v.is_finite())
            .fold(0f32, f32::max);
        let ev_scale = (max_ev / 32767.0).max(1e-6);
        let m = picked.len();
        let mut strategy = vec![0u16; na * m];
        let mut ev = vec![0i16; na * m];
        for (k, &h) in picked.iter().enumerate() {
            for a in 0..na {
                let s = info.strategy[a * n + h];
                strategy[a * m + k] = (s.clamp(0.0, 1.0) * 65535.0).round() as u16;
                let e = info.ev[a * n + h];
                ev[a * m + k] =
                    if e.is_finite() { (e / ev_scale).round().clamp(-32767.0, 32767.0) as i16 } else { 0 };
            }
        }
        NodeHands {
            num_actions: na,
            combos: picked.iter().map(|&h| info.combos[h]).collect(),
            reach: picked.iter().map(|&h| info.reach[h].max(0.0)).collect(),
            strategy,
            ev,
            ev_scale,
        }
    }

    pub fn len(&self) -> usize {
        self.combos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.combos.is_empty()
    }

    /// Probability of action `a` for hand `h`.
    pub fn freq(&self, h: usize, a: usize) -> f32 {
        self.strategy[a * self.len() + h] as f32 / 65535.0
    }

    /// EV (chips, from this decision on) of action `a` for hand `h`.
    pub fn ev(&self, h: usize, a: usize) -> f32 {
        self.ev[a * self.len() + h] as f32 * self.ev_scale
    }

    /// The hand's mix over the actions.
    pub fn mix(&self, h: usize) -> Vec<f32> {
        (0..self.num_actions).map(|a| self.freq(h, a)).collect()
    }

    pub fn evs(&self, h: usize) -> Vec<f32> {
        (0..self.num_actions).map(|a| self.ev(h, a)).collect()
    }

    /// EV of the hand playing the solver's mix.
    pub fn mixed_ev(&self, h: usize) -> f32 {
        (0..self.num_actions).map(|a| self.freq(h, a) * self.ev(h, a)).sum()
    }

    pub fn index_of(&self, combo: usize) -> Option<usize> {
        self.combos.iter().position(|&c| c as usize == combo)
    }
}

/// A range as (combo, weight) pairs for the combos with weight > 0.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SparseRange {
    #[serde(with = "b64_u16")]
    pub combos: Vec<u16>,
    #[serde(with = "b64_f32")]
    pub weights: Vec<f32>,
}

impl SparseRange {
    pub fn from_dense(w: &[f32]) -> SparseRange {
        let mut r = SparseRange::default();
        for (c, &x) in w.iter().enumerate() {
            if x > 0.0 {
                r.combos.push(c as u16);
                r.weights.push(x);
            }
        }
        r
    }

    /// 1326 weights.
    pub fn to_dense(&self) -> Vec<f32> {
        let mut w = vec![0f32; NUM_COMBOS];
        for (&c, &x) in self.combos.iter().zip(&self.weights) {
            w[c as usize] = x;
        }
        w
    }

    /// Number of combos (sum of weights).
    pub fn total(&self) -> f32 {
        self.weights.iter().sum()
    }

    pub fn weight(&self, combo: usize) -> f32 {
        self.combos.iter().position(|&c| c as usize == combo).map_or(0.0, |i| self.weights[i])
    }
}

// ---------------------------------------------------------------------------
// Line data

/// One decision on the hand's actual line, by either player.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineNode {
    /// Index of the action taken here in the hand's history.
    pub history_index: usize,
    /// Acting seat.
    pub seat: usize,
    /// Acting player's index in [`StreetSolve::seats`].
    pub player: usize,
    pub actions: Vec<Action>,
    pub labels: Vec<String>,
    /// The action actually taken (`None` if it isn't in the solver's tree).
    pub taken: Option<usize>,
    pub pot: Chips,
    pub to_call: Chips,
    /// Earlier actions on this street, e.g. "BB Check · BTN Bet 2bb (33%)".
    pub history: String,
    pub hands: NodeHands,
    /// Every street player's range here, in [`StreetSolve::seats`] order
    /// (empty for players who folded).
    pub ranges: Vec<SparseRange>,
    /// Share of each player's street-start range that reaches this node.
    pub reach_fraction: Vec<f64>,
    /// The node comes from a re-solve started at a rarely reached point.
    pub resolved: bool,
    pub exploitability_pct: f64,
    /// The solver that produced this node (`None`: saved before solvers
    /// were recorded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solver: Option<SolverTag>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// A street the review solved, and the decisions on the hand's line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreetSolve {
    pub variant: Variant,
    pub street: Street,
    /// Board at this street (3 to 5 cards).
    pub board: Vec<Card>,
    /// Seats in the street's acting order (out of position first).
    pub seats: Vec<usize>,
    /// Position names of `seats`.
    pub names: Vec<String>,
    pub pot: Chips,
    /// Chips behind per player at the street's start.
    pub stacks: Vec<Chips>,
    /// Ranges at the street's start, as solved (the hero's hand floored).
    pub ranges: Vec<SparseRange>,
    pub exploitability_pct: f64,
    /// Three players: approximate solve (convergence instead of
    /// exploitability).
    pub multiway: bool,
    pub nodes: Vec<LineNode>,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl StreetSolve {
    /// Index in `seats` of a seat.
    pub fn player_of(&self, seat: usize) -> Option<usize> {
        self.seats.iter().position(|&s| s == seat)
    }
}

// ---------------------------------------------------------------------------
// Derived views

/// Live (not board-blocked) combos of a class.
pub fn live_combos(class: usize, board: &[Card]) -> usize {
    let dead = CardSet::from_cards(board).0;
    HandClass::from_grid_index(class).combos().into_iter().filter(|&c| combo_mask(c) & dead == 0).count()
}

/// A hand class's strategy at a node.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassStrategy {
    /// Summed reach of the class's combos (number of combos in range).
    pub combos: f32,
    /// Live combos of the class on this board.
    pub live: usize,
    /// Reach-weighted mix.
    pub freq: Vec<f32>,
    /// Reach-weighted EV of each action (chips).
    pub ev: Vec<f32>,
    /// Reach-weighted EV playing the mix (chips).
    pub mixed_ev: f32,
}

impl ClassStrategy {
    /// Share of the class's live combos in range (0..=1).
    pub fn fill(&self) -> f32 {
        if self.live == 0 {
            0.0
        } else {
            (self.combos / self.live as f32).clamp(0.0, 1.0)
        }
    }
}

/// One combo's row in a class breakdown.
#[derive(Clone, Debug, PartialEq)]
pub struct ComboRow {
    pub combo: usize,
    pub reach: f32,
    pub mix: Vec<f32>,
    pub ev: Vec<f32>,
    pub mixed_ev: f32,
}

impl NodeHands {
    /// Strategy per hand class (grid order); `None` where nothing of the
    /// class is in range.
    pub fn class_strategies(&self, board: &[Card]) -> Vec<Option<ClassStrategy>> {
        let na = self.num_actions;
        let mut acc: Vec<(f32, Vec<f32>, Vec<f32>, f32)> =
            vec![(0.0, vec![0.0; na], vec![0.0; na], 0.0); NUM_CLASSES];
        for h in 0..self.len() {
            let w = self.reach[h];
            if w <= 0.0 {
                continue;
            }
            let g = COMBO_CLASS[self.combos[h] as usize] as usize;
            let e = &mut acc[g];
            e.0 += w;
            for a in 0..na {
                e.1[a] += w * self.freq(h, a);
                e.2[a] += w * self.ev(h, a);
            }
            e.3 += w * self.mixed_ev(h);
        }
        acc.into_iter()
            .enumerate()
            .map(|(g, (w, f, e, m))| {
                (w > 0.0).then(|| ClassStrategy {
                    combos: w,
                    live: live_combos(g, board),
                    freq: f.into_iter().map(|x| x / w).collect(),
                    ev: e.into_iter().map(|x| x / w).collect(),
                    mixed_ev: m / w,
                })
            })
            .collect()
    }

    /// Frequency of each action over the whole range (reach-weighted: equal
    /// to the class strategies weighted by their combos).
    pub fn range_strategy(&self) -> Vec<f64> {
        let total: f64 = self.reach.iter().map(|&w| w as f64).sum();
        (0..self.num_actions)
            .map(|a| {
                if total <= 0.0 {
                    return 0.0;
                }
                (0..self.len()).map(|h| self.reach[h] as f64 * self.freq(h, a) as f64).sum::<f64>() / total
            })
            .collect()
    }

    /// Reach-weighted EV of the whole range playing the mix (chips).
    pub fn range_ev(&self) -> f32 {
        let total: f32 = self.reach.iter().sum();
        if total <= 0.0 {
            return 0.0;
        }
        (0..self.len()).map(|h| self.reach[h] * self.mixed_ev(h)).sum::<f32>() / total
    }

    /// Combos of a hand class with their mix and EVs, most reach first
    /// (kept combos out of range come last, with reach 0).
    pub fn combo_rows(&self, class: usize) -> Vec<ComboRow> {
        let mut rows: Vec<ComboRow> = (0..self.len())
            .filter(|&h| COMBO_CLASS[self.combos[h] as usize] as usize == class)
            .map(|h| self.row(h))
            .collect();
        rows.sort_by(|a, b| b.reach.total_cmp(&a.reach).then(a.combo.cmp(&b.combo)));
        rows
    }

    /// One combo's row (also for kept combos out of range).
    pub fn combo_row(&self, combo: usize) -> Option<ComboRow> {
        self.index_of(combo).map(|h| self.row(h))
    }

    fn row(&self, h: usize) -> ComboRow {
        ComboRow {
            combo: self.combos[h] as usize,
            reach: self.reach[h],
            mix: self.mix(h),
            ev: self.evs(h),
            mixed_ev: self.mixed_ev(h),
        }
    }

    /// Combos in range (sum of reach).
    pub fn range_combos(&self) -> f32 {
        self.reach.iter().sum()
    }
}

impl LineNode {
    pub fn class_strategies(&self, board: &[Card]) -> Vec<Option<ClassStrategy>> {
        self.hands.class_strategies(board)
    }

    pub fn range_strategy(&self) -> Vec<f64> {
        self.hands.range_strategy()
    }

    pub fn combo_rows(&self, class: usize) -> Vec<ComboRow> {
        self.hands.combo_rows(class)
    }

    pub fn combo_row(&self, combo: usize) -> Option<ComboRow> {
        self.hands.combo_row(combo)
    }

    pub fn range_combos(&self) -> f32 {
        self.hands.range_combos()
    }
}

/// Share of each class's live combos in a range (0..=1, grid order).
pub fn class_fill(weights: &[f32], board: &[Card]) -> Vec<f32> {
    let dead = CardSet::from_cards(board).0;
    let mut sum = vec![0f32; NUM_CLASSES];
    let mut live = vec![0f32; NUM_CLASSES];
    for (c, &w) in weights.iter().enumerate() {
        if combo_mask(c) & dead != 0 {
            continue;
        }
        let g = COMBO_CLASS[c] as usize;
        sum[g] += w;
        live[g] += 1.0;
    }
    (0..NUM_CLASSES).map(|g| if live[g] > 0.0 { (sum[g] / live[g]).clamp(0.0, 1.0) } else { 0.0 }).collect()
}

/// A range in class notation with weights (`AA, AKs:0.5, ...`): each class's
/// average weight over its live combos, rounded to 2 decimals.
pub fn range_notation(weights: &[f32], board: &[Card]) -> String {
    let dead = CardSet::from_cards(board).0;
    let mut parts = Vec::new();
    for g in 0..NUM_CLASSES {
        let class = HandClass::from_grid_index(g);
        let live: Vec<usize> = class.combos().into_iter().filter(|&c| combo_mask(c) & dead == 0).collect();
        if live.is_empty() {
            continue;
        }
        let avg = live.iter().map(|&c| weights[c]).sum::<f32>() / live.len() as f32;
        if avg < 0.005 {
            continue;
        }
        if avg > 0.995 {
            parts.push(class.to_string());
        } else {
            parts.push(format!("{class}:{avg:.2}"));
        }
    }
    parts.join(",")
}

/// "A♠K♦" style text of a combo (high card first).
pub fn combo_text(combo: usize) -> String {
    let (a, b) = combo_cards(combo);
    let (hi, lo) = if a.rank() >= b.rank() { (a, b) } else { (b, a) };
    format!("{}{}", card_text(hi), card_text(lo))
}

/// "A♠" style text of a card.
pub fn card_text(c: Card) -> String {
    let suit = match c.suit() {
        0 => '♣',
        1 => '♦',
        2 => '♥',
        _ => '♠',
    };
    format!("{}{suit}", c.rank_char())
}

// ---------------------------------------------------------------------------
// Base64 packing of numeric arrays (little-endian bytes).

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(crate) fn b64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(B64[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

pub(crate) fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut val = [0u8; 256];
    let mut ok = [false; 256];
    for (i, &c) in B64.iter().enumerate() {
        val[c as usize] = i as u8;
        ok[c as usize] = true;
    }
    let bytes = s.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err("base64 length isn't a multiple of 4".into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks(4) {
        let pad = chunk.iter().rev().take_while(|&&c| c == b'=').count();
        let mut n = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            let v = if i >= 4 - pad {
                0
            } else if ok[c as usize] {
                val[c as usize]
            } else {
                return Err(format!("bad base64 character {:?}", c as char));
            };
            n = n << 6 | v as u32;
        }
        let b = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        out.extend_from_slice(&b[..3 - pad.min(2)]);
    }
    Ok(out)
}

macro_rules! b64_array {
    ($name:ident, $t:ty, $n:expr) => {
        mod $name {
            use serde::{Deserialize, Deserializer, Serializer};

            pub fn serialize<S: Serializer>(v: &[$t], s: S) -> Result<S::Ok, S::Error> {
                let mut bytes = Vec::with_capacity(v.len() * $n);
                for x in v {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                s.serialize_str(&super::b64_encode(&bytes))
            }

            pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<$t>, D::Error> {
                let s = String::deserialize(d)?;
                let bytes = super::b64_decode(&s).map_err(serde::de::Error::custom)?;
                if bytes.len() % $n != 0 {
                    return Err(serde::de::Error::custom("packed array has a partial element"));
                }
                Ok(bytes.chunks($n).map(|c| <$t>::from_le_bytes(c.try_into().unwrap())).collect())
            }
        }
    };
}

b64_array!(b64_u16, u16, 2);
b64_array!(b64_i16, i16, 2);
b64_array!(b64_f32, f32, 4);

#[cfg(test)]
mod proptests;

#[cfg(test)]
mod tests {
    use super::*;

    fn info(combos: Vec<u16>, reach: Vec<f32>, strategy: Vec<f32>, ev: Vec<f32>) -> NodeInfo {
        NodeInfo {
            player: 0,
            actions: vec![Action::Check, Action::Raise(300)],
            combos,
            strategy,
            ev,
            reach,
            reach_fraction: [1.0, 1.0],
            pot: 600,
            invest: [0, 0],
        }
    }

    #[test]
    fn base64_round_trips() {
        for len in 0..10 {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            assert_eq!(b64_decode(&b64_encode(&bytes)).unwrap(), bytes);
        }
        assert_eq!(b64_encode(b"Man"), "TWFu");
        assert_eq!(b64_encode(b"Ma"), "TWE=");
        assert!(b64_decode("TW?u").is_err());
    }

    #[test]
    fn node_hands_round_trip_and_keep() {
        let combos = vec![0u16, 5, 77, 1300];
        let reach = vec![1.0, 0.0, 0.25, 0.5];
        // Action-major: check for each hand, then bet.
        let strategy = vec![0.3, 1.0, 0.0, 0.75, 0.7, 0.0, 1.0, 0.25];
        let ev = vec![120.0, -5.5, 3000.0, 0.0, 130.0, -50.0, 2999.0, 10.0];
        let i = info(combos, reach, strategy, ev);
        let hands = NodeHands::from_info(&i, &[]);
        assert_eq!(hands.combos, vec![0, 77, 1300], "zero reach dropped");
        let kept = NodeHands::from_info(&i, &[5]);
        assert_eq!(kept.combos, vec![0, 5, 77, 1300], "an actual hand is kept");
        let json = serde_json::to_string(&kept).unwrap();
        let back: NodeHands = serde_json::from_str(&json).unwrap();
        assert_eq!(back, kept);
        assert!((back.freq(0, 0) - 0.3).abs() < 1e-4);
        assert!((back.ev(2, 0) - 3000.0).abs() < 0.1);
        assert!((back.ev(1, 1) + 50.0).abs() < 0.1);
    }

    /// The grid's class strategies, weighted by their combos, add up to the
    /// whole-range frequencies (the review's chart and its numbers agree).
    #[test]
    fn classes_add_up_to_the_range() {
        let combos: Vec<u16> = (0..1326u16).step_by(7).collect();
        let n = combos.len();
        let reach: Vec<f32> = (0..n).map(|h| ((h * 13) % 10) as f32 / 9.0).collect();
        let mut strategy = vec![0f32; 2 * n];
        for h in 0..n {
            let p = ((h * 31) % 100) as f32 / 99.0;
            strategy[h] = p;
            strategy[n + h] = 1.0 - p;
        }
        let ev: Vec<f32> = (0..2 * n).map(|k| (k % 17) as f32 * 10.0).collect();
        let node = LineNode {
            history_index: 0,
            seat: 0,
            player: 0,
            actions: vec![Action::Check, Action::Raise(300)],
            labels: vec!["Check".into(), "Bet".into()],
            taken: Some(0),
            pot: 600,
            to_call: 0,
            history: String::new(),
            hands: NodeHands::from_info(&info(combos, reach, strategy, ev), &[]),
            ranges: Vec::new(),
            reach_fraction: vec![1.0, 1.0],
            resolved: false,
            exploitability_pct: 0.3,
            solver: None,
            notes: Vec::new(),
        };
        let classes = node.class_strategies(&[]);
        let total: f32 = classes.iter().flatten().map(|c| c.combos).sum();
        let range = node.range_strategy();
        for a in 0..2 {
            let from_grid: f32 = classes.iter().flatten().map(|c| c.combos * c.freq[a]).sum::<f32>() / total;
            assert!((from_grid as f64 - range[a]).abs() < 1e-4, "action {a}: {from_grid} vs {}", range[a]);
        }
        // A class's mix is the reach-weighted mix of its combo rows.
        for (g, c) in classes.iter().enumerate() {
            let Some(c) = c else { continue };
            let rows = node.combo_rows(g);
            let w: f32 = rows.iter().map(|r| r.reach).sum();
            assert!((w - c.combos).abs() < 1e-4);
            for a in 0..2 {
                let f: f32 = rows.iter().map(|r| r.reach * r.mix[a]).sum::<f32>() / w;
                assert!((f - c.freq[a]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn notation_and_sparse_ranges() {
        let mut w = vec![0f32; NUM_COMBOS];
        for c in HandClass::from_grid_index(0).combos() {
            w[c] = 1.0; // AA
        }
        for c in HandClass::from_grid_index(1).combos() {
            w[c] = 0.5; // AKs
        }
        assert_eq!(range_notation(&w, &[]), "AA,AKs:0.50");
        let s = SparseRange::from_dense(&w);
        assert_eq!(s.combos.len(), 10);
        assert_eq!(s.to_dense(), w);
        let back: SparseRange = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back, s);
    }
}
