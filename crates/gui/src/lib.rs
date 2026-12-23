//! `poker-trainer`: NLHE trainer with a desktop GUI.
//!
//! Play hands against AI styles, get every postflop decision reviewed by a
//! solver (with an interactive strategy grid per decision, for you and your
//! opponents), export hands for review, and browse solver strategies in
//! study mode.

pub mod app;
pub mod charts_cmd;
pub mod export_cmd;
pub mod history;
pub mod review;
mod score;
pub mod selfplay;
pub mod setup;
pub mod sizes;
pub mod solve_preflop_cmd;
pub mod strategy;
pub mod study;
mod table;
pub mod theme;
pub mod widgets;

#[cfg(test)]
mod proptests;

pub use app::{App, Screen};
