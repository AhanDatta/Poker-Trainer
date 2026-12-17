//! Plays hands with a scripted hero until one has a solver review, then
//! prints its Markdown export (`cargo run --release -p trainer --example
//! export -- [seed] [players]`).

use holdem::{Action, Street};
use trainer::{Session, StepResult, TrainerConfig};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let seed = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);
    let players = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2);
    let mut cfg = TrainerConfig { players, seed: Some(seed), ..TrainerConfig::default() };
    cfg.solver.flop_mode = trainer::FlopMode::Fast;
    let mut session = Session::new(cfg).expect("config");
    loop {
        let mut hand = session.new_hand();
        while hand.run_until_hero() == StepResult::HeroToAct {
            let acts = hand.hero_actions();
            let roll = hand.current_roll().unwrap();
            let raise = acts.iter().copied().find(|a| matches!(a, Action::Raise(_)));
            let passive = acts.iter().copied().find(|a| matches!(a, Action::Check | Action::Call));
            let pick =
                if hand.state.street != Street::Preflop && roll < 40 { raise.or(passive) } else { passive };
            hand.hero_act(pick.unwrap_or(acts[0])).unwrap();
        }
        if let Some(r) = hand.review() {
            while !r.is_finished() {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if !r.status().decisions.is_empty() {
                println!("{}", trainer::export::hand_markdown(&hand, &session.config));
                return;
            }
        }
        session.finish_hand(hand);
    }
}
