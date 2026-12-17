//! `poker-trainer`: NLHE trainer with a desktop GUI.

use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use poker_trainer::{charts_cmd, selfplay, App};
use std::path::Path;
use trainer::{Session, TrainerConfig};

const DEFAULT_CONFIG: &str = "poker-trainer.toml";

#[derive(Parser)]
#[command(
    name = "poker-trainer",
    version,
    about = "Play NLHE hands against AI styles and check your decisions with a solver"
)]
struct Cli {
    /// Config file (default: ./poker-trainer.toml if it exists).
    #[arg(short, long, global = true)]
    config: Option<String>,
    /// Random seed for reproducible hands.
    #[arg(long, global = true)]
    seed: Option<u64>,
    /// Don't save this session (or offer to continue saved ones).
    #[arg(long, global = true)]
    no_save: bool,
    #[command(subcommand)]
    command: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Open the app (default).
    Play,
    /// Open the solver study mode directly.
    Study,
    /// Write a config file with all settings and their defaults.
    InitConfig {
        /// Output path.
        #[arg(default_value = DEFAULT_CONFIG)]
        path: String,
    },
    /// Convert a preflop range collection into a chart file (set it as
    /// charts_hu / charts_6max / charts_9max in the config to use it).
    ImportCharts {
        /// Directory with the ranges.
        dir: String,
        /// "lines" (one file per decision, named by the line) or "tree"
        /// (leaf directories with *_range.txt files).
        #[arg(long, default_value = "lines")]
        format: String,
        /// Table size the ranges are for.
        #[arg(long, default_value_t = 6)]
        players: usize,
        /// Raises of at least this many big blinds count as all-in.
        #[arg(long, default_value_t = 90.0)]
        allin_bb: f64,
        /// Output chart file.
        #[arg(short, long, default_value = "charts.txt")]
        out: String,
    },
    /// Headless: play hands with a scripted hero and print the solver review
    /// (useful to check performance on your machine).
    Selfplay {
        /// Hands that reach the flop to play.
        #[arg(long, default_value_t = 3)]
        hands: usize,
        /// Opponent style (or "random").
        #[arg(long)]
        style: Option<String>,
    },
}

fn load_config(cli: &Cli) -> Result<(TrainerConfig, String)> {
    let path = cli.config.clone().unwrap_or_else(|| DEFAULT_CONFIG.to_string());
    let mut cfg = if Path::new(&path).exists() {
        TrainerConfig::load(&path).map_err(|e| anyhow!(e))?
    } else if cli.config.is_some() {
        return Err(anyhow!("config file {path} not found"));
    } else {
        TrainerConfig::default()
    };
    if cli.seed.is_some() {
        cfg.seed = cli.seed;
    }
    Ok((cfg, path))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.command {
        Some(Cmd::InitConfig { path }) => {
            if Path::new(path).exists() {
                return Err(anyhow!("{path} already exists"));
            }
            std::fs::write(path, TrainerConfig::default().to_toml())?;
            println!("Wrote {path}");
            Ok(())
        }
        Some(Cmd::ImportCharts { dir, format, players, allin_bb, out }) => {
            charts_cmd::import(dir, format, *players, *allin_bb, out)
        }
        Some(Cmd::Selfplay { hands, style }) => {
            let (mut cfg, _) = load_config(&cli)?;
            if let Some(s) = style {
                cfg.opponent = s.clone();
            }
            selfplay::run(cfg, *hands)
        }
        Some(Cmd::Play) | None | Some(Cmd::Study) => {
            let (cfg, path) = load_config(&cli)?;
            let mut app = App::new(Session::new(cfg).map_err(|e| anyhow!(e))?, path);
            let save = !cli.no_save && app.session.config.save_sessions;
            if let Some(root) = app.session.config.sessions_root().filter(|_| save) {
                app.enable_saving(root);
            }
            if matches!(cli.command, Some(Cmd::Study)) {
                app.open_study();
            } else if !app.sessions.is_empty() {
                // Offer to continue a saved session.
                app.open_sessions();
            }
            run(app)
        }
    }
}

fn run(app: App) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Poker Trainer")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([1000.0, 640.0]),
        ..Default::default()
    };
    eframe::run_native("Poker Trainer", options, Box::new(|_cc| Ok(Box::new(app))))
        .map_err(|e| anyhow!("couldn't open the window: {e}"))
}
