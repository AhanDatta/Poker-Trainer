//! The `solve-preflop` command.

use anyhow::{anyhow, Context, Result};
use preflop::generate::{self, Job};
use preflop::{GameSpec, Limp, Realization};
use std::path::Path;

/// Most deals `--deals` accepts, in millions.
pub const MAX_MILLION_DEALS: f64 = 100_000.0;

/// Settings of `solve-preflop`.
pub struct Settings<'a> {
    pub players: usize,
    pub stack_bb: f64,
    /// Percent of the pot.
    pub rake_pct: f64,
    pub rake_cap_bb: f64,
    /// Millions of deals.
    pub million_deals: f64,
    /// 0 = every core.
    pub threads: usize,
    pub seed: u64,
    pub cold_callers: usize,
    /// `"sb"` or `"never"`; `None`: sb heads-up, never otherwise.
    pub limp: Option<&'a str>,
    /// A factors file, or the built-in measured factors.
    pub factors: Option<&'a str>,
    pub out: &'a str,
}

/// Checks the settings and reads the factors. Errors on bad settings or an
/// unreadable or invalid factors file.
pub fn job(s: &Settings) -> Result<Job> {
    if !(0.0..=MAX_MILLION_DEALS).contains(&s.million_deals) {
        return Err(anyhow!("--deals {}: millions of deals, from 0 to {MAX_MILLION_DEALS}", s.million_deals));
    }
    let mut spec =
        GameSpec::new(s.players).with_stack(s.stack_bb).with_rake(s.rake_pct / 100.0, s.rake_cap_bb);
    spec.rules.max_cold_callers = s.cold_callers;
    spec.rules.limp = match s.limp {
        None if s.players == 2 => Limp::SmallBlind,
        None | Some("never") => Limp::Never,
        Some("sb") => Limp::SmallBlind,
        Some(other) => return Err(anyhow!("--limp {other}: sb or never")),
    };
    spec.validate().map_err(|e| anyhow!(e))?;
    let (factors, factors_name) = match s.factors {
        Some(path) => {
            let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
            (Realization::parse(&text).map_err(|e| anyhow!("{path}: {e}"))?, path.to_string())
        }
        None => (Realization::builtin(), Realization::BUILTIN_NAME.to_string()),
    };
    let threads =
        if s.threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { s.threads };
    Ok(Job {
        spec,
        factors,
        factors_name,
        deals: (s.million_deals * 1e6).round() as u64,
        threads,
        seed: s.seed,
    })
}

/// Makes sure the charts can be written before minutes of solving, by opening
/// the file (an existing one stays as it is).
fn check_output(path: &Path) -> Result<()> {
    let new = !path.exists();
    let mut open = std::fs::OpenOptions::new();
    open.write(true).create(true).truncate(false);
    open.open(path).with_context(|| format!("writing {}", path.display()))?;
    if new {
        let _ = std::fs::remove_file(path);
    }
    Ok(())
}

/// Solves the preflop game with the model and writes its charts.
pub fn run(s: &Settings) -> Result<()> {
    let job = job(s)?;
    check_output(Path::new(s.out))?;
    println!(
        "Solving {}-handed preflop, {}bb, rake {}% capped at {}bb, {} million deals on {} threads...",
        s.players, s.stack_bb, s.rake_pct, s.rake_cap_bb, s.million_deals, job.threads
    );
    let out = generate::solve(&job, |p| {
        let left = job.deals.saturating_sub(p.deals) as f64;
        let eta = if p.deals > 0 { p.seconds / p.deals as f64 * left } else { 0.0 };
        println!("  {:>6.1}M deals, {:>6.0} s (about {:.0} s left)", p.deals as f64 / 1e6, p.seconds, eta);
    })
    .map_err(|e| anyhow!(e))?;
    let header = generate::header(&job, &out);
    println!("{header}");
    std::fs::write(s.out, out.charts.to_text(&header)).with_context(|| format!("writing {}", s.out))?;
    println!("Wrote {} spots to {}", out.charts.charts.len(), s.out);
    Ok(())
}

#[cfg(test)]
mod tests;
