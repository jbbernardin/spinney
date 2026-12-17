use crate::{Error, Flat, Model, Predictor, Ranked, Scorer};
use std::{hint::black_box, time::Instant};

/// Most calibration rows scored per timed sample. Larger sets are strided.
const MAX_ROWS: usize = 256;
/// Approximate predictions per engine in each timed sample.
const CALLS_PER_SAMPLE: usize = 256;
/// Timed samples per engine. Odd, so the median is a single sample.
const SAMPLES: usize = 9;

/// The engine retained after calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// Adjacent sibling pairs.
    Flat,
    /// Multiword leaf masks.
    Scorer,
    /// Exact feature ranks and interleaved tree traversal.
    Ranked,
}

/// A loaded engine, used both for timing candidates and for the winner.
#[derive(Debug)]
enum Selected {
    Flat(Flat),
    Scorer(Scorer),
    Ranked(Ranked),
}

impl Selected {
    fn engine(&self) -> Engine {
        match self {
            Self::Flat(_) => Engine::Flat,
            Self::Scorer(_) => Engine::Scorer,
            Self::Ranked(_) => Engine::Ranked,
        }
    }
}

/// Selects one of [`crate::Flat`], [`crate::Scorer`] and [`crate::Ranked`] at load time.
///
/// Supply representative calibration rows independent of the evaluation set.
/// The choice can vary with system load. Only the winner is retained.
/// Prediction performs no timing or allocation.
///
/// ```
/// use spinney::{Calibrated, Predictor};
///
/// let text = std::fs::read_to_string("tests/fixtures/binary_basic/model.txt")?;
/// let model = Calibrated::new(&text, &[&[0.3, -0.5, 1.2, 0.7]])?;
/// let probability = model.predict(&[1.0, 0.0, -0.5, 0.2])?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct Calibrated {
    selected: Selected,
}

impl Calibrated {
    /// Compare median times over repeated warm samples, rotating engine order
    /// on a bounded subset of rows. Empty calibration prefers [`Engine::Flat`].
    ///
    /// Every calibration row is validated, including unused columns. Each
    /// timed sample scores the bounded row subset with
    /// [`std::hint::black_box`], and the engine with the strictly lowest
    /// median wins. Ties keep the earlier of Flat, Scorer and Ranked.
    /// [`crate::Ranked`] is only timed when it uses its rank layout, since
    /// otherwise it delegates to another engine. If a valid model exceeds the
    /// limits of Flat and Scorer, Ranked is selected because it always loads.
    ///
    /// Returns [`Error::Model`] for malformed or unsupported models and
    /// [`Error::RowWidthMismatch`] for any incorrect width, even outside the sample.
    pub fn new(text: &str, rows: &[&[f64]]) -> Result<Self, Error> {
        if rows.is_empty() {
            let selected = if let Ok(flat) = text.parse::<Flat>() {
                Selected::Flat(flat)
            } else if let Ok(scorer) = text.parse::<Scorer>() {
                Selected::Scorer(scorer)
            } else {
                Selected::Ranked(text.parse::<Ranked>()?)
            };
            return Ok(Self { selected });
        }

        let model = text.parse::<Model>()?;
        let width = model.feature_names.len();
        if let Some(row) = rows.iter().find(|row| row.len() != width) {
            return Err(Error::row_width(width, row.len()));
        }
        let ranked = Ranked::try_compact(&model);
        drop(model);
        let mut candidates = Vec::with_capacity(3);
        if let Ok(flat) = text.parse::<Flat>() {
            candidates.push(Selected::Flat(flat));
        }
        if let Ok(scorer) = text.parse::<Scorer>() {
            candidates.push(Selected::Scorer(scorer));
        }
        if let Some(ranked) = ranked {
            candidates.push(Selected::Ranked(ranked));
        } else if candidates.is_empty() {
            candidates.push(Selected::Ranked(text.parse::<Ranked>()?));
        }

        let winner = fastest(&candidates, rows);
        let selected = candidates.swap_remove(winner);
        Ok(Self { selected })
    }

    /// Report the engine selected at construction.
    pub fn engine(&self) -> Engine {
        self.selected.engine()
    }
}

/// Return the index of the candidate with the strictly lowest median sample
/// time, preferring earlier candidates on ties. Fewer than two candidates are
/// not timed.
fn fastest(candidates: &[Selected], rows: &[&[f64]]) -> usize {
    let count = candidates.len();
    if count < 2 {
        return 0;
    }
    let stride = rows.len().div_ceil(MAX_ROWS);
    let sample: Vec<&[f64]> = rows.iter().step_by(stride).copied().collect();
    let passes = CALLS_PER_SAMPLE.div_ceil(sample.len());

    for candidate in candidates {
        run(candidate, &sample, passes);
    }

    let mut times = vec![Vec::with_capacity(SAMPLES); count];
    for round in 0..SAMPLES {
        // Rotate which engine runs first so order effects are shared.
        for offset in 0..count {
            let index = (round + offset) % count;
            times[index].push(run(&candidates[index], &sample, passes));
        }
    }

    // `min_by_key` returns the first minimum, so earlier candidates win ties.
    times
        .iter_mut()
        .map(|samples| {
            samples.sort_unstable();
            samples[SAMPLES / 2]
        })
        .enumerate()
        .min_by_key(|&(_, median)| median)
        .map_or(0, |(index, _)| index)
}

/// Score every sampled row `passes` times and return elapsed nanoseconds.
fn run(engine: &Selected, rows: &[&[f64]], passes: usize) -> u128 {
    let start = Instant::now();
    for _ in 0..passes {
        for &row in rows {
            let score = black_box(engine.predict_raw(black_box(row)));
            debug_assert!(score.is_ok(), "calibration widths were validated");
        }
    }
    start.elapsed().as_nanos()
}

impl Predictor for Selected {
    #[inline]
    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error> {
        match self {
            Self::Flat(engine) => engine.predict_raw(row),
            Self::Scorer(engine) => engine.predict_raw(row),
            Self::Ranked(engine) => engine.predict_raw(row),
        }
    }

    #[inline]
    fn predict(&self, row: &[f64]) -> Result<f64, Error> {
        match self {
            Self::Flat(engine) => engine.predict(row),
            Self::Scorer(engine) => engine.predict(row),
            Self::Ranked(engine) => engine.predict(row),
        }
    }
}

impl Predictor for Calibrated {
    /// Validate the row width and sum leaf values in tree order.
    #[inline]
    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error> {
        self.selected.predict_raw(row)
    }

    /// Apply the model objective once to the raw score.
    #[inline]
    fn predict(&self, row: &[f64]) -> Result<f64, Error> {
        self.selected.predict(row)
    }
}
