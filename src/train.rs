//! The encoder: initialization, progressive growth, LR schedule, early stop.

use crate::config::FitConfig;
use crate::engine::{Backend, StepParams};
use crate::gaussians::{Gaussians, gaussians_for_bpp};
use crate::image_io::ImageF32;
use anyhow::{Result, ensure};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

/// Progress reported to a callback (console printer, live viewer).
#[derive(Clone, Debug)]
pub enum Event {
    Eval { step: usize, n: usize, psnr: f64, ssim: f64, secs: f64 },
    Grow { step: usize, added: usize, n: usize },
    Decay { step: usize, lr_scale: f32 },
    Level { step: usize, width: u32, height: u32 },
    /// Dead Gaussians (in no top-K since the last check) moved to high-error spots.
    Relocate { step: usize, moved: usize, n: usize },
    /// A parameter snapshot (only when `snapshot_every` > 0).
    Snapshot { step: usize, gaussians: Gaussians },
}

pub struct FitResult {
    pub gaussians: Gaussians,
    pub steps: usize,
    pub psnr: f64,
    pub ssim: f64,
    pub secs: f64,
}

#[derive(Default)]
pub struct FitHooks<'a> {
    pub on_event: Option<&'a mut dyn FnMut(&Event)>,
    /// Send `Event::Snapshot` every this many steps (0 = never).
    pub snapshot_every: usize,
    /// Polled each step; return true to stop early.
    pub should_stop: Option<&'a dyn Fn() -> bool>,
}

pub fn target_count(cfg: &FitConfig, img: &ImageF32) -> Result<usize> {
    let n = match (cfg.num_gaussians, cfg.bpp) {
        (Some(n), _) => n,
        (None, Some(bpp)) => gaussians_for_bpp(bpp, img.width, img.height, img.channels, &cfg.bits),
        (None, None) => 10000,
    };
    ensure!(n > 0, "Gaussian count is 0 (bitrate too low for this image?)");
    Ok(n)
}

/// Fit Gaussians to `img` on `backend`.
pub fn fit(backend: &mut dyn Backend, img: &ImageF32, cfg: &FitConfig, mut hooks: FitHooks) -> Result<FitResult> {
    cfg.bits.validate()?;
    let n_total = target_count(cfg, img)?;
    let start = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let emit = |e: Event, hooks: &mut FitHooks| {
        if let Some(f) = hooks.on_event.as_mut() {
            f(&e);
        }
    };

    let use_coarse = cfg.coarse_steps > 0 && img.width >= 64 && img.height >= 64;
    let mut levels = vec![img.clone()];
    if use_coarse {
        levels.push(img.downsample2());
    }
    backend.set_targets(&levels);
    // Growth and relocation compare renders against blurred targets.
    let blurred: Vec<ImageF32> = levels.iter().map(crate::init::growth_target).collect();

    let n0 = if cfg.progressive { ((cfg.initial_ratio as f64 * n_total as f64).ceil() as usize).clamp(1, n_total) } else { n_total };
    let init_level = if use_coarse { &levels[1] } else { &levels[0] };
    let mut g = crate::init::init_gaussians(init_level, n0, cfg.init_scale, cfg.init_random_ratio, &mut rng);
    // Positions are normalized and scales are in full-resolution pixels.
    g.width = img.width;
    g.height = img.height;
    backend.set_gaussians(&g);
    let mut count = n0;

    let max_steps = cfg.effective_max_steps();
    let add_per = if cfg.progressive && cfg.add_times > 0 { (n_total - n0).div_ceil(cfg.add_times) } else { 0 };
    let base_lr = [cfg.pos_lr, cfg.scale_lr, cfg.rot_lr, cfg.feat_lr];
    let mut lr_scale = 1.0f32;
    let (mut best_psnr, mut best_ssim) = (0.0f64, 0.0f64);
    let mut no_improve = 0usize;
    let mut decays = 0usize;
    let (mut last_psnr, mut last_ssim) = (0.0, 0.0);
    let mut level = if use_coarse { 1 } else { 0 };
    if use_coarse {
        emit(Event::Level { step: 0, width: levels[1].width, height: levels[1].height }, &mut hooks);
    }
    let mut step = 0usize;
    let mut forced_growth = false;
    // Step at which top-K hit counting last restarted (set_gaussians resets it).
    let mut hits_since = 0usize;
    let relocate_until = (cfg.relocate_until as f64 * max_steps as f64) as usize;

    let grow = |backend: &mut dyn Backend, count: &mut usize, add: usize, level: usize, rng: &mut ChaCha8Rng| {
        let mut cur = backend.gaussians();
        let lv = &levels[level];
        let view = crate::engine::View::resized(img.width, img.height, lv.width, lv.height).with_pixel_center(cfg.pixel_center);
        let r = backend.render(&view, &Default::default());
        let mut new = crate::init::grow_gaussians(&blurred[level], &r.image, add, cfg.init_scale, rng);
        new.width = img.width;
        new.height = img.height;
        let added = new.len();
        cur.append(&new);
        backend.set_gaussians(&cur); // also resets Adam (reference quirk Q4)
        *count += added;
        added
    };

    while step < max_steps {
        step += 1;
        if level == 1 && step > cfg.coarse_steps {
            level = 0;
            emit(Event::Level { step, width: img.width, height: img.height }, &mut hooks);
        }
        let lr = base_lr.map(|l| l * lr_scale);
        backend.step(&StepParams {
            lr,
            level,
            l1: cfg.l1_weight,
            l2: cfg.l2_weight,
            ssim: cfg.ssim_weight,
            quantize: if cfg.quantize { Some(cfg.bits) } else { None },
            pixel_center: cfg.pixel_center,
        });

        let elapsed = start.elapsed().as_secs_f64();
        // Time budget: once 75% is used, add whatever Gaussians are still missing.
        if let Some(b) = cfg.time_budget {
            if count < n_total && elapsed > 0.75 * b && !forced_growth {
                forced_growth = true;
                let missing = n_total - count;
                let added = grow(backend, &mut count, missing, level, &mut rng);
                hits_since = step;
                emit(Event::Grow { step, added, n: count }, &mut hooks);
            }
        }
        if cfg.progressive && count < n_total && step % cfg.add_steps == 0 {
            let add = add_per.min(n_total - count);
            let added = grow(backend, &mut count, add, level, &mut rng);
            hits_since = step;
            emit(Event::Grow { step, added, n: count }, &mut hooks);
            if count >= n_total {
                // The plateau schedule restarts once all Gaussians exist.
                no_improve = 0;
                best_psnr = 0.0;
                best_ssim = 0.0;
            }
        }
        if cfg.relocate_every > 0 && step % cfg.relocate_every == 0 && step <= relocate_until && step >= hits_since + cfg.relocate_every {
            let hits = backend.take_hits();
            hits_since = step;
            let dead: Vec<usize> = (0..hits.len()).filter(|&i| hits[i] == 0).collect();
            if !dead.is_empty() {
                let lv = &levels[level];
                let view = crate::engine::View::resized(img.width, img.height, lv.width, lv.height).with_pixel_center(cfg.pixel_center);
                let r = backend.render(&view, &Default::default());
                let mut new = crate::init::grow_gaussians(&blurred[level], &r.image, dead.len(), cfg.init_scale, &mut rng);
                new.width = img.width;
                new.height = img.height;
                let moved = new.len().min(dead.len());
                backend.relocate(&dead[..moved], &new);
                emit(Event::Relocate { step, moved, n: count }, &mut hooks);
            }
        }
        if hooks.snapshot_every > 0 && step % hooks.snapshot_every == 0 {
            let gs = backend.gaussians();
            emit(Event::Snapshot { step, gaussians: gs }, &mut hooks);
        }
        let mut stop = hooks.should_stop.map(|f| f()).unwrap_or(false);
        if let Some(b) = cfg.time_budget {
            if start.elapsed().as_secs_f64() >= b {
                stop = true;
            }
        }
        if step % cfg.eval_steps == 0 || step == max_steps || stop {
            let (psnr, ssim) = backend.eval(0, cfg.pixel_center);
            last_psnr = psnr;
            last_ssim = ssim;
            emit(Event::Eval { step, n: count, psnr, ssim, secs: start.elapsed().as_secs_f64() }, &mut hooks);
            if count >= n_total {
                if let Some(t) = cfg.target_psnr {
                    if psnr >= t {
                        stop = true;
                    }
                }
                if cfg.lr_schedule && level == 0 {
                    // Reference rule: both PSNR and SSIM must improve (quirk Q6).
                    if psnr > best_psnr + 100.0 * cfg.decay_threshold && ssim > best_ssim + cfg.decay_threshold {
                        best_psnr = psnr;
                        best_ssim = ssim;
                        no_improve = 0;
                    } else {
                        no_improve += cfg.eval_steps;
                    }
                    if no_improve >= cfg.check_decay_steps {
                        if decays >= cfg.max_decay_times {
                            stop = true;
                        } else {
                            decays += 1;
                            lr_scale /= cfg.decay_ratio;
                            no_improve = 0;
                            emit(Event::Decay { step, lr_scale }, &mut hooks);
                        }
                    }
                }
            }
        }
        if stop {
            break;
        }
    }
    if count < n_total {
        // Stopped while still growing: add the rest so the file has the requested N.
        let missing = n_total - count;
        let added = grow(backend, &mut count, missing, 0, &mut rng);
        emit(Event::Grow { step, added, n: count }, &mut hooks);
        let (psnr, ssim) = backend.eval(0, cfg.pixel_center);
        last_psnr = psnr;
        last_ssim = ssim;
    }
    backend.sync();
    let gaussians = backend.gaussians();
    Ok(FitResult { gaussians, steps: step, psnr: last_psnr, ssim: last_ssim, secs: start.elapsed().as_secs_f64() })
}
