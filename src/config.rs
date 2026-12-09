//! Fitting hyperparameters. Defaults equal the reference `cfgs/default.yaml`;
//! presets only change how long and at which resolution the fit runs.

use crate::gaussians::Bits;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Preset {
    /// ~2000 steps, half-resolution warm-up. Default.
    Fast,
    /// ~5000 steps, half-resolution warm-up.
    Balanced,
    /// The reference schedule (10000 steps, full resolution throughout).
    Quality,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct FitConfig {
    /// Gaussian count. When `None`, derived from `bpp`.
    pub num_gaussians: Option<usize>,
    /// Target bits per pixel (paper accounting, Gaussians only).
    pub bpp: Option<f64>,

    pub max_steps: usize,
    /// Initial standard deviation in pixels (scale starts at 1/init_scale).
    pub init_scale: f32,
    pub init_random_ratio: f32,

    pub l1_weight: f32,
    pub l2_weight: f32,
    pub ssim_weight: f32,

    pub pos_lr: f32,
    pub scale_lr: f32,
    pub rot_lr: f32,
    pub feat_lr: f32,

    pub eval_steps: usize,
    pub decay_ratio: f32,
    pub check_decay_steps: usize,
    pub max_decay_times: usize,
    pub decay_threshold: f64,
    pub lr_schedule: bool,

    pub progressive: bool,
    pub initial_ratio: f32,
    pub add_steps: usize,
    pub add_times: usize,
    pub post_min_steps: usize,

    /// Train at half resolution until this step (0 = never).
    pub coarse_steps: usize,

    /// Every this many steps, move Gaussians that were in no pixel's top-K since the
    /// previous check to high-error spots (0 = never; not in the reference).
    pub relocate_every: usize,
    /// Last step (as a fraction of the step count) at which relocation happens.
    pub relocate_until: f32,

    /// STE quantization during training.
    pub quantize: bool,
    pub bits: Bits,

    /// Evaluate Gaussians at pixel centers instead of the reference's integer
    /// pixel coordinates (quirk Q1).
    pub pixel_center: bool,

    pub seed: u64,

    /// Stop after this many seconds (Gaussians still being added are added at
    /// once when 75% of the budget is used).
    pub time_budget: Option<f64>,
    /// Stop as soon as an eval reaches this PSNR (dB), once all Gaussians exist.
    pub target_psnr: Option<f64>,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            num_gaussians: None,
            bpp: None,
            max_steps: 10000,
            init_scale: 5.0,
            init_random_ratio: 0.3,
            l1_weight: 1.0,
            l2_weight: 0.0,
            ssim_weight: 0.1,
            pos_lr: 5e-4,
            scale_lr: 2e-3,
            rot_lr: 2e-3,
            feat_lr: 5e-3,
            eval_steps: 100,
            decay_ratio: 10.0,
            check_decay_steps: 1000,
            max_decay_times: 1,
            decay_threshold: 1e-3,
            lr_schedule: true,
            progressive: true,
            initial_ratio: 0.5,
            add_steps: 500,
            add_times: 4,
            post_min_steps: 3000,
            coarse_steps: 0,
            relocate_every: 0,
            relocate_until: 0.8,
            quantize: false,
            bits: Bits::default(),
            pixel_center: false,
            seed: 123,
            time_budget: None,
            target_psnr: None,
        }
    }
}

impl FitConfig {
    pub fn preset(p: Preset) -> Self {
        let mut c = Self::default();
        c.apply_preset(p);
        c
    }

    pub fn apply_preset(&mut self, p: Preset) {
        match p {
            Preset::Quality => {
                self.max_steps = 10000;
                self.add_steps = 500;
                self.add_times = 4;
                self.post_min_steps = 3000;
                self.coarse_steps = 0;
                self.check_decay_steps = 1000;
                self.relocate_every = 100;
            }
            Preset::Balanced => {
                self.max_steps = 5000;
                self.add_steps = 400;
                self.add_times = 4;
                self.post_min_steps = 2000;
                self.coarse_steps = 800;
                self.check_decay_steps = 600;
                self.relocate_every = 100;
            }
            Preset::Fast => {
                self.max_steps = 2000;
                self.add_steps = 200;
                self.add_times = 4;
                self.post_min_steps = 1000;
                self.coarse_steps = 400;
                self.check_decay_steps = 400;
                self.relocate_every = 100;
            }
        }
    }

    /// Total steps once progressive growth is taken into account.
    pub fn effective_max_steps(&self) -> usize {
        if self.progressive {
            self.max_steps.max(self.add_steps * self.add_times + self.post_min_steps)
        } else {
            self.max_steps
        }
    }

    pub fn load_toml(path: &std::path::Path) -> anyhow::Result<Self> {
        let s = std::fs::read_to_string(path)?;
        Ok(toml::from_str(&s)?)
    }
}
