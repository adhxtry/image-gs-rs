//! Random-access sampling: the texture use case. A tile index (CSR lists of the
//! Gaussians touching each 16×16 tile) lets any UV be evaluated by walking one list.

use crate::engine::{Projected, TileBins, TopK, View, bin_tiles, project_one, sigma_at};
use crate::gaussians::{EPS, Gaussians, TILE};
use rayon::prelude::*;

pub struct Sampler {
    g: Gaussians,
    view: View,
    proj: Vec<Projected>,
    bins: TileBins,
}

/// One pixel's contributors: (Gaussian id, α, normalized weight).
pub type Contributors = Vec<(u32, f32, f32)>;

impl Sampler {
    pub fn new(g: &Gaussians, pixel_center: bool) -> Self {
        let view = View::identity(g.width, g.height).with_pixel_center(pixel_center);
        let proj: Vec<Projected> = (0..g.len())
            .map(|i| project_one([g.xy[2 * i], g.xy[2 * i + 1]], [g.scale[2 * i], g.scale[2 * i + 1]], g.rot[i], g.width, g.height, &view))
            .collect();
        let bins = bin_tiles(&proj, &view);
        Self { g: g.clone(), view, proj, bins }
    }

    /// Index size in bytes (offsets + ids as stored u32).
    pub fn index_bytes(&self) -> usize {
        4 * (self.bins.offsets.len() + self.bins.ids.len())
    }

    /// Mean list length per tile (Gaussians read per sample).
    pub fn mean_reads(&self) -> f64 {
        self.bins.ids.len() as f64 / (self.bins.offsets.len() - 1).max(1) as f64
    }

    fn topk_at(&self, x: f32, y: f32) -> TopK {
        let mut tk = TopK::default();
        let (tx, ty) = self.view.tiles();
        if !(x >= 0.0 && y >= 0.0) {
            return tk;
        }
        let (ix, iy) = ((x / TILE as f32) as u32, (y / TILE as f32) as u32);
        if ix >= tx || iy >= ty {
            return tk;
        }
        let t = (iy * tx + ix) as usize;
        for &gid in &self.bins.ids[self.bins.offsets[t] as usize..self.bins.offsets[t + 1] as usize] {
            let p = &self.proj[gid as usize];
            let s = sigma_at(p.conic, p.xy[0] - x, p.xy[1] - y);
            if !(s >= 0.0) || !s.is_finite() {
                continue;
            }
            tk.insert((-s).exp(), gid as i32);
        }
        tk
    }

    /// Color at normalized `uv` (u = column, v = row, [0,1)), in reference pixel
    /// coordinates (sample point = u·W, v·H).
    pub fn sample(&self, u: f32, v: f32, out: &mut [f32]) {
        let x = u * self.g.width as f32;
        let y = v * self.g.height as f32;
        let tk = self.topk_at(x, y);
        let c = self.g.channels as usize;
        let d: f32 = tk.alpha[..tk.count].iter().sum::<f32>() + EPS;
        out.iter_mut().for_each(|o| *o = 0.0);
        for k in 0..tk.count {
            let g = tk.id[k] as usize;
            for ch in 0..c {
                out[ch] += tk.alpha[k] / d * self.g.feat[g * c + ch];
            }
        }
    }

    pub fn sample_many(&self, uv: &[[f32; 2]]) -> Vec<f32> {
        let c = self.g.channels as usize;
        let mut out = vec![0f32; uv.len() * c];
        out.par_chunks_mut(c).zip(uv).for_each(|(o, p)| self.sample(p[0], p[1], o));
        out
    }

    /// The Gaussians that make up output pixel (x, y), strongest first.
    pub fn contributors(&self, x: f32, y: f32) -> Contributors {
        let tk = self.topk_at(x, y);
        let d: f32 = tk.alpha[..tk.count].iter().sum::<f32>() + EPS;
        let mut v: Contributors = (0..tk.count).map(|k| (tk.id[k] as u32, tk.alpha[k], tk.alpha[k] / d)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }
}
