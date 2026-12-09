//! Gradient-guided initialization and error-guided growth sampling (CPU).

use crate::gaussians::Gaussians;
use crate::image_io::ImageF32;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

/// Sobel gradient magnitude per pixel, L2 across channels per direction.
pub fn gradient_magnitude(img: &ImageF32) -> Vec<f32> {
    let (w, h, c) = (img.width as isize, img.height as isize, img.channels as usize);
    let at = |x: isize, y: isize, ch: usize| -> f32 {
        let x = x.clamp(0, w - 1);
        let y = y.clamp(0, h - 1);
        img.data[((y * w + x) as usize) * c + ch]
    };
    let mut out = vec![0f32; (w * h) as usize];
    use rayon::prelude::*;
    out.par_chunks_mut(w as usize).enumerate().for_each(|(y, row)| {
        let y = y as isize;
        for x in 0..w {
            let (mut gx2, mut gy2) = (0f32, 0f32);
            for ch in 0..c {
                let gx = (at(x + 1, y - 1, ch) + 2.0 * at(x + 1, y, ch) + at(x + 1, y + 1, ch))
                    - (at(x - 1, y - 1, ch) + 2.0 * at(x - 1, y, ch) + at(x - 1, y + 1, ch));
                let gy = (at(x - 1, y + 1, ch) + 2.0 * at(x, y + 1, ch) + at(x + 1, y + 1, ch))
                    - (at(x - 1, y - 1, ch) + 2.0 * at(x, y - 1, ch) + at(x + 1, y - 1, ch));
                gx2 += gx * gx;
                gy2 += gy * gy;
            }
            row[x as usize] = gx2.sqrt().hypot(gy2.sqrt());
        }
    });
    out
}

/// Draw `n` distinct indices with probability proportional to `weights`
/// (Efraimidis–Spirakis: key = ln(u)/w, keep the n largest). Zero-weight entries
/// are only used, uniformly, when there are fewer than `n` positive ones.
pub fn sample_without_replacement(weights: &[f32], n: usize, rng: &mut ChaCha8Rng) -> Vec<usize> {
    let n = n.min(weights.len());
    if n == 0 {
        return Vec::new();
    }
    let mut keyed: Vec<(f32, usize)> = Vec::with_capacity(weights.len());
    let mut zeros = Vec::new();
    for (i, &w) in weights.iter().enumerate() {
        if w > 0.0 && w.is_finite() {
            let u: f32 = rng.random_range(f32::MIN_POSITIVE..1.0);
            keyed.push((u.ln() / w, i));
        } else {
            zeros.push(i);
        }
    }
    let mut out: Vec<usize>;
    if keyed.len() > n {
        keyed.select_nth_unstable_by(n - 1, |a, b| b.0.total_cmp(&a.0));
        out = keyed[..n].iter().map(|k| k.1).collect();
    } else {
        out = keyed.iter().map(|k| k.1).collect();
        let need = n - out.len();
        out.extend(sample_uniform(&zeros, need, rng));
    }
    out
}

/// `n` distinct elements of `pool`, uniformly.
pub fn sample_uniform(pool: &[usize], n: usize, rng: &mut ChaCha8Rng) -> Vec<usize> {
    let n = n.min(pool.len());
    let mut v = pool.to_vec();
    for i in 0..n {
        let j = rng.random_range(i..v.len());
        v.swap(i, j);
    }
    v.truncate(n);
    v
}

fn pixel_center(idx: usize, w: u32, h: u32) -> [f32; 2] {
    let (x, y) = (idx % w as usize, idx / w as usize);
    [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32]
}

/// Gradient-guided start: 30% uniform pixels, 70% drawn from |∇I|².
pub fn init_gaussians(img: &ImageF32, n: usize, init_scale: f32, random_ratio: f32, rng: &mut ChaCha8Rng) -> Gaussians {
    let (w, h, c) = (img.width, img.height, img.channels as usize);
    let npx = img.pixels();
    let n_rand = ((n as f32 * random_ratio).round() as usize).min(n);
    let n_grad = n - n_rand;

    let mut g = gradient_magnitude(img);
    let gmax = g.iter().cloned().fold(0f32, f32::max);
    if gmax > 0.0 {
        g.iter_mut().for_each(|v| *v = (*v / gmax) * (*v / gmax));
    }
    let all: Vec<usize> = (0..npx).collect();
    let mut idx = sample_uniform(&all, n_rand, rng);
    // More Gaussians than pixels: sampling w/o replacement inside each group caps at the pixel count.
    let mut rest = n_grad;
    while rest > 0 {
        let take = rest.min(npx);
        idx.extend(sample_without_replacement(&g, take, rng));
        rest -= take;
    }
    while idx.len() < n {
        idx.push(rng.random_range(0..npx));
    }

    let mut out = Gaussians::new(w, h, c as u32);
    let s = 1.0 / init_scale;
    for &i in &idx {
        out.push(pixel_center(i, w, h), [s, s], 0.0, &img.data[i * c..(i + 1) * c]);
    }
    out
}

/// The blurred target that growth compares the render against.
pub fn growth_target(gt: &ImageF32) -> ImageF32 {
    let k = crate::image_io::growth_blur_kernel(gt.width, gt.height);
    crate::image_io::gaussian_blur(gt, k)
}

/// Error-guided growth: `n` new Gaussians where |blurred − render| is largest, with
/// `blurred` = [`growth_target`] of the target. New colors are the residual at that
/// pixel (reference quirk Q5).
pub fn grow_gaussians(blurred: &ImageF32, render: &[f32], n: usize, init_scale: f32, rng: &mut ChaCha8Rng) -> Gaussians {
    let (w, h, c) = (blurred.width, blurred.height, blurred.channels as usize);
    let diff: Vec<f32> = blurred.data.iter().zip(render).map(|(b, r)| b - r.clamp(0.0, 1.0)).collect();
    let err: Vec<f32> = diff
        .chunks(c)
        .map(|p| {
            let m = p.iter().map(|v| v.abs()).sum::<f32>() / c as f32;
            m * m
        })
        .collect();
    let idx = sample_without_replacement(&err, n, rng);
    let mut out = Gaussians::new(w, h, c as u32);
    let s = 1.0 / init_scale;
    for &i in &idx {
        out.push(pixel_center(i, w, h), [s, s], 0.0, &diff[i * c..(i + 1) * c]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn weighted_sampling_is_distinct_and_prefers_heavy() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut w = vec![0.001f32; 1000];
        for v in &mut w[..10] {
            *v = 100.0;
        }
        let s = sample_without_replacement(&w, 20, &mut rng);
        let mut d = s.clone();
        d.sort();
        d.dedup();
        assert_eq!(d.len(), 20);
        assert!((0..10).all(|i| s.contains(&i)));
    }
}
