//! PSNR and SSIM (fused_ssim conventions: 11×11 Gaussian window, σ = 1.5,
//! C1 = 0.01², C2 = 0.03², zero "same" padding, mean over the map), with the
//! SSIM gradient for the CPU backend.

use rayon::prelude::*;

pub const SSIM_WIN: usize = 11;
pub const SSIM_C1: f32 = 0.01 * 0.01;
pub const SSIM_C2: f32 = 0.03 * 0.03;

pub fn ssim_window() -> [f32; SSIM_WIN] {
    let sigma = 1.5f64;
    let mut w = [0f64; SSIM_WIN];
    for (i, v) in w.iter_mut().enumerate() {
        let x = i as f64 - 5.0;
        *v = (-(x * x) / (2.0 * sigma * sigma)).exp();
    }
    let s: f64 = w.iter().sum();
    w.map(|v| (v / s) as f32)
}

/// PSNR in dB of `x` against `y` (values in [0,1]; caller clamps).
pub fn psnr(x: &[f32], y: &[f32]) -> f64 {
    let mse: f64 = x.par_iter().zip(y).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / x.len() as f64;
    psnr_from_mse(mse)
}

pub fn psnr_from_mse(mse: f64) -> f64 {
    if mse <= 1e-20 { 200.0 } else { -10.0 * mse.log10() }
}

/// Separable "same" convolution with zero padding of `n` HWC maps.
fn blur(maps: &[&[f32]], w: usize, h: usize, c: usize) -> Vec<Vec<f32>> {
    let win = ssim_window();
    maps.iter()
        .map(|m| {
            let mut tmp = vec![0f32; m.len()];
            tmp.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    for ch in 0..c {
                        let mut a = 0.0;
                        for (t, kv) in win.iter().enumerate() {
                            let sx = x as isize + t as isize - 5;
                            if sx >= 0 && (sx as usize) < w {
                                a += kv * m[(y * w + sx as usize) * c + ch];
                            }
                        }
                        row[x * c + ch] = a;
                    }
                }
            });
            let mut out = vec![0f32; m.len()];
            out.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    for ch in 0..c {
                        let mut a = 0.0;
                        for (t, kv) in win.iter().enumerate() {
                            let sy = y as isize + t as isize - 5;
                            if sy >= 0 && (sy as usize) < h {
                                a += kv * tmp[(sy as usize * w + x) * c + ch];
                            }
                        }
                        row[x * c + ch] = a;
                    }
                }
            });
            out
        })
        .collect()
}

/// Mean SSIM of `x` against `y`, and optionally d(mean SSIM)/dx.
pub fn ssim(x: &[f32], y: &[f32], w: usize, h: usize, c: usize, want_grad: bool) -> (f64, Option<Vec<f32>>) {
    let xx: Vec<f32> = x.iter().map(|v| v * v).collect();
    let yy: Vec<f32> = y.iter().map(|v| v * v).collect();
    let xy: Vec<f32> = x.iter().zip(y).map(|(a, b)| a * b).collect();
    let b = blur(&[x, y, &xx, &yy, &xy], w, h, c);
    let (mu1, mu2, e11, e22, e12) = (&b[0], &b[1], &b[2], &b[3], &b[4]);
    let n = x.len();
    let mut dm1 = if want_grad { vec![0f32; n] } else { Vec::new() };
    let mut de11 = if want_grad { vec![0f32; n] } else { Vec::new() };
    let mut de12 = if want_grad { vec![0f32; n] } else { Vec::new() };
    let mut total = 0f64;
    for i in 0..n {
        let (m1, m2) = (mu1[i], mu2[i]);
        let s11 = e11[i] - m1 * m1;
        let s22 = e22[i] - m2 * m2;
        let s12 = e12[i] - m1 * m2;
        let a1 = 2.0 * m1 * m2 + SSIM_C1;
        let a2 = 2.0 * s12 + SSIM_C2;
        let b1 = m1 * m1 + m2 * m2 + SSIM_C1;
        let b2 = s11 + s22 + SSIM_C2;
        let s = (a1 * a2) / (b1 * b2);
        total += s as f64;
        if want_grad {
            let inv = 1.0 / n as f32;
            let d_mu1 = (2.0 * m2 * a2) / (b1 * b2) - 2.0 * m1 * s / b1;
            let d_s11 = -s / b2;
            let d_s12 = 2.0 * a1 / (b1 * b2);
            dm1[i] = inv * (d_mu1 + d_s11 * (-2.0 * m1) + d_s12 * (-m2));
            de11[i] = inv * d_s11;
            de12[i] = inv * d_s12;
        }
    }
    let mean = total / n as f64;
    if !want_grad {
        return (mean, None);
    }
    let g = blur(&[&dm1, &de11, &de12], w, h, c);
    let grad: Vec<f32> = (0..n).map(|i| g[0][i] + 2.0 * x[i] * g[1][i] + y[i] * g[2][i]).collect();
    (mean, Some(grad))
}

/// Training loss `l1·L1 + l2·L2 + s·(1 − SSIM)` and its gradient w.r.t. the render.
pub fn loss_and_grad(x: &[f32], y: &[f32], w: usize, h: usize, c: usize, l1: f32, l2: f32, ws: f32) -> (f64, Vec<f32>) {
    let n = x.len() as f32;
    let (s, g) = ssim(x, y, w, h, c, ws != 0.0);
    let mut loss = ws as f64 * (1.0 - s);
    let mut grad = vec![0f32; x.len()];
    for i in 0..x.len() {
        let d = x[i] - y[i];
        loss += (l1 * d.abs() / n) as f64 + (l2 * d * d / n) as f64;
        let sign = if d > 0.0 { 1.0 } else if d < 0.0 { -1.0 } else { 0.0 };
        grad[i] = l1 * sign / n + l2 * 2.0 * d / n;
        if let Some(g) = &g {
            grad[i] -= ws * g[i];
        }
    }
    (loss, grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssim_of_identical_is_one() {
        let x: Vec<f32> = (0..32 * 24 * 3).map(|i| ((i * 37) % 101) as f32 / 100.0).collect();
        let (s, _) = ssim(&x, &x, 32, 24, 3, false);
        assert!((s - 1.0).abs() < 1e-5);
    }

    #[test]
    fn ssim_gradient_matches_finite_differences() {
        let (w, h, c) = (13, 9, 2);
        let x: Vec<f32> = (0..w * h * c).map(|i| ((i * 37) % 101) as f32 / 100.0).collect();
        let y: Vec<f32> = (0..w * h * c).map(|i| ((i * 53 + 7) % 97) as f32 / 96.0).collect();
        let (_, g) = ssim(&x, &y, w, h, c, true);
        let g = g.unwrap();
        for &i in &[0usize, 5, 40, 117, w * h * c - 1] {
            let e = 1e-3f32;
            let mut xp = x.clone();
            xp[i] += e;
            let mut xm = x.clone();
            xm[i] -= e;
            let fd = (ssim(&xp, &y, w, h, c, false).0 - ssim(&xm, &y, w, h, c, false).0) / (2.0 * e as f64);
            assert!((fd - g[i] as f64).abs() < 1e-4 + 1e-2 * fd.abs(), "i={i} fd={fd} g={}", g[i]);
        }
    }
}
