//! Correctness tests: CPU gradients vs finite differences, and every GPU runtime
//! that opens on this machine vs the CPU oracle (forward, aux, gradients, eval).

use igs::device::DeviceChoice;
use igs::engine::cpu::CpuBackend;
use igs::engine::{Aux, Backend, RenderOpts, StepParams, View};
use igs::gaussians::{Bits, Gaussians};
use igs::image_io::ImageF32;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn scene(w: u32, h: u32, c: u32, n: usize, seed: u64) -> (Gaussians, ImageF32) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut g = Gaussians::new(w, h, c);
    for _ in 0..n {
        let feat: Vec<f32> = (0..c).map(|_| rng.random_range(-0.2..1.2)).collect();
        g.push(
            [rng.random_range(-0.05..1.05), rng.random_range(-0.05..1.05)],
            [rng.random_range(0.08..0.7), rng.random_range(0.08..0.7)],
            rng.random_range(-3.0..3.0),
            &feat,
        );
    }
    let data: Vec<f32> = (0..w * h * c).map(|_| rng.random_range(0.0..1.0)).collect();
    (g, ImageF32::new(w, h, c, data))
}

fn params(level: usize) -> StepParams {
    StepParams { lr: [0.0; 4], level, l1: 1.0, l2: 0.3, ssim: 0.1, quantize: None, pixel_center: false }
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-12);
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale
}

/// Fraction of entries whose error exceeds `tol` × (largest |b|).
///
/// Top-K selection is discontinuous: where the K-th and (K+1)-th α are nearly equal,
/// a last-ulp difference in `exp` between runtimes picks a different Gaussian. That
/// is expected and rare, so GPU results are compared by the share of mismatches.
fn mismatch_share(a: &[f32], b: &[f32], tol: f32) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-12);
    a.iter().zip(b).filter(|(x, y)| (*x - *y).abs() > tol * scale).count() as f64 / a.len().max(1) as f64
}

fn gpu_backends() -> Vec<Box<dyn Backend>> {
    let mut v = Vec::new();
    for d in [DeviceChoice::Cuda, DeviceChoice::Hip, DeviceChoice::Metal, DeviceChoice::Vulkan, DeviceChoice::Dx12] {
        if let Ok(b) = igs::device::open_backend_indexed(d, 0, false) {
            eprintln!("testing {}", b.name());
            v.push(b);
        }
    }
    if v.is_empty() {
        eprintln!("no GPU runtime available; GPU parity tests skipped");
    }
    v
}

#[test]
fn cpu_gradients_match_finite_differences() {
    // At most K Gaussians, so every pixel keeps all of them and the loss is smooth
    // (no top-K rank swaps inside the finite-difference interval).
    let (g, img) = scene(37, 29, 3, 8, 7);
    let mut cpu = CpuBackend::new();
    cpu.set_targets(&[img]);
    cpu.set_gaussians(&g);
    let sp = params(0);
    let (_, an) = cpu.loss_and_grads(&sp);
    let loss_at = |g: &Gaussians| {
        let mut b = CpuBackend::new();
        b.set_targets(&[scene(37, 29, 3, 8, 7).1]);
        b.set_gaussians(g);
        b.loss_and_grads(&sp).0
    };
    let mut checked = 0;
    let mut bad = Vec::new();
    for (name, which) in [("xy", 0), ("scale", 1), ("rot", 2), ("feat", 3)] {
        let len = [g.xy.len(), g.scale.len(), g.rot.len(), g.feat.len()][which];
        let grads = [&an.xy, &an.scale, &an.rot, &an.feat][which];
        // Check the entries with the largest analytic gradients.
        let mut order: Vec<usize> = (0..len).collect();
        order.sort_by(|&a, &b| grads[b].abs().total_cmp(&grads[a].abs()));
        for &i in order.iter().take(4) {
            let set = |g: &mut Gaussians, d: f32| match which {
                0 => g.xy[i] += d,
                1 => g.scale[i] += d,
                2 => g.rot[i] += d,
                _ => g.feat[i] += d,
            };
            let a = grads[i] as f64;
            // The tile radius is ceil(3σ), so a step can add or drop a tile: try a few
            // step sizes and accept the gradient if any interval is free of such a jump.
            let mut fds = Vec::new();
            let ok = [1e-3f32, 3e-4, 1e-4].iter().any(|&eps| {
                let (mut gp, mut gm) = (g.clone(), g.clone());
                set(&mut gp, eps);
                set(&mut gm, -eps);
                let fd = (loss_at(&gp) - loss_at(&gm)) / (2.0 * eps as f64);
                fds.push(fd);
                (fd - a).abs() <= 1e-2 * fd.abs().max(a.abs()) + 1e-6
            });
            checked += 1;
            if !ok {
                bad.push(format!("{name}[{i}]: analytic {a:.6e} fd {fds:?}"));
            }
        }
    }
    // The L1 term has kinks where render == target; allow one unlucky entry.
    assert!(bad.len() <= 1, "{} of {checked} gradients off:\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn gpu_forward_matches_cpu() {
    for mut gpu in gpu_backends() {
        for (w, h, c, n, seed) in [(37, 29, 3, 60, 1), (64, 48, 1, 300, 2), (50, 70, 7, 150, 3), (33, 17, 12, 80, 4), (130, 97, 3, 2000, 5)] {
            let (g, img) = scene(w, h, c, n, seed);
            let mut cpu = CpuBackend::new();
            for b in [&mut cpu as &mut dyn Backend, gpu.as_mut()] {
                b.set_targets(std::slice::from_ref(&img));
                b.set_gaussians(&g);
            }
            for view in [View::identity(w, h), View::resized(w, h, w * 2 + 3, h * 2 + 1), View::identity(w, h).with_pixel_center(true)] {
                for aux in [Aux::None, Aux::TopK, Aux::Outline, Aux::Centers] {
                    let o = RenderOpts { aux, ..Default::default() };
                    let a = gpu.render(&view, &o);
                    let b = cpu.render(&view, &o);
                    let e = mismatch_share(&a.image, &b.image, 1e-4);
                    assert!(e < 2e-3, "{} image {w}x{h}x{c} {view:?} {aux:?}: {:.3}% of values differ (max rel {})", gpu.name(), e * 100.0, max_rel(&a.image, &b.image));
                    if aux != Aux::None {
                        let bad = a.aux.iter().zip(&b.aux).filter(|(x, y)| (*x - *y).abs() > 1e-3 * y.abs().max(1.0)).count();
                        // Exact ties (equal center distance) may pick a different id.
                        assert!(bad <= a.aux.len() / 1000 + 2, "{} aux {aux:?} differs at {bad} entries", gpu.name());
                    }
                }
            }
        }
    }
}

#[test]
fn gpu_gradients_match_cpu() {
    for mut gpu in gpu_backends() {
        for (w, h, c, n, seed, quant) in [(37, 29, 3, 60, 11, false), (64, 48, 2, 300, 12, false), (45, 31, 3, 100, 13, true)] {
            let (g, img) = scene(w, h, c, n, seed);
            let mut cpu = CpuBackend::new();
            for b in [&mut cpu as &mut dyn Backend, gpu.as_mut()] {
                b.set_targets(std::slice::from_ref(&img));
                b.set_gaussians(&g);
            }
            let mut sp = params(0);
            if quant {
                sp.quantize = Some(Bits { pos: 10, scale: 8, rot: 8, feat: 6 });
            }
            let a = gpu.grads(&sp);
            let b = cpu.grads(&sp);
            for (name, x, y) in [("xy", &a.xy, &b.xy), ("scale", &a.scale, &b.scale), ("rot", &a.rot, &b.rot), ("feat", &a.feat, &b.feat)] {
                let e = mismatch_share(x, y, 2e-3);
                assert!(e < 0.02, "{} grad {name} ({w}x{h}x{c}, quant {quant}): {:.2}% differ (max rel {})", gpu.name(), e * 100.0, max_rel(x, y));
            }
        }
    }
}

#[test]
fn gpu_eval_and_step_match_cpu() {
    for mut gpu in gpu_backends() {
        let (g, img) = scene(61, 43, 3, 200, 21);
        let mut cpu = CpuBackend::new();
        let half = img.downsample2();
        for b in [&mut cpu as &mut dyn Backend, gpu.as_mut()] {
            b.set_targets(&[img.clone(), half.clone()]);
            b.set_gaussians(&g);
        }
        let (pa, sa) = gpu.eval(0, false);
        let (pb, sb) = cpu.eval(0, false);
        assert!((pa - pb).abs() < 1e-3 && (sa - sb).abs() < 1e-4, "eval {pa} {sa} vs {pb} {sb}");
        let mut sp = params(1);
        sp.lr = [5e-4, 2e-3, 2e-3, 5e-3];
        for _ in 0..5 {
            gpu.step(&sp);
            cpu.step(&sp);
        }
        let ga = gpu.gaussians();
        let gb = cpu.gaussians();
        for (x, y) in [(&ga.xy, &gb.xy), (&ga.scale, &gb.scale), (&ga.rot, &gb.rot), (&ga.feat, &gb.feat)] {
            let e = x.iter().zip(y.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(e < 1e-3, "{} params diverged after 5 Adam steps: {e}", gpu.name());
        }
    }
}

#[test]
fn gpu_hits_and_relocate_match_cpu() {
    for mut gpu in gpu_backends() {
        let (mut g, img) = scene(61, 43, 3, 200, 31);
        // Ten Gaussians far off the image: never in any top-K.
        for i in 0..10 {
            g.push([1.8 + 0.05 * i as f32, -0.9], [0.5, 0.5], 0.0, &[0.5, 0.5, 0.5]);
        }
        let mut cpu = CpuBackend::new();
        for b in [&mut cpu as &mut dyn Backend, gpu.as_mut()] {
            b.set_targets(std::slice::from_ref(&img));
            b.set_gaussians(&g);
        }
        let mut sp = params(0);
        sp.lr = [5e-4, 2e-3, 2e-3, 5e-3];
        for _ in 0..3 {
            gpu.step(&sp);
            cpu.step(&sp);
        }
        // Units differ (pixels vs. subgroup entries); only "used at all" must agree.
        let (ha, hb) = (gpu.take_hits(), cpu.take_hits());
        let dead = hb.iter().filter(|&&h| h == 0).count();
        let bad = ha.iter().zip(&hb).filter(|(a, b)| (**a == 0) != (**b == 0)).count();
        eprintln!("{}: {dead} of 210 unused, {bad} disagree", gpu.name());
        assert!(bad <= 2, "{}: {bad} Gaussians disagree on being used ({dead} unused on CPU)", gpu.name());
        assert!(gpu.take_hits().iter().all(|&h| h == 0), "{}: take_hits did not reset", gpu.name());

        let idx: Vec<usize> = (0..210).step_by(17).collect();
        let (new, _) = scene(61, 43, 3, idx.len(), 32);
        gpu.relocate(&idx, &new);
        cpu.relocate(&idx, &new);
        let ga = gpu.gaussians();
        assert_eq!(ga.xy[2 * idx[1]], new.xy[2], "{}: relocate did not copy", gpu.name());
        for _ in 0..3 {
            gpu.step(&sp);
            cpu.step(&sp);
        }
        let (ga, gb) = (gpu.gaussians(), cpu.gaussians());
        for (x, y) in [(&ga.xy, &gb.xy), (&ga.scale, &gb.scale), (&ga.rot, &gb.rot), (&ga.feat, &gb.feat)] {
            let e = x.iter().zip(y.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(e < 1e-3, "{} params diverged after relocate + 3 Adam steps: {e}", gpu.name());
        }
    }
}

#[test]
fn short_fit_improves_psnr() {
    let (w, h) = (64u32, 48u32);
    let data: Vec<f32> = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| {
            let r = if (x / 8 + y / 8) % 2 == 0 { 0.9 } else { 0.1 };
            [r, x as f32 / w as f32, y as f32 / h as f32]
        }))
        .collect();
    let img = ImageF32::new(w, h, 3, data);
    let mut cfg = igs::config::FitConfig::preset(igs::config::Preset::Fast);
    cfg.num_gaussians = Some(300);
    cfg.max_steps = 300;
    cfg.add_steps = 50;
    cfg.post_min_steps = 100;
    cfg.coarse_steps = 0;
    let mut b = igs::device::open_backend(DeviceChoice::Auto).unwrap();
    let mut first = None;
    let mut on_event = |e: &igs::train::Event| {
        if let igs::train::Event::Eval { psnr, .. } = e {
            first.get_or_insert(*psnr);
        }
    };
    let hooks = igs::train::FitHooks { on_event: Some(&mut on_event), ..Default::default() };
    let res = igs::train::fit(b.as_mut(), &img, &cfg, hooks).unwrap();
    let first = first.unwrap();
    assert_eq!(res.gaussians.len(), 300);
    assert!(res.psnr > first + 3.0 && res.psnr > 18.0, "PSNR on {}: first eval {first}, final {}", b.name(), res.psnr);
}
