//! CubeCL kernels. One source compiles to CUDA, HIP, Metal (MSL), SPIR-V and WGSL.
//!
//! Layouts: images are HWC f32; per-Gaussian tensors are row-major (xy: 2N, conic: 3N,
//! feat: N·C). One-dimensional kernels use 256-unit cubes on a 2D cube grid (to stay
//! under per-dimension dispatch limits) and compute their linear index themselves.

#![allow(clippy::too_many_arguments)]
// Kernel-local variables are declared before comptime branches assign them.
#![allow(unused_assignments)]

use cubecl::prelude::*;

pub const BLOCK: u32 = 256;
pub const TILE: u32 = 16;

#[cube]
fn linear_index() -> usize {
    (CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize) * BLOCK as usize + UNIT_POS as usize
}

/// Tiny kernel used to check that a runtime can compile and run code at all.
#[cube(launch)]
pub fn probe(out: &mut [f32]) {
    let i = UNIT_POS as usize;
    out[i] = f32::cast_from(UNIT_POS).exp().ln() + 1.0f32;
}

#[cube(launch)]
pub fn fill_f32(buf: &mut [f32], value: f32, n: u32) {
    let i = linear_index();
    if i < n as usize {
        buf[i] = value;
    }
}

#[cube(launch)]
pub fn fill_u32(buf: &mut [u32], value: u32, n: u32) {
    let i = linear_index();
    if i < n as usize {
        buf[i] = value;
    }
}

#[cube]
fn clamp_tile(v: f32, n: u32) -> u32 {
    // (int) truncation toward zero, then clamp to [0, n] like the reference get_bbox.
    let t = i32::cast_from(v);
    let mut r = 0u32;
    if t > 0i32 {
        r = u32::cast_from(t);
    }
    if r > n {
        r = n;
    }
    r
}

/// §3.2 projection + tile rectangle + per-tile counts.
/// `rect` gets 4 u32 per Gaussian: [min_x, min_y, max_x, max_y).
#[cube(launch)]
pub fn project(
    xy: &[f32],
    scale: &[f32],
    rot: &[f32],
    pxy: &mut [f32],
    conic: &mut [f32],
    rect: &mut [u32],
    tile_count: &[Atomic<u32>],
    n: u32,
    img_w: f32,
    img_h: f32,
    zx: f32,
    zy: f32,
    ox: f32,
    oy: f32,
    tiles_x: u32,
    tiles_y: u32,
) {
    let g = linear_index();
    if g >= n as usize {
        terminate!();
    }
    let cx = xy[2 * g] * img_w * zx - ox;
    let cy = xy[2 * g + 1] * img_h * zy - oy;
    let th = rot[g];
    let sn = th.sin();
    let cs = th.cos();
    let sx = scale[2 * g];
    let sy = scale[2 * g + 1];
    let d1 = sx * sx;
    let d2 = sy * sy;
    let ca = (cs * cs * d1 + sn * sn * d2) / (zx * zx);
    let cb = (cs * sn * (d1 - d2)) / (zx * zy);
    let cc = (sn * sn * d1 + cs * cs * d2) / (zy * zy);
    pxy[2 * g] = cx;
    pxy[2 * g + 1] = cy;
    conic[3 * g] = ca;
    conic[3 * g + 1] = cb;
    conic[3 * g + 2] = cc;

    let s1 = 1.0f32 / d1;
    let s2 = 1.0f32 / d2;
    let a = (cs * cs * s1 + sn * sn * s2) * zx * zx;
    let b = (cs * sn * (s1 - s2)) * zx * zy;
    let c = (sn * sn * s1 + cs * cs * s2) * zy * zy;
    let det = a * c - b * b;
    let mut x0 = 0u32;
    let mut y0 = 0u32;
    let mut x1 = 0u32;
    let mut y1 = 0u32;
    let bad = det == 0.0f32
        || det.is_nan()
        || det.is_inf()
        || ca.is_nan()
        || ca.is_inf()
        || cb.is_nan()
        || cb.is_inf()
        || cc.is_nan()
        || cc.is_inf()
        || cx.is_nan()
        || cx.is_inf()
        || cy.is_nan()
        || cy.is_inf();
    if !bad {
        let mid = 0.5f32 * (a + c);
        let lambda = mid + f32::max(mid * mid - det, 0.1f32).sqrt();
        let radius = (3.0f32 * lambda.sqrt()).ceil();
        if radius > 0.0f32 && !radius.is_inf() && !radius.is_nan() {
            let t = 16.0f32;
            x0 = clamp_tile((cx - radius) / t, tiles_x);
            y0 = clamp_tile((cy - radius) / t, tiles_y);
            x1 = clamp_tile((cx + radius + t - 1.0f32) / t, tiles_x);
            y1 = clamp_tile((cy + radius + t - 1.0f32) / t, tiles_y);
        }
    }
    rect[4 * g] = x0;
    rect[4 * g + 1] = y0;
    rect[4 * g + 2] = x1;
    rect[4 * g + 3] = y1;
    let mut ty = y0;
    while ty < y1 {
        let mut tx = x0;
        while tx < x1 {
            tile_count[(ty * tiles_x + tx) as usize].fetch_add(1u32);
            tx += 1;
        }
        ty += 1;
    }
}

/// Exclusive prefix sum of `count[0..n]` into `offsets[0..=n]` and `cursor[0..n]`,
/// total in `total[0]`. One cube of 256 units, each scanning a contiguous chunk.
#[cube(launch)]
pub fn scan_tiles(count: &[u32], offsets: &mut [u32], cursor: &mut [u32], total: &mut [u32], n: u32) {
    let mut sh = Shared::<[u32]>::new_slice(256usize);
    let t = UNIT_POS;
    let chunk = (n + 255u32) / 256u32;
    let start = t * chunk;
    let mut end = start + chunk;
    if end > n {
        end = n;
    }
    let mut s = 0u32;
    let mut i = start;
    while i < end {
        s += count[i as usize];
        i += 1;
    }
    sh[t as usize] = s;
    sync_cube();
    let mut d = 1u32;
    while d < 256u32 {
        let mut v = 0u32;
        if t >= d {
            v = sh[(t - d) as usize];
        }
        sync_cube();
        sh[t as usize] += v;
        sync_cube();
        d *= 2u32;
    }
    let mut run = sh[t as usize] - s;
    let mut j = start;
    while j < end {
        offsets[j as usize] = run;
        cursor[j as usize] = run;
        run += count[j as usize];
        j += 1;
    }
    if t == 255u32 {
        offsets[n as usize] = sh[255usize];
        total[0] = sh[255usize];
    }
}

/// Scatter Gaussian ids into their tiles' lists (order within a tile is arbitrary,
/// which is fine: the top-K average does not depend on order except for exact ties).
#[cube(launch)]
pub fn scatter_ids(rect: &[u32], cursor: &[Atomic<u32>], ids: &mut [u32], n: u32, tiles_x: u32, cap: u32) {
    let g = linear_index();
    if g >= n as usize {
        terminate!();
    }
    let x0 = rect[4 * g];
    let y0 = rect[4 * g + 1];
    let x1 = rect[4 * g + 2];
    let y1 = rect[4 * g + 3];
    let mut ty = y0;
    while ty < y1 {
        let mut tx = x0;
        while tx < x1 {
            let slot = cursor[(ty * tiles_x + tx) as usize].fetch_add(1u32);
            if slot < cap {
                ids[slot as usize] = g as u32;
            }
            tx += 1;
        }
        ty += 1;
    }
}

/// Forward rasterizer: one 16×16 cube per tile, one unit per pixel, Gaussians staged
/// through shared memory in batches of 256. Keeps the K largest α per pixel, writes
/// the normalized average, the chosen ids (for the backward pass) and the
/// visualization aux channel selected by `mode` (see `engine::Aux`).
/// With `staged = false` (FXC/DX12, which rejects barriers in data-dependent loops)
/// every unit reads the tile list from global memory instead.
#[cube(launch)]
pub fn rasterize(
    offsets: &[u32],
    ids: &[u32],
    pxy: &[f32],
    conic: &[f32],
    feat: &[f32],
    out: &mut [f32],
    topk_out: &mut [u32],
    aux: &mut [f32],
    w: u32,
    h: u32,
    cap: u32,
    contour_s: f32,
    line_px: f32,
    #[comptime] c: usize,
    #[comptime] k: usize,
    #[comptime] mode: u32,
    #[comptime] store_topk: bool,
    #[comptime] wide: bool,
    #[comptime] planar: bool,
    #[comptime] staged: bool,
) {
    let mut sh_id = Shared::<[u32]>::new_slice(256usize);
    let mut sh_xy = Shared::<[f32]>::new_slice(512usize);
    let mut sh_con = Shared::<[f32]>::new_slice(768usize);

    let tiles_x = CUBE_COUNT_X as u32;
    let tx = CUBE_POS_X as u32;
    let ty = CUBE_POS_Y as u32;
    let px = tx * 16u32 + UNIT_POS_X;
    let py = ty * 16u32 + UNIT_POS_Y;
    let inside = px < w && py < h;
    let tile = (ty * tiles_x + tx) as usize;
    let start = offsets[tile];
    let mut end = offsets[tile + 1];
    if end > cap {
        end = cap;
    }
    let fx = f32::cast_from(px);
    let fy = f32::cast_from(py);
    let lid = UNIT_POS;

    let mut vals = Array::<f32>::new(k);
    let mut idx = Array::<i32>::new(k);
    #[unroll]
    for q in 0..k {
        vals[q] = 0.0f32;
        idx[q] = -1i32;
    }
    let mut cnt = 0u32;
    let mut min_i = 0u32;
    let mut min_v = 0.0f32;
    let mut outline = 0.0f32;
    let mut best_d2 = 3.0e38f32;
    let mut best_id = 0i32;
    best_id -= 1i32;

    let mut b = start;
    while b < end {
        if staged {
            let gi = b + lid;
            if gi < end {
                let g = ids[gi as usize];
                let gu = g as usize;
                sh_id[lid as usize] = g;
                sh_xy[2 * lid as usize] = pxy[2 * gu];
                sh_xy[2 * lid as usize + 1] = pxy[2 * gu + 1];
                sh_con[3 * lid as usize] = conic[3 * gu];
                sh_con[3 * lid as usize + 1] = conic[3 * gu + 1];
                sh_con[3 * lid as usize + 2] = conic[3 * gu + 2];
            }
            sync_cube();
        }
        let mut batch = end - b;
        if batch > 256u32 {
            batch = 256u32;
        }
        if inside {
            let mut j = 0u32;
            while j < batch {
                let ju = j as usize;
                let mut g_id = 0u32;
                let mut gxp = 0.0f32;
                let mut gyp = 0.0f32;
                let mut ca = 0.0f32;
                let mut cb = 0.0f32;
                let mut cc = 0.0f32;
                if staged {
                    g_id = sh_id[ju];
                    gxp = sh_xy[2 * ju];
                    gyp = sh_xy[2 * ju + 1];
                    ca = sh_con[3 * ju];
                    cb = sh_con[3 * ju + 1];
                    cc = sh_con[3 * ju + 2];
                } else {
                    g_id = ids[(b + j) as usize];
                    let gu = g_id as usize;
                    gxp = pxy[2 * gu];
                    gyp = pxy[2 * gu + 1];
                    ca = conic[3 * gu];
                    cb = conic[3 * gu + 1];
                    cc = conic[3 * gu + 2];
                }
                let dx = gxp - fx;
                let dy = gyp - fy;
                let s = 0.5f32 * (ca * dx * dx + cc * dy * dy) + cb * dx * dy;
                if comptime![mode == 2] {
                    let gx = ca * dx + cb * dy;
                    let gy = cb * dx + cc * dy;
                    let gn = f32::max((gx * gx + gy * gy).sqrt(), 1.0e-6f32);
                    let dd = (s - contour_s).abs() / gn;
                    let v = f32::min(f32::max(1.0f32 - dd / line_px, 0.0f32), 1.0f32);
                    outline = f32::max(outline, v);
                }
                if comptime![mode == 3] {
                    let d2 = dx * dx + dy * dy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_id = i32::cast_from(g_id);
                    }
                }
                if s >= 0.0f32 && !s.is_inf() {
                    let a = (-s).exp();
                    // Position in this tile's list; the global id is ids[start + it].
                    let gid = i32::cast_from(b + j - start);
                    // Same replacement rule as `engine::TopK`, written with compile-time
                    // slot indices only so the arrays stay in registers.
                    let mut tgt = 0u32;
                    tgt += comptime![k as u32];
                    if cnt < k as u32 {
                        tgt = cnt;
                        cnt += 1;
                    } else if a > min_v {
                        tgt = min_i;
                    }
                    if tgt < k as u32 {
                        #[unroll]
                        for q in 0..k {
                            if q as u32 == tgt {
                                vals[q] = a;
                                idx[q] = gid;
                            }
                        }
                        if cnt == k as u32 {
                            let mut mi = 0u32;
                            let mut mv = vals[0];
                            #[unroll]
                            for q in 1..k {
                                if vals[q] < mv {
                                    mv = vals[q];
                                    mi = q as u32;
                                }
                            }
                            min_i = mi;
                            min_v = mv;
                        }
                    }
                }
                j += 1;
            }
        }
        if staged {
            sync_cube();
        }
        b += 256u32;
    }

    if inside {
        let pix = (py * w + px) as usize;
        let mut d = 1.0e-4f32;
        let mut gl = Array::<u32>::new(k);
        #[unroll]
        for q in 0..k {
            gl[q] = 0u32;
            if (q as u32) < cnt {
                d += vals[q];
                gl[q] = ids[(start + idx[q] as u32) as usize];
            }
        }
        #[unroll]
        for ch in 0..c {
            let mut acc = 0.0f32;
            #[unroll]
            for q in 0..k {
                if (q as u32) < cnt {
                    acc += vals[q] / d * feat[gl[q] as usize * c + ch];
                }
            }
            if planar {
                out[ch * (w * h) as usize + pix] = acc;
            } else {
                out[pix * c + ch] = acc;
            }
        }
        if store_topk {
            // List positions, 0xFFFF (or 0xFFFFFFFF when `wide`) for empty slots;
            // two 16-bit positions per word unless lists can exceed 65535 entries.
            if wide {
                #[unroll]
                for q in 0..k {
                    topk_out[pix * k + q] = u32::cast_from(idx[q]);
                }
            } else {
                #[unroll]
                for q in 0..comptime![k / 2] {
                    let lo = u32::cast_from(idx[2 * q]) & 65535u32;
                    let hi = u32::cast_from(idx[2 * q + 1]) & 65535u32;
                    topk_out[pix * comptime![k / 2] + q] = lo | (hi << 16u32);
                }
            }
        }
        if comptime![mode == 1] {
            let mut used = 0u32;
            #[unroll]
            for q in 0..k {
                if (q as u32) < cnt && vals[q] > 0.003921569f32 {
                    used += 1u32;
                }
            }
            aux[2 * pix] = f32::cast_from(used);
            aux[2 * pix + 1] = 0.0f32;
        }
        if comptime![mode == 2] {
            aux[2 * pix] = outline;
            aux[2 * pix + 1] = 0.0f32;
        }
        if comptime![mode == 3] {
            aux[2 * pix] = f32::cast_from(best_id);
            aux[2 * pix + 1] = best_d2.sqrt();
        }
    }
}

#[cube]
fn add_native(arr: &[Atomic<f32>], i: usize, v: f32) {
    arr[i].fetch_add(v);
}

/// Float add through a compare-exchange loop on the bit pattern, for runtimes
/// without native f32 atomics (WGSL on DX12/Metal, older Vulkan drivers).
#[cube]
fn add_cas(arr: &[Atomic<u32>], i: usize, v: f32) {
    let mut old = arr[i].load();
    loop {
        let new = u32::reinterpret(f32::reinterpret(old) + v);
        let prev = arr[i].compare_exchange_weak(old, new);
        if prev == old {
            break;
        }
        old = prev;
    }
}

macro_rules! raster_backward_kernel {
    ($modname:ident, $aty:ty, $add:ident) => {
        pub mod $modname {
        use super::*;
        use super::$add as atomic_add;
        /// Raster backward (§3.3), one 16×16 cube per tile like the forward pass.
        /// `topk` holds each pixel's entries as positions in the tile's Gaussian list.
        ///
        /// With `plane` (subgroup ops available), each plane walks the union of its
        /// pixels' entries in increasing order, sums every Gaussian's gradient across
        /// the plane and issues one global atomic per parameter, instead of one per
        /// pixel; neighboring pixels share most of their top-K, so this removes the
        /// bulk of the atomic traffic. Without it every pixel adds directly.
        #[cube(launch)]
        pub fn raster_backward(
            offsets: &[u32],
            ids: &[u32],
            topk: &[u32],
            pxy: &[f32],
            conic: &[f32],
            feat: &[f32],
            v_img: &[f32],
            v_xy: &[Atomic<$aty>],
            v_conic: &[Atomic<$aty>],
            v_feat: &[Atomic<$aty>],
            hits: &[Atomic<u32>],
            w: u32,
            h: u32,
            #[comptime] c: usize,
            #[comptime] k: usize,
            #[comptime] plane: bool,
            #[comptime] plane_width: u32,
            #[comptime] wide: bool,
        ) {
            let tiles_x = CUBE_COUNT_X as u32;
            let tx = CUBE_POS_X as u32;
            let ty = CUBE_POS_Y as u32;
            let px_u = tx * 16u32 + UNIT_POS_X;
            let py_u = ty * 16u32 + UNIT_POS_Y;
            let inside = px_u < w && py_u < h;
            let tile = (ty * tiles_x + tx) as usize;
            let start = offsets[tile];
            let none = 4294967295u32;

            // Per slot: list position, normalized weight α/D and vs = ∂L/∂σ-scale
            // (the geometry gradients are vs times terms of the Gaussian's center
            // and conic, recomputed where they are summed).
            let mut loc = Array::<u32>::new(k);
            let mut wq = Array::<f32>::new(k);
            let mut vsq = Array::<f32>::new(k);
            let mut vo = Array::<f32>::new(c);
            let mut alpha = Array::<f32>::new(k);
            let mut vn = Array::<f32>::new(k);
            #[unroll]
            for ch in 0..c {
                vo[ch] = 0.0f32;
            }
            #[unroll]
            for q in 0..k {
                loc[q] = none;
                wq[q] = 0.0f32;
                vsq[q] = 0.0f32;
                alpha[q] = 0.0f32;
                vn[q] = 0.0f32;
            }
            let px = f32::cast_from(px_u);
            let py = f32::cast_from(py_u);
            if inside {
                let pix = (py_u * w + px_u) as usize;
                #[unroll]
                for ch in 0..c {
                    vo[ch] = v_img[ch * (w * h) as usize + pix];
                }
                let mut d = 1.0e-4f32;
                let mut s_sum = 0.0f32;
                #[unroll]
                for q in 0..k {
                    let mut li = 0u32;
                    let mut valid = false;
                    if wide {
                        li = topk[pix * k + q];
                        valid = li != none;
                    } else {
                        li = (topk[pix * comptime![k / 2] + comptime![q / 2]] >> comptime![16 * (q as u32 % 2)]) & 65535u32;
                        valid = li != 65535u32;
                    }
                    if valid {
                        loc[q] = li;
                        let gu = ids[(start + li) as usize] as usize;
                        let dx = pxy[2 * gu] - px;
                        let dy = pxy[2 * gu + 1] - py;
                        let s = 0.5f32 * (conic[3 * gu] * dx * dx + conic[3 * gu + 2] * dy * dy) + conic[3 * gu + 1] * dx * dy;
                        let a = (-s).exp();
                        alpha[q] = a;
                        d += a;
                        let mut t = 0.0f32;
                        #[unroll]
                        for ch in 0..c {
                            t += feat[gu * c + ch] * vo[ch];
                        }
                        vn[q] = t;
                        s_sum += a * t;
                    }
                }
                let inv_d = 1.0f32 / d;
                #[unroll]
                for q in 0..k {
                    let a = alpha[q];
                    wq[q] = a * inv_d;
                    vsq[q] = -a * (vn[q] * inv_d - s_sum * inv_d * inv_d);
                }
            }

            if plane {
                let mut next = 0u32;
                loop {
                    // Smallest entry ≥ next among this pixel's slots, then over the plane.
                    let mut cand = 0u32;
                    cand += none;
                    #[unroll]
                    for q in 0..k {
                        let l = loc[q];
                        if l >= next && l < cand {
                            cand = l;
                        }
                    }
                    let e = plane_min(cand);
                    if e == none {
                        break;
                    }
                    next = e + 1u32;
                    let mut sw = 0.0f32;
                    let mut vs = 0.0f32;
                    #[unroll]
                    for q in 0..k {
                        if loc[q] == e {
                            sw = wq[q];
                            vs = vsq[q];
                        }
                    }
                    // The same Gaussian for the whole plane: uniform loads.
                    let gu = ids[(start + e) as usize] as usize;
                    let dx = pxy[2 * gu] - px;
                    let dy = pxy[2 * gu + 1] - py;
                    let ca = conic[3 * gu];
                    let cb = conic[3 * gu + 1];
                    let cc = conic[3 * gu + 2];
                    let s0 = vs * 0.5f32 * dx * dx;
                    let s1 = vs * dx * dy;
                    let s2 = vs * 0.5f32 * dy * dy;
                    let s3 = vs * (ca * dx + cb * dy);
                    let s4 = vs * (cb * dx + cc * dy);
                    if comptime![plane_width > 0] {
                        // Reduce-scatter: each xor step halves the values a lane holds,
                        // so F fields cost ~F + log2 shuffles instead of 5·F.
                        let fp = comptime![(c + 5).next_power_of_two()];
                        let mut v = Array::<f32>::new(fp);
                        #[unroll]
                        for f in 0..fp {
                            v[f] = 0.0f32;
                        }
                        #[unroll]
                        for ch in 0..c {
                            v[ch] = sw * vo[ch];
                        }
                        v[c] = s0;
                        v[c + 1] = s1;
                        v[c + 2] = s2;
                        v[c + 3] = s3;
                        v[c + 4] = s4;
                        let lane = UNIT_POS_PLANE;
                        let steps = comptime![fp.trailing_zeros() as usize];
                        let mut field = 0u32;
                        #[unroll]
                        for st in 0..steps {
                            let half = comptime![fp >> (st + 1)];
                            let m = comptime![plane_width >> (st as u32 + 1)];
                            let upper = (lane & m) != 0u32;
                            if upper {
                                field += half as u32;
                            }
                            #[unroll]
                            for i in 0..half {
                                let lo = v[i];
                                let hi = v[i + half];
                                let send = select(upper, lo, hi);
                                let keep = select(upper, hi, lo);
                                v[i] = keep + plane_shuffle_xor(send, m);
                            }
                        }
                        let rest = comptime![(plane_width >> steps as u32).trailing_zeros() as usize];
                        let mut tot = v[0];
                        #[unroll]
                        for r in 0..rest {
                            let m = comptime![(plane_width >> steps as u32) >> (r as u32 + 1)];
                            tot += plane_shuffle_xor(tot, m);
                        }
                        let low = comptime![(plane_width >> steps as u32) - 1];
                        let f = field as usize;
                        if (lane & low) == 0u32 && f < comptime![c + 5] {
                            if f == 0 {
                                hits[gu].fetch_add(1u32);
                            }
                            if f < c {
                                atomic_add(v_feat, gu * c + f, tot);
                            } else if f < comptime![c + 3] {
                                atomic_add(v_conic, 3 * gu + f - c, tot);
                            } else {
                                atomic_add(v_xy, 2 * gu + f - c - 3, tot);
                            }
                        }
                    } else {
                        #[unroll]
                        for ch in 0..c {
                            let t = plane_sum(sw * vo[ch]);
                            if plane_elect() {
                                atomic_add(v_feat, gu * c + ch, t);
                            }
                        }
                        let t0 = plane_sum(s0);
                        let t1 = plane_sum(s1);
                        let t2 = plane_sum(s2);
                        let t3 = plane_sum(s3);
                        let t4 = plane_sum(s4);
                        if plane_elect() {
                            hits[gu].fetch_add(1u32);
                            atomic_add(v_conic, 3 * gu, t0);
                            atomic_add(v_conic, 3 * gu + 1, t1);
                            atomic_add(v_conic, 3 * gu + 2, t2);
                            atomic_add(v_xy, 2 * gu, t3);
                            atomic_add(v_xy, 2 * gu + 1, t4);
                        }
                    }
                }
            } else {
                #[unroll]
                for q in 0..k {
                    let l = loc[q];
                    if l != none {
                        let gu = ids[(start + l) as usize] as usize;
                        hits[gu].fetch_add(1u32);
                        #[unroll]
                        for ch in 0..c {
                            atomic_add(v_feat, gu * c + ch, wq[q] * vo[ch]);
                        }
                        let vs = vsq[q];
                        let dx = pxy[2 * gu] - px;
                        let dy = pxy[2 * gu + 1] - py;
                        let ca = conic[3 * gu];
                        let cb = conic[3 * gu + 1];
                        let cc = conic[3 * gu + 2];
                        atomic_add(v_conic, 3 * gu, vs * 0.5f32 * dx * dx);
                        atomic_add(v_conic, 3 * gu + 1, vs * dx * dy);
                        atomic_add(v_conic, 3 * gu + 2, vs * 0.5f32 * dy * dy);
                        atomic_add(v_xy, 2 * gu, vs * (ca * dx + cb * dy));
                        atomic_add(v_xy, 2 * gu + 1, vs * (cb * dx + cc * dy));
                    }
                }
            }
        }
        }
    };
}

raster_backward_kernel!(bwd_native, f32, add_native);
raster_backward_kernel!(bwd_cas, u32, add_cas);

/// Projection backward: (v_center, v_conic) → (v_xy, v_scale, v_rot).
#[cube(launch)]
pub fn project_backward(
    scale: &[f32],
    rot: &[f32],
    v_c: &[f32],
    v_con: &[f32],
    g_xy: &mut [f32],
    g_scale: &mut [f32],
    g_rot: &mut [f32],
    n: u32,
    img_w: f32,
    img_h: f32,
    zx: f32,
    zy: f32,
) {
    let i = linear_index();
    if i >= n as usize {
        terminate!();
    }
    g_xy[2 * i] = v_c[2 * i] * img_w * zx;
    g_xy[2 * i + 1] = v_c[2 * i + 1] * img_h * zy;
    let va = v_con[3 * i] / (zx * zx);
    let vb = v_con[3 * i + 1] / (zx * zy);
    let vc = v_con[3 * i + 2] / (zy * zy);
    let th = rot[i];
    let sn = th.sin();
    let cs = th.cos();
    let sx = scale[2 * i];
    let sy = scale[2 * i + 1];
    let d1 = sx * sx;
    let d2 = sy * sy;
    let g_d1 = va * cs * cs + vb * cs * sn + vc * sn * sn;
    let g_d2 = va * sn * sn - vb * cs * sn + vc * cs * cs;
    g_scale[2 * i] = g_d1 * 2.0f32 * sx;
    g_scale[2 * i + 1] = g_d2 * 2.0f32 * sy;
    g_rot[i] = (d1 - d2) * (-2.0f32 * cs * sn * va + (cs * cs - sn * sn) * vb + 2.0f32 * cs * sn * vc);
}

/// Adam (PyTorch formulation) over one parameter tensor.
#[cube(launch)]
pub fn adam(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], n: u32, step_size: f32, inv_sqrt_bc2: f32) {
    let i = linear_index();
    if i >= n as usize {
        terminate!();
    }
    let gi = g[i];
    let mi = 0.9f32 * m[i] + 0.1f32 * gi;
    let vi = 0.999f32 * v[i] + 0.001f32 * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] -= step_size * mi / (vi.sqrt() * inv_sqrt_bc2 + 1.0e-8f32);
}

// ---------------------------------------------------------------- SSIM / loss
//
// SSIM uses an 11×11 separable Gaussian window with zero padding, on planar
// (one plane per channel) images. Each cube covers a strip 256 columns wide and
// `STRIP` rows tall of one channel (cube z): each unit owns one column and walks
// down the strip, keeping the last 11 horizontally filtered rows in registers.
// Every image row is staged once in shared memory (double-buffered, one barrier
// per row), so the halo costs 10 extra columns per 256 and 10 rows per STRIP.

/// Columns per strip (= units per cube) and rows per strip.
const SW: usize = 256;
const STRIP: u32 = 64;

/// Strip grid for a `w`×`h`×`c` planar image.
pub fn strip_grid(w: u32, h: u32, c: u32) -> (u32, u32, u32) {
    (w.div_ceil(SW as u32), h.div_ceil(STRIP), c)
}

/// Forward SSIM per pixel and channel. With `grad`, writes the derivative maps of
/// `scale · S` w.r.t. (μx, E[x²], E[xy]) to `o0`, `o1`, `o2`; otherwise writes the
/// SSIM map to `o0`. `clamp` clamps `x` to [0, 1] first (eval).
#[cube(launch)]
pub fn ssim_strip(
    x: &[f32],
    y: &[f32],
    win: &[f32],
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    w: u32,
    h: u32,
    scale: f32,
    #[comptime] grad: bool,
    #[comptime] clamp: bool,
) {
    let mut sx = Shared::<[f32]>::new_slice(comptime![2 * (SW + 10)]);
    let mut sy = Shared::<[f32]>::new_slice(comptime![2 * (SW + 10)]);
    let mut kw = Array::<f32>::new(11usize);
    let mut w1 = Array::<f32>::new(11usize);
    let mut w2 = Array::<f32>::new(11usize);
    let mut w11 = Array::<f32>::new(11usize);
    let mut w22 = Array::<f32>::new(11usize);
    let mut w12 = Array::<f32>::new(11usize);
    #[unroll]
    for t in 0..11usize {
        kw[t] = win[t];
        w1[t] = 0.0f32;
        w2[t] = 0.0f32;
        w11[t] = 0.0f32;
        w22[t] = 0.0f32;
        w12[t] = 0.0f32;
    }
    let lid = UNIT_POS as usize;
    let x0 = CUBE_POS_X as i32 * comptime![SW as i32];
    let ox = x0 + lid as i32;
    let y0 = CUBE_POS_Y as i32 * comptime![STRIP as i32];
    let plane = CUBE_POS_Z as usize * (w as usize * h as usize);
    let mut r = 0u32;
    while r < comptime![STRIP + 10] {
        let gy = y0 - 5i32 + r as i32;
        let buf = (r % 2u32) as usize * comptime![SW + 10];
        let row_ok = gy >= 0i32 && gy < h as i32;
        let mut p = lid;
        while p < comptime![SW + 10] {
            let gx = x0 - 5i32 + p as i32;
            let mut xv = 0.0f32;
            let mut yv = 0.0f32;
            if row_ok && gx >= 0i32 && gx < w as i32 {
                let j = plane + gy as usize * w as usize + gx as usize;
                xv = x[j];
                if clamp {
                    xv = f32::min(f32::max(xv, 0.0f32), 1.0f32);
                }
                yv = y[j];
            }
            sx[buf + p] = xv;
            sy[buf + p] = yv;
            p += SW;
        }
        sync_cube();
        let mut a = 0.0f32;
        let mut b = 0.0f32;
        let mut aa = 0.0f32;
        let mut bb = 0.0f32;
        let mut ab = 0.0f32;
        #[unroll]
        for t in 0..11usize {
            let kv = kw[t];
            let xv = sx[buf + lid + t];
            let yv = sy[buf + lid + t];
            a += kv * xv;
            b += kv * yv;
            aa += kv * xv * xv;
            bb += kv * yv * yv;
            ab += kv * xv * yv;
        }
        #[unroll]
        for t in 0..10usize {
            w1[t] = w1[t + 1];
            w2[t] = w2[t + 1];
            w11[t] = w11[t + 1];
            w22[t] = w22[t + 1];
            w12[t] = w12[t + 1];
        }
        w1[10] = a;
        w2[10] = b;
        w11[10] = aa;
        w22[10] = bb;
        w12[10] = ab;
        // The window now holds rows gy-10 ..= gy: output row gy - 5.
        let oy = gy - 5i32;
        if r >= 10u32 && oy < h as i32 && ox < w as i32 {
            let mut m1 = 0.0f32;
            let mut m2 = 0.0f32;
            let mut e11 = 0.0f32;
            let mut e22 = 0.0f32;
            let mut e12 = 0.0f32;
            #[unroll]
            for t in 0..11usize {
                let kv = kw[t];
                m1 += kv * w1[t];
                m2 += kv * w2[t];
                e11 += kv * w11[t];
                e22 += kv * w22[t];
                e12 += kv * w12[t];
            }
            let c1 = 0.0001f32;
            let c2 = 0.0009f32;
            let s11 = e11 - m1 * m1;
            let s22 = e22 - m2 * m2;
            let s12 = e12 - m1 * m2;
            let a1 = 2.0f32 * m1 * m2 + c1;
            let a2 = 2.0f32 * s12 + c2;
            let b1 = m1 * m1 + m2 * m2 + c1;
            let b2 = s11 + s22 + c2;
            let s = (a1 * a2) / (b1 * b2);
            let o = plane + oy as usize * w as usize + ox as usize;
            if grad {
                let d_mu1 = (2.0f32 * m2 * a2) / (b1 * b2) - 2.0f32 * m1 * s / b1;
                let d_s11 = -s / b2;
                let d_s12 = 2.0f32 * a1 / (b1 * b2);
                o0[o] = scale * (d_mu1 - 2.0f32 * m1 * d_s11 - m2 * d_s12);
                o1[o] = scale * d_s11;
                o2[o] = scale * d_s12;
            } else {
                o0[o] = s;
            }
        }
        r += 1u32;
    }
}

/// Loss gradient w.r.t. the render: the (symmetric) window convolution of the
/// three SSIM derivative maps, combined with x and y, plus the L1/L2 terms.
#[cube(launch)]
pub fn loss_grad_strip(
    a: &[f32],
    b: &[f32],
    cc: &[f32],
    win: &[f32],
    x: &[f32],
    y: &[f32],
    v_img: &mut [f32],
    w: u32,
    h: u32,
    l1: f32,
    l2: f32,
    inv_n: f32,
) {
    let mut sa = Shared::<[f32]>::new_slice(comptime![2 * (SW + 10)]);
    let mut sb = Shared::<[f32]>::new_slice(comptime![2 * (SW + 10)]);
    let mut sc = Shared::<[f32]>::new_slice(comptime![2 * (SW + 10)]);
    let mut kw = Array::<f32>::new(11usize);
    let mut wa = Array::<f32>::new(11usize);
    let mut wb = Array::<f32>::new(11usize);
    let mut wc = Array::<f32>::new(11usize);
    #[unroll]
    for t in 0..11usize {
        kw[t] = win[t];
        wa[t] = 0.0f32;
        wb[t] = 0.0f32;
        wc[t] = 0.0f32;
    }
    let lid = UNIT_POS as usize;
    let x0 = CUBE_POS_X as i32 * comptime![SW as i32];
    let ox = x0 + lid as i32;
    let y0 = CUBE_POS_Y as i32 * comptime![STRIP as i32];
    let plane = CUBE_POS_Z as usize * (w as usize * h as usize);
    let mut r = 0u32;
    while r < comptime![STRIP + 10] {
        let gy = y0 - 5i32 + r as i32;
        let buf = (r % 2u32) as usize * comptime![SW + 10];
        let row_ok = gy >= 0i32 && gy < h as i32;
        let mut p = lid;
        while p < comptime![SW + 10] {
            let gx = x0 - 5i32 + p as i32;
            let mut va = 0.0f32;
            let mut vb = 0.0f32;
            let mut vc = 0.0f32;
            if row_ok && gx >= 0i32 && gx < w as i32 {
                let j = plane + gy as usize * w as usize + gx as usize;
                va = a[j];
                vb = b[j];
                vc = cc[j];
            }
            sa[buf + p] = va;
            sb[buf + p] = vb;
            sc[buf + p] = vc;
            p += SW;
        }
        sync_cube();
        let mut ra = 0.0f32;
        let mut rb = 0.0f32;
        let mut rc = 0.0f32;
        #[unroll]
        for t in 0..11usize {
            let kv = kw[t];
            ra += kv * sa[buf + lid + t];
            rb += kv * sb[buf + lid + t];
            rc += kv * sc[buf + lid + t];
        }
        #[unroll]
        for t in 0..10usize {
            wa[t] = wa[t + 1];
            wb[t] = wb[t + 1];
            wc[t] = wc[t + 1];
        }
        wa[10] = ra;
        wb[10] = rb;
        wc[10] = rc;
        let oy = gy - 5i32;
        if r >= 10u32 && oy < h as i32 && ox < w as i32 {
            let mut va = 0.0f32;
            let mut vb = 0.0f32;
            let mut vc = 0.0f32;
            #[unroll]
            for t in 0..11usize {
                let kv = kw[t];
                va += kv * wa[t];
                vb += kv * wb[t];
                vc += kv * wc[t];
            }
            let o = plane + oy as usize * w as usize + ox as usize;
            let xv = x[o];
            let yv = y[o];
            let diff = xv - yv;
            let mut sign = 0.0f32;
            if diff > 0.0f32 {
                sign = 1.0f32;
            }
            if diff < 0.0f32 {
                sign = -1.0f32;
            }
            v_img[o] = l1 * sign * inv_n + l2 * 2.0f32 * diff * inv_n + va + 2.0f32 * xv * vb + yv * vc;
        }
        r += 1u32;
    }
}

/// Loss gradient without SSIM: the L1/L2 terms only (any layout).
#[cube(launch)]
pub fn loss_grad_plain(x: &[f32], y: &[f32], v_img: &mut [f32], total: u32, l1: f32, l2: f32, inv_n: f32) {
    let i = linear_index();
    if i >= total as usize {
        terminate!();
    }
    let diff = x[i] - y[i];
    let mut sign = 0.0f32;
    if diff > 0.0f32 {
        sign = 1.0f32;
    }
    if diff < 0.0f32 {
        sign = -1.0f32;
    }
    v_img[i] = l1 * sign * inv_n + l2 * 2.0f32 * diff * inv_n;
}

/// Per-cube partial sums of the SSIM map and of the squared error of the clamped
/// render (for eval). Writes 2 floats per cube.
#[cube(launch)]
pub fn eval_partials(ssim_map: &[f32], x: &[f32], y: &[f32], partial: &mut [f32], total: u32) {
    let mut sh_s = Shared::<[f32]>::new_slice(256usize);
    let mut sh_e = Shared::<[f32]>::new_slice(256usize);
    let i = linear_index();
    let t = UNIT_POS as usize;
    let mut s = 0.0f32;
    let mut e = 0.0f32;
    if i < total as usize {
        s = ssim_map[i];
        let xv = f32::min(f32::max(x[i], 0.0f32), 1.0f32);
        let d = xv - y[i];
        e = d * d;
    }
    sh_s[t] = s;
    sh_e[t] = e;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if t < stride {
            sh_s[t] += sh_s[t + stride];
            sh_e[t] += sh_e[t + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if t == 0usize {
        let cube = CUBE_POS_Y as usize * CUBE_COUNT_X as usize + CUBE_POS_X as usize;
        partial[2 * cube] = sh_s[0];
        partial[2 * cube + 1] = sh_e[0];
    }
}

// ---------------------------------------------------------------- quantization

/// Min and max of `v[0..n]` into `mm[0..2]` (one cube).
#[cube(launch)]
pub fn min_max(v: &[f32], mm: &mut [f32], n: u32) {
    let mut lo_s = Shared::<[f32]>::new_slice(256usize);
    let mut hi_s = Shared::<[f32]>::new_slice(256usize);
    let t = UNIT_POS;
    let mut lo = 3.0e38f32;
    let mut hi = 0.0f32;
    hi -= 3.0e38f32;
    let mut i = t;
    while i < n {
        let x = v[i as usize];
        lo = f32::min(lo, x);
        hi = f32::max(hi, x);
        i += 256u32;
    }
    lo_s[t as usize] = lo;
    hi_s[t as usize] = hi;
    sync_cube();
    let mut stride = 128u32;
    while stride > 0u32 {
        if t < stride {
            lo_s[t as usize] = f32::min(lo_s[t as usize], lo_s[(t + stride) as usize]);
            hi_s[t as usize] = f32::max(hi_s[t as usize], hi_s[(t + stride) as usize]);
        }
        sync_cube();
        stride /= 2u32;
    }
    if t == 0u32 {
        mm[0] = lo_s[0];
        mm[1] = hi_s[0];
    }
}

/// Straight-through quantization forward value: min/max mapped to `levels` steps.
#[cube(launch)]
pub fn quantize(v: &[f32], mm: &[f32], out: &mut [f32], n: u32, levels: f32) {
    let i = linear_index();
    if i >= n as usize {
        terminate!();
    }
    let lo = mm[0];
    let hi = mm[1];
    if hi > lo {
        let q = f32::min(f32::max(((v[i] - lo) / (hi - lo) * levels).round(), 0.0f32), levels);
        out[i] = lo + q / levels * (hi - lo);
    } else {
        out[i] = lo;
    }
}
