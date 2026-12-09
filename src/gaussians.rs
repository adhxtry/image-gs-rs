//! The Gaussian set (host side), bit budgets and min/max quantization.

/// Tile edge in pixels (reference `BLOCK_X/BLOCK_Y`).
pub const TILE: u32 = 16;
/// Number of Gaussians kept per pixel (reference `topk`).
pub const TOPK: usize = 10;
/// Added to the top-K weight sum before normalizing (reference tiled `EPS`).
pub const EPS: f32 = 1e-4;
/// Most channels one Gaussian set can carry (reference `MAX_CHANNELS`).
pub const MAX_CHANNELS: u32 = 12;

/// N 2D Gaussians fitted to a `width`×`height` image with `channels` channels.
///
/// * `xy`    N×2, centers normalized to [0,1] (x = column, y = row)
/// * `scale` N×2, *inverse* standard deviation in image pixels (1/σ)
/// * `rot`   N,   angle in radians
/// * `feat`  N×C, color per channel, unconstrained
#[derive(Clone, Debug, Default)]
pub struct Gaussians {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub xy: Vec<f32>,
    pub scale: Vec<f32>,
    pub rot: Vec<f32>,
    pub feat: Vec<f32>,
}

impl Gaussians {
    pub fn new(width: u32, height: u32, channels: u32) -> Self {
        Self { width, height, channels, ..Default::default() }
    }

    pub fn len(&self) -> usize {
        self.rot.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rot.is_empty()
    }

    pub fn push(&mut self, xy: [f32; 2], scale: [f32; 2], rot: f32, feat: &[f32]) {
        debug_assert_eq!(feat.len(), self.channels as usize);
        self.xy.extend_from_slice(&xy);
        self.scale.extend_from_slice(&scale);
        self.rot.push(rot);
        self.feat.extend_from_slice(feat);
    }

    pub fn append(&mut self, other: &Gaussians) {
        assert_eq!(self.channels, other.channels);
        self.xy.extend_from_slice(&other.xy);
        self.scale.extend_from_slice(&other.scale);
        self.rot.extend_from_slice(&other.rot);
        self.feat.extend_from_slice(&other.feat);
    }

    /// Copy with every tensor min/max-quantized to `bits` (what the file stores).
    pub fn quantized(&self, bits: &Bits) -> Gaussians {
        let mut g = self.clone();
        quantize_in_place(&mut g.xy, bits.pos);
        quantize_in_place(&mut g.scale, bits.scale);
        quantize_in_place(&mut g.rot, bits.rot);
        quantize_in_place(&mut g.feat, bits.feat);
        g
    }

    /// Feature buffer replaced by a fixed pseudo-random color per Gaussian id
    /// (the reference's `vis_feat` view).
    pub fn with_id_colors(&self) -> Gaussians {
        let mut g = self.clone();
        g.channels = 3;
        g.feat = (0..self.len()).flat_map(|i| crate::vis::id_color(i as u32)).collect();
        g
    }
}

/// Bits per attribute. 32 means "raw f32", anything else min/max quantization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Bits {
    pub pos: u8,
    pub scale: u8,
    pub rot: u8,
    pub feat: u8,
}

impl Default for Bits {
    fn default() -> Self {
        Self::uniform(16)
    }
}

impl Bits {
    pub fn uniform(b: u8) -> Self {
        Self { pos: b, scale: b, rot: b, feat: b }
    }

    /// Bits per Gaussian as the paper counts them.
    pub fn per_gaussian(&self, channels: u32) -> u32 {
        2 * self.pos as u32 + 2 * self.scale as u32 + self.rot as u32 + channels * self.feat as u32
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        for b in [self.pos, self.scale, self.rot, self.feat] {
            anyhow::ensure!((1..=32).contains(&b), "bit widths must be within 1..=32, got {b}");
        }
        Ok(())
    }
}

/// Min and max of a tensor (0,0 when empty).
pub fn min_max(v: &[f32]) -> (f32, f32) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)))
}

/// Integer code of `x` in `[min, max]` mapped onto `[0, 2^bits - 1]`.
#[inline]
pub fn encode(x: f32, min: f32, max: f32, bits: u8) -> u32 {
    let levels = ((1u64 << bits) - 1) as f64;
    if max <= min {
        return 0;
    }
    let t = ((x - min) as f64 / (max - min) as f64 * levels).round();
    t.clamp(0.0, levels) as u32
}

#[inline]
pub fn decode(code: u32, min: f32, max: f32, bits: u8) -> f32 {
    let levels = ((1u64 << bits) - 1) as f64;
    if max <= min {
        return min;
    }
    (min as f64 + code as f64 / levels * (max - min) as f64) as f32
}

/// Per-tensor min/max quantization round trip (no-op for 32 bits).
pub fn quantize_in_place(v: &mut [f32], bits: u8) {
    if bits >= 32 {
        return;
    }
    let (lo, hi) = min_max(v);
    for x in v.iter_mut() {
        *x = decode(encode(*x, lo, hi, bits), lo, hi, bits);
    }
}

/// Number of Gaussians for a target bitrate: `floor(bpp·H·W / bits_per_gaussian)`.
pub fn gaussians_for_bpp(bpp: f64, width: u32, height: u32, channels: u32, bits: &Bits) -> usize {
    (bpp * width as f64 * height as f64 / bits.per_gaussian(channels) as f64).floor() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_round_trip_is_close() {
        let mut v: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        let orig = v.clone();
        quantize_in_place(&mut v, 16);
        let (lo, hi) = min_max(&orig);
        let step = (hi - lo) / 65535.0;
        for (a, b) in v.iter().zip(&orig) {
            assert!((a - b).abs() <= step * 0.51, "{a} vs {b}");
        }
    }

    #[test]
    fn bpp_count_matches_reference_formula() {
        let b = Bits::default();
        assert_eq!(b.per_gaussian(3), 16 * 8);
        assert_eq!(gaussians_for_bpp(0.5, 512, 512, 3, &b), 1024);
    }
}
