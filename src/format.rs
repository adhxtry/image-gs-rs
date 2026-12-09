//! `.igs` files (little-endian):
//!
//! ```text
//! magic "IGS1" | version u16 | flags u16 (bit0 zstd, bit1 pixel_center)
//! H u32 | W u32 | C u16 | N u32 | groups: u8 count + u8 per map | bit depth u8
//! bits: pos u8, scale u8, rot u8, feat u8           (32 = raw f32)
//! for each of xy, scale, rot, feat: min f32, max f32
//! payload (zstd): bit-packed codes, attribute-major (all xy, then scale, rot, feat)
//! ```

use crate::gaussians::{Bits, Gaussians, decode, encode, min_max};
use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

const MAGIC: &[u8; 4] = b"IGS1";
const VERSION: u16 = 1;
const FLAG_ZSTD: u16 = 1;
const FLAG_PIXEL_CENTER: u16 = 2;

pub struct IgsFile {
    pub gaussians: Gaussians,
    pub bits: Bits,
    pub groups: Vec<u8>,
    pub bit_depth: u8,
    pub pixel_center: bool,
}

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, v: u32, bits: u8) {
        let mut v = v as u64 & ((1u64 << bits) - 1);
        let mut bits = bits as u32;
        while bits > 0 {
            let take = (64 - self.n).min(bits);
            self.acc |= (v & ((1u64 << take) - 1)) << self.n;
            self.n += take;
            v >>= take;
            bits -= take;
            while self.n >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.n -= 8;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
}

impl BitReader<'_> {
    fn get(&mut self, bits: u8) -> Result<u32> {
        while self.n < bits as u32 {
            ensure!(self.pos < self.data.len(), "truncated payload");
            self.acc |= (self.data[self.pos] as u64) << self.n;
            self.pos += 1;
            self.n += 8;
        }
        let v = (self.acc & ((1u64 << bits) - 1)) as u32;
        self.acc >>= bits;
        self.n -= bits as u32;
        Ok(v)
    }
}

fn tensors(g: &Gaussians) -> [&[f32]; 4] {
    [&g.xy, &g.scale, &g.rot, &g.feat]
}

fn bit_list(b: &Bits) -> [u8; 4] {
    [b.pos, b.scale, b.rot, b.feat]
}

pub fn encode_bytes(f: &IgsFile) -> Result<Vec<u8>> {
    let g = &f.gaussians;
    f.bits.validate()?;
    let mut h = Vec::new();
    h.extend_from_slice(MAGIC);
    h.extend_from_slice(&VERSION.to_le_bytes());
    let flags = FLAG_ZSTD | if f.pixel_center { FLAG_PIXEL_CENTER } else { 0 };
    h.extend_from_slice(&flags.to_le_bytes());
    h.extend_from_slice(&g.height.to_le_bytes());
    h.extend_from_slice(&g.width.to_le_bytes());
    h.extend_from_slice(&(g.channels as u16).to_le_bytes());
    h.extend_from_slice(&(g.len() as u32).to_le_bytes());
    h.push(f.groups.len() as u8);
    h.extend_from_slice(&f.groups);
    h.push(f.bit_depth);
    let bits = bit_list(&f.bits);
    h.extend_from_slice(&bits);
    let mut bw = BitWriter { out: Vec::new(), acc: 0, n: 0 };
    for (t, &b) in tensors(g).iter().zip(&bits) {
        let (lo, hi) = min_max(t);
        h.extend_from_slice(&lo.to_le_bytes());
        h.extend_from_slice(&hi.to_le_bytes());
        for &x in t.iter() {
            let code = if b >= 32 { x.to_bits() } else { encode(x, lo, hi, b) };
            bw.put(code, b);
        }
    }
    let payload = zstd::encode_all(&bw.finish()[..], 19)?;
    h.extend_from_slice(&payload);
    Ok(h)
}

pub fn decode_bytes(data: &[u8]) -> Result<IgsFile> {
    let mut p = 0usize;
    let mut take = |n: usize| -> Result<&[u8]> {
        ensure!(p + n <= data.len(), "file truncated");
        let s = &data[p..p + n];
        p += n;
        Ok(s)
    };
    if take(4)? != MAGIC {
        bail!("not an .igs file");
    }
    let version = u16::from_le_bytes(take(2)?.try_into()?);
    ensure!(version == VERSION, "unsupported .igs version {version}");
    let flags = u16::from_le_bytes(take(2)?.try_into()?);
    let height = u32::from_le_bytes(take(4)?.try_into()?);
    let width = u32::from_le_bytes(take(4)?.try_into()?);
    let channels = u16::from_le_bytes(take(2)?.try_into()?) as u32;
    let n = u32::from_le_bytes(take(4)?.try_into()?) as usize;
    let ng = take(1)?[0] as usize;
    let groups = take(ng)?.to_vec();
    let bit_depth = take(1)?[0];
    let b = take(4)?;
    let bits = Bits { pos: b[0], scale: b[1], rot: b[2], feat: b[3] };
    bits.validate()?;
    let mut ranges = [(0f32, 0f32); 4];
    for r in &mut ranges {
        let lo = f32::from_le_bytes(take(4)?.try_into()?);
        let hi = f32::from_le_bytes(take(4)?.try_into()?);
        *r = (lo, hi);
    }
    let rest = &data[p..];
    let payload = if flags & FLAG_ZSTD != 0 { zstd::decode_all(rest).context("zstd payload")? } else { rest.to_vec() };
    let mut br = BitReader { data: &payload, pos: 0, acc: 0, n: 0 };
    let lens = [2 * n, 2 * n, n, n * channels as usize];
    let bl = bit_list(&bits);
    let mut out: [Vec<f32>; 4] = Default::default();
    for i in 0..4 {
        let (lo, hi) = ranges[i];
        out[i] = (0..lens[i])
            .map(|_| br.get(bl[i]).map(|c| if bl[i] >= 32 { f32::from_bits(c) } else { decode(c, lo, hi, bl[i]) }))
            .collect::<Result<_>>()?;
    }
    let [xy, scale, rot, feat] = out;
    Ok(IgsFile {
        gaussians: Gaussians { width, height, channels, xy, scale, rot, feat },
        bits,
        groups,
        bit_depth,
        pixel_center: flags & FLAG_PIXEL_CENTER != 0,
    })
}

pub fn save(path: &Path, f: &IgsFile) -> Result<usize> {
    let b = encode_bytes(f)?;
    if let Some(d) = path.parent() {
        if !d.as_os_str().is_empty() {
            std::fs::create_dir_all(d)?;
        }
    }
    std::fs::write(path, &b).with_context(|| format!("writing {}", path.display()))?;
    Ok(b.len())
}

pub fn load(path: &Path) -> Result<IgsFile> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    decode_bytes(&b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_matches_quantized_values() {
        let mut g = Gaussians::new(64, 48, 3);
        for i in 0..100 {
            let f = i as f32;
            g.push([f / 100.0, 1.0 - f / 100.0], [0.2 + f * 0.01, 0.3], f * 0.1, &[f * 0.01, -0.5, 2.0]);
        }
        for b in [Bits::uniform(16), Bits { pos: 12, scale: 10, rot: 7, feat: 5 }, Bits::uniform(32)] {
            let f = IgsFile { gaussians: g.clone(), bits: b, groups: vec![3], bit_depth: 8, pixel_center: true };
            let back = decode_bytes(&encode_bytes(&f).unwrap()).unwrap();
            let q = g.quantized(&b);
            assert_eq!(back.gaussians.xy, q.xy);
            assert_eq!(back.gaussians.scale, q.scale);
            assert_eq!(back.gaussians.rot, q.rot);
            assert_eq!(back.gaussians.feat, q.feat);
            assert!(back.pixel_center);
        }
    }
}
