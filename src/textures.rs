//! Procedurally synthesised, seamlessly tiling surface materials.

use crate::world::noise::*;
use rayon::prelude::*;

pub const SIZE: usize = 1024;
pub const LAYERS: usize = 4;
/// metres covered by one tile: regolith, ripple sand, bedrock, rock face
pub const TILE_M: [f32; LAYERS] = [2.0, 2.6, 3.4, 1.0];
/// relief in metres encoded by height 0..1
pub const RELIEF_M: [f32; LAYERS] = [0.030, 0.016, 0.060, 0.045];

pub struct MaterialTextures {
    /// per mip: all layers concatenated, RGBA8 sRGB colour + linear height
    pub albedo: Vec<Vec<u8>>,
    /// per mip: normal x, normal y, occlusion, unused
    pub normal: Vec<Vec<u8>>,
}

#[derive(Clone, Copy)]
struct Texel {
    col: [f32; 3],
    h: f32,
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

const DUST: [f32; 3] = [0.232, 0.142, 0.083];
const DARK: [f32; 3] = [0.050, 0.040, 0.036];
const LIGHT: [f32; 3] = [0.37, 0.28, 0.20];
const ROCK: [f32; 3] = [0.108, 0.078, 0.062];
const RUST: [f32; 3] = [0.20, 0.098, 0.050];

/// Scattered angular grains on a periodic cell grid; keeps the highest one.
fn grains(t: &mut Texel, u: f32, v: f32, cells: i32, prob: f32, size: f32, height: f32, base: f32, seed: u32) {
    let (x, y) = (u * cells as f32, v * cells as f32);
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (cx, cy) = (ix + dx, iy + dy);
            let mut rng = Rng::new(hash2(cx.rem_euclid(cells), cy.rem_euclid(cells), seed));
            if rng.next() > prob {
                continue;
            }
            let px = cx as f32 + rng.next();
            let py = cy as f32 + rng.next();
            let r = size * rng.range(0.45, 1.0);
            let (vx, vy) = (x - px, y - py);
            let a = rng.range(0.0, std::f32::consts::PI);
            let (s, c) = a.sin_cos();
            let rx = vx * c - vy * s;
            let ry = (vx * s + vy * c) * rng.range(1.0, 1.7);
            // facetted outline
            let ang = ry.atan2(rx);
            let wob = 1.0 + 0.22 * (ang * 3.0 + a * 7.0).sin() + 0.12 * (ang * 5.0 + a * 3.0).sin();
            let d = (rx * rx + ry * ry).sqrt() * wob / r;
            if d >= 1.0 {
                continue;
            }
            let dome = (1.0 - d * d).sqrt();
            let facet = 1.0 + 0.25 * (rx / r * rng.range(-1.0, 1.0) + ry / r * rng.range(-1.0, 1.0));
            let h = base + height * dome * facet * (r / size);
            if h > t.h {
                let pick = rng.next();
                let col = if pick < 0.34 {
                    DARK
                } else if pick < 0.76 {
                    ROCK
                } else if pick < 0.9 {
                    RUST
                } else {
                    LIGHT
                };
                // thin dust film settles on grains
                let film = rng.range(0.05, 0.55);
                t.col = scale3(mix3(col, DUST, film), rng.range(0.8, 1.2));
                t.h = h;
            }
        }
    }
}

fn regolith(u: f32, v: f32) -> Texel {
    let n = fbm_tile(u, v, 5, 6, 0.55, 11);
    let fine = fbm_tile(u, v, 96, 3, 0.6, 12);
    let mut t = Texel {
        col: scale3(mix3(DUST, ROCK, (n * 1.4 + 0.1).clamp(0.0, 0.55)), 1.0 + fine * 0.55),
        h: 0.2 + n * 0.22 + fine * 0.09,
    };
    let warp = (fbm_tile(u, v, 24, 3, 0.5, 13) * 0.006, fbm_tile(u, v, 24, 3, 0.5, 14) * 0.006);
    let (u, v) = (u + warp.0, v + warp.1);
    grains(&mut t, u, v, 19, 0.45, 0.34, 0.62, 0.2, 101);
    grains(&mut t, u, v, 47, 0.62, 0.40, 0.34, 0.2, 102);
    grains(&mut t, u, v, 110, 0.7, 0.46, 0.19, 0.19, 103);
    grains(&mut t, u, v, 250, 0.7, 0.55, 0.09, 0.18, 104);
    t
}

fn sand(u: f32, v: f32) -> Texel {
    let warp = fbm_tile(u, v, 4, 4, 0.55, 21);
    let ph = (u * 24.0 + v * 9.0) + warp * 1.7;
    let f = ph - ph.floor();
    let crest = if f < 0.65 { smoothstep(0.0, 0.65, f) } else { 1.0 - smoothstep(0.65, 1.0, f) };
    let strength = (0.25 + fbm_tile(u, v, 6, 3, 0.5, 22) * 1.2).clamp(0.0, 0.7);
    let grain = fbm_tile(u, v, 160, 2, 0.7, 23);
    let patch = fbm_tile(u, v, 7, 4, 0.55, 24);
    let base = mix3(scale3(DUST, 0.98), scale3(RUST, 0.85), (patch * 1.2).clamp(0.0, 0.35));
    let base = mix3(base, DARK, (crest * strength * 0.3 + patch.min(0.0).abs() * 0.4).clamp(0.0, 0.45));
    let mut t = Texel { col: scale3(base, 1.0 + grain * 0.5), h: 0.2 + crest * strength * 0.42 + grain * 0.16 };
    let h = t.h;
    grains(&mut t, u, v, 210, 0.25 * crest + 0.05, 0.5, 0.12, h - 0.05, 201);
    grains(&mut t, u, v, 60, 0.07, 0.3, 0.3, h - 0.04, 202);
    t
}

fn bedrock(u: f32, v: f32) -> Texel {
    let wu = u + fbm_tile(u, v, 6, 4, 0.55, 31) * 0.07;
    let wv = v + fbm_tile(u, v, 6, 4, 0.55, 32) * 0.07;
    // two crack sets: wide joints and hairlines
    let (e1, e2, _, _) = worley2(wu * 5.0, wv * 5.0, 5, 34);
    let (f1, f2, _, _) = worley2(wu * 17.0, wv * 17.0, 17, 35);
    let crack = 1.0 - smoothstep(0.0, 0.05, e2 - e1);
    let hair = (1.0 - smoothstep(0.0, 0.07, f2 - f1)) * smoothstep(0.0, 0.2, fbm_tile(u, v, 5, 3, 0.5, 36));
    let n = fbm_tile(u, v, 8, 6, 0.55, 37);
    let lam = fbm_tile(wu, wv * 1.0 + wu * 2.0, 14, 4, 0.6, 38);
    let layers = ((wv * 21.0 + lam * 1.6) * std::f32::consts::TAU).sin() * smoothstep(-0.1, 0.25, lam);
    let fine = fbm_tile(u, v, 128, 2, 0.6, 39);
    let mut col = mix3([0.170, 0.115, 0.080], [0.300, 0.220, 0.152], (n * 1.8 + 0.4).clamp(0.0, 1.0));
    col = mix3(col, ROCK, (-lam * 2.0).clamp(0.0, 0.6));
    col = scale3(col, 1.0 + layers * 0.07 + fine * 0.45);
    let dust_pocket = smoothstep(0.0, 0.2, -n);
    col = mix3(col, DUST, (dust_pocket * 0.85 + crack * 0.35 + hair * 0.15).min(1.0));
    let h = 0.6 + n * 0.4 + layers * 0.025 + fine * 0.1 - crack * 0.2 - hair * 0.05;
    let mut t = Texel { col, h };
    grains(&mut t, u, v, 90, 0.4, 0.45, 0.14, h - 0.06, 301);
    grains(&mut t, u, v, 26, 0.22, 0.38, 0.32, h - 0.08, 302);
    t
}

fn rock_face(u: f32, v: f32) -> Texel {
    let wu = u + fbm_tile(u, v, 5, 4, 0.55, 41) * 0.09;
    let wv = v + fbm_tile(u, v, 5, 4, 0.55, 42) * 0.09;
    let n = fbm_tile(wu, wv, 4, 6, 0.58, 43);
    let ridge = 1.0 - (fbm_tile(wu, wv, 9, 4, 0.55, 44)).abs() * 3.0;
    let fine = fbm_tile(u, v, 90, 3, 0.6, 45);
    let (p1, _, pid, _) = worley2(u * 38.0, v * 38.0, 38, 46);
    let pit_zone = smoothstep(0.0, 0.18, fbm_tile(u, v, 4, 3, 0.5, 47));
    let pit = smoothstep(0.38, 0.1, p1) * pit_zone * if unit(pid) > 0.35 { 1.0 } else { 0.0 };
    let (c1, c2, _, _) = worley2(wu * 6.0, wv * 6.0, 6, 48);
    let crack = 1.0 - smoothstep(0.0, 0.04, c2 - c1);
    let mottle = fbm_tile(wu, wv, 13, 4, 0.6, 49);
    let mut col = mix3([0.072, 0.056, 0.048], [0.180, 0.124, 0.086], (n * 1.9 + 0.45).clamp(0.0, 1.0));
    col = mix3(col, RUST, (mottle * 2.2 - 0.15).clamp(0.0, 0.55));
    col = mix3(col, LIGHT, ((-mottle - 0.2) * 2.0).clamp(0.0, 0.35));
    col = scale3(col, 1.0 + fine * 0.8);
    col = mix3(col, DUST, (pit * 0.35 + crack * 0.5).min(1.0));
    let h = 0.55 + n * 0.55 + ridge.max(0.0).powi(3) * 0.14 + fine * 0.12 - pit * 0.22 - crack * 0.2;
    let mut t = Texel { col, h };
    // pale phenocrysts
    let (q1, _, qid, _) = worley2(u * 150.0, v * 150.0, 150, 50);
    if q1 < 0.22 && unit(qid) > 0.82 {
        t.col = mix3(t.col, LIGHT, 0.7);
    }
    t
}

fn to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5) as u8
}

fn from_srgb(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn build_layer(layer: usize) -> (Vec<u8>, Vec<u8>) {
    let gen_fn: fn(f32, f32) -> Texel = match layer {
        0 => regolith,
        1 => sand,
        2 => bedrock,
        _ => rock_face,
    };
    let texels: Vec<Texel> = (0..SIZE * SIZE)
        .into_par_iter()
        .map(|i| gen_fn((i % SIZE) as f32 / SIZE as f32, (i / SIZE) as f32 / SIZE as f32))
        .collect();
    let at = |x: i32, y: i32| texels[(y.rem_euclid(SIZE as i32) as usize) * SIZE + x.rem_euclid(SIZE as i32) as usize].h;
    let texel_m = TILE_M[layer] / SIZE as f32;
    let relief = RELIEF_M[layer];
    let mut albedo = vec![0u8; SIZE * SIZE * 4];
    let mut normal = vec![0u8; SIZE * SIZE * 4];
    albedo
        .par_chunks_mut(SIZE * 4)
        .zip(normal.par_chunks_mut(SIZE * 4))
        .enumerate()
        .for_each(|(y, (arow, nrow))| {
            for x in 0..SIZE {
                let t = texels[y * SIZE + x];
                let (xi, yi) = (x as i32, y as i32);
                let dx = (at(xi + 1, yi) - at(xi - 1, yi)) * relief / (2.0 * texel_m);
                let dy = (at(xi, yi + 1) - at(xi, yi - 1)) * relief / (2.0 * texel_m);
                let len = (dx * dx + dy * dy + 1.0).sqrt();
                // cavity occlusion from the local neighbourhood
                let mut around = 0.0;
                for (ox, oy) in [(7, 0), (-7, 0), (0, 7), (0, -7), (5, 5), (-5, 5), (5, -5), (-5, -5)] {
                    around += (at(xi + ox, yi + oy) - t.h).max(0.0);
                }
                let ao = (1.0 - around / 8.0 * relief / (7.0 * texel_m) * 0.9).clamp(0.35, 1.0);
                for c in 0..3 {
                    arow[x * 4 + c] = to_srgb(t.col[c]);
                }
                arow[x * 4 + 3] = (t.h.clamp(0.0, 1.0) * 255.0) as u8;
                nrow[x * 4] = ((-dx / len * 0.5 + 0.5) * 255.0) as u8;
                nrow[x * 4 + 1] = ((-dy / len * 0.5 + 0.5) * 255.0) as u8;
                nrow[x * 4 + 2] = (ao * 255.0) as u8;
                nrow[x * 4 + 3] = 255;
            }
        });
    (albedo, normal)
}

fn downsample(src: &[u8], size: usize, srgb: bool) -> Vec<u8> {
    let half = size / 2;
    let mut out = vec![0u8; half * half * 4];
    out.par_chunks_mut(half * 4).enumerate().for_each(|(y, row)| {
        for x in 0..half {
            for c in 0..4 {
                let px = |dx: usize, dy: usize| src[((y * 2 + dy) * size + x * 2 + dx) * 4 + c];
                row[x * 4 + c] = if srgb && c < 3 {
                    to_srgb((from_srgb(px(0, 0)) + from_srgb(px(1, 0)) + from_srgb(px(0, 1)) + from_srgb(px(1, 1))) / 4.0)
                } else {
                    ((px(0, 0) as u32 + px(1, 0) as u32 + px(0, 1) as u32 + px(1, 1) as u32 + 2) / 4) as u8
                };
            }
        }
    });
    out
}

pub fn mip_count() -> u32 {
    SIZE.trailing_zeros() + 1
}

pub fn generate() -> MaterialTextures {
    let mut albedo: Vec<Vec<u8>> = vec![Vec::new(); mip_count() as usize];
    let mut normal = albedo.clone();
    for layer in 0..LAYERS {
        let (mut a, mut n) = build_layer(layer);
        let mut size = SIZE;
        for mip in 0..mip_count() as usize {
            albedo[mip].extend_from_slice(&a);
            normal[mip].extend_from_slice(&n);
            if size > 1 {
                a = downsample(&a, size, true);
                n = downsample(&n, size, false);
                size /= 2;
            }
        }
    }
    MaterialTextures { albedo, normal }
}
