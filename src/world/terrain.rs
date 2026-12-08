//! The Martian landscape as a deterministic function of (x, z), plus cached height maps.
//! Y is up, -Z is the direction the player faces at spawn.

use super::noise::*;
use rayon::prelude::*;

pub const NEAR_EXTENT: f32 = 1024.0;
pub const NEAR_RES: usize = 4096;
pub const FAR_EXTENT: f32 = 24576.0;
pub const FAR_RES: usize = 4096;

#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub height: f32,
    /// 0..1 fine wind blown sand
    pub sand: f32,
    /// 0..1 exposed flagstone bedrock
    pub bedrock: f32,
    /// 0..1 darkness of the loose material (basaltic sand)
    pub dark: f32,
    /// 0..1 layered cliff material
    pub strata: f32,
}

/// Isolated hills and mesas placed to compose the horizon: (x, z, radius, height, seed).
const BUTTES: &[(f32, f32, f32, f32, u32)] = &[
    (-260.0, -760.0, 150.0, 34.0, 11),
    (-640.0, -1250.0, 330.0, 82.0, 12),
    (-180.0, -1900.0, 420.0, 105.0, 13),
    (520.0, -1500.0, 140.0, 58.0, 14),
    (930.0, -2350.0, 380.0, 150.0, 15),
    (-1900.0, -900.0, 700.0, 130.0, 16),
    (1700.0, 400.0, 500.0, 90.0, 17),
    (-800.0, 1500.0, 450.0, 75.0, 18),
    (600.0, 2400.0, 800.0, 170.0, 19),
];

/// Value at distance `d` (in crater radii) of a unit crater's cross section.
fn crater_profile(d: f32) -> (f32, f32) {
    let bowl = if d < 1.0 { -(1.0 - d * d) } else { 0.0 };
    let r = (d - 1.0) / if d < 1.0 { 0.22 } else { 0.45 };
    (bowl, (-r * r).exp())
}

/// Sum of random impact craters on a jittered grid. Returns (height, floor sand).
fn craters(x: f32, z: f32, cell: f32, rmin: f32, rmax: f32, prob: f32, seed: u32) -> (f32, f32) {
    let (ix, iz) = ((x / cell).floor() as i32, (z / cell).floor() as i32);
    let mut h = 0.0;
    let mut floor = 0.0f32;
    for dz in -1..=1 {
        for dx in -1..=1 {
            let (cx, cz) = (ix + dx, iz + dz);
            let mut rng = Rng::new(hash2(cx, cz, seed));
            if rng.next() > prob {
                continue;
            }
            let px = (cx as f32 + rng.next()) * cell;
            let pz = (cz as f32 + rng.next()) * cell;
            let r = rmin * (rmax / rmin).powf(rng.next().powi(2));
            let fresh = rng.range(0.25, 1.0);
            let dist = ((x - px).powi(2) + (z - pz).powi(2)).sqrt();
            if dist > r * 2.6 {
                continue;
            }
            // keep the spawn area walkable
            if (px * px + pz * pz).sqrt() < r * 1.7 + 12.0 {
                continue;
            }
            let wob = 1.0 + 0.12 * perlin2(x / (r * 0.45), z / (r * 0.45), seed ^ 77);
            let d = dist / r * wob;
            let (bowl, rim) = crater_profile(d);
            h += r * (bowl * 0.2 * fresh + rim * 0.055 * fresh);
            floor = floor.max(smoothstep(0.85, 0.35, d));
        }
    }
    (h, floor)
}

/// A mesa / butte with a talus apron and a cliff band. Returns (height, cliffness).
fn butte(x: f32, z: f32, bx: f32, bz: f32, r: f32, h: f32, seed: u32) -> (f32, f32) {
    let (dx, dz) = (x - bx, z - bz);
    let d = (dx * dx + dz * dz).sqrt();
    if d > r * 2.2 {
        return (0.0, 0.0);
    }
    let warp = fbm2(x / (r * 0.55), z / (r * 0.55), 5, seed) * 0.62 + fbm2(x / (r * 0.12), z / (r * 0.12), 3, seed ^ 5) * 0.12;
    let s = 1.0 - d / r + warp;
    if s <= -0.35 {
        return (0.0, 0.0);
    }
    // gullies carve the slopes
    let gully = (perlin2(x / (r * 0.07), z / (r * 0.07), seed ^ 9)).abs();
    let talus = smoothstep(-0.35, 0.42, s);
    let talus = talus * talus * 0.48;
    let cliff1 = smoothstep(0.34, 0.40, s) * 0.27;
    let cliff2 = smoothstep(0.50, 0.55, s) * 0.2;
    let cap = smoothstep(0.55, 1.2, s) * 0.08;
    let mut v = talus + cliff1 + cliff2 + cap;
    v *= 1.0 - 0.09 * (1.0 - gully) * smoothstep(0.55, 0.3, s) * smoothstep(-0.2, 0.2, s);
    let cliffness = smoothstep(0.31, 0.36, s) * smoothstep(0.62, 0.55, s) + 0.45 * smoothstep(-0.05, 0.3, s) * smoothstep(0.36, 0.3, s);
    // resistant beds stand out as ledges; softer ones weather back
    let bed = h * 0.055;
    let lv = v * h / bed + fbm2(x / (r * 0.3), z / (r * 0.3), 2, seed ^ 13) * 1.5;
    let ledged = (lv.floor() + smoothstep(0.55, 0.95, lv - lv.floor()) - lv) * bed;
    let rough = fbm2(x / (r * 0.045), z / (r * 0.045), 3, seed ^ 21) * h * 0.045;
    let on_slope = smoothstep(0.05, 0.3, s);
    (v * h + ledged * cliffness.clamp(0.0, 1.0) * 0.85 + rough * on_slope, cliffness.clamp(0.0, 1.0))
}

/// Evaluate the landscape. `texel` is the sampling spacing; finer features are skipped.
pub fn sample(x: f32, z: f32, texel: f32) -> Surface {
    let fine = |wavelength: f32| smoothstep(texel * 1.5, texel * 3.0, wavelength);

    // regional relief
    let mut h = fbm2(x / 900.0, z / 900.0, 4, 1) * 28.0 + fbm2(x / 210.0, z / 210.0, 3, 2) * 5.0;

    // masks, domain warped so patches have natural outlines
    let wx = x + fbm2(x / 23.0, z / 23.0, 3, 31) * 16.0;
    let wz = z + fbm2(x / 23.0, z / 23.0, 3, 32) * 16.0;
    let bed_n = fbm2(wx / 75.0, wz / 75.0, 4, 3);
    let bedrock = smoothstep(0.06, 0.2, bed_n);
    let sand_n = fbm2(wx / 48.0 + 17.0, wz / 48.0 - 9.0, 4, 4);
    let sand = smoothstep(-0.03, 0.17, sand_n) * (1.0 - bedrock);
    let dark = smoothstep(-0.02, 0.3, fbm2(wx / 160.0, wz / 160.0, 4, 5));

    // meso relief
    let mut meso = 0.0;
    meso += perlin2(x / 41.0, z / 41.0, 6) * 0.85 * fine(41.0);
    meso += perlin2(x / 13.0, z / 13.0, 7) * 0.3 * fine(13.0);
    meso += perlin2(x / 4.3, z / 4.3, 8) * 0.09 * fine(4.3);
    meso += perlin2(x / 1.4, z / 1.4, 9) * 0.028 * fine(1.4);
    meso += perlin2(x / 0.55, z / 0.55, 10) * 0.011 * fine(0.55);
    h += meso * (1.0 - 0.55 * sand);

    // craters at three scales
    let (c1, f1) = if texel < 6.0 { craters(x, z, 55.0, 1.6, 11.0, 0.4, 100) } else { (0.0, 0.0) };
    let (c2, f2) = craters(x, z, 340.0, 14.0, 62.0, 0.45, 200);
    let (c3, f3) = craters(x, z, 2100.0, 90.0, 420.0, 0.4, 300);
    h += c1 + c2 + c3;
    let crater_floor = f1.max(f2).max(f3 * 0.6);
    let sand = (sand + crater_floor * 0.8).clamp(0.0, 1.0) * (1.0 - bedrock * (1.0 - crater_floor));

    // wind ripples (transverse aeolian ridges) in sandy places
    if sand > 0.01 && texel < 1.0 {
        let warp = fbm2(x / 5.0, z / 5.0, 3, 40) * 1.7;
        let phase = (x * 0.83 + z * 0.56) / 2.1 + warp;
        let t = phase - phase.floor();
        // asymmetric: long windward side, short lee side
        let crest = if t < 0.68 { smoothstep(0.0, 0.68, t) } else { 1.0 - smoothstep(0.68, 1.0, t) };
        let amp = 0.17 * (0.6 + 0.8 * perlin2(x / 7.0, z / 7.0, 41).abs());
        h += crest * amp * smoothstep(0.15, 0.75, sand) * fine(2.1);
    }

    // flagstone pavement: broken plates with open joints and low ledges
    if bedrock > 0.01 {
        // layered ledges
        let layer = (fbm2(x / 17.0, z / 17.0, 4, 50) * 3.2 + h * 0.15) / 0.34;
        let step = layer.floor() + smoothstep(0.78, 1.0, layer - layer.floor());
        h += (step - layer) * 0.16 * bedrock + bedrock * 0.1;
        if texel < 0.6 {
            let qx = x + perlin2(x / 0.9, z / 0.9, 51) * 0.28;
            let qz = z + perlin2(x / 0.9, z / 0.9, 52) * 0.28;
            let (d1, d2, id, off) = worley2(qx / 1.35, qz / 1.1, 0, 53);
            let edge = smoothstep(0.015, 0.14, d2 - d1);
            let tiltx = unit(hash_u32(id ^ 1)) - 0.5;
            let tiltz = unit(hash_u32(id ^ 2)) - 0.5;
            let lift = (unit(hash_u32(id ^ 3)) - 0.35) * 0.09;
            let plate = lift + (off.0 * tiltx + off.1 * tiltz) * 0.1;
            h += bedrock * (plate * edge - 0.055 * (1.0 - edge));
        }
    }

    // mesas and buttes
    let mut strata = 0.0f32;
    let mut mesa = 0.0f32;
    for &(bx, bz, r, bh, seed) in BUTTES {
        let (v, c) = butte(x, z, bx, bz, r, bh, seed);
        mesa = mesa.max(v);
        strata = strata.max(c);
    }
    // a layered mountain to the north east and the ancient crater rim around everything
    let (mv, mc) = butte(x, z, 3900.0, -5600.0, 2500.0, 950.0, 90);
    mesa = mesa.max(mv);
    strata = strata.max(mc * 0.8);
    h += mesa;

    let rx = x + 900.0;
    let rz = z + 400.0;
    let rd = (rx * rx + rz * rz).sqrt() + fbm2(x / 2300.0, z / 2300.0, 4, 60) * 2600.0;
    if rd > 5200.0 {
        let wall = smoothstep(5600.0, 9200.0, rd);
        let ridge = 1.0 - fbm2(x / 1300.0, z / 1300.0, 5, 61).abs() * 2.0;
        let spur = 1.0 - fbm2(x / 380.0, z / 380.0, 4, 62).abs() * 2.0;
        let swell = fbm2(x / 2900.0, z / 2900.0, 3, 63);
        h += wall * (330.0 + 520.0 * swell + 190.0 * ridge * ridge + 35.0 * spur) + smoothstep(5200.0, 6400.0, rd) * 40.0 * spur;
        strata = strata.max(wall * smoothstep(0.7, 0.95, spur) * 0.25);
    }

    Surface {
        height: h,
        sand,
        bedrock: bedrock * (1.0 - crater_floor * 0.7),
        dark,
        strata,
    }
}

/// A square grid of cached samples, centred on `center`.
#[derive(Clone)]
pub struct HeightMap {
    pub center: [f32; 2],
    pub extent: f32,
    pub res: usize,
    pub heights: Vec<f32>,
    /// sand, bedrock, dark, strata at half resolution
    pub material: Vec<[u8; 4]>,
}

impl HeightMap {
    pub fn generate(center: [f32; 2], extent: f32, res: usize) -> Self {
        let texel = extent / res as f32;
        let origin = [center[0] - extent * 0.5, center[1] - extent * 0.5];
        let mut heights = vec![0.0f32; res * res];
        let mres = res / 2;
        let mut material = vec![[0u8; 4]; mres * mres];
        // heights are rows of texel centres; material takes every other sample
        heights
            .par_chunks_mut(res * 2)
            .zip(material.par_chunks_mut(mres))
            .enumerate()
            .for_each(|(block, (hrows, mrow))| {
                for j in 0..2 {
                    let z = origin[1] + ((block * 2 + j) as f32 + 0.5) * texel;
                    for i in 0..res {
                        let x = origin[0] + (i as f32 + 0.5) * texel;
                        let s = sample(x, z, texel);
                        hrows[j * res + i] = s.height;
                        if j == 0 && i % 2 == 0 {
                            let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            mrow[i / 2] = [q(s.sand), q(s.bedrock), q(s.dark), q(s.strata)];
                        }
                    }
                }
            });
        HeightMap { center, extent, res, heights, material }
    }

    pub fn contains(&self, x: f32, z: f32, margin: f32) -> bool {
        let half = self.extent * 0.5 - margin;
        (x - self.center[0]).abs() < half && (z - self.center[1]).abs() < half
    }

    /// Bilinear height lookup (clamped at the borders).
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let texel = self.extent / self.res as f32;
        let u = (x - (self.center[0] - self.extent * 0.5)) / texel - 0.5;
        let v = (z - (self.center[1] - self.extent * 0.5)) / texel - 0.5;
        let u = u.clamp(0.0, (self.res - 2) as f32);
        let v = v.clamp(0.0, (self.res - 2) as f32);
        let (i, j) = (u as usize, v as usize);
        let (fx, fy) = (u - i as f32, v - j as f32);
        let r = self.res;
        let a = self.heights[j * r + i] * (1.0 - fx) + self.heights[j * r + i + 1] * fx;
        let b = self.heights[(j + 1) * r + i] * (1.0 - fx) + self.heights[(j + 1) * r + i + 1] * fx;
        a * (1.0 - fy) + b * fy
    }

    pub fn material_at(&self, x: f32, z: f32) -> [f32; 4] {
        let mres = self.res / 2;
        let texel = self.extent / mres as f32;
        let u = ((x - (self.center[0] - self.extent * 0.5)) / texel).clamp(0.0, (mres - 1) as f32);
        let v = ((z - (self.center[1] - self.extent * 0.5)) / texel).clamp(0.0, (mres - 1) as f32);
        let m = self.material[v as usize * mres + u as usize];
        m.map(|c| c as f32 / 255.0)
    }

    /// Sun visibility per texel, from marching the height field toward the sun.
    pub fn sun_visibility(&self, sun: [f32; 3]) -> Vec<u8> {
        let res = self.res;
        let texel = self.extent / res as f32;
        let hlen = (sun[0] * sun[0] + sun[2] * sun[2]).sqrt().max(1e-4);
        let (dx, dz) = (sun[0] / hlen, sun[2] / hlen);
        let slope = sun[1] / hlen;
        let origin = [self.center[0] - self.extent * 0.5, self.center[1] - self.extent * 0.5];
        let mut out = vec![255u8; res * res];
        out.par_chunks_mut(res).enumerate().for_each(|(j, row)| {
            for (i, px) in row.iter_mut().enumerate() {
                let x = origin[0] + (i as f32 + 0.5) * texel;
                let z = origin[1] + (j as f32 + 0.5) * texel;
                let h0 = self.heights[j * res + i] + 0.5;
                let mut t = texel * 1.5;
                let mut vis = 1.0f32;
                while t < 3500.0 {
                    let (sx, sz) = (x + dx * t, z + dz * t);
                    if !self.contains(sx, sz, texel) {
                        break;
                    }
                    let clearance = (h0 + slope * t) - self.height(sx, sz);
                    vis = vis.min((clearance / (t * 0.012) + 0.5).clamp(0.0, 1.0));
                    if vis <= 0.0 {
                        break;
                    }
                    t += (t * 0.06).max(texel);
                }
                *px = (vis * 255.0) as u8;
            }
        });
        out
    }
}

/// The near (detailed) and far (panoramic) maps together.
pub struct Terrain {
    pub near: HeightMap,
    pub far: HeightMap,
}

impl Terrain {
    pub fn new(center: [f32; 2]) -> Self {
        Self::with_resolution(center, NEAR_RES, FAR_RES)
    }

    pub fn with_resolution(center: [f32; 2], near_res: usize, far_res: usize) -> Self {
        let near_extent = NEAR_EXTENT * near_res as f32 / NEAR_RES as f32;
        let (near, far) = rayon::join(
            || HeightMap::generate(center, near_extent, near_res),
            || HeightMap::generate([0.0, 0.0], FAR_EXTENT, far_res),
        );
        Terrain { near, far }
    }

    /// Height as the renderer draws it: near map, cross faded into the far map at its border.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        let half = self.near.extent * 0.5;
        let d = (x - self.near.center[0]).abs().max((z - self.near.center[1]).abs());
        let w = smoothstep(half - 48.0, half - 4.0, d);
        if w <= 0.0 {
            self.near.height(x, z)
        } else if w >= 1.0 {
            self.far.height(x, z)
        } else {
            self.near.height(x, z) * (1.0 - w) + self.far.height(x, z) * w
        }
    }

    pub fn normal(&self, x: f32, z: f32) -> glam::Vec3 {
        let e = 0.25;
        let dx = self.height(x + e, z) - self.height(x - e, z);
        let dz = self.height(x, z + e) - self.height(x, z - e);
        glam::Vec3::new(-dx, 2.0 * e, -dz).normalize()
    }
}
