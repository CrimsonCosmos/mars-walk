//! Deterministic gradient / cellular noise used by terrain, rocks and textures.

#[inline]
pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
pub fn hash2(x: i32, y: i32, seed: u32) -> u32 {
    hash_u32((x as u32).wrapping_mul(0x8da6_b343) ^ hash_u32((y as u32).wrapping_add(seed.wrapping_mul(0x9e37_79b9))))
}

#[inline]
pub fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    hash_u32((x as u32).wrapping_mul(0x8da6_b343) ^ hash2(y, z, seed))
}

#[inline]
pub fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / 16_777_216.0
}

/// Small deterministic RNG for scatter and rock shapes.
pub struct Rng(u32);
impl Rng {
    pub fn new(seed: u32) -> Self {
        Rng(hash_u32(seed ^ 0xa5a5_1234) | 1)
    }
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        unit(self.0)
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn grad2(h: u32, x: f32, y: f32) -> f32 {
    use std::f32::consts::FRAC_1_SQRT_2 as D;
    const G: [(f32, f32); 8] = [
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (D, D),
        (-D, D),
        (D, -D),
        (-D, -D),
    ];
    let g = G[(h >> 13) as usize & 7];
    g.0 * x + g.1 * y
}

/// Gradient noise in roughly [-1, 1]. `period` > 0 makes it tile.
pub fn perlin2p(x: f32, y: f32, period: i32, seed: u32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (ix, iy) = (fx as i32, fy as i32);
    let (tx, ty) = (x - fx, y - fy);
    let w = |v: i32| if period > 0 { v.rem_euclid(period) } else { v };
    let (x0, x1, y0, y1) = (w(ix), w(ix + 1), w(iy), w(iy + 1));
    let a = grad2(hash2(x0, y0, seed), tx, ty);
    let b = grad2(hash2(x1, y0, seed), tx - 1.0, ty);
    let c = grad2(hash2(x0, y1, seed), tx, ty - 1.0);
    let d = grad2(hash2(x1, y1, seed), tx - 1.0, ty - 1.0);
    let u = fade(tx);
    lerp(lerp(a, b, u), lerp(c, d, u), fade(ty)) * 1.41
}

pub fn perlin2(x: f32, y: f32, seed: u32) -> f32 {
    perlin2p(x, y, 0, seed)
}

pub fn fbm2(x: f32, y: f32, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let (mut px, mut py) = (x, y);
    for i in 0..octaves {
        sum += amp * perlin2(px, py, seed.wrapping_add(i * 131));
        amp *= 0.5;
        // rotate between octaves to hide the lattice
        let nx = px * 1.6 + py * 1.2;
        py = py * 1.6 - px * 1.2;
        px = nx;
    }
    sum
}

/// Tiling fbm over a unit square; `freq` is the base lattice count.
pub fn fbm_tile(u: f32, v: f32, freq: i32, octaves: u32, gain: f32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut f = freq;
    for i in 0..octaves {
        sum += amp * perlin2p(u * f as f32, v * f as f32, f, seed.wrapping_add(i * 977));
        amp *= gain;
        f *= 2;
    }
    sum
}

/// Cellular noise: (distance to nearest, distance to second nearest, id of nearest, vector to nearest).
pub fn worley2(x: f32, y: f32, period: i32, seed: u32) -> (f32, f32, u32, (f32, f32)) {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (mut d1, mut d2, mut id, mut off) = (9.0f32, 9.0f32, 0u32, (0.0, 0.0));
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (cx, cy) = (ix + dx, iy + dy);
            let (wx, wy) = if period > 0 { (cx.rem_euclid(period), cy.rem_euclid(period)) } else { (cx, cy) };
            let h = hash2(wx, wy, seed);
            let px = cx as f32 + unit(h);
            let py = cy as f32 + unit(hash_u32(h));
            let (vx, vy) = (x - px, y - py);
            let d = (vx * vx + vy * vy).sqrt();
            if d < d1 {
                d2 = d1;
                d1 = d;
                id = h;
                off = (vx, vy);
            } else if d < d2 {
                d2 = d;
            }
        }
    }
    (d1, d2, id, off)
}

#[inline]
fn grad3(h: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = (h >> 11) & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 { y } else if h == 12 || h == 14 { x } else { z };
    (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
}

pub fn perlin3(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let (fx, fy, fz) = (x.floor(), y.floor(), z.floor());
    let (ix, iy, iz) = (fx as i32, fy as i32, fz as i32);
    let (tx, ty, tz) = (x - fx, y - fy, z - fz);
    let g = |dx: i32, dy: i32, dz: i32| {
        grad3(hash3(ix + dx, iy + dy, iz + dz, seed), tx - dx as f32, ty - dy as f32, tz - dz as f32)
    };
    let (u, v, w) = (fade(tx), fade(ty), fade(tz));
    lerp(
        lerp(lerp(g(0, 0, 0), g(1, 0, 0), u), lerp(g(0, 1, 0), g(1, 1, 0), u), v),
        lerp(lerp(g(0, 0, 1), g(1, 0, 1), u), lerp(g(0, 1, 1), g(1, 1, 1), u), v),
        w,
    )
}

pub fn fbm3(p: [f32; 3], octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut f = 1.0;
    for i in 0..octaves {
        sum += amp * perlin3(p[0] * f, p[1] * f, p[2] * f, seed.wrapping_add(i * 613));
        amp *= 0.5;
        f *= 2.03;
    }
    sum
}
