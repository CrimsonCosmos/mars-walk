//! Physically based Martian sky: suspended dust (Mie like, wavelength dependent) plus a thin
//! CO2 Rayleigh component, with a multiple scattering table (Hillaire 2020). Evaluated on the CPU
//! because the sun does not move.

use glam::Vec3;
use rayon::prelude::*;
use std::f32::consts::PI;

const R_GROUND: f32 = 3389.5; // km
const R_TOP: f32 = R_GROUND + 90.0;
const DUST_H: f32 = 11.0;
const CO2_H: f32 = 11.1;
pub const SKY_W: usize = 256;
pub const SKY_H: usize = 256;
/// Irradiance of the sun above the atmosphere, in renderer units.
pub const SUN_IRRADIANCE: f32 = 10.0;

/// Vertical optical depth of dust per channel (a clear-ish afternoon).
const TAU: Vec3 = Vec3::new(0.38, 0.40, 0.43);
const SSA: Vec3 = Vec3::new(0.975, 0.905, 0.735);
const GROUND_ALBEDO: Vec3 = Vec3::new(0.24, 0.14, 0.08);
const RAYLEIGH: Vec3 = Vec3::new(5.8e-5, 13.5e-5, 33.1e-5); // per km

fn hg(c: f32, g: f32) -> f32 {
    (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * c).max(1e-5).powf(1.5))
}

/// Dust phase function; blue concentrates more strongly forward, which gives blue sunsets.
fn dust_phase(c: f32) -> Vec3 {
    let lobe = |g: f32, narrow: f32, w: f32| 0.88 * ((1.0 - w) * hg(c, g) + w * hg(c, narrow)) + 0.12 * hg(c, -0.25);
    Vec3::new(lobe(0.54, 0.84, 0.04), lobe(0.57, 0.86, 0.10), lobe(0.61, 0.88, 0.22))
}

struct Medium {
    scat_dust: Vec3,
    scat_ray: Vec3,
    ext: Vec3,
}

fn medium(alt: f32) -> Medium {
    let d = (-alt.max(0.0) / DUST_H).exp();
    let c = (-alt.max(0.0) / CO2_H).exp();
    let ext_d = TAU / DUST_H * d;
    let scat_ray = RAYLEIGH * c;
    Medium { scat_dust: ext_d * SSA, scat_ray, ext: ext_d + scat_ray }
}

/// Distance to the sphere of radius `r` from a point at radius `pr`, ray cosine `mu`.
fn hit(pr: f32, mu: f32, r: f32) -> Option<f32> {
    // double precision: the planet radius dwarfs the path lengths
    let (pr, mu, r) = (pr as f64, mu as f64, r as f64);
    let b = pr * mu;
    let c = pr * pr - r * r;
    let d = b * b - c;
    if d < 0.0 {
        return None;
    }
    let s = d.sqrt();
    let t0 = -b - s;
    let t1 = -b + s;
    if t0 > 0.0 { Some(t0 as f32) } else if t1 > 0.0 { Some(t1 as f32) } else { None }
}

pub fn transmittance(alt: f32, mu: f32) -> Vec3 {
    let r = R_GROUND + alt.max(0.001);
    if hit(r, mu, R_GROUND).is_some() {
        return Vec3::ZERO;
    }
    let Some(len) = hit(r, mu, R_TOP) else { return Vec3::ONE };
    let n = 40;
    let mut od = Vec3::ZERO;
    let mut prev = 0.0;
    for i in 0..n {
        let t = len * ((i as f32 + 1.0) / n as f32).powi(2);
        let tm = 0.5 * (t + prev);
        let h = ((r * r + tm * tm + 2.0 * r * tm * mu) as f64).sqrt() as f32 - R_GROUND;
        od += medium(h).ext * (t - prev);
        prev = t;
    }
    (-od).exp()
}

const MS_N: usize = 32;

fn build_ms() -> Vec<Vec3> {
    (0..MS_N * MS_N)
        .into_par_iter()
        .map(|idx| {
            let mu_s = (idx % MS_N) as f32 / (MS_N - 1) as f32 * 2.0 - 1.0;
            let alt = ((idx / MS_N) as f32 / (MS_N - 1) as f32).powi(2) * (R_TOP - R_GROUND - 1.0) + 0.002;
            let r = R_GROUND + alt;
            let pos = Vec3::new(0.0, r, 0.0);
            let sun = Vec3::new((1.0 - mu_s * mu_s).max(0.0).sqrt(), mu_s, 0.0);
            let dirs = 64;
            let mut l2 = Vec3::ZERO;
            let mut f = Vec3::ZERO;
            for k in 0..dirs {
                let y = 1.0 - 2.0 * (k as f32 + 0.5) / dirs as f32;
                let phi = k as f32 * 2.399_963;
                let s = (1.0 - y * y).sqrt();
                let dir = Vec3::new(s * phi.cos(), y, s * phi.sin());
                let ground = hit(r, y, R_GROUND);
                let len = ground.or_else(|| hit(r, y, R_TOP)).unwrap_or(0.0);
                let steps = 20;
                let mut tr = Vec3::ONE;
                let mut prev = 0.0;
                for i in 0..steps {
                    let t = len * ((i as f32 + 1.0) / steps as f32).powi(2);
                    let dt = t - prev;
                    let p = pos + dir * (0.5 * (t + prev));
                    prev = t;
                    let pr = p.length();
                    let m = medium(pr - R_GROUND);
                    let step_tr = (-m.ext * dt).exp();
                    let scat = m.scat_dust + m.scat_ray;
                    let ts = transmittance(pr - R_GROUND, p.dot(sun) / pr);
                    let integ = (Vec3::ONE - step_tr) / m.ext.max(Vec3::splat(1e-9));
                    // forward peaked dust: use a blend of isotropic and directional phase
                    let c = dir.dot(sun);
                    let ph = dust_phase(c) * 0.5 + Vec3::splat(0.5 / (4.0 * PI));
                    l2 += tr * integ * scat * ts * ph;
                    f += tr * integ * scat;
                    tr *= step_tr;
                }
                if let Some(tg) = ground {
                    let p = (pos + dir * tg).normalize();
                    let ts = transmittance(0.01, p.dot(sun));
                    l2 += tr * GROUND_ALBEDO / PI * ts * p.dot(sun).max(0.0);
                }
            }
            let l2 = l2 / dirs as f32;
            let f = (f / dirs as f32).min(Vec3::splat(0.96));
            l2 / (Vec3::ONE - f)
        })
        .collect()
}

fn ms_lookup(table: &[Vec3], alt: f32, mu_s: f32) -> Vec3 {
    let u = ((mu_s * 0.5 + 0.5).clamp(0.0, 1.0)) * (MS_N - 1) as f32;
    let v = ((alt / (R_TOP - R_GROUND - 1.0)).max(0.0).sqrt().min(1.0)) * (MS_N - 1) as f32;
    let (i, j) = ((u as usize).min(MS_N - 2), (v as usize).min(MS_N - 2));
    let (fx, fy) = (u - i as f32, v - j as f32);
    let a = table[j * MS_N + i].lerp(table[j * MS_N + i + 1], fx);
    let b = table[(j + 1) * MS_N + i].lerp(table[(j + 1) * MS_N + i + 1], fx);
    a.lerp(b, fy)
}

/// Radiance of the sky along `dir` seen from just above the ground.
fn sky_radiance(ms: &[Vec3], dir: Vec3, sun: Vec3) -> Vec3 {
    let alt = 0.002;
    let r = R_GROUND + alt;
    let pos = Vec3::new(0.0, r, 0.0);
    let len = hit(r, dir.y, R_GROUND).or_else(|| hit(r, dir.y, R_TOP)).unwrap_or(0.0);
    let c = dir.dot(sun);
    let pd = dust_phase(c);
    let pr_ray = 3.0 / (16.0 * PI) * (1.0 + c * c);
    let steps = 64;
    let mut tr = Vec3::ONE;
    let mut l = Vec3::ZERO;
    let mut prev = 0.0;
    for i in 0..steps {
        let t = len * ((i as f32 + 1.0) / steps as f32).powi(2);
        let dt = t - prev;
        let p = pos + dir * (prev + 0.5 * dt);
        prev = t;
        let h = p.length() - R_GROUND;
        let m = medium(h);
        let mu_s = p.normalize().dot(sun);
        let ts = transmittance(h, mu_s);
        let psi = ms_lookup(ms, h, mu_s);
        let s = ts * (m.scat_dust * pd + m.scat_ray * pr_ray) + psi * (m.scat_dust + m.scat_ray);
        let step_tr = (-m.ext * dt).exp();
        l += tr * s * (Vec3::ONE - step_tr) / m.ext.max(Vec3::splat(1e-9));
        tr *= step_tr;
    }
    l * SUN_IRRADIANCE
}

/// Table parametrisation shared with the shader (`sky_uv` in common.wgsl).
fn dir_from_uv(u: f32, v: f32, sun_az: f32) -> Vec3 {
    let az = sun_az + u * u * PI;
    let s = v * 2.0 - 1.0;
    let el = s * s.abs() * PI * 0.5;
    Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin())
}

pub struct Sky {
    /// RGBA radiance table, SKY_W x SKY_H
    pub lut: Vec<[f32; 4]>,
    /// irradiance reaching a surface facing the sun
    pub sun_color: Vec3,
    /// spherical harmonics giving ambient radiance (irradiance / pi) for a normal
    pub sh: [Vec3; 9],
    pub sun_dir: Vec3,
}

impl Sky {
    pub fn compute(sun_dir: Vec3) -> Sky {
        let sun = sun_dir.normalize();
        let sun_az = sun.z.atan2(sun.x);
        let ms = build_ms();
        let lut: Vec<[f32; 4]> = (0..SKY_W * SKY_H)
            .into_par_iter()
            .map(|i| {
                let u = (i % SKY_W) as f32 / (SKY_W - 1) as f32;
                let v = (i / SKY_W) as f32 / (SKY_H - 1) as f32;
                let c = sky_radiance(&ms, dir_from_uv(u, v, sun_az), sun);
                [c.x, c.y, c.z, 1.0]
            })
            .collect();
        let sun_color = transmittance(0.002, sun.y) * SUN_IRRADIANCE;

        // ambient: sky above, sunlit ground below
        let n = 1024;
        let dirs: Vec<Vec3> = (0..n)
            .map(|k| {
                let y = 1.0 - 2.0 * (k as f32 + 0.5) / n as f32;
                let phi = k as f32 * 2.399_963;
                let s = (1.0 - y * y).sqrt();
                Vec3::new(s * phi.cos(), y, s * phi.sin())
            })
            .collect();
        let sky: Vec<Vec3> = dirs
            .par_iter()
            .map(|&d| if d.y > 0.0 { sky_radiance(&ms, d, sun) } else { Vec3::ZERO })
            .collect();
        let mut sky_down = Vec3::ZERO;
        for (d, l) in dirs.iter().zip(&sky) {
            sky_down += *l * d.y.max(0.0) * (4.0 * PI / n as f32);
        }
        let ground = GROUND_ALBEDO / PI * (sun_color * sun.y.max(0.0) * 0.85 + sky_down);
        let mut sh = [Vec3::ZERO; 9];
        for (d, l) in dirs.iter().zip(&sky) {
            let l = if d.y > 0.0 { *l } else { ground };
            for (i, b) in sh_basis(*d).iter().enumerate() {
                sh[i] += l * *b * (4.0 * PI / n as f32);
            }
        }
        // cosine lobe convolution, divided by pi
        for (i, c) in sh.iter_mut().enumerate() {
            let a = match i {
                0 => 1.0,
                1..=3 => 2.0 / 3.0,
                _ => 0.25,
            };
            *c *= a;
        }
        Sky { lut, sun_color, sh, sun_dir: sun }
    }
}

pub fn sh_basis(d: Vec3) -> [f32; 9] {
    [
        0.282095,
        0.488603 * d.y,
        0.488603 * d.z,
        0.488603 * d.x,
        1.092548 * 0.5 * 2.0 * d.x * d.y,
        1.092548 * d.y * d.z,
        0.315392 * (3.0 * d.z * d.z - 1.0),
        1.092548 * d.x * d.z,
        0.546274 * (d.x * d.x - d.y * d.y),
    ]
}
