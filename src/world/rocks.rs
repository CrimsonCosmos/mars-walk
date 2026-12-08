//! Procedural rock meshes: fractured convex cores with noise weathering and vesicles.

use super::noise::*;
use glam::Vec3;
use std::collections::HashMap;

pub const VARIANTS: usize = 16;
pub const LODS: usize = 4;
const LOD_SUBDIV: [u32; LODS] = [5, 4, 3, 1];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RockVertex {
    pub pos: [f32; 3],
    /// cavity occlusion
    pub ao: f32,
    pub normal: [f32; 3],
    pub _pad: f32,
}

pub struct RockMesh {
    pub vertices: Vec<RockVertex>,
    pub indices: Vec<u32>,
}

pub fn icosphere(subdiv: u32) -> (Vec<Vec3>, Vec<u32>) {
    let t = (1.0 + 5.0f32.sqrt()) / 2.0;
    let mut v: Vec<Vec3> = [
        (-1.0, t, 0.0), (1.0, t, 0.0), (-1.0, -t, 0.0), (1.0, -t, 0.0),
        (0.0, -1.0, t), (0.0, 1.0, t), (0.0, -1.0, -t), (0.0, 1.0, -t),
        (t, 0.0, -1.0), (t, 0.0, 1.0), (-t, 0.0, -1.0), (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| Vec3::new(x, y, z).normalize())
    .collect();
    let mut idx: Vec<u32> = vec![
        0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
        3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
    ];
    for _ in 0..subdiv {
        let mut cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut mid = |a: u32, b: u32, v: &mut Vec<Vec3>| {
            *cache.entry((a.min(b), a.max(b))).or_insert_with(|| {
                v.push(((v[a as usize] + v[b as usize]) * 0.5).normalize());
                v.len() as u32 - 1
            })
        };
        let mut next = Vec::with_capacity(idx.len() * 4);
        for tri in idx.chunks(3) {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            let ab = mid(a, b, &mut v);
            let bc = mid(b, c, &mut v);
            let ca = mid(c, a, &mut v);
            next.extend_from_slice(&[a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca]);
        }
        idx = next;
    }
    (v, idx)
}

struct Shape {
    planes: Vec<(Vec3, f32)>,
    axes: Vec3,
    seed: u32,
    lumpy: f32,
    pits: f32,
    sharp: f32,
}

impl Shape {
    fn new(variant: usize) -> Self {
        let mut rng = Rng::new(1000 + variant as u32 * 7);
        // 0..8 angular blocks, 8..12 slabs, 12..16 weathered pitted lumps
        let (nplanes, axes, lumpy, pits, sharp) = match variant {
            0..=7 => (
                11 + (rng.next() * 8.0) as usize,
                Vec3::new(1.0, rng.range(0.55, 0.82), rng.range(0.68, 0.95)),
                0.18,
                if variant.is_multiple_of(3) { 0.08 } else { 0.0 },
                0.025,
            ),
            8..=11 => (10, Vec3::new(1.15, rng.range(0.23, 0.37), rng.range(0.78, 1.0)), 0.1, 0.0, 0.01),
            _ => (
                7,
                Vec3::new(1.0, rng.range(0.6, 0.8), rng.range(0.75, 0.95)),
                0.32,
                0.11,
                0.1,
            ),
        };
        let mut planes = Vec::new();
        for i in 0..nplanes {
            let z = rng.range(-1.0, 1.0);
            let a = rng.range(0.0, std::f32::consts::TAU);
            let s = (1.0 - z * z).sqrt();
            let mut n = Vec3::new(s * a.cos(), z, s * a.sin());
            let mut h = rng.range(0.56, 0.92);
            if (8..12).contains(&variant) {
                if i < 2 {
                    // bedding planes: flat top and bottom
                    n = Vec3::new(rng.range(-0.07, 0.07), if i == 0 { 1.0 } else { -1.0 }, rng.range(-0.07, 0.07)).normalize();
                } else {
                    // joints break the slab edges nearly vertically
                    let a = (i as f32 - 2.0 + rng.range(-0.35, 0.35)) / (nplanes - 2) as f32 * std::f32::consts::TAU;
                    n = Vec3::new(a.cos(), rng.range(-0.22, 0.22), a.sin()).normalize();
                    h = rng.range(0.5, 0.86);
                }
            }
            planes.push((n, h));
        }
        Shape { planes, axes, seed: 5000 + variant as u32 * 31, lumpy, pits, sharp }
    }

    /// Returns (position, cavity occlusion) along direction `d`.
    fn eval(&self, d: Vec3, detail: u32) -> (Vec3, f32) {
        let warp = Vec3::new(
            fbm3((d * 2.1).to_array(), 3, self.seed ^ 1),
            fbm3((d * 2.1).to_array(), 3, self.seed ^ 2),
            fbm3((d * 2.1).to_array(), 3, self.seed ^ 3),
        );
        let w = (d + warp * 0.16).normalize();
        // smooth minimum of the fracture planes
        let mut r: f32 = 1.0;
        for &(n, h) in &self.planes {
            let c = w.dot(n);
            if c > 0.05 {
                let t = h / c;
                let k = self.sharp;
                let m = (0.5 + 0.5 * (r - t) / k).clamp(0.0, 1.0);
                r = r * (1.0 - m) + t * m - k * m * (1.0 - m);
            }
        }
        r *= 1.0 + self.lumpy * fbm3((d * 1.6).to_array(), 3, self.seed);
        // thin beds weather into ledges around the sides of slabs
        if self.axes.y < 0.4 {
            let y = d.y * r * 3.8 + fbm3((d * 2.3).to_array(), 2, self.seed ^ 5) * 2.2;
            let ledge = smoothstep(0.35, 0.65, (y - y.floor() - 0.5).abs() * 2.0);
            let side = 1.0 - smoothstep(0.55, 0.9, d.y.abs());
            let depth = 0.03 + 0.09 * (fbm3((d * 3.1).to_array(), 2, self.seed ^ 6) + 0.35).clamp(0.0, 1.0);
            r *= 1.0 - ledge * depth * side;
        }
        let mut cavity = 0.0;
        if detail >= 3 {
            let ridge = 0.5 - fbm3((d * 4.0).to_array(), 3, self.seed ^ 7).abs() * 2.0;
            let n = fbm3((d * 8.5).to_array(), if detail >= 5 { 3 } else { 2 }, self.seed ^ 8);
            let disp = -ridge.max(0.0).powi(2) * 0.03 + n * 0.075;
            r *= 1.0 + disp;
            cavity += (-disp).max(0.0) * 4.0 - disp.min(0.0).abs() * 0.0;
            if self.pits > 0.0 {
                let (d1, _, _, _) = worley3(d * 6.5, self.seed ^ 11);
                let pit = smoothstep(0.42, 0.12, d1);
                r *= 1.0 - pit * self.pits;
                cavity += pit * self.pits * 3.5;
            }
        }
        (d * r * self.axes, (1.0 - cavity).clamp(0.35, 1.0))
    }
}

fn worley3(p: Vec3, seed: u32) -> (f32, f32, u32, ()) {
    let c = p.floor();
    let (mut d1, mut d2, mut id) = (9.0f32, 9.0f32, 0);
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y, z) = (c.x as i32 + dx, c.y as i32 + dy, c.z as i32 + dz);
                let h = hash3(x, y, z, seed);
                let q = Vec3::new(
                    x as f32 + unit(h),
                    y as f32 + unit(hash_u32(h)),
                    z as f32 + unit(hash_u32(h ^ 99)),
                );
                let d = p.distance(q);
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    id = h;
                } else if d < d2 {
                    d2 = d;
                }
            }
        }
    }
    (d1, d2, id, ())
}

pub fn build_mesh(variant: usize, lod: usize) -> RockMesh {
    let shape = Shape::new(variant);
    let subdiv = LOD_SUBDIV[lod];
    let (dirs, indices) = icosphere(subdiv);
    let mut vertices: Vec<RockVertex> = dirs
        .iter()
        .map(|&d| {
            let (p, ao) = shape.eval(d, subdiv);
            RockVertex { pos: p.to_array(), ao, normal: [0.0; 3], _pad: 0.0 }
        })
        .collect();
    let mut normals = vec![Vec3::ZERO; vertices.len()];
    for t in indices.chunks(3) {
        let a = Vec3::from(vertices[t[0] as usize].pos);
        let b = Vec3::from(vertices[t[1] as usize].pos);
        let c = Vec3::from(vertices[t[2] as usize].pos);
        let n = (b - a).cross(c - a);
        for &i in t {
            normals[i as usize] += n;
        }
    }
    for (v, n) in vertices.iter_mut().zip(normals) {
        v.normal = n.normalize_or_zero().to_array();
    }
    RockMesh { vertices, indices }
}

/// Vertical half extent of a variant (unit scale), used to seat rocks in the soil.
pub fn half_height(variant: usize) -> f32 {
    let s = Shape::new(variant);
    let (top, _) = s.eval(Vec3::Y, 1);
    let (bot, _) = s.eval(-Vec3::Y, 1);
    (top.y - bot.y) * 0.5
}
