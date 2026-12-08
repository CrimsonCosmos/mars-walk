//! CDLOD terrain node selection and shadow cascade fitting.

use crate::world::scatter::{CASCADES, frustum_planes};
use crate::world::terrain::Terrain;
use glam::{Mat4, Vec3};

pub const LEAF: f32 = 4.0;
pub const RANGE: f32 = 5.5;
pub const QUADS: u32 = 32;
const LEVELS: u32 = 12;

pub fn grid_mesh() -> (Vec<[f32; 2]>, Vec<u32>) {
    let n = QUADS + 1;
    let mut v = Vec::new();
    for j in 0..n {
        for i in 0..n {
            v.push([i as f32, j as f32]);
        }
    }
    let mut idx = Vec::new();
    for j in 0..QUADS {
        for i in 0..QUADS {
            let a = j * n + i;
            let (b, c, d) = (a + 1, a + n, a + n + 1);
            // counter clockwise seen from above
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    (v, idx)
}

#[derive(Default)]
pub struct Nodes {
    /// x, z, size, level
    pub main: Vec<[f32; 4]>,
    pub shadow: [Vec<[f32; 4]>; CASCADES],
}

pub fn select_nodes(terrain: &Terrain, eye: Vec3, view_proj: Mat4, cascades: &[(Vec3, f32); CASCADES]) -> Nodes {
    let planes = frustum_planes(view_proj);
    let mut out = Nodes::default();
    let root = LEAF * (1 << (LEVELS - 1)) as f32;
    for z in -2..2 {
        for x in -2..2 {
            visit(terrain, eye, &planes, cascades, x as f32 * root, z as f32 * root, LEVELS - 1, &mut out);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn visit(
    terrain: &Terrain,
    eye: Vec3,
    planes: &[glam::Vec4; 5],
    cascades: &[(Vec3, f32); CASCADES],
    x: f32,
    z: f32,
    level: u32,
    out: &mut Nodes,
) {
    let size = LEAF * (1 << level) as f32;
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for j in 0..=4 {
        for i in 0..=4 {
            let h = terrain.height(x + size * i as f32 / 4.0, z + size * j as f32 / 4.0);
            lo = lo.min(h);
            hi = hi.max(h);
        }
    }
    let margin = (size * 0.12).min(250.0) + 1.0;
    let min = Vec3::new(x, lo - margin, z);
    let max = Vec3::new(x + size, hi + margin, z + size);
    let dist = (eye.clamp(min, max) - eye).length();
    if level > 0 && dist < size * 0.5 * RANGE {
        let half = size * 0.5;
        for (dx, dz) in [(0.0, 0.0), (half, 0.0), (0.0, half), (half, half)] {
            visit(terrain, eye, planes, cascades, x + dx, z + dz, level - 1, out);
        }
        return;
    }
    let node = [x, z, size, level as f32];
    let center = (min + max) * 0.5;
    let extent = (max - min) * 0.5;
    if planes.iter().all(|p| p.truncate().dot(center) + p.w + p.truncate().abs().dot(extent) >= 0.0) {
        out.main.push(node);
    }
    for (i, &(c, r)) in cascades.iter().enumerate() {
        // include up-sun casters for the wider cascades
        let reach = r * if i >= 2 { 1.6 } else { 1.15 } + 3.0;
        if (c.clamp(min, max) - c).length() < reach {
            out.shadow[i].push(node);
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Cascade {
    pub view_proj: Mat4,
    pub center: Vec3,
    pub radius: f32,
}

/// Stable cascades: each bounds a frustum slice with a sphere and snaps to whole texels.
pub fn cascades(
    eye: Vec3,
    dir: Vec3,
    aspect: f32,
    fov_y: f32,
    splits: &[f32; CASCADES + 1],
    sun: Vec3,
    res: u32,
) -> [Cascade; CASCADES] {
    let t = (fov_y * 0.5).tan();
    let k2 = t * t * (1.0 + aspect * aspect);
    std::array::from_fn(|i| {
        let (n, f) = (splits[i], splits[i + 1]);
        let (c, r) = if k2 >= (f - n) / (f + n) {
            (f, f * k2.sqrt())
        } else {
            let c = 0.5 * (f + n) * (1.0 + k2);
            (c, 0.5 * ((f - n).powi(2) + 2.0 * (f * f + n * n) * k2 + (f + n).powi(2) * k2 * k2).sqrt())
        };
        let radius = (r * 16.0).ceil() / 16.0;
        let center = eye + dir * c;
        let light_view = Mat4::look_to_rh(Vec3::ZERO, -sun, Vec3::Y);
        let mut lc = light_view.transform_point3(center);
        let texel = 2.0 * radius / res as f32;
        lc.x = (lc.x / texel).floor() * texel;
        lc.y = (lc.y / texel).floor() * texel;
        let back = radius + 500.0;
        let proj = Mat4::orthographic_rh(
            lc.x - radius,
            lc.x + radius,
            lc.y - radius,
            lc.y + radius,
            -lc.z - back,
            -lc.z + radius + 100.0,
        );
        Cascade { view_proj: proj * light_view, center, radius }
    })
}
