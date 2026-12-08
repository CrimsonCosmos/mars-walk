//! Deterministic, cell based rock scatter with distance LOD and culling.

use super::noise::*;
use super::rocks::{LODS, VARIANTS, half_height};
use super::terrain::Terrain;
use glam::{Mat4, Quat, Vec3, Vec4};
use rayon::prelude::*;
use std::collections::HashMap;

pub const CASCADES: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Debug)]
pub struct Instance {
    /// xyz position, w uniform scale
    pub pos_scale: [f32; 4],
    pub rot: [f32; 4],
    /// tone variation, ground height under rock, dust cover, fade
    pub params: [f32; 4],
}

#[derive(Clone, Copy)]
pub struct Rock {
    pub inst: Instance,
    pub variant: u8,
}

struct Class {
    cell: f32,
    count: u32,
    rmin: f32,
    rmax: f32,
    range: f32,
}

/// pebbles, cobbles, rocks, blocks, boulders, flagstones, outcrops
const CLASSES: [Class; 7] = [
    Class { cell: 2.0, count: 130, rmin: 0.008, rmax: 0.05, range: 18.0 },
    Class { cell: 6.0, count: 130, rmin: 0.03, rmax: 0.13, range: 62.0 },
    Class { cell: 20.0, count: 110, rmin: 0.11, rmax: 0.55, range: 240.0 },
    Class { cell: 80.0, count: 110, rmin: 0.35, rmax: 2.2, range: 900.0 },
    Class { cell: 320.0, count: 40, rmin: 1.2, rmax: 5.0, range: 3600.0 },
    // flagstones: only on exposed bedrock
    Class { cell: 8.0, count: 60, rmin: 0.16, rmax: 0.85, range: 130.0 },
    // layered outcrops with their rubble (built by `make_outcrops`)
    Class { cell: 64.0, count: 0, rmin: 0.1, rmax: 1.2, range: 750.0 },
];
const FLAGSTONES: usize = 5;
const OUTCROPS: usize = 6;
/// outcrops composed into the first view: (x, z, bearing, length, layers)
const HERO_OUTCROPS: [(f32, f32, f32, f32, u32); 3] =
    [(-11.0, -23.0, 0.35, 9.0, 5), (16.0, -41.0, -0.5, 15.0, 6), (-34.0, 12.0, 1.9, 11.0, 4)];

/// A ledge of stacked, broken beds stepping back up slope, with talus at its foot.
#[allow(clippy::too_many_arguments)]
fn outcrop(terrain: &Terrain, rng: &mut Rng, x: f32, z: f32, bearing: f32, length: f32, layers: u32, half_h: &[f32; VARIANTS], out: &mut Vec<Rock>) {
    let along = Vec3::new(bearing.cos(), 0.0, bearing.sin());
    let back = Vec3::new(along.z, 0.0, -along.x);
    let tone = rng.range(0.45, 0.78);
    let mut push = |p: Vec3, scale: f32, variant: usize, rot: Quat, tone: f32, dust: f32| {
        out.push(Rock {
            inst: Instance {
                pos_scale: [p.x, p.y, p.z, scale],
                rot: rot.to_array(),
                params: [tone, terrain.height(p.x, p.z), dust, 1.0],
            },
            variant: variant as u8,
        });
    };
    let mut height = -0.12;
    for layer in 0..layers {
        let k = layer as f32;
        let thick = rng.range(0.2, 0.46);
        let span = length * (1.0 - 0.11 * k);
        let mut t = -span * 0.5 + rng.range(0.0, 0.5);
        while t < span * 0.5 {
            let scale = thick / (2.0 * half_h[8]) * rng.range(0.85, 1.5);
            let scale = scale.clamp(0.4, 2.0);
            let q = Vec3::new(x, 0.0, z) + along * t + back * (k * 0.28 + rng.range(-0.18, 0.18));
            let y = terrain.height(x + along.x * t, z + along.z * t) + height + rng.range(-0.03, 0.04);
            let rot = Quat::from_rotation_y(-bearing + rng.range(-0.3, 0.3))
                * Quat::from_euler(glam::EulerRot::XZY, rng.range(-0.09, 0.09), rng.range(-0.09, 0.09), 0.0);
            if rng.next() > 0.08 {
                push(Vec3::new(q.x, y, q.z), scale, 8 + (rng.next() * 3.999) as usize, rot, tone + rng.range(-0.1, 0.1), 0.35 + rng.next() * 0.5);
            }
            t += scale * rng.range(0.95, 1.5);
        }
        height += thick * 0.82;
    }
    for _ in 0..(length * 14.0) as u32 {
        let t = rng.range(-0.65, 0.65) * length;
        let away = rng.next().powi(2) * 3.2 + 0.3;
        let q = Vec3::new(x, 0.0, z) + along * t - back * away * if rng.next() < 0.85 { 1.0 } else { -1.3 };
        let scale = 0.04 * 12.0f32.powf(rng.next().powi(3));
        let variant = if rng.next() < 0.4 { 8 + (rng.next() * 3.999) as usize } else { (rng.next() * 7.999) as usize };
        let rot = Quat::from_euler(glam::EulerRot::YXZ, rng.range(0.0, std::f32::consts::TAU), rng.range(-0.5, 0.5), rng.range(-0.5, 0.5));
        let y = terrain.height(q.x, q.z) + scale * rng.range(0.05, 0.3);
        push(Vec3::new(q.x, y, q.z), scale, variant, rot, tone + rng.range(-0.3, 0.15), rng.next());
    }
}

fn make_outcrops(terrain: &Terrain, ix: i32, iz: i32, half_h: &[f32; VARIANTS]) -> Vec<Rock> {
    let cell = CLASSES[OUTCROPS].cell;
    let mut rng = Rng::new(hash2(ix, iz, 9100));
    let mut out = Vec::new();
    let inside = |x: f32, z: f32| (x / cell).floor() as i32 == ix && (z / cell).floor() as i32 == iz;
    for &(x, z, bearing, length, layers) in &HERO_OUTCROPS {
        if inside(x, z) {
            outcrop(terrain, &mut rng, x, z, bearing, length, layers, half_h, &mut out);
        }
    }
    for _ in 0..2 {
        let x = (ix as f32 + rng.range(0.1, 0.9)) * cell;
        let z = (iz as f32 + rng.range(0.1, 0.9)) * cell;
        let chance = rng.next();
        let bearing = rng.range(0.0, std::f32::consts::PI);
        let length = rng.range(3.0, 13.0);
        let layers = 1 + (rng.next() * 4.5) as u32;
        let m = if terrain.near.contains(x, z, 2.0) { terrain.near.material_at(x, z) } else { terrain.far.material_at(x, z) };
        let likely = 0.14 + m[1] * 0.6 - m[0] * 0.14;
        if chance < likely && (x * x + z * z).sqrt() > 70.0 {
            outcrop(terrain, &mut rng, x, z, bearing, length, layers, half_h, &mut out);
        }
    }
    out
}

fn make_cell(terrain: &Terrain, class: usize, ix: i32, iz: i32, half_h: &[f32; VARIANTS]) -> Vec<Rock> {
    if class == OUTCROPS {
        return make_outcrops(terrain, ix, iz, half_h);
    }
    let c = &CLASSES[class];
    let mut rng = Rng::new(hash2(ix, iz, 7000 + class as u32));
    let mut out = Vec::new();
    // clustering: whole cells are richer or poorer
    let (cx, cz) = ((ix as f32 + 0.5) * c.cell, (iz as f32 + 0.5) * c.cell);
    let rich = (0.62 + 1.5 * fbm2(cx / (c.cell * 3.0), cz / (c.cell * 3.0), 3, 8100 + class as u32)).clamp(0.08, 1.35);
    let count = (c.count as f32 * rich) as u32;
    for _ in 0..count {
        let x = (ix as f32 + rng.next()) * c.cell;
        let z = (iz as f32 + rng.next()) * c.cell;
        let keep = rng.next();
        let u = rng.next();
        let var_pick = rng.next();
        let yaw = rng.range(0.0, std::f32::consts::TAU);
        let tilt_x = rng.range(-0.28, 0.28);
        let tilt_z = rng.range(-0.28, 0.28);
        let tone = rng.next();
        let sink = rng.next();
        let dust = rng.next();

        let m = if terrain.near.contains(x, z, 2.0) {
            terrain.near.material_at(x, z)
        } else {
            terrain.far.material_at(x, z)
        };
        let [sand, bedrock, _dark, strata] = m;
        let mut density = 1.0 - sand * if class == 0 { 0.8 } else { 0.94 };
        if class == 3 || class == 4 {
            // boulders collect on talus slopes, are scarce on the open plain
            density *= if class == 4 { 0.12 + strata * 1.6 } else { 0.45 + strata };
        }
        // rocks gather in strewn fields with bare soil between them
        let clump = fbm2(x / 19.0, z / 19.0, 3, 8200) + 0.5 * fbm2(x / 4.5, z / 4.5, 2, 8201);
        if class > 0 {
            density *= 0.35 + 1.3 * smoothstep(-0.14, 0.3, clump);
        }
        if class == FLAGSTONES {
            density = smoothstep(0.35, 0.8, bedrock);
        }
        if keep > density {
            continue;
        }
        let scale = c.rmin * (c.rmax / c.rmin).powf(u.powf(1.9));
        // keep the immediate spawn view clear of large blocks
        if (x * x + z * z).sqrt() < scale * 6.0 {
            continue;
        }
        let slab_chance = 0.1 + bedrock * 0.6;
        let variant = if var_pick < slab_chance {
            8 + ((var_pick / slab_chance * 4.0) as usize).min(3)
        } else {
            let t = (var_pick - slab_chance) / (1.0 - slab_chance);
            if t < 0.72 { ((t / 0.72 * 8.0) as usize).min(7) } else { 12 + (((t - 0.72) / 0.28 * 4.0) as usize).min(3) }
        };
        let flag = class == FLAGSTONES;
        let variant = if flag { 8 + (var_pick * 3.999) as usize } else { variant };
        let (tilt_x, tilt_z) = if flag { (tilt_x * 0.45, tilt_z * 0.45) } else { (tilt_x, tilt_z) };
        // flagstones share the pale tone of the outcrop they broke from
        let tone = if flag { 0.62 + tone * 0.32 } else { tone };
        let ground = terrain.height(x, z);
        let n = terrain.normal(x, z);
        let align = Quat::from_rotation_arc(Vec3::Y, n);
        let rot = (align * Quat::from_rotation_y(yaw) * Quat::from_euler(glam::EulerRot::XZY, tilt_x, tilt_z, 0.0)).normalize();
        let hh = half_h[variant] * scale;
        // how far the centre sits above ground, in half heights
        let lift = if class == 0 { 0.1 + 0.45 * sink } else { -0.05 + 0.6 * sink * sink + 0.1 * (1.0 - sand) - sand * 0.25 };
        let lift = if flag { -0.65 + sink * 0.7 } else { lift };
        let y = ground + hh * lift;
        out.push(Rock {
            inst: Instance {
                pos_scale: [x, y, z, scale],
                rot: rot.to_array(),
                params: [tone, ground, dust, 1.0],
            },
            variant: variant as u8,
        });
    }
    out
}

/// Per draw batches: `batches[variant * LODS + lod]`.
pub type Batches = Vec<Vec<Instance>>;

fn empty_batches() -> Batches {
    vec![Vec::new(); VARIANTS * LODS]
}

#[derive(Default)]
pub struct Visible {
    pub main: Batches,
    pub shadow: Vec<Batches>,
}

pub struct Scatter {
    cells: HashMap<(u8, i32, i32), Vec<Rock>>,
    half_h: [f32; VARIANTS],
}

impl Default for Scatter {
    fn default() -> Self {
        Self::new()
    }
}

/// Planes (pointing inward) of a reversed-Z infinite view projection.
pub fn frustum_planes(view_proj: Mat4) -> [Vec4; 5] {
    let r0 = view_proj.row(0);
    let r1 = view_proj.row(1);
    let r2 = view_proj.row(2);
    let r3 = view_proj.row(3);
    let n = |p: Vec4| p / p.truncate().length().max(1e-6);
    [n(r3 + r0), n(r3 - r0), n(r3 + r1), n(r3 - r1), n(r3 - r2)]
}

impl Scatter {
    pub fn new() -> Self {
        let mut half_h = [0.0; VARIANTS];
        for (v, h) in half_h.iter_mut().enumerate() {
            *h = half_height(v);
        }
        Scatter { cells: HashMap::new(), half_h }
    }

    /// Drop long range cells after the detail map moves: they may have been seated on the coarse
    /// map. Short range cells always lie inside the detail map, whose texels never shift.
    pub fn invalidate_distant(&mut self) {
        self.cells.retain(|k, _| CLASSES[k.0 as usize].range < 300.0);
    }

    fn ensure(&mut self, terrain: &Terrain, eye: Vec3) {
        let mut missing = Vec::new();
        for (ci, c) in CLASSES.iter().enumerate() {
            let r = c.range + c.cell;
            let (x0, x1) = (((eye.x - r) / c.cell).floor() as i32, ((eye.x + r) / c.cell).floor() as i32);
            let (z0, z1) = (((eye.z - r) / c.cell).floor() as i32, ((eye.z + r) / c.cell).floor() as i32);
            for iz in z0..=z1 {
                for ix in x0..=x1 {
                    if !self.cells.contains_key(&(ci as u8, ix, iz)) {
                        let dx = (ix as f32 + 0.5) * c.cell - eye.x;
                        let dz = (iz as f32 + 0.5) * c.cell - eye.z;
                        if (dx * dx + dz * dz).sqrt() < c.range + c.cell {
                            missing.push((ci as u8, ix, iz));
                        }
                    }
                }
            }
        }
        let half_h = self.half_h;
        let made: Vec<_> = missing
            .par_iter()
            .map(|&k| (k, make_cell(terrain, k.0 as usize, k.1, k.2, &half_h)))
            .collect();
        self.cells.extend(made);
        if self.cells.len() > 12_000 {
            self.cells.retain(|k, _| {
                let c = &CLASSES[k.0 as usize];
                let dx = (k.1 as f32 + 0.5) * c.cell - eye.x;
                let dz = (k.2 as f32 + 0.5) * c.cell - eye.z;
                (dx * dx + dz * dz).sqrt() < c.range * 1.5 + c.cell * 2.0
            });
        }
    }

    /// Gather the instances to draw for the main view and each shadow cascade.
    /// `pix` is the projected size in pixels of a 1 m object at 1 m.
    pub fn collect(
        &mut self,
        terrain: &Terrain,
        eye: Vec3,
        view_proj: Mat4,
        pix: f32,
        cascades: &[(Vec3, f32); CASCADES],
    ) -> Visible {
        self.ensure(terrain, eye);
        let planes = frustum_planes(view_proj);
        let mut main = empty_batches();
        let mut shadow: Vec<Batches> = (0..CASCADES).map(|_| empty_batches()).collect();
        for (key, rocks) in &self.cells {
            let c = &CLASSES[key.0 as usize];
            let center = Vec3::new((key.1 as f32 + 0.5) * c.cell, eye.y, (key.2 as f32 + 0.5) * c.cell);
            if (center - eye).length() > c.range + c.cell {
                continue;
            }
            for rock in rocks {
                let p = Vec3::new(rock.inst.pos_scale[0], rock.inst.pos_scale[1], rock.inst.pos_scale[2]);
                let s = rock.inst.pos_scale[3];
                let d = p.distance(eye);
                // shrink into the ground near the class range instead of popping
                let range = c.range * (0.8 + 0.2 * rock.inst.params[2]);
                if d > range {
                    continue;
                }
                let fade = smoothstep(range, range * 0.72, d);
                let size_px = 2.0 * s * pix / d.max(0.05);
                if size_px < 0.9 {
                    continue;
                }
                let mut inst = rock.inst;
                inst.params[3] = fade;
                let lod = if size_px > 300.0 { 0 } else if size_px > 70.0 { 1 } else if size_px > 14.0 { 2 } else { 3 };
                let v = rock.variant as usize;
                let radius = s * 1.35;
                if planes.iter().all(|pl| pl.truncate().dot(p) + pl.w > -radius) {
                    main[v * LODS + lod].push(inst);
                }
                for (i, &(cc, cr)) in cascades.iter().enumerate() {
                    // a caster matters if its shadow can reach the cascade's sphere
                    let min_size = cr / 700.0;
                    if s < min_size || p.distance(cc) > cr + radius + s * 8.0 {
                        continue;
                    }
                    let slod = (lod + if i == 0 { 0 } else { 1 }).max(if i >= 2 { 2 } else { 1 }).min(LODS - 1);
                    shadow[i][v * LODS + slod].push(inst);
                }
            }
        }
        Visible { main, shadow }
    }

    /// Circles (x, z, radius) of rocks tall enough to block a walker near (x, z).
    pub fn obstacles(&self, x: f32, z: f32) -> Vec<(f32, f32, f32)> {
        let mut out = Vec::new();
        for (ci, c) in CLASSES.iter().enumerate().skip(2) {
            let (ix, iz) = ((x / c.cell).floor() as i32, (z / c.cell).floor() as i32);
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if let Some(rocks) = self.cells.get(&(ci as u8, ix + dx, iz + dz)) {
                        for r in rocks {
                            let s = r.inst.pos_scale[3];
                            let top = r.inst.pos_scale[1] + self.half_h[r.variant as usize] * s - r.inst.params[1];
                            if top > 0.35 {
                                out.push((r.inst.pos_scale[0], r.inst.pos_scale[2], s * 0.72));
                            }
                        }
                    }
                }
            }
        }
        out
    }
}
