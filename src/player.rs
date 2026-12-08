//! First person walker driven only by the arrow keys.

use crate::render::{Body, Camera};
use crate::world::scatter::Scatter;
use crate::world::terrain::Terrain;
use glam::Vec3;

pub const EYE_HEIGHT: f32 = 1.75;
const WALK_SPEED: f32 = 2.6;
const BACK_SPEED: f32 = 1.6;
const TURN_SPEED: f32 = 1.45;
const BODY_RADIUS: f32 = 0.35;
const WORLD_RADIUS: f32 = 4200.0;

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Input {
    pub forward: bool,
    pub back: bool,
    pub left: bool,
    pub right: bool,
}

#[derive(Clone, Debug)]
pub struct Player {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    speed: f32,
    turn: f32,
    stride: f32,
    bob: f32,
    /// distance walked on foot, metres
    pub odometer: f32,
}

impl Player {
    /// `yaw` 0 faces -Z (north), positive turns left.
    pub fn new(terrain: &Terrain, x: f32, z: f32, yaw: f32) -> Self {
        Player {
            pos: Vec3::new(x, terrain.height(x, z) + EYE_HEIGHT, z),
            yaw,
            pitch: -0.12,
            speed: 0.0,
            turn: 0.0,
            stride: 0.0,
            bob: 0.0,
            odometer: 0.0,
        }
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }

    pub fn look_dir(&self) -> Vec3 {
        let f = self.forward();
        Vec3::new(f.x * self.pitch.cos(), self.pitch.sin(), f.z * self.pitch.cos())
    }

    pub fn eye(&self) -> Vec3 {
        let right = Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin());
        self.pos
            + Vec3::Y * ((self.stride * 2.0).sin() * 0.028 * self.bob)
            + right * (self.stride.sin() * 0.018 * self.bob)
    }

    pub fn camera(&self, time: f32) -> Camera {
        Camera {
            eye: self.eye(),
            dir: self.look_dir(),
            time,
            body: Some(Body {
                feet: self.pos - Vec3::Y * EYE_HEIGHT,
                yaw: self.yaw,
                stride: self.stride,
                walking: self.bob,
            }),
        }
    }

    pub fn update(&mut self, dt: f32, input: Input, terrain: &Terrain, scatter: &Scatter) {
        let ease = |cur: f32, target: f32, rate: f32| cur + (target - cur) * (1.0 - (-rate * dt).exp());
        let turn_in = (input.left as i32 - input.right as i32) as f32;
        self.turn = ease(self.turn, turn_in * TURN_SPEED, 12.0);
        self.yaw = (self.yaw + self.turn * dt).rem_euclid(std::f32::consts::TAU);

        let want = match (input.forward, input.back) {
            (true, false) => WALK_SPEED,
            (false, true) => -BACK_SPEED,
            _ => 0.0,
        };
        // low gravity: gentle acceleration and braking
        self.speed = ease(self.speed, want, 5.0);

        let dir = self.forward();
        let (x, z) = (self.pos.x, self.pos.z);
        let ahead = terrain.height(x + dir.x * 0.6, z + dir.z * 0.6) - terrain.height(x, z);
        let grade = ahead / 0.6 * self.speed.signum();
        // climbing is slower; near vertical faces cannot be walked up
        let factor = if grade > 1.0 { 0.0 } else { 1.0 - (grade.max(0.0) * 0.6).min(0.6) };
        let step = self.speed * factor * dt;
        let mut nx = x + dir.x * step;
        let mut nz = z + dir.z * step;

        for (ox, oz, r) in scatter.obstacles(nx, nz) {
            let (dx, dz) = (nx - ox, nz - oz);
            let d = (dx * dx + dz * dz).sqrt();
            let min = r + BODY_RADIUS;
            if d < min && d > 1e-4 {
                nx = ox + dx / d * min;
                nz = oz + dz / d * min;
            }
        }
        let rad = (nx * nx + nz * nz).sqrt();
        if rad > WORLD_RADIUS {
            nx *= WORLD_RADIUS / rad;
            nz *= WORLD_RADIUS / rad;
        }

        let moved = ((nx - x).powi(2) + (nz - z).powi(2)).sqrt();
        self.odometer += moved;
        self.pos.x = nx;
        self.pos.z = nz;
        let target_y = terrain.height(nx, nz) + EYE_HEIGHT;
        self.pos.y = ease(self.pos.y, target_y, 14.0);

        let walking = if dt > 0.0 { (moved / dt / WALK_SPEED).clamp(0.0, 1.0) } else { 0.0 };
        self.bob = ease(self.bob, walking, 7.0);
        self.stride += moved * 4.1;

        // the gaze follows the ground ahead a little
        let far = terrain.height(nx + dir.x * 7.0, nz + dir.z * 7.0) - terrain.height(nx, nz);
        let target_pitch = -0.12 + (far / 7.0).atan() * 0.55;
        self.pitch = ease(self.pitch, target_pitch.clamp(-0.45, 0.25), 2.0);
    }
}
