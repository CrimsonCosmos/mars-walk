//! World construction plus a headless driver for screenshots, scripted walks and benchmarks.
//! The scripted walk feeds the same `Input` -> `Player` path the window uses.

use crate::atmosphere::Sky;
use crate::player::{Input, Player};
use crate::render::{Renderer, generate_materials, sun_direction};
use crate::textures::MaterialTextures;
use crate::world::scatter::Scatter;
use crate::world::terrain::{HeightMap, NEAR_EXTENT, NEAR_RES, Terrain};
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::mpsc::{Receiver, channel};
use std::time::Instant;

pub struct World {
    pub terrain: Terrain,
    pub scatter: Scatter,
}

pub struct Assets {
    pub world: World,
    pub sky: Sky,
    pub materials: MaterialTextures,
}

pub fn build_assets(spawn: [f32; 2]) -> Assets {
    let t = Instant::now();
    let ((terrain, sky), materials) = rayon::join(
        || rayon::join(|| Terrain::new(snap(spawn)), || Sky::compute(sun_direction())),
        generate_materials,
    );
    eprintln!("world generated in {:.1}s", t.elapsed().as_secs_f32());
    Assets { world: World { terrain, scatter: Scatter::new() }, sky, materials }
}

/// Regenerates the detail map around the walker on its own small thread pool, so the frame
/// loop (which also uses rayon) never waits behind it.
#[derive(Default)]
pub struct Streamer {
    pending: Option<Receiver<HeightMap>>,
    pub swaps: u32,
}

impl Streamer {
    /// Distance from the map centre at which a new map is requested, metres.
    const TRIGGER: f32 = 200.0;

    pub fn update(&mut self, renderer: &mut Renderer, world: &mut World, x: f32, z: f32) {
        if let Some(rx) = &self.pending {
            if let Ok(map) = rx.try_recv() {
                renderer.set_near_map(&map);
                world.terrain.near = map;
                world.scatter.invalidate_distant();
                self.pending = None;
                self.swaps += 1;
            }
            return;
        }
        let c = world.terrain.near.center;
        if (x - c[0]).abs().max((z - c[1]).abs()) > Self::TRIGGER {
            let (tx, rx) = channel();
            let target = snap([x, z]);
            std::thread::spawn(move || {
                let threads = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).max(1));
                let make = || HeightMap::generate(target, NEAR_EXTENT, NEAR_RES);
                let map = match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                    Ok(pool) => pool.install(make),
                    Err(_) => make(),
                };
                let _ = tx.send(map);
            });
            self.pending = Some(rx);
        }
    }

    pub fn busy(&self) -> bool {
        self.pending.is_some()
    }
}

/// Detail maps are centred on a coarse lattice so re-centring never shifts texels.
pub fn snap(p: [f32; 2]) -> [f32; 2] {
    [(p[0] / 64.0).round() * 64.0, (p[1] / 64.0).round() * 64.0]
}

pub async fn request_device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface,
            ..Default::default()
        })
        .await
        .context("no suitable GPU adapter")?;
    let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor::default()).await?;
    Ok((adapter, device, queue))
}

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

pub struct Headless {
    pub renderer: Renderer,
    pub world: World,
    target: wgpu::Texture,
    pub streamer: Streamer,
    width: u32,
    height: u32,
}

impl Headless {
    pub fn new(width: u32, height: u32, scale: f32, spawn: [f32; 2]) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let (_, device, queue) = pollster::block_on(request_device(&instance, None))?;
        let assets = build_assets(spawn);
        let renderer = Renderer::new(
            device,
            queue,
            FORMAT,
            width,
            height,
            scale,
            &assets.world.terrain,
            assets.sky,
            &assets.materials,
        );
        let target = renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        Ok(Headless { renderer, world: assets.world, target, streamer: Streamer::default(), width, height })
    }

    pub fn render(&mut self, player: &Player, time: f32) {
        self.streamer.update(&mut self.renderer, &mut self.world, player.pos.x, player.pos.z);
        let view = self.target.create_view(&Default::default());
        self.renderer.render(&view, &player.camera(time), &self.world.terrain, &mut self.world.scatter);
    }

    pub fn wait(&self) {
        let _ = self.renderer.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }

    /// Converge temporal accumulation on a still view.
    pub fn settle(&mut self, player: &Player, frames: u32) {
        self.renderer.reset_history();
        for i in 0..frames {
            self.render(player, i as f32 / 60.0);
            self.wait();
        }
    }

    pub fn read_pixels(&self) -> Result<Vec<u8>> {
        let padded = (self.width * 4).div_ceil(256) * 256;
        let buf = self.renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded * self.height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.renderer.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: None },
            },
            self.target.size(),
        );
        self.renderer.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait();
        rx.recv()??;
        let data = buf.slice(..).get_mapped_range()?;
        let mut out = Vec::with_capacity((self.width * self.height * 4) as usize);
        for row in data.chunks(padded as usize) {
            out.extend_from_slice(&row[..(self.width * 4) as usize]);
        }
        Ok(out)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let px = self.read_pixels()?;
        image::save_buffer(path, &px, self.width, self.height, image::ExtendedColorType::Rgba8)?;
        eprintln!("saved {}", path.display());
        Ok(())
    }
}

/// Parse "up:3,left:0.5,up+right:2,wait:1" into (input, seconds) steps.
pub fn parse_script(s: &str) -> Result<Vec<(Input, f32)>> {
    s.split(',')
        .map(|step| {
            let (keys, secs) = step.trim().split_once(':').context("step must look like keys:seconds")?;
            let mut input = Input::default();
            for k in keys.split('+') {
                match k {
                    "up" => input.forward = true,
                    "down" => input.back = true,
                    "left" => input.left = true,
                    "right" => input.right = true,
                    "wait" => {}
                    other => anyhow::bail!("unknown key {other}"),
                }
            }
            Ok((input, secs.parse()?))
        })
        .collect()
}
