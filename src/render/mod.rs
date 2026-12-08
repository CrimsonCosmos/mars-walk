//! Deferred renderer: cascaded shadows -> G-buffer -> GTAO/contact shadows -> lighting and
//! atmosphere -> temporal upsampling -> bloom, eye adaptation, tone mapping.

mod gpu;
mod lod;

use crate::atmosphere::{SKY_H, SKY_W, Sky};
use crate::textures::{self, MaterialTextures};
use crate::world::rocks::{self, LODS, VARIANTS};
use crate::world::scatter::{CASCADES, Instance, Scatter};
use crate::world::terrain::{FAR_RES, HeightMap, NEAR_RES, Terrain};
use glam::{Mat4, Vec3, Vec4};
use gpu::*;

pub const FOV_Y: f32 = 58.0 * std::f32::consts::PI / 180.0;
const NEAR: f32 = 0.05;
const SHADOW_RES: u32 = 2048;
const SPLITS: [f32; CASCADES + 1] = [0.05, 6.5, 24.0, 95.0, 430.0];
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const BLOOM_LEVELS: usize = 6;
const MAX_INSTANCES: usize = 450_000;
const MAX_NODES: usize = 6000;

/// Sun about 31 degrees up in the west-south-west: long enough shadows to model every stone.
pub fn sun_direction() -> Vec3 {
    let el = 25f32.to_radians();
    let a = 18f32.to_radians();
    Vec3::new(-el.cos() * a.cos(), el.sin(), el.cos() * a.sin()).normalize()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [f32; 16],
    inv_view_proj: [f32; 16],
    clean_view_proj: [f32; 16],
    prev_view_proj: [f32; 16],
    view: [f32; 16],
    proj: [f32; 16],
    cascade_vp: [[f32; 16]; CASCADES],
    cascade_sphere: [[f32; 4]; CASCADES],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sh: [[f32; 4]; 9],
    render_size: [f32; 4],
    out_size: [f32; 4],
    jitter: [f32; 4],
    near_map: [f32; 4],
    far_map: [f32; 4],
    lod: [f32; 4],
    body: [f32; 4],
    gait: [f32; 4],
}

pub struct Camera {
    pub eye: Vec3,
    pub dir: Vec3,
    pub time: f32,
    /// the walker, so that it can cast a shadow
    pub body: Option<Body>,
}

#[derive(Clone, Copy)]
pub struct Body {
    pub feet: Vec3,
    pub yaw: f32,
    pub stride: f32,
    pub walking: f32,
}

/// Textures whose size follows the window.
struct Targets {
    render: (u32, u32),
    out: (u32, u32),
    depth: wgpu::TextureView,
    albedo: wgpu::TextureView,
    normal: wgpu::TextureView,
    misc: wgpu::TextureView,
    ao_raw: wgpu::TextureView,
    ao: wgpu::TextureView,
    hdr: wgpu::TextureView,
    ao_bind: wgpu::BindGroup,
    blur_bind: wgpu::BindGroup,
    light_bind: wgpu::BindGroup,
    taa_bind: [wgpu::BindGroup; 2],
    history: [wgpu::TextureView; 2],
    bloom: Vec<wgpu::TextureView>,
    down_bind: [wgpu::BindGroup; 2],
    chain_down: Vec<wgpu::BindGroup>,
    chain_up: Vec<wgpu::BindGroup>,
    exposure: [wgpu::TextureView; 2],
    expose_bind: [wgpu::BindGroup; 2],
    final_bind: [[wgpu::BindGroup; 2]; 2],
}

struct Pipelines {
    terrain: wgpu::RenderPipeline,
    terrain_shadow: wgpu::RenderPipeline,
    rock: wgpu::RenderPipeline,
    rock_shadow: wgpu::RenderPipeline,
    ao: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    light: wgpu::RenderPipeline,
    taa: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    expose: wgpu::RenderPipeline,
    finish: wgpu::RenderPipeline,
}

struct Layouts {
    ss: wgpu::BindGroupLayout,
    light: wgpu::BindGroupLayout,
    taa: wgpu::BindGroupLayout,
    post: wgpu::BindGroupLayout,
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    globals: wgpu::Buffer,
    world_bind: wgpu::BindGroup,
    near_height: wgpu::Texture,
    near_mat: wgpu::Texture,
    layouts: Layouts,
    pipes: Pipelines,
    targets: Targets,
    shadow_layers: Vec<wgpu::TextureView>,
    shadow_array: wgpu::TextureView,
    shadow_samp: wgpu::Sampler,
    cascade_binds: Vec<wgpu::BindGroup>,
    grid_vb: wgpu::Buffer,
    grid_ib: wgpu::Buffer,
    grid_indices: u32,
    node_buf: wgpu::Buffer,
    rock_vb: wgpu::Buffer,
    rock_ib: wgpu::Buffer,
    /// (first index, index count, base vertex) per variant * lod
    rock_draws: Vec<(u32, u32, i32)>,
    inst_buf: wgpu::Buffer,
    dummy: wgpu::TextureView,
    sky: Sky,
    near_origin: [f32; 4],
    far_origin: [f32; 4],
    frame: u32,
    cached: [lod::Cascade; CASCADES],
    prev_view_proj: Mat4,
    history_valid: bool,
    pub render_scale: f32,
}

impl Renderer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        out_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        render_scale: f32,
        terrain: &Terrain,
        sky: Sky,
        mats: &MaterialTextures,
    ) -> Self {
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---- static world textures
        let near_height = texture_2d(&device, NEAR_RES as u32, NEAR_RES as u32, wgpu::TextureFormat::R32Float);
        let near_mat = texture_2d(&device, NEAR_RES as u32 / 2, NEAR_RES as u32 / 2, wgpu::TextureFormat::Rgba8Unorm);
        let far_height = texture_2d(&device, FAR_RES as u32, FAR_RES as u32, wgpu::TextureFormat::R32Float);
        let far_mat = texture_2d(&device, FAR_RES as u32 / 2, FAR_RES as u32 / 2, wgpu::TextureFormat::Rgba8Unorm);
        let far_vis = texture_2d(&device, FAR_RES as u32, FAR_RES as u32, wgpu::TextureFormat::R8Unorm);
        assert_eq!(terrain.near.res, NEAR_RES);
        assert_eq!(terrain.far.res, FAR_RES);
        write_2d(&queue, &near_height, bytemuck::cast_slice(&terrain.near.heights), NEAR_RES as u32, 4);
        write_2d(&queue, &near_mat, bytemuck::cast_slice(&terrain.near.material), NEAR_RES as u32 / 2, 4);
        write_2d(&queue, &far_height, bytemuck::cast_slice(&terrain.far.heights), FAR_RES as u32, 4);
        write_2d(&queue, &far_mat, bytemuck::cast_slice(&terrain.far.material), FAR_RES as u32 / 2, 4);
        write_2d(&queue, &far_vis, &terrain.far.sun_visibility(sky.sun_dir.to_array()), FAR_RES as u32, 1);

        let sky_tex = texture_2d(&device, SKY_W as u32, SKY_H as u32, HDR);
        let half: Vec<u16> = sky.lut.iter().flat_map(|c| c.map(f32_to_f16)).collect();
        write_2d(&queue, &sky_tex, bytemuck::cast_slice(&half), SKY_W as u32, 8);

        let albedo_arr = material_array(&device, &queue, &mats.albedo, wgpu::TextureFormat::Rgba8UnormSrgb);
        let normal_arr = material_array(&device, &queue, &mats.normal, wgpu::TextureFormat::Rgba8Unorm);

        let samp_aniso = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("aniso"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let samp_clamp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // ---- shared bind group
        use wgpu::ShaderStages as S;
        let vf = S::VERTEX | S::FRAGMENT;
        let world_layout = layout(
            &device,
            "world",
            &[
                entry(0, vf, uniform()),
                entry(1, vf, tex(false)),
                entry(2, vf, tex(true)),
                entry(3, vf, tex(false)),
                entry(4, vf, tex(true)),
                entry(5, vf, tex(true)),
                entry(6, vf, tex(true)),
                entry(7, vf, tex_array()),
                entry(8, vf, tex_array()),
                entry(9, vf, sampler(wgpu::SamplerBindingType::Filtering)),
                entry(10, vf, sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        );
        let views: Vec<wgpu::TextureView> =
            [&near_height, &near_mat, &far_height, &far_mat, &far_vis, &sky_tex].iter().map(|t| view(t)).collect();
        let av = array_view(&albedo_arr);
        let nv = array_view(&normal_arr);
        let world_bind = bind(
            &device,
            &world_layout,
            &[
                globals.as_entire_binding(),
                tv(&views[0]),
                tv(&views[1]),
                tv(&views[2]),
                tv(&views[3]),
                tv(&views[4]),
                tv(&views[5]),
                tv(&av),
                tv(&nv),
                wgpu::BindingResource::Sampler(&samp_aniso),
                wgpu::BindingResource::Sampler(&samp_clamp),
            ],
        );

        // ---- pass layouts
        let f = S::FRAGMENT;
        let layouts = Layouts {
            ss: layout(&device, "ss", &[entry(0, f, depth_tex()), entry(1, f, tex(true)), entry(2, f, tex(true))]),
            light: layout(
                &device,
                "light",
                &[
                    entry(0, f, depth_tex()),
                    entry(1, f, tex(true)),
                    entry(2, f, tex(true)),
                    entry(3, f, tex(true)),
                    entry(4, f, tex(true)),
                    entry(5, f, depth_array()),
                    entry(6, f, sampler(wgpu::SamplerBindingType::Comparison)),
                ],
            ),
            taa: layout(&device, "taa", &[entry(0, f, tex(true)), entry(1, f, depth_tex()), entry(2, f, tex(true))]),
            post: layout(&device, "post", &[entry(0, f, tex(true)), entry(1, f, tex(true)), entry(2, f, tex(false))]),
        };
        let cascade_layout = layout(&device, "cascade", &[entry(0, S::VERTEX, uniform())]);

        let pipes = Pipelines::new(&device, &world_layout, &cascade_layout, &layouts, out_format);

        // ---- shadow map
        let shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"),
            size: wgpu::Extent3d { width: SHADOW_RES, height: SHADOW_RES, depth_or_array_layers: CASCADES as u32 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_layers = (0..CASCADES as u32)
            .map(|i| {
                shadow.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: i,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let shadow_array = array_view(&shadow);
        let shadow_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let cascade_binds = (0..CASCADES as u32)
            .map(|i| {
                let b = buffer_init(&device, bytemuck::cast_slice(&[i, 0, 0, 0]), wgpu::BufferUsages::UNIFORM);
                bind(&device, &cascade_layout, &[b.as_entire_binding()])
            })
            .collect();

        // ---- terrain grid and rock meshes
        let (gv, gi) = lod::grid_mesh();
        let grid_vb = buffer_init(&device, bytemuck::cast_slice(&gv), wgpu::BufferUsages::VERTEX);
        let grid_ib = buffer_init(&device, bytemuck::cast_slice(&gi), wgpu::BufferUsages::INDEX);
        let mut rv: Vec<rocks::RockVertex> = Vec::new();
        let mut ri: Vec<u32> = Vec::new();
        let mut rock_draws = Vec::new();
        let meshes: Vec<_> = {
            use rayon::prelude::*;
            (0..VARIANTS * LODS).into_par_iter().map(|k| rocks::build_mesh(k / LODS, k % LODS)).collect()
        };
        for m in meshes {
            rock_draws.push((ri.len() as u32, m.indices.len() as u32, rv.len() as i32));
            rv.extend_from_slice(&m.vertices);
            ri.extend_from_slice(&m.indices);
        }
        let rock_vb = buffer_init(&device, bytemuck::cast_slice(&rv), wgpu::BufferUsages::VERTEX);
        let rock_ib = buffer_init(&device, bytemuck::cast_slice(&ri), wgpu::BufferUsages::INDEX);
        let dynamic = |size: usize, label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let inst_buf = dynamic(MAX_INSTANCES * std::mem::size_of::<Instance>(), "instances");
        let node_buf = dynamic(MAX_NODES * 16, "nodes");

        let dummy = view(&texture_2d(&device, 1, 1, wgpu::TextureFormat::R8Unorm));
        let targets = Targets::new(
            &device,
            &layouts,
            &dummy,
            &shadow_array,
            &shadow_samp,
            width,
            height,
            render_scale,
        );

        let near_origin = map_info(&terrain.near);
        let far_origin = map_info(&terrain.far);
        Renderer {
            globals,
            world_bind,
            near_height,
            near_mat,
            layouts,
            pipes,
            targets,
            shadow_layers,
            shadow_array,
            shadow_samp,
            cascade_binds,
            grid_vb,
            grid_ib,
            grid_indices: gi.len() as u32,
            node_buf,
            rock_vb,
            rock_ib,
            rock_draws,
            inst_buf,
            dummy,
            sky,
            near_origin,
            far_origin,
            frame: 0,
            cached: Default::default(),
            prev_view_proj: Mat4::IDENTITY,
            history_valid: false,
            render_scale,
            device,
            queue,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.targets = Targets::new(
            &self.device,
            &self.layouts,
            &self.dummy,
            &self.shadow_array,
            &self.shadow_samp,
            width,
            height,
            self.render_scale,
        );
        self.history_valid = false;
    }

    /// Swap in a re-centred detail map.
    pub fn set_near_map(&mut self, map: &HeightMap) {
        write_2d(&self.queue, &self.near_height, bytemuck::cast_slice(&map.heights), NEAR_RES as u32, 4);
        write_2d(&self.queue, &self.near_mat, bytemuck::cast_slice(&map.material), NEAR_RES as u32 / 2, 4);
        self.near_origin = map_info(map);
    }

    /// Forget temporal history (after a teleport).
    pub fn reset_history(&mut self) {
        self.history_valid = false;
    }

    pub fn render_size(&self) -> (u32, u32) {
        self.targets.render
    }

    pub fn render(&mut self, target: &wgpu::TextureView, cam: &Camera, terrain: &Terrain, scatter: &mut Scatter) {
        let (rw, rh) = self.targets.render;
        let (ow, oh) = self.targets.out;
        let aspect = ow as f32 / oh as f32;
        let view_m = Mat4::look_to_rh(cam.eye, cam.dir, Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(FOV_Y, aspect, NEAR);
        let clean_vp = proj * view_m;
        let phase = self.frame % 16 + 1;
        let jitter = [halton(phase, 2) - 0.5, halton(phase, 3) - 0.5];
        let mut jproj = proj;
        jproj.z_axis.x = -2.0 * jitter[0] / rw as f32;
        jproj.z_axis.y = 2.0 * jitter[1] / rh as f32;
        let vp = jproj * view_m;

        let mut cascades = lod::cascades(cam.eye, cam.dir, aspect, FOV_Y, &SPLITS, self.sky.sun_dir, SHADOW_RES);
        // Sun and scenery are static, so the two wide cascades can be refreshed on alternate frames;
        // a skipped one keeps the matrix it was drawn with.
        let mut redraw = [true; CASCADES];
        if self.history_valid {
            for c in 2..CASCADES {
                if self.frame as usize % 2 != c % 2 {
                    redraw[c] = false;
                    cascades[c] = self.cached[c];
                }
            }
        }
        self.cached = cascades;
        let spheres: [(Vec3, f32); CASCADES] = std::array::from_fn(|i| (cascades[i].center, cascades[i].radius));

        // ---- geometry selection
        let nodes = lod::select_nodes(terrain, cam.eye, clean_vp, &spheres);
        let mut node_data: Vec<[f32; 4]> = Vec::new();
        let main_nodes = nodes.main.len().min(MAX_NODES);
        node_data.extend_from_slice(&nodes.main[..main_nodes]);
        let mut shadow_nodes = [(0u32, 0u32); CASCADES];
        for (i, list) in nodes.shadow.iter().enumerate() {
            let n = list.len().min(MAX_NODES.saturating_sub(node_data.len()));
            shadow_nodes[i] = (node_data.len() as u32, (node_data.len() + n) as u32);
            node_data.extend_from_slice(&list[..n]);
        }
        self.queue.write_buffer(&self.node_buf, 0, bytemuck::cast_slice(&node_data));

        let pix = rh as f32 / (2.0 * (FOV_Y * 0.5).tan());
        let vis = scatter.collect(terrain, cam.eye, clean_vp, pix, &spheres);
        let mut inst: Vec<Instance> = Vec::new();
        let mut pack = |batches: &Vec<Vec<Instance>>| -> Vec<(u32, u32)> {
            batches
                .iter()
                .map(|b| {
                    let start = inst.len() as u32;
                    let n = b.len().min(MAX_INSTANCES - inst.len());
                    inst.extend_from_slice(&b[..n]);
                    (start, start + n as u32)
                })
                .collect()
        };
        let main_ranges = pack(&vis.main);
        let shadow_ranges: Vec<_> = vis.shadow.iter().map(&mut pack).collect();
        if !inst.is_empty() {
            self.queue.write_buffer(&self.inst_buf, 0, bytemuck::cast_slice(&inst));
        }

        // ---- uniforms
        let v4 = |v: Vec3, w: f32| Vec4::new(v.x, v.y, v.z, w).to_array();
        let globals = Globals {
            view_proj: vp.to_cols_array(),
            inv_view_proj: vp.inverse().to_cols_array(),
            clean_view_proj: clean_vp.to_cols_array(),
            prev_view_proj: if self.history_valid { self.prev_view_proj } else { clean_vp }.to_cols_array(),
            view: view_m.to_cols_array(),
            proj: jproj.to_cols_array(),
            cascade_vp: std::array::from_fn(|i| cascades[i].view_proj.to_cols_array()),
            cascade_sphere: std::array::from_fn(|i| v4(cascades[i].center, cascades[i].radius)),
            cam_pos: v4(cam.eye, cam.time),
            sun_dir: v4(self.sky.sun_dir, 1.14),
            sun_color: v4(self.sky.sun_color, 1.0),
            sh: std::array::from_fn(|i| v4(self.sky.sh[i], 0.0)),
            render_size: [rw as f32, rh as f32, 1.0 / rw as f32, 1.0 / rh as f32],
            out_size: [ow as f32, oh as f32, 1.0 / ow as f32, 1.0 / oh as f32],
            jitter: [jitter[0], jitter[1], self.frame as f32, if self.history_valid { 1.0 } else { 0.0 }],
            near_map: self.near_origin,
            far_map: self.far_origin,
            lod: [lod::LEAF, lod::RANGE, lod::QUADS as f32, 0.0],
            body: cam.body.map_or([0.0; 4], |b| v4(b.feet, b.yaw)),
            gait: cam.body.map_or([0.0; 4], |b| [b.stride, b.walking, 1.0, 0.0]),
        };
        self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));

        let cur = (self.frame % 2) as usize;
        let t = &self.targets;
        let p = &self.pipes;
        let mut enc = self.device.create_command_encoder(&Default::default());

        // ---- shadows
        for c in (0..CASCADES).filter(|&c| redraw[c]) {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(depth_attach(&self.shadow_layers[c], 1.0)),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.world_bind, &[]);
            pass.set_bind_group(1, &self.cascade_binds[c], &[]);
            pass.set_pipeline(&p.terrain_shadow);
            pass.set_vertex_buffer(0, self.grid_vb.slice(..));
            pass.set_vertex_buffer(1, self.node_buf.slice(..));
            pass.set_index_buffer(self.grid_ib.slice(..), wgpu::IndexFormat::Uint32);
            if shadow_nodes[c].1 > shadow_nodes[c].0 {
                pass.draw_indexed(0..self.grid_indices, 0, shadow_nodes[c].0..shadow_nodes[c].1);
            }
            pass.set_pipeline(&p.rock_shadow);
            self.draw_rocks(&mut pass, &shadow_ranges[c]);
        }

        // ---- G-buffer
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gbuffer"),
                color_attachments: &[color(&t.albedo), color(&t.normal), color(&t.misc)],
                depth_stencil_attachment: Some(depth_attach(&t.depth, 0.0)),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.world_bind, &[]);
            pass.set_bind_group(1, &self.cascade_binds[0], &[]);
            // rocks first: they occlude the costly terrain shading
            pass.set_pipeline(&p.rock);
            self.draw_rocks(&mut pass, &main_ranges);
            pass.set_pipeline(&p.terrain);
            pass.set_vertex_buffer(0, self.grid_vb.slice(..));
            pass.set_vertex_buffer(1, self.node_buf.slice(..));
            pass.set_index_buffer(self.grid_ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.grid_indices, 0, 0..main_nodes as u32);
        }

        let mut full = |label: &str, target: &wgpu::TextureView, pipe: &wgpu::RenderPipeline, bg: &wgpu::BindGroup, load: bool| {
            let mut att = color(target);
            if load
                && let Some(a) = att.as_mut() {
                    a.ops.load = wgpu::LoadOp::Load;
                }
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[att],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &self.world_bind, &[]);
            pass.set_bind_group(1, bg, &[]);
            pass.draw(0..3, 0..1);
        };

        full("ao", &t.ao_raw, &p.ao, &t.ao_bind, false);
        full("ao blur", &t.ao, &p.blur, &t.blur_bind, false);
        full("light", &t.hdr, &p.light, &t.light_bind, false);
        full("taa", &t.history[cur], &p.taa, &t.taa_bind[cur], false);
        full("down0", &t.bloom[0], &p.down, &t.down_bind[cur], false);
        for i in 1..BLOOM_LEVELS {
            full("down", &t.bloom[i], &p.down, &t.chain_down[i - 1], false);
        }
        full("expose", &t.exposure[cur], &p.expose, &t.expose_bind[cur], false);
        for i in (0..BLOOM_LEVELS - 1).rev() {
            full("up", &t.bloom[i], &p.up, &t.chain_up[i], true);
        }
        full("final", target, &p.finish, &t.final_bind[cur][cur], false);

        self.queue.submit([enc.finish()]);
        self.prev_view_proj = clean_vp;
        self.history_valid = true;
        self.frame = self.frame.wrapping_add(1);
    }

    fn draw_rocks(&self, pass: &mut wgpu::RenderPass<'_>, ranges: &[(u32, u32)]) {
        pass.set_vertex_buffer(0, self.rock_vb.slice(..));
        pass.set_vertex_buffer(1, self.inst_buf.slice(..));
        pass.set_index_buffer(self.rock_ib.slice(..), wgpu::IndexFormat::Uint32);
        for (k, &(a, b)) in ranges.iter().enumerate() {
            if b > a {
                let (first, count, base) = self.rock_draws[k];
                pass.draw_indexed(first..first + count, base, a..b);
            }
        }
    }
}

fn map_info(m: &HeightMap) -> [f32; 4] {
    [m.center[0] - m.extent * 0.5, m.center[1] - m.extent * 0.5, m.extent, m.res as f32]
}

fn halton(mut i: u32, base: u32) -> f32 {
    let mut f = 1.0;
    let mut r = 0.0;
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

impl Targets {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        l: &Layouts,
        dummy: &wgpu::TextureView,
        shadow: &wgpu::TextureView,
        shadow_samp: &wgpu::Sampler,
        width: u32,
        height: u32,
        scale: f32,
    ) -> Targets {
        let out = (width.max(64), height.max(64));
        let render = (((out.0 as f32 * scale) as u32).max(64), ((out.1 as f32 * scale) as u32).max(64));
        let rt = |w, h, f| view(&target_tex(device, w, h, f));
        let (rw, rh) = render;
        let depth = rt(rw, rh, DEPTH);
        let albedo = rt(rw, rh, wgpu::TextureFormat::Rgba8UnormSrgb);
        let normal = rt(rw, rh, wgpu::TextureFormat::Rgb10a2Unorm);
        let misc = rt(rw, rh, wgpu::TextureFormat::Rg8Unorm);
        let ao_raw = rt(rw, rh, wgpu::TextureFormat::Rg8Unorm);
        let ao = rt(rw, rh, wgpu::TextureFormat::Rg8Unorm);
        let hdr = rt(rw, rh, HDR);
        let history = [rt(out.0, out.1, HDR), rt(out.0, out.1, HDR)];
        let bloom: Vec<_> = (0..BLOOM_LEVELS)
            .map(|i| rt((out.0 >> (i + 1)).max(1), (out.1 >> (i + 1)).max(1), HDR))
            .collect();
        let exposure = [rt(1, 1, wgpu::TextureFormat::R32Float), rt(1, 1, wgpu::TextureFormat::R32Float)];

        let b = |l: &wgpu::BindGroupLayout, v: &[&wgpu::TextureView]| {
            let r: Vec<_> = v.iter().map(|v| tv(v)).collect();
            bind(device, l, &r)
        };
        let ao_bind = b(&l.ss, &[&depth, &normal, dummy]);
        let blur_bind = b(&l.ss, &[&depth, &normal, &ao_raw]);
        let light_bind = bind(
            device,
            &l.light,
            &[tv(&depth), tv(&albedo), tv(&normal), tv(&misc), tv(&ao), tv(shadow), wgpu::BindingResource::Sampler(shadow_samp)],
        );
        // taa_bind[cur] reads the other history
        let taa_bind = [b(&l.taa, &[&hdr, &depth, &history[1]]), b(&l.taa, &[&hdr, &depth, &history[0]])];
        // post bindings: source, bloom, exposure (the dummy is non filterable compatible)
        let post = |src: &wgpu::TextureView, bl: &wgpu::TextureView, ex: &wgpu::TextureView| b(&l.post, &[src, bl, ex]);
        let down_bind = [post(&history[0], dummy, dummy), post(&history[1], dummy, dummy)];
        let chain_down = (0..BLOOM_LEVELS - 1).map(|i| post(&bloom[i], dummy, dummy)).collect();
        let chain_up = (0..BLOOM_LEVELS - 1).map(|i| post(&bloom[i + 1], dummy, dummy)).collect();
        // exposure reads a coarse mip and the previous value
        let expose_bind = [post(&bloom[3], dummy, &exposure[1]), post(&bloom[3], dummy, &exposure[0])];
        let final_bind = std::array::from_fn(|h| std::array::from_fn(|e| post(&history[h], &bloom[0], &exposure[e])));

        Targets {
            render,
            out,
            depth,
            albedo,
            normal,
            misc,
            ao_raw,
            ao,
            hdr,
            ao_bind,
            blur_bind,
            light_bind,
            taa_bind,
            history,
            bloom,
            down_bind,
            chain_down,
            chain_up,
            exposure,
            expose_bind,
            final_bind,
        }
    }
}

impl Pipelines {
    fn new(
        device: &wgpu::Device,
        world: &wgpu::BindGroupLayout,
        cascade: &wgpu::BindGroupLayout,
        l: &Layouts,
        out_format: wgpu::TextureFormat,
    ) -> Pipelines {
        let common = include_str!("../shaders/common.wgsl");
        let fs = include_str!("../shaders/fullscreen.wgsl");
        let module = |label: &str, parts: &[&str]| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(parts.concat().into()),
            })
        };
        let geom = module("geometry", &[common, include_str!("../shaders/geometry.wgsl")]);
        let ss = module("screenspace", &[common, fs, include_str!("../shaders/screenspace.wgsl")]);
        let light = module("lighting", &[common, fs, include_str!("../shaders/lighting.wgsl")]);
        let taa = module("taa", &[common, fs, include_str!("../shaders/taa.wgsl")]);
        let post = module("post", &[common, fs, include_str!("../shaders/post.wgsl")]);

        let pl = |layouts: &[&wgpu::BindGroupLayout]| {
            let v: Vec<_> = layouts.iter().map(|l| Some(*l)).collect();
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &v,
                immediate_size: 0,
            })
        };
        let geom_layout = pl(&[world, cascade]);

        let grid_attrs = wgpu::vertex_attr_array![0 => Float32x2];
        let node_attrs = wgpu::vertex_attr_array![1 => Float32x4];
        let rock_attrs = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];
        let inst_attrs = wgpu::vertex_attr_array![2 => Float32x4, 3 => Float32x4, 4 => Float32x4];
        let vbl = |stride: u64, step: wgpu::VertexStepMode, attributes| {
            Some(wgpu::VertexBufferLayout { array_stride: stride, step_mode: step, attributes })
        };
        use wgpu::VertexStepMode::{Instance as PerInstance, Vertex as PerVertex};
        let terrain_buffers = [vbl(8, PerVertex, &grid_attrs[..]), vbl(16, PerInstance, &node_attrs[..])];
        let rock_buffers = [
            vbl(32, PerVertex, &rock_attrs[..]),
            vbl(std::mem::size_of::<Instance>() as u64, PerInstance, &inst_attrs[..]),
        ];

        let gbuffer_targets = [
            Some(wgpu::TextureFormat::Rgba8UnormSrgb.into()),
            Some(wgpu::TextureFormat::Rgb10a2Unorm.into()),
            Some(wgpu::TextureFormat::Rg8Unorm.into()),
        ];
        let geometry = |label: &str,
                        vs: &str,
                        frag: Option<&str>,
                        buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
                        cull: Option<wgpu::Face>| {
            let shadow = frag.is_none();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&geom_layout),
                vertex: wgpu::VertexState {
                    module: &geom,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState { cull_mode: cull, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(if shadow { wgpu::CompareFunction::LessEqual } else { wgpu::CompareFunction::Greater }),
                    stencil: Default::default(),
                    bias: if shadow {
                        wgpu::DepthBiasState { constant: 2, slope_scale: 1.6, clamp: 0.0 }
                    } else {
                        Default::default()
                    },
                }),
                multisample: Default::default(),
                fragment: frag.map(|f| wgpu::FragmentState {
                    module: &geom,
                    entry_point: Some(f),
                    compilation_options: Default::default(),
                    targets: &gbuffer_targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let full = |label: &str,
                    m: &wgpu::ShaderModule,
                    entry: &str,
                    group1: &wgpu::BindGroupLayout,
                    format: wgpu::TextureFormat,
                    additive: bool| {
            let layout = pl(&[world, group1]);
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: m,
                    entry_point: Some("fs_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: m,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: additive.then_some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent::REPLACE,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        Pipelines {
            terrain: geometry("terrain", "terrain_vs", Some("terrain_fs"), &terrain_buffers, Some(wgpu::Face::Back)),
            terrain_shadow: geometry("terrain shadow", "terrain_shadow_vs", None, &terrain_buffers, None),
            rock: geometry("rock", "rock_vs", Some("rock_fs"), &rock_buffers, Some(wgpu::Face::Back)),
            rock_shadow: geometry("rock shadow", "rock_shadow_vs", None, &rock_buffers, None),
            ao: full("ao", &ss, "ao_fs", &l.ss, wgpu::TextureFormat::Rg8Unorm, false),
            blur: full("blur", &ss, "blur_fs", &l.ss, wgpu::TextureFormat::Rg8Unorm, false),
            light: full("light", &light, "light_fs", &l.light, HDR, false),
            taa: full("taa", &taa, "taa_fs", &l.taa, HDR, false),
            down: full("down", &post, "down_fs", &l.post, HDR, false),
            up: full("up", &post, "up_fs", &l.post, HDR, true),
            expose: full("expose", &post, "expose_fs", &l.post, wgpu::TextureFormat::R32Float, false),
            finish: full("final", &post, "final_fs", &l.post, out_format, false),
        }
    }
}

pub fn generate_materials() -> MaterialTextures {
    textures::generate()
}
