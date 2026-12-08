//! The playable window. The only controls are the four arrow keys.

use anyhow::{Context, Result};
use mars_walk::harness::{Assets, Streamer, World, build_assets, request_device};
use mars_walk::player::{Input, Player};
use mars_walk::render::Renderer;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

pub const RENDER_SCALE: f32 = 0.56;

struct Live {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    world: World,
    player: Player,
    last: Instant,
    start: Instant,
    frames: u32,
    stats_at: Instant,
    streamer: Streamer,
}

#[derive(Default)]
struct App {
    assets: Option<Assets>,
    live: Option<Live>,
    input: Input,
    error: Option<anyhow::Error>,
}

impl App {
    fn open(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let assets = self.assets.take().context("assets already used")?;
        let attrs = Window::default_attributes()
            .with_title("Mars  —  arrow keys to walk")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 800.0));
        let window = Arc::new(event_loop.create_window(attrs)?);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
            event_loop.owned_display_handle(),
        )));
        let surface = instance.create_surface(window.clone())?;
        let (adapter, device, queue) = pollster::block_on(request_device(&instance, Some(&surface)))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("surface not supported by adapter")?;
        let formats = surface.get_capabilities(&adapter).formats;
        config.format = formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(config.format);
        config.present_mode = wgpu::PresentMode::AutoVsync;
        config.desired_maximum_frame_latency = 2;
        surface.configure(&device, &config);
        let renderer = Renderer::new(
            device,
            queue,
            config.format,
            config.width,
            config.height,
            RENDER_SCALE,
            &assets.world.terrain,
            assets.sky,
            &assets.materials,
        );
        let player = Player::new(&assets.world.terrain, 0.0, 0.0, 0.0);
        let now = Instant::now();
        window.request_redraw();
        self.live = Some(Live {
            window,
            surface,
            config,
            renderer,
            world: assets.world,
            player,
            last: now,
            start: now,
            frames: 0,
            stats_at: now,
            streamer: Streamer::default(),
        });
        Ok(())
    }
}

impl Live {
    fn frame(&mut self, input: Input) {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().min(0.05);
        self.last = now;
        self.player.update(dt, input, &self.world.terrain, &self.world.scatter);
        self.streamer.update(&mut self.renderer, &mut self.world, self.player.pos.x, self.player.pos.z);

        use wgpu::CurrentSurfaceTexture as Frame;
        let frame = match self.surface.get_current_texture() {
            Frame::Success(f) | Frame::Suboptimal(f) => f,
            Frame::Outdated | Frame::Lost => {
                self.surface.configure(&self.renderer.device, &self.config);
                return;
            }
            _ => {
                std::thread::sleep(std::time::Duration::from_millis(16));
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let cam = self.player.camera((now - self.start).as_secs_f32());
        self.renderer.render(&view, &cam, &self.world.terrain, &mut self.world.scatter);
        self.window.pre_present_notify();
        self.renderer.queue.present(frame);

        self.frames += 1;
        let span = (now - self.stats_at).as_secs_f32();
        if span >= 5.0 {
            let p = self.player.pos;
            eprintln!(
                "{:.0} fps | position ({:.1}, {:.1}) | walked {:.1} m",
                self.frames as f32 / span,
                p.x,
                p.z,
                self.player.odometer
            );
            self.frames = 0;
            self.stats_at = now;
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.live.is_none()
            && let Err(e) = self.open(event_loop) {
                self.error = Some(e);
                event_loop.exit();
            }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(live) = self.live.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => self.input = Input::default(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                live.config.width = size.width;
                live.config.height = size.height;
                live.surface.configure(&live.renderer.device, &live.config);
                live.renderer.resize(size.width, size.height);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let down = event.state == ElementState::Pressed;
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::ArrowUp) => self.input.forward = down,
                    PhysicalKey::Code(KeyCode::ArrowDown) => self.input.back = down,
                    PhysicalKey::Code(KeyCode::ArrowLeft) => self.input.left = down,
                    PhysicalKey::Code(KeyCode::ArrowRight) => self.input.right = down,
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                live.frame(self.input);
                live.window.request_redraw();
            }
            _ => {}
        }
    }
}

pub fn run() -> Result<()> {
    eprintln!("generating Mars…");
    let mut app = App { assets: Some(build_assets([0.0, 0.0])), ..Default::default() };
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(&mut app)?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
