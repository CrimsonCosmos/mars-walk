mod app;

use anyhow::{Context, Result};
use mars_walk::harness::{Headless, parse_script};
use mars_walk::player::{EYE_HEIGHT, Player};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

const HELP: &str = "mars-walk                 play (arrow keys: walk and turn)
mars-walk shot  --out f.png [--x M --z M --yaw DEG --pitch DEG --width PX --height PX --scale S --frames N --eye M]
mars-walk tour  --out dir  [--width PX --height PX]
mars-walk walk  --script \"up:4,left:1\" --out dir [--every SECONDS]
mars-walk bench [--width PX --height PX --scale S]";

/// Named viewpoints used to judge image quality: (name, x, z, yaw deg, pitch deg, eye height)
const TOUR: &[(&str, f32, f32, f32, f32, f32)] = &[
    ("north", 0.0, 0.0, 0.0, -6.0, 1.75),
    ("west", 0.0, 0.0, 90.0, -6.0, 1.75),
    ("south", 0.0, 0.0, 180.0, -8.0, 1.75),
    ("east", 0.0, 0.0, 270.0, -6.0, 1.75),
    ("ground", 3.0, -4.0, 20.0, -38.0, 1.75),
    ("mesa", -120.0, -420.0, 22.0, 2.0, 1.75),
    ("vista", 0.0, 0.0, -30.0, -2.0, 14.0),
];

fn options(args: &[String]) -> Result<HashMap<String, String>> {
    let mut map = HashMap::new();
    for pair in args.chunks(2) {
        let key = pair[0].strip_prefix("--").with_context(|| format!("unexpected argument {}", pair[0]))?;
        map.insert(key.to_string(), pair.get(1).with_context(|| format!("--{key} needs a value"))?.clone());
    }
    Ok(map)
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else { return app::run() };
    if cmd == "--help" || cmd == "help" {
        println!("{HELP}");
        return Ok(());
    }
    let o = options(&args[1..])?;
    let num = |k: &str, d: f32| -> Result<f32> { o.get(k).map_or(Ok(d), |v| v.parse().with_context(|| format!("bad --{k}"))) };
    let width = num("width", 1600.0)? as u32;
    let height = num("height", 1000.0)? as u32;
    let scale = num("scale", 1.0)?;
    let out = PathBuf::from(o.get("out").map_or("shots/shot.png", |s| s));

    let place = |h: &Headless, x: f32, z: f32, yaw: f32, pitch: f32, eye: f32| {
        let mut p = Player::new(&h.world.terrain, x, z, yaw.to_radians());
        p.pitch = pitch.to_radians();
        p.pos.y += eye - EYE_HEIGHT;
        p
    };

    match cmd.as_str() {
        "shot" => {
            let (x, z) = (num("x", 0.0)?, num("z", 0.0)?);
            let mut h = Headless::new(width, height, scale, [x, z])?;
            let p = place(&h, x, z, num("yaw", 0.0)?, num("pitch", -6.0)?, num("eye", EYE_HEIGHT)?);
            h.settle(&p, num("frames", 40.0)? as u32);
            h.save(&out)?;
        }
        "tour" => {
            let mut h = Headless::new(width, height, scale, [0.0, 0.0])?;
            let dir = PathBuf::from(o.get("out").map_or("shots/tour", |s| s));
            for &(name, x, z, yaw, pitch, eye) in TOUR {
                let p = place(&h, x, z, yaw, pitch, eye);
                h.settle(&p, 40);
                h.save(&dir.join(format!("{name}.png")))?;
            }
        }
        "walk" => {
            let script = parse_script(o.get("script").map_or("up:4,left:1,up:4", |s| s))?;
            let every = num("every", 2.0)?;
            let dir = PathBuf::from(o.get("out").map_or("shots/walk", |s| s));
            let mut h = Headless::new(width, height, num("scale", 0.67)?, [0.0, 0.0])?;
            let mut p = Player::new(&h.world.terrain, 0.0, 0.0, 0.0);
            h.settle(&p, 8);
            let dt = 1.0 / 60.0;
            let (mut t, mut next, mut n) = (0.0f32, 0.0f32, 0);
            let mut worst = 0.0f32;
            for (input, secs) in script {
                for _ in 0..(secs * 60.0).round() as u32 {
                    p.update(dt, input, &h.world.terrain, &h.world.scatter);
                    let start = Instant::now();
                    h.render(&p, t);
                    h.wait();
                    worst = worst.max(start.elapsed().as_secs_f32() * 1000.0);
                    t += dt;
                    if t >= next {
                        println!("t={t:5.2}s pos=({:.2}, {:.2}, {:.2}) yaw={:.0} walked={:.2}m {input:?}", p.pos.x, p.pos.y, p.pos.z, p.yaw.to_degrees(), p.odometer);
                        h.save(&dir.join(format!("frame_{n:03}.png")))?;
                        n += 1;
                        next += every;
                    }
                }
            }
            println!("end pos=({:.2}, {:.2}, {:.2}) yaw={:.0} walked={:.2}m", p.pos.x, p.pos.y, p.pos.z, p.yaw.to_degrees(), p.odometer);
            println!(
                "terrain map swaps: {} (centre {:?}); slowest frame {worst:.1} ms",
                h.streamer.swaps, h.world.terrain.near.center
            );
            h.save(&dir.join("final.png"))?;
        }
        "bench" => {
            let (w, ht) = (num("width", 2560.0)? as u32, num("height", 1600.0)? as u32);
            let mut h = Headless::new(w, ht, num("scale", app::RENDER_SCALE)?, [0.0, 0.0])?;
            let mut p = Player::new(&h.world.terrain, 0.0, 0.0, 0.0);
            h.settle(&p, 10);
            let input = mars_walk::player::Input { forward: true, left: true, ..Default::default() };
            let mut times = Vec::new();
            for i in 0..300 {
                let start = Instant::now();
                let input = mars_walk::player::Input { left: i % 100 < 25, ..input };
                p.update(1.0 / 60.0, input, &h.world.terrain, &h.world.scatter);
                h.render(&p, i as f32 / 60.0);
                h.wait();
                times.push(start.elapsed().as_secs_f32() * 1000.0);
            }
            times.sort_by(f32::total_cmp);
            let mean = times.iter().sum::<f32>() / times.len() as f32;
            let (rw, rh) = h.renderer.render_size();
            println!(
                "output {w}x{ht}, internal {rw}x{rh}: mean {mean:.1} ms ({:.0} fps), median {:.1} ms, p99 {:.1} ms",
                1000.0 / mean,
                times[150],
                times[296]
            );
        }
        _ => println!("{HELP}"),
    }
    Ok(())
}
