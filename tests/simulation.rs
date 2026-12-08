//! CPU side behaviour: terrain, walking with the arrow keys, rocks and sky.

use mars_walk::atmosphere::Sky;
use mars_walk::harness::parse_script;
use mars_walk::player::{EYE_HEIGHT, Input, Player};
use mars_walk::render::sun_direction;
use mars_walk::world::rocks::{LODS, VARIANTS, build_mesh};
use mars_walk::world::scatter::Scatter;
use mars_walk::world::terrain::{HeightMap, Terrain, sample};

fn terrain() -> Terrain {
    Terrain::with_resolution([0.0, 0.0], 1024, 256)
}

const UP: Input = Input { forward: true, back: false, left: false, right: false };
const DOWN: Input = Input { forward: false, back: true, left: false, right: false };
const LEFT: Input = Input { forward: false, back: false, left: true, right: false };
const RIGHT: Input = Input { forward: false, back: false, left: false, right: true };

fn drive(p: &mut Player, input: Input, seconds: f32, t: &Terrain, s: &Scatter) {
    for _ in 0..(seconds * 60.0) as u32 {
        p.update(1.0 / 60.0, input, t, s);
    }
}

#[test]
fn up_walks_forward_and_down_walks_back() {
    let (t, s) = (terrain(), Scatter::new());
    let mut p = Player::new(&t, 0.0, 0.0, 0.0);
    drive(&mut p, UP, 3.0, &t, &s);
    assert!(p.pos.z < -5.0, "forward is -Z at yaw 0, got {:?}", p.pos);
    assert!(p.pos.x.abs() < 0.01);
    let z = p.pos.z;
    drive(&mut p, DOWN, 3.0, &t, &s);
    assert!(p.pos.z > z + 2.0);
}

#[test]
fn left_and_right_turn_in_place() {
    let (t, s) = (terrain(), Scatter::new());
    let mut p = Player::new(&t, 0.0, 0.0, 1.0);
    drive(&mut p, LEFT, 0.5, &t, &s);
    assert!(p.yaw > 1.4);
    drive(&mut p, RIGHT, 1.0, &t, &s);
    assert!(p.yaw < 1.0);
    assert!(p.pos.x.abs() < 1e-4 && p.pos.z.abs() < 1e-4);
}

#[test]
fn feet_stay_on_the_ground() {
    let (t, s) = (terrain(), Scatter::new());
    let mut p = Player::new(&t, 3.0, 5.0, 2.2);
    for _ in 0..1200 {
        p.update(1.0 / 60.0, UP, &t, &s);
        let above = p.pos.y - t.height(p.pos.x, p.pos.z);
        assert!((above - EYE_HEIGHT).abs() < 0.35, "eye {above} m above ground");
    }
    assert!(p.odometer > 20.0);
}

#[test]
fn released_keys_come_to_rest() {
    let (t, s) = (terrain(), Scatter::new());
    let mut p = Player::new(&t, 0.0, 0.0, 0.0);
    drive(&mut p, UP, 2.0, &t, &s);
    drive(&mut p, Input::default(), 2.0, &t, &s);
    let a = p.pos;
    drive(&mut p, Input::default(), 1.0, &t, &s);
    assert!(a.distance(p.pos) < 0.01);
}

#[test]
fn terrain_is_deterministic_and_finite() {
    for i in -40..40 {
        let (x, z) = (i as f32 * 173.3, i as f32 * -91.7);
        let a = sample(x, z, 0.25);
        assert_eq!(a.height, sample(x, z, 0.25).height);
        assert!(a.height.is_finite() && a.height.abs() < 2500.0);
        for m in [a.sand, a.bedrock, a.dark, a.strata] {
            assert!((0.0..=1.001).contains(&m), "mask {m}");
        }
    }
}

#[test]
fn recentred_detail_map_agrees_where_it_overlaps() {
    let a = HeightMap::generate([0.0, 0.0], 128.0, 512);
    let b = HeightMap::generate([64.0, 0.0], 128.0, 512);
    for i in 0..50 {
        let (x, z) = (i as f32 * 1.1 + 2.0, i as f32 * 0.9 - 30.0);
        assert!((a.height(x, z) - b.height(x, z)).abs() < 1e-3);
    }
}

#[test]
fn every_rock_mesh_is_well_formed() {
    for v in 0..VARIANTS {
        for lod in 0..LODS {
            let m = build_mesh(v, lod);
            assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
            for vert in &m.vertices {
                assert!(vert.pos.iter().chain(&vert.normal).all(|c| c.is_finite()));
                assert!(vert.pos.iter().all(|c| c.abs() < 2.0));
            }
        }
    }
}

#[test]
fn sky_is_butterscotch_away_from_the_sun() {
    let sky = Sky::compute(sun_direction());
    assert!(sky.sun_color.min_element() > 1.0);
    // the ambient light on an upward face is warm, as dust absorbs blue
    let up = mars_walk::atmosphere::sh_basis(glam::Vec3::Y);
    let amb: glam::Vec3 = sky.sh.iter().zip(up).map(|(c, b)| *c * b).sum();
    assert!(amb.x > amb.z, "ambient {amb:?}");
}

#[test]
fn walk_scripts_parse() {
    let s = parse_script("up:2, left+up:1,wait:0.5").unwrap();
    assert_eq!(s.len(), 3);
    assert!(s[1].0.left && s[1].0.forward);
    assert!(parse_script("jump:1").is_err());
}
