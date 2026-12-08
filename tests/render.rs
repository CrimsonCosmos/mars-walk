//! GPU smoke test: the whole pipeline produces a plausible Martian frame.

use mars_walk::harness::Headless;
use mars_walk::player::Player;

#[test]
fn frame_has_a_tan_sky_over_reddish_ground() {
    let (w, h) = (320u32, 200u32);
    let mut hl = Headless::new(w, h, 1.0, [0.0, 0.0]).expect("GPU required");
    let p = Player::new(&hl.world.terrain, 0.0, 0.0, 0.0);
    hl.settle(&p, 12);
    let px = hl.read_pixels().unwrap();
    let mean = |y0: u32, y1: u32| {
        let mut sum = [0.0f32; 3];
        for y in y0..y1 {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    sum[c] += px[i + c] as f32;
                }
            }
        }
        sum.map(|s| s / ((y1 - y0) * w) as f32)
    };
    let sky = mean(0, h / 8);
    let ground = mean(h * 3 / 4, h);
    assert!(sky[0] > 110.0 && sky[0] > sky[2], "sky {sky:?}");
    assert!(ground[0] > 50.0 && ground[0] > ground[2] * 1.3, "ground {ground:?}");
    assert!(sky[1] > ground[1], "sky should be brighter than ground");
}
