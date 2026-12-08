const PI: f32 = 3.14159265;

struct Globals {
  view_proj: mat4x4<f32>,
  inv_view_proj: mat4x4<f32>,
  clean_view_proj: mat4x4<f32>,
  prev_view_proj: mat4x4<f32>,
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  cascade_vp: array<mat4x4<f32>, 4>,
  cascade_sphere: array<vec4<f32>, 4>,
  cam_pos: vec4<f32>,      // xyz, time
  sun_dir: vec4<f32>,      // xyz, exposure
  sun_color: vec4<f32>,
  sh: array<vec4<f32>, 9>,
  render_size: vec4<f32>,  // w, h, 1/w, 1/h
  out_size: vec4<f32>,
  jitter: vec4<f32>,       // jx, jy (pixels), frame, history valid
  near_map: vec4<f32>,     // origin x, origin z, extent, resolution
  far_map: vec4<f32>,
  lod: vec4<f32>,          // leaf node size, range factor, quads per node, -
  body: vec4<f32>,         // walker's feet position, yaw
  gait: vec4<f32>,         // stride phase, walking amount, shadow enabled, -
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var near_height: texture_2d<f32>;
@group(0) @binding(2) var near_mat: texture_2d<f32>;
@group(0) @binding(3) var far_height: texture_2d<f32>;
@group(0) @binding(4) var far_mat: texture_2d<f32>;
@group(0) @binding(5) var far_sunvis: texture_2d<f32>;
@group(0) @binding(6) var sky_lut: texture_2d<f32>;
@group(0) @binding(7) var mat_albedo: texture_2d_array<f32>;
@group(0) @binding(8) var mat_normal: texture_2d_array<f32>;
@group(0) @binding(9) var samp_aniso: sampler;
@group(0) @binding(10) var samp_clamp: sampler;

fn load_bilinear(t: texture_2d<f32>, uv_texels: vec2<f32>, res: f32) -> f32 {
  let p = clamp(uv_texels, vec2<f32>(0.0), vec2<f32>(res - 2.0));
  let i = vec2<i32>(floor(p));
  let f = p - floor(p);
  let a = textureLoad(t, i, 0).r;
  let b = textureLoad(t, i + vec2<i32>(1, 0), 0).r;
  let c = textureLoad(t, i + vec2<i32>(0, 1), 0).r;
  let d = textureLoad(t, i + vec2<i32>(1, 1), 0).r;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn near_weight(p: vec2<f32>) -> f32 {
  let half = g.near_map.z * 0.5;
  let c = g.near_map.xy + vec2<f32>(half);
  let d = max(abs(p.x - c.x), abs(p.y - c.y));
  return 1.0 - smoothstep(half - 48.0, half - 4.0, d);
}

fn terrain_height(p: vec2<f32>) -> f32 {
  let w = near_weight(p);
  var hn = 0.0;
  var hf = 0.0;
  if (w > 0.0) {
    hn = load_bilinear(near_height, (p - g.near_map.xy) / g.near_map.z * g.near_map.w - 0.5, g.near_map.w);
  }
  if (w < 1.0) {
    hf = load_bilinear(far_height, (p - g.far_map.xy) / g.far_map.z * g.far_map.w - 0.5, g.far_map.w);
  }
  return mix(hf, hn, w);
}

fn terrain_normal(p: vec2<f32>, e: f32) -> vec3<f32> {
  let dx = terrain_height(p + vec2<f32>(e, 0.0)) - terrain_height(p - vec2<f32>(e, 0.0));
  let dz = terrain_height(p + vec2<f32>(0.0, e)) - terrain_height(p - vec2<f32>(0.0, e));
  return normalize(vec3<f32>(-dx, 2.0 * e, -dz));
}

fn terrain_material(p: vec2<f32>) -> vec4<f32> {
  let w = near_weight(p);
  let n = textureSampleLevel(near_mat, samp_clamp, (p - g.near_map.xy) / g.near_map.z, 0.0);
  let f = textureSampleLevel(far_mat, samp_clamp, (p - g.far_map.xy) / g.far_map.z, 0.0);
  return mix(f, n, w);
}

// Sky table parametrisation (matches atmosphere.rs).
fn sky_uv(dir: vec3<f32>) -> vec2<f32> {
  let sun_az = atan2(g.sun_dir.z, g.sun_dir.x);
  var az = atan2(dir.z, dir.x) - sun_az;
  az = abs(az - 2.0 * PI * floor(az / (2.0 * PI) + 0.5));
  let el = asin(clamp(dir.y, -1.0, 1.0));
  let v = 0.5 + 0.5 * sign(el) * sqrt(abs(el) / (PI * 0.5));
  let u = sqrt(az / PI);
  let size = vec2<f32>(textureDimensions(sky_lut));
  return (vec2<f32>(u, v) * (size - 1.0) + 0.5) / size;
}

fn sky_radiance(dir: vec3<f32>) -> vec3<f32> {
  return textureSampleLevel(sky_lut, samp_clamp, sky_uv(dir), 0.0).rgb;
}

fn sh_ambient(n: vec3<f32>) -> vec3<f32> {
  var r = g.sh[0].rgb * 0.282095;
  r += g.sh[1].rgb * (0.488603 * n.y);
  r += g.sh[2].rgb * (0.488603 * n.z);
  r += g.sh[3].rgb * (0.488603 * n.x);
  r += g.sh[4].rgb * (1.092548 * n.x * n.y);
  r += g.sh[5].rgb * (1.092548 * n.y * n.z);
  r += g.sh[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0));
  r += g.sh[7].rgb * (1.092548 * n.x * n.z);
  r += g.sh[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
  return max(r, vec3<f32>(0.0));
}

fn ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn hash21(p: vec2<f32>) -> f32 {
  var q = fract(vec3<f32>(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
  var q = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yzx + 33.33);
  return fract((q.xx + q.yz) * q.zy);
}

fn vnoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
             mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}
