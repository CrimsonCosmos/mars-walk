// Deferred sun + sky lighting, cascaded soft shadows, aerial perspective and the sky itself.
@group(1) @binding(0) var gdepth: texture_depth_2d;
@group(1) @binding(1) var galbedo: texture_2d<f32>;
@group(1) @binding(2) var gnormal: texture_2d<f32>;
@group(1) @binding(3) var gmisc: texture_2d<f32>;
@group(1) @binding(4) var gao: texture_2d<f32>;
@group(1) @binding(5) var shadow_map: texture_depth_2d_array;
@group(1) @binding(6) var shadow_samp: sampler_comparison;

const POISSON = array<vec2<f32>, 12>(
  vec2<f32>(-0.326, -0.406), vec2<f32>(-0.840, -0.074), vec2<f32>(-0.696, 0.457), vec2<f32>(-0.203, 0.621),
  vec2<f32>(0.962, -0.195), vec2<f32>(0.473, -0.480), vec2<f32>(0.519, 0.767), vec2<f32>(0.185, -0.893),
  vec2<f32>(0.507, 0.064), vec2<f32>(0.896, 0.412), vec2<f32>(-0.322, -0.933), vec2<f32>(-0.792, -0.598));

fn cascade_shadow(i: i32, world: vec3<f32>, n: vec3<f32>, rot: vec2<f32>) -> f32 {
  let radius = g.cascade_sphere[i].w;
  let size = f32(textureDimensions(shadow_map).x);
  let texel = 2.0 * radius / size;
  let slope = clamp(1.0 - dot(n, g.sun_dir.xyz), 0.0, 1.0);
  let p = world + n * texel * (0.8 + 2.2 * slope);
  let c = g.cascade_vp[i] * vec4<f32>(p, 1.0);
  let uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
  // penumbra of a 0.35 degree sun, at least a couple of texels for anti aliasing
  let filter_r = max(1.6, 0.004 / texel) / size;
  var sum = 0.0;
  var pois = POISSON;
  for (var k = 0; k < 12; k++) {
    let o = pois[k];
    let r = vec2<f32>(o.x * rot.x - o.y * rot.y, o.x * rot.y + o.y * rot.x) * filter_r;
    sum += textureSampleCompareLevel(shadow_map, shadow_samp, uv + r, i, c.z - 0.00004);
  }
  return sum / 12.0;
}

fn sun_shadow(world: vec3<f32>, n: vec3<f32>, pix: vec2<f32>) -> f32 {
  let a = ign(pix + (g.jitter.z % 8.0) * 5.588238) * 2.0 * PI;
  let rot = vec2<f32>(cos(a), sin(a));
  // terrain horizon shadows cover everything past the cascades
  let fuv = (world.xz - g.far_map.xy) / g.far_map.z;
  let far_vis = textureSampleLevel(far_sunvis, samp_clamp, fuv, 0.0).r;
  let far_h = load_bilinear(far_height, (world.xz - g.far_map.xy) / g.far_map.z * g.far_map.w - 0.5, g.far_map.w);
  let far_term = max(far_vis, smoothstep(3.0, 20.0, world.y - far_h));
  let distant = smoothstep(150.0, 400.0, distance(world, g.cam_pos.xyz));
  for (var i = 0; i < 4; i++) {
    let s = g.cascade_sphere[i];
    let d = distance(world, s.xyz) / s.w;
    if (d < 0.98) {
      var v = cascade_shadow(i, world, n, rot);
      let edge = smoothstep(0.86, 0.98, d);
      if (edge > 0.0) {
        let next = select(far_term, 1.0, i < 3);
        var nv = next;
        if (i < 3) { nv = cascade_shadow(i + 1, world, n, rot); }
        v = mix(v, nv, edge);
      }
      return min(v, mix(1.0, far_term, distant));
    }
  }
  return far_term;
}

// ---- the walker's own shadow, from capsules standing in for a pressure suit
fn capsule_shade(p: vec3<f32>, s: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
  let ab = b - a;
  let w = p - a;
  let e = dot(ab, ab);
  let c = dot(s, ab);
  let d = dot(s, w);
  let f = dot(ab, w);
  let den = e - c * c;
  var u = 0.0;
  if (den > 1e-5) { u = clamp((f - c * d) / den, 0.0, 1.0); }
  let t = max(c * u - d, 0.0);
  u = clamp((f + c * t) / max(e, 1e-5), 0.0, 1.0);
  let dist = length(w + s * t - ab * u);
  let soft = 0.012 + t * 0.006;
  if (t <= 0.02) { return 1.0; }
  return smoothstep(r - soft, r + soft, dist);
}

fn walker_shadow(world: vec3<f32>) -> f32 {
  if (g.gait.z < 0.5) { return 1.0; }
  let rel = world - g.body.xyz;
  if (dot(rel.xz, rel.xz) > 64.0) { return 1.0; }
  // into the body frame: x right, -z forward
  let cy = cos(g.body.w);
  let sy = sin(g.body.w);
  let p = vec3<f32>(rel.x * cy - rel.z * sy, rel.y, rel.x * sy + rel.z * cy);
  let l = g.sun_dir.xyz;
  let s = vec3<f32>(l.x * cy - l.z * sy, l.y, l.x * sy + l.z * cy);
  let swing = sin(g.gait.x) * 0.3 * g.gait.y;
  let lift = cos(g.gait.x) * 0.09 * g.gait.y;
  var v = 1.0;
  for (var i = 0; i < 2; i++) {
    let side = f32(i) * 2.0 - 1.0;
    let knee = vec3<f32>(side * 0.13, 0.5, side * swing * 0.45 - 0.04);
    let foot = vec3<f32>(side * 0.14, 0.07 + max(side * lift, 0.0), side * swing);
    v *= capsule_shade(p, s, vec3<f32>(side * 0.12, 0.92, 0.0), knee, 0.105);
    v *= capsule_shade(p, s, knee, foot, 0.09);
    v *= capsule_shade(p, s, foot, foot + vec3<f32>(0.0, 0.0, -0.14), 0.085);
    let hand = vec3<f32>(side * 0.43, 0.86, -side * swing * 0.6);
    v *= capsule_shade(p, s, vec3<f32>(side * 0.3, 1.42, 0.0), hand, 0.085);
  }
  v *= capsule_shade(p, s, vec3<f32>(0.0, 0.98, 0.0), vec3<f32>(0.0, 1.4, 0.0), 0.235);
  v *= capsule_shade(p, s, vec3<f32>(0.0, 1.06, 0.24), vec3<f32>(0.0, 1.46, 0.24), 0.19);
  v *= capsule_shade(p, s, vec3<f32>(0.0, 1.69, 0.0), vec3<f32>(0.0, 1.73, 0.0), 0.19);
  return v;
}

fn aerial(color: vec3<f32>, world_dir: vec3<f32>, dist: f32, height: f32) -> vec3<f32> {
  // well mixed dust plus a denser boundary layer hugging low ground
  let low = exp(-max((g.cam_pos.y + height) * 0.5, 0.0) / 500.0);
  let beta = vec3<f32>(2.1, 2.3, 2.7) * 1e-5 + vec3<f32>(2.9, 3.2, 3.9) * 1e-5 * low;
  let tr = exp(-beta * max(dist - 12.0, 0.0));
  let hdir = normalize(vec3<f32>(world_dir.x, max(world_dir.y, 0.0) * 0.4 + 0.018, world_dir.z));
  let air = sky_radiance(hdir) * vec3<f32>(0.86, 0.84, 0.83);
  return color * tr + air * (1.0 - tr);
}

fn sky_color(dir: vec3<f32>) -> vec3<f32> {
  var col = sky_radiance(normalize(vec3<f32>(dir.x, max(dir.y, 0.004), dir.z)));
  // faint structure in the suspended dust
  let q = dir.xz / (max(dir.y, 0.0) + 0.09);
  let band = vnoise(q * vec2<f32>(0.35, 1.4)) * 0.6 + vnoise(q * vec2<f32>(1.3, 4.2)) * 0.4;
  col *= 1.0 + (band - 0.5) * 0.05 * smoothstep(0.0, 0.06, dir.y) * smoothstep(0.6, 0.1, dir.y);
  // sun disc, 0.35 degrees across
  let c = dot(dir, g.sun_dir.xyz);
  let ang = acos(clamp(c, -1.0, 1.0));
  let rad = 0.0031;
  if (ang < rad * 1.3) {
    let r = clamp(ang / rad, 0.0, 1.0);
    let limb = 0.6 + 0.4 * sqrt(1.0 - r * r);
    col += g.sun_color.rgb * 40.0 * limb * smoothstep(1.15, 0.9, ang / rad);
  }
  return col;
}

@fragment
fn light_fs(in: FsOut) -> @location(0) vec4<f32> {
  let pix = vec2<i32>(in.pos.xy);
  let depth = textureLoad(gdepth, pix, 0);
  let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let h = g.inv_view_proj * vec4<f32>(ndc, max(depth, 1e-7), 1.0);
  let world = h.xyz / h.w;
  let ray = normalize(world - g.cam_pos.xyz);
  if (depth <= 0.0) {
    return vec4<f32>(sky_color(ray), 1.0);
  }
  let al = textureLoad(galbedo, pix, 0);
  let albedo = al.rgb;
  let n = normalize(textureLoad(gnormal, pix, 0).xyz * 2.0 - 1.0);
  let misc = textureLoad(gmisc, pix, 0).rg;
  let ss = textureLoad(gao, pix, 0).rg;
  let dist = distance(world, g.cam_pos.xyz);
  let l = g.sun_dir.xyz;
  let v = -ray;
  let nl = dot(n, l);
  var direct = vec3<f32>(0.0);
  if (nl > 0.0) {
    let shadow = sun_shadow(world, n, in.pos.xy) * ss.g * misc.r * walker_shadow(world);
    // Oren-Nayar (Fujii) for a rough particulate surface
    let sigma = 0.55;
    let A = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * sigma);
    let B = sigma * A;
    let nv = max(dot(n, v), 0.02);
    let s = dot(l, v) - nl * nv;
    let t = select(1.0, max(nl, nv), s > 0.0);
    let diffuse = A + B * s / t;
    // opposition surge: regolith brightens when the sun is behind the viewer
    let phase = acos(clamp(dot(l, v), -1.0, 1.0));
    let surge = 1.0 + 0.28 * exp(-phase / 0.16);
    direct = albedo / PI * g.sun_color.rgb * nl * max(diffuse, 0.0) * surge * shadow;
    // weak sheen on bare rock
    if (misc.g > 0.2) {
      let hv = normalize(l + v);
      let spec = pow(max(dot(n, hv), 0.0), 24.0) * (0.04 + 0.96 * pow(1.0 - max(dot(v, hv), 0.0), 5.0));
      direct += g.sun_color.rgb * spec * 0.55 * misc.g * nl * shadow;
    }
  }
  let ao = min(al.a, 1.0) * pow(ss.r, 1.25);
  // multiple bounce approximation (Jimenez) keeps crevices warm
  let a = 2.0404 * albedo - 0.3324;
  let b = -4.7951 * albedo + 0.6417;
  let c = 2.7552 * albedo + 0.6903;
  let mbao = max(vec3<f32>(ao), ((ao * a + b) * ao + c) * ao);
  let ambient = albedo * sh_ambient(n) * mbao * 0.72;
  var color = direct + ambient;
  color = aerial(color, ray, dist, world.y);
  return vec4<f32>(color, 1.0);
}
