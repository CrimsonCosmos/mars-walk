// G-buffer and shadow passes for terrain and rocks.

struct Cascade { index: u32 };
@group(1) @binding(0) var<uniform> cascade: Cascade;

struct GOut {
  @location(0) albedo_ao: vec4<f32>,
  @location(1) normal: vec4<f32>,
  @location(2) misc: vec2<f32>,   // sun micro shadow, rock flag
};

// ---------------------------------------------------------------- terrain (CDLOD)
struct TerrainVOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
};

fn terrain_world(grid: vec2<f32>, node: vec4<f32>) -> vec3<f32> {
  let quads = g.lod.z;
  let cell = node.z / quads;
  var p = node.xy + grid * cell;
  var h = terrain_height(p);
  let range = node.z * g.lod.y;
  let dist = distance(vec3<f32>(p.x, h, p.y), g.cam_pos.xyz);
  let k = clamp((dist - range * 0.78) / (range * 0.2), 0.0, 1.0);
  let odd = fract(grid * 0.5) * 2.0;
  p -= odd * cell * k;
  h = terrain_height(p);
  return vec3<f32>(p.x, h, p.y);
}

@vertex
fn terrain_vs(@location(0) grid: vec2<f32>, @location(1) node: vec4<f32>) -> TerrainVOut {
  var o: TerrainVOut;
  o.world = terrain_world(grid, node);
  o.clip = g.view_proj * vec4<f32>(o.world, 1.0);
  return o;
}

@vertex
fn terrain_shadow_vs(@location(0) grid: vec2<f32>, @location(1) node: vec4<f32>) -> @builtin(position) vec4<f32> {
  return g.cascade_vp[cascade.index] * vec4<f32>(terrain_world(grid, node), 1.0);
}

// Hex tiling (Mikkelsen 2022): three randomly offset and rotated copies, blended on a triangle grid.
struct Layer { col: vec4<f32>, nrm: vec2<f32>, ao: f32 };

struct Hex { w: vec3<f32>, v1: vec2<f32>, v2: vec2<f32>, v3: vec2<f32> };

fn hex_grid(st_in: vec2<f32>) -> Hex {
  let st = st_in * 3.4641016 * 0.55;
  let skewed = vec2<f32>(st.x - 0.57735027 * st.y, 1.15470054 * st.y);
  let base = floor(skewed);
  var temp = vec3<f32>(fract(skewed), 0.0);
  temp.z = 1.0 - temp.x - temp.y;
  var h: Hex;
  let s = step(0.0, -temp.z);
  let s2 = 2.0 * s - 1.0;
  h.w = vec3<f32>(-temp.z * s2, s - temp.y * s2, s - temp.x * s2);
  h.v1 = base + vec2<f32>(s, s);
  h.v2 = base + vec2<f32>(s, 1.0 - s);
  h.v3 = base + vec2<f32>(1.0 - s, s);
  return h;
}

fn hex_sample(layer: i32, st: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> Layer {
  var h = hex_grid(st);
  var w = pow(h.w, vec3<f32>(5.0));
  var verts = array<vec2<f32>, 3>(h.v1, h.v2, h.v3);
  var col = vec4<f32>(0.0);
  var nrm = vec2<f32>(0.0);
  var ao = 0.0;
  var total = 0.0;
  var cols: array<vec4<f32>, 3>;
  var nrms: array<vec4<f32>, 3>;
  var rots: array<vec2<f32>, 3>;
  for (var i = 0; i < 3; i++) {
    let r = hash22(verts[i] + f32(layer) * 17.3);
    let a = (hash21(verts[i] * 1.7 + 4.1) - 0.5) * 2.2;
    let cs = vec2<f32>(cos(a), sin(a));
    let m = mat2x2<f32>(cs.x, cs.y, -cs.y, cs.x);
    let uv = m * st + r;
    cols[i] = textureSampleGrad(mat_albedo, samp_aniso, uv, layer, m * ddx, m * ddy);
    nrms[i] = textureSampleGrad(mat_normal, samp_aniso, uv, layer, m * ddx, m * ddy);
    rots[i] = cs;
  }
  // favour the taller sample so grains stay crisp across blends
  for (var i = 0; i < 3; i++) {
    let wi = w[i] * (0.15 + cols[i].a * cols[i].a);
    let n = nrms[i].xy * 2.0 - 1.0;
    let cs = rots[i];
    nrm += vec2<f32>(cs.x * n.x + cs.y * n.y, -cs.y * n.x + cs.x * n.y) * wi;
    col += cols[i] * wi;
    ao += nrms[i].z * wi;
    total += wi;
  }
  var out: Layer;
  out.col = col / total;
  out.nrm = nrm / total;
  out.ao = ao / total;
  return out;
}

// height only variant of hex_sample for the self shadow march
fn hex_height(layer: i32, st: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> f32 {
  var h = hex_grid(st);
  let w = pow(h.w, vec3<f32>(5.0));
  var verts = array<vec2<f32>, 3>(h.v1, h.v2, h.v3);
  var sum = 0.0;
  var total = 0.0;
  for (var i = 0; i < 3; i++) {
    let r = hash22(verts[i] + f32(layer) * 17.3);
    let a = (hash21(verts[i] * 1.7 + 4.1) - 0.5) * 2.2;
    let cs = vec2<f32>(cos(a), sin(a));
    let m = mat2x2<f32>(cs.x, cs.y, -cs.y, cs.x);
    let v = textureSampleGrad(mat_albedo, samp_aniso, m * st + r, layer, m * ddx, m * ddy).a;
    let wi = w[i] * (0.15 + v * v);
    sum += v * wi;
    total += wi;
  }
  return sum / total;
}

const TILE = vec4<f32>(2.0, 2.6, 3.4, 1.0);

fn tex_noise(p: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> f32 {
  return textureSampleGrad(mat_albedo, samp_aniso, p, 3, ddx, ddy).a;
}

@fragment
fn terrain_fs(in: TerrainVOut) -> GOut {
  let p = in.world.xz;
  let dpx = dpdx(p);
  let dpy = dpdy(p);
  let dist = distance(in.world, g.cam_pos.xyz);
  let footprint = max(length(dpx), length(dpy));
  let eps = clamp(min(length(dpx), length(dpy)) * 1.5, 0.22, 24.0);
  var n = terrain_normal(p, eps);

  var m = terrain_material(p);
  let breakup = tex_noise(p / 7.3, dpx / 7.3, dpy / 7.3) - 0.5;
  let breakup2 = tex_noise(p / 1.9 + 0.37, dpx / 1.9, dpy / 1.9) - 0.5;
  let sand = smoothstep(0.3, 0.7, m.r + breakup * 0.7 + breakup2 * 0.35);
  let rocky_slope = smoothstep(0.82, 0.68, n.y);
  var bed = smoothstep(0.34, 0.62, m.g + breakup * 0.55 + breakup2 * 0.6);
  bed = max(bed, rocky_slope * 0.8);
  let strata = m.a;

  let drift = smoothstep(0.52, 0.8, vnoise(p / 3.7) * 0.55 + vnoise(p / 1.3 + 9.0) * 0.25 + vnoise(p / 11.0) * 0.45 - breakup2 * 0.3);
  var w_sand = max(sand, drift * 0.75) * (1.0 - bed);
  var w_bed = bed;
  var w_reg = max(1.0 - w_sand - w_bed, 0.0);

  var albedo = vec3<f32>(0.0);
  var tn = vec2<f32>(0.0);
  var ao = 0.0;
  var height = 0.0;
  var dominant = 0;
  var dom_w = w_reg;
  if (w_reg > 0.01) {
    let l = hex_sample(0, p / TILE.x, dpx / TILE.x, dpy / TILE.x);
    albedo += l.col.rgb * w_reg; tn += l.nrm * w_reg; ao += l.ao * w_reg; height += l.col.a * w_reg;
  }
  if (w_sand > 0.01) {
    // ripple texture keeps its wind direction: no rotation, plain lookups at two scales
    let uv = p / TILE.y;
    let c = textureSampleGrad(mat_albedo, samp_aniso, uv, 1, dpx / TILE.y, dpy / TILE.y);
    let nm = textureSampleGrad(mat_normal, samp_aniso, uv, 1, dpx / TILE.y, dpy / TILE.y);
    let l2 = hex_sample(1, p / (TILE.y * 2.3), dpx / (TILE.y * 2.3), dpy / (TILE.y * 2.3));
    // broad ripples: darker coarse crests, bright dusty troughs
    let ripple = m.r * (vnoise(p / 6.0) * 0.4 + 0.6);
    albedo += mix(c.rgb, l2.col.rgb, 0.4) * mix(1.0, 0.82, smoothstep(0.5, 1.0, ripple) * 0.6) * w_sand;
    tn += mix(nm.xy * 2.0 - 1.0, l2.nrm, 0.3) * w_sand;
    ao += mix(nm.z, l2.ao, 0.3) * w_sand;
    height += c.a * w_sand;
    if (w_sand > dom_w) { dominant = 1; dom_w = w_sand; }
  }
  if (w_bed > 0.01) {
    let l = hex_sample(2, p / TILE.z, dpx / TILE.z, dpy / TILE.z);
    albedo += l.col.rgb * w_bed; tn += l.nrm * w_bed; ao += l.ao * w_bed; height += l.col.a * w_bed;
    if (w_bed > dom_w) { dominant = 2; dom_w = w_bed; }
  }
  let total = max(w_reg * step(0.01, w_reg) + w_sand * step(0.01, w_sand) + w_bed * step(0.01, w_bed), 0.001);
  albedo /= total; tn /= total; ao /= total; height /= total;

  // macro colour variation: dusty bright patches, darker coarse lag, rusty stains
  let v1 = tex_noise(p / 31.0, dpx / 31.0, dpy / 31.0) - 0.5;
  let v2 = tex_noise(p / 173.0 + 0.5, dpx / 173.0, dpy / 173.0) - 0.5;
  let v3 = vnoise(p / 540.0) - 0.5;
  albedo *= 1.0 + v1 * 0.38 + v2 * 0.42 + v3 * 0.22;
  albedo = mix(albedo, albedo * vec3<f32>(1.12, 0.96, 0.82), clamp(v2 * 2.0 + 0.2, 0.0, 1.0) * 0.6);
  let darksand = m.b * (0.35 + 0.65 * sand) * (1.0 - bed * 0.7);
  albedo = mix(albedo, albedo * vec3<f32>(0.55, 0.58, 0.64), clamp(darksand + breakup * 0.3, 0.0, 1.0) * 0.85);

  // layered sedimentary bands on mesas and the crater wall
  let lay = max(strata, rocky_slope * smoothstep(40.0, 200.0, dist) * 0.4);
  if (lay > 0.01) {
    // beds dip gently and thicken and thin along their length
    let y = in.world.y + (tex_noise(p / 90.0, dpx / 90.0, dpy / 90.0) - 0.5) * 14.0 + (vnoise(p / 310.0) - 0.5) * 38.0 + (vnoise(p / 47.0) - 0.5) * 5.0;
    let b1 = vnoise(vec2<f32>(y / 7.3, 3.1));
    let b2 = vnoise(vec2<f32>(y / 2.1, 9.7));
    let b3 = vnoise(vec2<f32>(y / 0.7, 1.7));
    var band = mix(vec3<f32>(0.06, 0.043, 0.035), vec3<f32>(0.165, 0.105, 0.068), smoothstep(0.2, 0.8, b1));
    band *= 0.8 + 0.4 * mix(b2, 0.5, clamp(footprint / 2.0, 0.0, 1.0));
    band *= 0.85 + 0.3 * mix(b3, 0.5, clamp(footprint / 0.7, 0.0, 1.0));
    albedo = mix(albedo, band, lay * smoothstep(0.93, 0.7, n.y));
    // dark rubble fans streak down the slopes below the cliffs
    let down = normalize(n.xz + vec2<f32>(1e-4, 0.0));
    let across = dot(p, vec2<f32>(-down.y, down.x));
    let fan = smoothstep(0.55, 0.8, vnoise(vec2<f32>(across / 11.0, in.world.y / 55.0)) * 0.7 + vnoise(vec2<f32>(across / 3.7, in.world.y / 20.0)) * 0.3);
    albedo *= 1.0 - fan * 0.4 * smoothstep(0.97, 0.88, n.y) * smoothstep(0.55, 0.75, n.y) * smoothstep(60.0, 300.0, dist);
    // resistant dark caprock
    let cap = smoothstep(0.62, 0.72, vnoise(vec2<f32>(y / 12.0, 5.3)));
    albedo *= 1.0 - cap * 0.28 * strata * smoothstep(0.9, 0.65, n.y);
    // thin ledges catch the light: tilt the normal with the bedding
    let fade = 1.0 - clamp(footprint / 1.4, 0.0, 1.0);
    let ledge = vnoise(vec2<f32>(y / 1.15, 4.4)) - vnoise(vec2<f32>((y - 0.35) / 1.15, 4.4));
    n = normalize(n + vec3<f32>(0.0, ledge * 2.2 * fade * lay * smoothstep(0.92, 0.65, n.y), 0.0));
    // vertical face detail for cliffs
    let side = vec2<f32>(dot(p, normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-4, 0.0))), in.world.y);
    let face = textureSampleLevel(mat_albedo, samp_aniso, side / 23.0, 3, log2(max(footprint / 23.0 * 1024.0, 1.0)));
    albedo *= mix(1.0, 0.7 + face.a * 0.55, lay * smoothstep(0.92, 0.7, n.y));
    let fn_ = textureSampleLevel(mat_normal, samp_aniso, side / 23.0, 3, log2(max(footprint / 23.0 * 1024.0, 1.0))).xy * 2.0 - 1.0;
    n = normalize(n + vec3<f32>(fn_.x, fn_.y, fn_.x) * lay * smoothstep(0.92, 0.7, n.y) * 1.3);
  }

  // distant terrain: broad bumps stand in for unresolved boulders and gullies
  let far_k = smoothstep(60.0, 400.0, dist);
  if (far_k > 0.0) {
    let s = 47.0;
    let nm = textureSampleGrad(mat_normal, samp_aniso, p / s, 3, dpx / s, dpy / s).xy * 2.0 - 1.0;
    n = normalize(n + vec3<f32>(nm.x, 0.0, nm.y) * 0.7 * far_k);
    albedo *= 1.0 + (tex_noise(p / 13.0, dpx / 13.0, dpy / 13.0) - 0.5) * 0.35 * far_k;
  }

  // wind streaks and dark basalt fields read across hundreds of metres
  let streak = vnoise(vec2<f32>(dot(p, vec2<f32>(0.83, 0.56)) / 210.0, dot(p, vec2<f32>(-0.56, 0.83)) / 38.0));
  let field = smoothstep(0.55, 0.85, vnoise(p / 95.0 + 7.0) * 0.6 + vnoise(p / 31.0) * 0.4);
  albedo *= 1.0 - field * 0.28 * far_k - (streak - 0.5) * 0.3 * smoothstep(20.0, 150.0, dist);

  // distant slopes carry dark rubble that the dusty plain lacks
  albedo *= 1.0 - 0.3 * smoothstep(700.0, 3000.0, dist) * smoothstep(0.98, 0.85, n.y);

  // apply tangent space detail normal on the terrain frame
  let t = normalize(vec3<f32>(1.0, 0.0, 0.0) - n * n.x);
  let b = cross(t, n);
  let detail = tn * mix(1.15, 0.65, smoothstep(0.35, 0.9, dot(normalize(g.cam_pos.xyz - in.world), g.sun_dir.xyz)));
  let nz = sqrt(max(1.0 - dot(detail, detail), 0.25));
  let normal = normalize(t * detail.x + b * detail.y + n * nz);

  // the height of grains casts tiny shadows near the camera
  var micro = 1.0;
  // grains hide their own shadows when the sun is behind the viewer
  let opposed = dot(normalize(g.cam_pos.xyz - in.world), g.sun_dir.xyz);
  let micro_k = (1.0 - smoothstep(7.0, 15.0, dist)) * (1.0 - 0.9 * smoothstep(0.35, 0.9, opposed));
  if (micro_k > 0.0) {
    let tile = select(select(TILE.x, TILE.y, dominant == 1), TILE.z, dominant == 2);
    let relief = select(select(0.030, 0.016, dominant == 1), 0.060, dominant == 2);
    let hl = max(length(g.sun_dir.xz), 0.05);
    let sdir = g.sun_dir.xz / hl;
    let slope = g.sun_dir.y / hl;
    var base_h = 0.0;
    var occl = 0.0;
    for (var i = 0; i < 5; i++) {
      let d = f32(i) * f32(i) * 0.0031 + f32(i) * 0.004;
      let q = p + sdir * d;
      var hh = 0.0;
      if (dominant == 1) {
        hh = textureSampleGrad(mat_albedo, samp_aniso, q / tile, 1, dpx / tile, dpy / tile).a;
      } else {
        hh = hex_height(dominant, q / tile, dpx / tile, dpy / tile);
      }
      if (i == 0) { base_h = hh; continue; }
      occl = max(occl, ((hh - base_h) * relief - d * slope) / (d * 0.35));
    }
    micro = 1.0 - clamp(occl, 0.0, 1.0) * 0.85 * micro_k;
  }

  var o: GOut;
  o.albedo_ao = vec4<f32>(albedo, mix(1.0, ao, 0.9));
  o.normal = vec4<f32>(normal * 0.5 + 0.5, 0.0);
  o.misc = vec2<f32>(micro, 0.0);
  return o;
}

// ---------------------------------------------------------------- rocks (instanced)
struct RockVOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) local: vec3<f32>,
  @location(2) lnormal: vec3<f32>,
  @location(3) rot: vec4<f32>,
  @location(4) info: vec4<f32>,   // ao, tone, height above ground, dust
  @location(5) scale: f32,
};

fn qrot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

@vertex
fn rock_vs(@location(0) pos_ao: vec4<f32>, @location(1) normal: vec4<f32>,
           @location(2) pos_scale: vec4<f32>, @location(3) rot: vec4<f32>, @location(4) params: vec4<f32>) -> RockVOut {
  var o: RockVOut;
  let s = pos_scale.w * params.w;
  o.world = pos_scale.xyz + qrot(rot, pos_ao.xyz * s);
  o.clip = g.view_proj * vec4<f32>(o.world, 1.0);
  o.local = pos_ao.xyz * s + hash22(pos_scale.xz).xyx * 7.0;
  o.lnormal = normal.xyz;
  o.rot = rot;
  o.info = vec4<f32>(pos_ao.w, params.x, o.world.y - params.y, params.z);
  o.scale = s;
  return o;
}

@vertex
fn rock_shadow_vs(@location(0) pos_ao: vec4<f32>, @location(1) normal: vec4<f32>,
                  @location(2) pos_scale: vec4<f32>, @location(3) rot: vec4<f32>, @location(4) params: vec4<f32>) -> @builtin(position) vec4<f32> {
  let world = pos_scale.xyz + qrot(rot, pos_ao.xyz * pos_scale.w * params.w);
  return g.cascade_vp[cascade.index] * vec4<f32>(world, 1.0);
}

struct Tri { col: vec4<f32>, n: vec3<f32>, ao: f32 };

// Triplanar lookup with whiteout-blended normals, in the rock's own frame.
fn triplanar(layer: i32, p: vec3<f32>, n: vec3<f32>, scale: f32, dx: vec3<f32>, dy: vec3<f32>, strength: f32) -> Tri {
  var w = pow(abs(n), vec3<f32>(5.0));
  w /= (w.x + w.y + w.z);
  let q = p * scale;
  let ax = textureSampleGrad(mat_albedo, samp_aniso, q.zy, layer, dx.zy * scale, dy.zy * scale);
  let ay = textureSampleGrad(mat_albedo, samp_aniso, q.xz, layer, dx.xz * scale, dy.xz * scale);
  let az = textureSampleGrad(mat_albedo, samp_aniso, q.xy, layer, dx.xy * scale, dy.xy * scale);
  let nx = textureSampleGrad(mat_normal, samp_aniso, q.zy, layer, dx.zy * scale, dy.zy * scale);
  let ny = textureSampleGrad(mat_normal, samp_aniso, q.xz, layer, dx.xz * scale, dy.xz * scale);
  let nz = textureSampleGrad(mat_normal, samp_aniso, q.xy, layer, dx.xy * scale, dy.xy * scale);
  let tx = (nx.xy * 2.0 - 1.0) * strength;
  let ty = (ny.xy * 2.0 - 1.0) * strength;
  let tz = (nz.xy * 2.0 - 1.0) * strength;
  let bx = vec3<f32>(n.x, tx.y + n.y, tx.x + n.z);
  let by = vec3<f32>(ty.x + n.x, n.y, ty.y + n.z);
  let bz = vec3<f32>(tz.x + n.x, tz.y + n.y, n.z);
  var t: Tri;
  t.col = ax * w.x + ay * w.y + az * w.z;
  t.n = normalize(bx * w.x + by * w.y + bz * w.z);
  t.ao = nx.z * w.x + ny.z * w.y + nz.z * w.z;
  return t;
}

@fragment
fn rock_fs(in: RockVOut) -> GOut {
  let dx = dpdx(in.local);
  let dy = dpdy(in.local);
  let wdx = dpdx(in.world);
  let wdy = dpdy(in.world);
  // blend in the true facet normal for crisp fracture edges
  var face = normalize(cross(wdy, wdx));
  if (dot(face, g.cam_pos.xyz - in.world) < 0.0) { face = -face; }
  let qc = vec4<f32>(-in.rot.xyz, in.rot.w);
  let ln = normalize(mix(normalize(in.lnormal), qrot(qc, face), 0.3));

  let tile = clamp(0.28 / sqrt(max(in.scale, 0.01)), 0.45, 2.6);
  let a = triplanar(3, in.local, ln, tile, dx, dy, 1.1);
  let b = triplanar(3, in.local * 1.0 + 3.7, ln, tile * 5.3, dx, dy, 0.7);
  var albedo = a.col.rgb * mix(vec3<f32>(1.0), b.col.rgb / vec3<f32>(0.13, 0.095, 0.07), 0.45);
  var normal = normalize(qrot(in.rot, normalize(a.n + (b.n - ln) * 0.8)));
  var ao = in.info.x * mix(1.0, a.ao, 0.8) * mix(1.0, b.ao, 0.5);

  let tone = in.info.y;
  // lithology: dark basalt, ordinary brown, pale altered bedrock
  var gloss = 0.35;
  if (tone < 0.27) {
    // wind polished dark basalt
    albedo *= vec3<f32>(0.46, 0.47, 0.49) * (0.75 + tone * 1.4);
    gloss = 1.0;
  } else if (tone > 0.86) {
    // pale sulphate veined stone
    albedo = (albedo * 0.7 + vec3<f32>(0.09, 0.072, 0.055)) * vec3<f32>(1.75, 1.74, 1.7);
  } else {
    albedo *= 0.85 + (tone - 0.3) * 0.7;
  }

  // dust settles on upward faces and in cavities
  let wn = normalize(qrot(in.rot, ln));
  let dn = b.col.a - 0.5 + (a.col.a - 0.5) * 0.7;
  let dust = clamp(smoothstep(0.5, 0.98, wn.y + dn * 0.9) * (0.2 + in.info.w * 0.7) * (1.0 - gloss * 0.45), 0.0, 1.0);
  let dustcol = vec3<f32>(0.235, 0.148, 0.09) * (0.85 + b.col.a * 0.35);
  albedo = mix(albedo, dustcol, dust * 0.72);
  normal = normalize(mix(normal, normalize(qrot(in.rot, normalize(in.lnormal))), dust * 0.4));
  // soil banked against the base
  let skirt = 1.0 - smoothstep(0.0, 0.16 * in.scale + 0.012, in.info.z + dn * 0.1 * in.scale);
  albedo = mix(albedo, vec3<f32>(0.21, 0.13, 0.078), skirt * 0.75);
  ao *= mix(0.55, 1.0, smoothstep(-0.05 * in.scale, 0.55 * in.scale, in.info.z));

  var o: GOut;
  o.albedo_ao = vec4<f32>(albedo, ao);
  o.normal = vec4<f32>(normal * 0.5 + 0.5, 0.0);
  o.misc = vec2<f32>(1.0, 0.4 + gloss * 0.6);
  return o;
}
