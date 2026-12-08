// Ground truth ambient occlusion (Jimenez 2016) and screen space contact shadows.
@group(1) @binding(0) var gdepth: texture_depth_2d;
@group(1) @binding(1) var gnormal: texture_2d<f32>;

fn view_pos(pix: vec2<i32>) -> vec3<f32> {
  let d = textureLoad(gdepth, pix, 0);
  let uv = (vec2<f32>(pix) + 0.5) * g.render_size.zw;
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  // infinite reversed Z: view distance = near / depth
  let z = g.proj[3][2] / max(d, 1e-7);
  return vec3<f32>((ndc.x + g.proj[2][0]) / g.proj[0][0] * z, (ndc.y + g.proj[2][1]) / g.proj[1][1] * z, -z);
}

fn project(v: vec3<f32>) -> vec2<f32> {
  let c = g.proj * vec4<f32>(v, 1.0);
  let ndc = c.xy / c.w;
  return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

@fragment
fn ao_fs(in: FsOut) -> @location(0) vec2<f32> {
  let pix = vec2<i32>(in.pos.xy);
  if (textureLoad(gdepth, pix, 0) <= 0.0) { return vec2<f32>(1.0, 1.0); }
  let size = vec2<i32>(g.render_size.xy);
  let P = view_pos(pix);
  let V = normalize(-P);
  let wn = textureLoad(gnormal, pix, 0).xyz * 2.0 - 1.0;
  let N = normalize((g.view * vec4<f32>(wn, 0.0)).xyz);
  let dist = length(P);
  let frame = g.jitter.z % 8.0;
  let noise = ign(in.pos.xy + frame * vec2<f32>(5.588238, 5.588238));
  let noise2 = ign(in.pos.yx + frame * vec2<f32>(3.17, 7.31) + 11.0);

  // ---- ambient occlusion
  let radius = clamp(dist * 0.09, 0.35, 5.0);
  let pix_per_m = g.render_size.y * 0.5 * g.proj[1][1] / max(-P.z, 0.05);
  let rpix = min(radius * pix_per_m, g.render_size.y * 0.18);
  var visibility = 1.0;
  if (rpix > 1.5) {
    let slices = 2;
    let steps = 6;
    var sum = 0.0;
    for (var s = 0; s < slices; s++) {
      let phi = (f32(s) + noise) / f32(slices) * PI;
      let omega = vec2<f32>(cos(phi), sin(phi));
      let dir3 = vec3<f32>(omega.x, omega.y, 0.0);
      let ortho = dir3 - V * dot(dir3, V);
      let axis = normalize(cross(dir3, V));
      let proj_n = N - axis * dot(N, axis);
      let len_n = length(proj_n);
      let cos_n = clamp(dot(proj_n, V) / max(len_n, 1e-4), -1.0, 1.0);
      let ang = sign(dot(ortho, proj_n)) * acos(cos_n);
      var h = vec2<f32>(cos(ang + PI * 0.5), cos(ang - PI * 0.5));
      for (var side = 0; side < 2; side++) {
        let sgn = select(1.0, -1.0, side == 1);
        for (var i = 0; i < steps; i++) {
          var t = (f32(i) + noise2) / f32(steps);
          t = t * t;
          let off = vec2<f32>(omega.x, -omega.y) * sgn * (t * rpix + 1.2);
          let q = vec2<i32>(in.pos.xy + off);
          if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) { continue; }
          let S = view_pos(q) - P;
          let l = length(S);
          let c = dot(S / max(l, 1e-4), V);
          let fall = clamp(1.0 - (l * l) / (radius * radius), 0.0, 1.0);
          if (side == 0) { h.x = max(h.x, mix(h.x, c, fall)); }
          else { h.y = max(h.y, mix(h.y, c, fall)); }
        }
      }
      let h1 = ang + clamp(acos(clamp(h.x, -1.0, 1.0)) - ang, -PI * 0.5, PI * 0.5);
      let h2 = ang + clamp(-acos(clamp(h.y, -1.0, 1.0)) - ang, -PI * 0.5, PI * 0.5);
      let a1 = 0.25 * (-cos(2.0 * h1 - ang) + cos(ang) + 2.0 * h1 * sin(ang));
      let a2 = 0.25 * (-cos(2.0 * h2 - ang) + cos(ang) + 2.0 * h2 * sin(ang));
      sum += len_n * (a1 + a2);
    }
    visibility = clamp(sum / f32(slices), 0.0, 1.0);
  }

  // ---- contact shadows: short march toward the sun
  var contact = 1.0;
  let L = normalize((g.view * vec4<f32>(g.sun_dir.xyz, 0.0)).xyz);
  if (dot(N, L) > 0.0 && dist < 90.0) {
    let len = clamp(dist * 0.045, 0.05, 1.4);
    let steps = 14;
    let origin = P + N * (0.002 + dist * 0.0012);
    for (var i = 0; i < steps; i++) {
      var t = (f32(i) + noise) / f32(steps);
      t = t * (0.35 + 0.65 * t);
      let q = origin + L * (t * len);
      if (q.z > -0.05) { break; }
      let uv = project(q);
      if (uv.x < 0.0 || uv.y < 0.0 || uv.x >= 1.0 || uv.y >= 1.0) { break; }
      let sp = view_pos(vec2<i32>(uv * g.render_size.xy));
      let delta = sp.z - q.z;      // positive: surface is in front of the ray
      if (delta > 0.001 + dist * 0.0008 && delta < 0.04 + len * 0.25) {
        contact = smoothstep(0.75, 1.0, t);
        break;
      }
    }
  }
  return vec2<f32>(visibility, contact);
}

// depth aware 4x4 blur for the noisy terms
@group(1) @binding(2) var gao: texture_2d<f32>;

@fragment
fn blur_fs(in: FsOut) -> @location(0) vec2<f32> {
  let pix = vec2<i32>(in.pos.xy);
  let d0 = textureLoad(gdepth, pix, 0);
  let size = vec2<i32>(g.render_size.xy) - 1;
  var sum = vec2<f32>(0.0);
  var wsum = vec2<f32>(0.0);
  for (var y = -2; y < 2; y++) {
    for (var x = -2; x < 2; x++) {
      let q = clamp(pix + vec2<i32>(x, y), vec2<i32>(0), size);
      let d = textureLoad(gdepth, q, 0);
      let w = max(0.001, 1.0 - abs(d - d0) / max(d0, 1e-7) * 25.0);
      // contact shadows stay sharper than occlusion
      let wc = w * select(0.15, 1.0, abs(x) + abs(y) <= 1);
      let v = textureLoad(gao, q, 0).rg;
      sum += v * vec2<f32>(w, wc);
      wsum += vec2<f32>(w, wc);
    }
  }
  return sum / wsum;
}
