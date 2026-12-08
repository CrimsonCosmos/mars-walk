// Temporal anti aliasing with upsampling: history lives at output resolution.
@group(1) @binding(0) var cur: texture_2d<f32>;
@group(1) @binding(1) var gdepth: texture_depth_2d;
@group(1) @binding(2) var hist: texture_2d<f32>;

fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }
fn compress(c: vec3<f32>) -> vec3<f32> { return c / (1.0 + lum(c)); }
fn expand(c: vec3<f32>) -> vec3<f32> { return c / max(1.0 - lum(c), 1e-3); }
fn rgb_ycocg(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(dot(c, vec3<f32>(0.25, 0.5, 0.25)), dot(c, vec3<f32>(0.5, 0.0, -0.5)), dot(c, vec3<f32>(-0.25, 0.5, -0.25)));
}
fn ycocg_rgb(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }

// Catmull-Rom filtered history from five bilinear taps
fn history(uv: vec2<f32>) -> vec3<f32> {
  let size = g.out_size.xy;
  let pos = uv * size;
  let t1 = floor(pos - 0.5) + 0.5;
  let f = pos - t1;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let p0 = (t1 - 1.0) / size;
  let p3 = (t1 + 2.0) / size;
  let p12 = (t1 + w2 / w12) / size;
  var c = textureSampleLevel(hist, samp_clamp, vec2<f32>(p12.x, p0.y), 0.0).rgb * (w12.x * w0.y);
  c += textureSampleLevel(hist, samp_clamp, vec2<f32>(p0.x, p12.y), 0.0).rgb * (w0.x * w12.y);
  c += textureSampleLevel(hist, samp_clamp, p12, 0.0).rgb * (w12.x * w12.y);
  c += textureSampleLevel(hist, samp_clamp, vec2<f32>(p3.x, p12.y), 0.0).rgb * (w3.x * w12.y);
  c += textureSampleLevel(hist, samp_clamp, vec2<f32>(p12.x, p3.y), 0.0).rgb * (w12.x * w3.y);
  let w = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return max(c / w, vec3<f32>(0.0));
}

@fragment
fn taa_fs(in: FsOut) -> @location(0) vec4<f32> {
  let rsize = vec2<i32>(g.render_size.xy);
  let jit = g.jitter.xy;
  let pin = in.uv * g.render_size.xy;
  let center = vec2<i32>(floor(pin + jit));
  var sum = vec3<f32>(0.0);
  var wsum = 0.0;
  var wmax = 0.0;
  var m1 = vec3<f32>(0.0);
  var m2 = vec3<f32>(0.0);
  var closest = 0.0;
  var closest_px = center;
  let upscale = g.out_size.x / g.render_size.x;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let q = clamp(center + vec2<i32>(x, y), vec2<i32>(0), rsize - 1);
      let c = compress(textureLoad(cur, q, 0).rgb);
      let d = vec2<f32>(center + vec2<i32>(x, y)) + 0.5 - jit - pin;
      let w = exp(-dot(d, d) * 1.9 * upscale);
      sum += c * w;
      wsum += w;
      wmax = max(wmax, w);
      let yc = rgb_ycocg(c);
      m1 += yc;
      m2 += yc * yc;
      let dp = textureLoad(gdepth, q, 0);
      if (dp > closest) { closest = dp; closest_px = q; }
    }
  }
  let now = sum / max(wsum, 1e-5);

  // reproject using the nearest surface in the neighbourhood (the world is static)
  let uv_c = (vec2<f32>(closest_px) + 0.5 - jit) * g.render_size.zw;
  let ndc_j = (vec2<f32>(closest_px) + 0.5) * g.render_size.zw;
  let h = g.inv_view_proj * vec4<f32>(ndc_j.x * 2.0 - 1.0, 1.0 - ndc_j.y * 2.0, max(closest, 1e-6), 1.0);
  let world = h.xyz / h.w;
  let pc = g.prev_view_proj * vec4<f32>(world, 1.0);
  let prev_uv = vec2<f32>(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
  let huv = in.uv + (prev_uv - uv_c);

  if (g.jitter.w < 0.5 || huv.x <= 0.0 || huv.y <= 0.0 || huv.x >= 1.0 || huv.y >= 1.0) {
    return vec4<f32>(expand(now), 1.0);
  }
  var old = rgb_ycocg(compress(history(huv)));
  let mean = m1 / 9.0;
  let dev = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
  let speed = length((huv - in.uv) * g.out_size.xy);
  let gamma = mix(1.6, 0.9, clamp(speed / 6.0, 0.0, 1.0));
  // clip toward the neighbourhood mean
  let off = old - mean;
  let unit_off = abs(off) / max(dev * gamma, vec3<f32>(1e-5));
  let m = max(unit_off.x, max(unit_off.y, unit_off.z));
  if (m > 1.0) { old = mean + off / m; }
  var alpha = mix(0.075, 0.16, clamp(speed / 10.0, 0.0, 1.0));
  alpha *= clamp(wmax * 1.15, 0.12, 1.0);
  let result = mix(ycocg_rgb(old), now, alpha);
  return vec4<f32>(expand(max(result, vec3<f32>(0.0))), 1.0);
}
