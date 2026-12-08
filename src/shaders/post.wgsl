// Bloom pyramid, eye adaptation and the final camera-like transform.
@group(1) @binding(0) var src: texture_2d<f32>;
@group(1) @binding(1) var bloom_tex: texture_2d<f32>;
@group(1) @binding(2) var exposure_tex: texture_2d<f32>;

fn tap(uv: vec2<f32>) -> vec3<f32> { return textureSampleLevel(src, samp_clamp, uv, 0.0).rgb; }

@fragment
fn down_fs(in: FsOut) -> @location(0) vec4<f32> {
  let t = 1.0 / vec2<f32>(textureDimensions(src));
  var c = tap(in.uv) * 0.125;
  c += (tap(in.uv + t * vec2<f32>(-2.0, -2.0)) + tap(in.uv + t * vec2<f32>(2.0, -2.0)) + tap(in.uv + t * vec2<f32>(-2.0, 2.0)) + tap(in.uv + t * vec2<f32>(2.0, 2.0))) * 0.03125;
  c += (tap(in.uv + t * vec2<f32>(0.0, -2.0)) + tap(in.uv + t * vec2<f32>(-2.0, 0.0)) + tap(in.uv + t * vec2<f32>(2.0, 0.0)) + tap(in.uv + t * vec2<f32>(0.0, 2.0))) * 0.0625;
  c += (tap(in.uv + t * vec2<f32>(-1.0, -1.0)) + tap(in.uv + t * vec2<f32>(1.0, -1.0)) + tap(in.uv + t * vec2<f32>(-1.0, 1.0)) + tap(in.uv + t * vec2<f32>(1.0, 1.0))) * 0.125;
  return vec4<f32>(min(c, vec3<f32>(400.0)), 1.0);
}

@fragment
fn up_fs(in: FsOut) -> @location(0) vec4<f32> {
  let t = 1.0 / vec2<f32>(textureDimensions(src));
  var c = tap(in.uv) * 4.0;
  c += (tap(in.uv + vec2<f32>(t.x, 0.0)) + tap(in.uv - vec2<f32>(t.x, 0.0)) + tap(in.uv + vec2<f32>(0.0, t.y)) + tap(in.uv - vec2<f32>(0.0, t.y))) * 2.0;
  c += tap(in.uv + t) + tap(in.uv - t) + tap(in.uv + vec2<f32>(t.x, -t.y)) + tap(in.uv + vec2<f32>(-t.x, t.y));
  return vec4<f32>(c / 16.0 * 0.62, 1.0);
}

// 1x1 target: log average luminance, eased toward over time
@fragment
fn expose_fs(in: FsOut) -> @location(0) vec4<f32> {
  var sum = 0.0;
  var wsum = 0.0;
  for (var y = 0; y < 18; y++) {
    for (var x = 0; x < 28; x++) {
      let uv = (vec2<f32>(f32(x), f32(y)) + 0.5) / vec2<f32>(28.0, 18.0);
      let l = dot(tap(uv), vec3<f32>(0.2126, 0.7152, 0.0722));
      let w = 1.0 - 0.6 * length(uv - 0.5);
      sum += log(max(l, 1e-4)) * w;
      wsum += w;
    }
  }
  let avg = exp(sum / wsum);
  let prev = textureLoad(exposure_tex, vec2<i32>(0), 0).r;
  var v = avg;
  if (g.jitter.w > 0.5 && prev > 0.0) { v = prev + (avg - prev) * 0.03; }
  return vec4<f32>(v, 0.0, 0.0, 1.0);
}

// AgX (Troy Sobotka), polynomial fit by Benjamin Wrensch
fn agx_curve(x: vec3<f32>) -> vec3<f32> {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

fn agx(col: vec3<f32>) -> vec3<f32> {
  let m = mat3x3<f32>(vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
                      vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
                      vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
  let inv = mat3x3<f32>(vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
                        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
                        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
  let min_ev = -12.47393;
  let max_ev = 4.026069;
  var v = m * max(col, vec3<f32>(1e-10));
  v = clamp(log2(v), vec3<f32>(min_ev), vec3<f32>(max_ev));
  v = (v - min_ev) / (max_ev - min_ev);
  v = agx_curve(v);
  // "punchy" look: the contrast and saturation of a consumer camera
  let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
  v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.32));
  let l2 = pow(max(luma, 0.0), 1.32);
  v = l2 + (v - l2) * 1.12;
  v = inv * v;
  return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));   // display encoded
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
  return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@fragment
fn final_fs(in: FsOut) -> @location(0) vec4<f32> {
  let t = g.out_size.zw;
  let uv = in.uv;
  var c = tap(uv);
  // contrast adaptive sharpening restores detail softened by temporal filtering
  let a = tap(uv + vec2<f32>(t.x, 0.0));
  let b = tap(uv - vec2<f32>(t.x, 0.0));
  let d = tap(uv + vec2<f32>(0.0, t.y));
  let e = tap(uv - vec2<f32>(0.0, t.y));
  let mn = min(c, min(min(a, b), min(d, e)));
  let mx = max(c, max(max(a, b), max(d, e)));
  let amp = sqrt(clamp(mn / max(mx, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
  c = clamp(c + (c * 4.0 - a - b - d - e) * amp * 0.14, mn * 0.9, mx * 1.1);

  let bl = textureSampleLevel(bloom_tex, samp_clamp, uv, 0.0).rgb;
  c = mix(c, bl * 0.45, 0.035);

  let avg = max(textureLoad(exposure_tex, vec2<i32>(0), 0).r, 1e-3);
  // partial adaptation, as a camera operator would expose
  let ev = g.sun_dir.w * clamp(pow(1.35 / avg, 0.55), 0.55, 1.6);
  c *= ev;
  // natural lens falloff
  let q = (uv - 0.5) * vec2<f32>(g.out_size.x / g.out_size.y, 1.0);
  c *= 1.0 / pow(1.0 + dot(q, q) * 0.16, 2.0);

  var disp = agx(c);
  // sensor grain and dithering
  let n = hash21(uv * g.out_size.xy + vec2<f32>(g.jitter.z % 61.0 * 7.0, g.jitter.z % 53.0 * 11.0)) - 0.5;
  disp += n * 0.016 * (1.0 - disp * 0.6);
  return vec4<f32>(srgb_to_linear(clamp(disp, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0);
}
