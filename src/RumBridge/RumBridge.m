// SPDX-License-Identifier: GPL-3.0
// Modified 2026-12-18 for Rum from Bridgeplay / NotProton contributors, overlay-shim/framegen.m
// https://github.com/raymondchins/Bridgeplay/blob/7839e2c13b4280bc0aee0cb52864fdf7ae82862f/overlay-shim/framegen.m
// Standalone compute kernels and optical flow only. Rum provides the input,
// timing, destination textures and command buffers. No interposition.
#import "include/RumBridge.h"
#import <MetalFX/MetalFX.h>
#include <math.h>
#define fg_log(...) fprintf(stderr,__VA_ARGS__)

enum fg_quality {
	fg_quality_performance = 0,
	fg_quality_balanced,
	fg_quality_quality,
};
static const char *const fg_shader_source =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"constant sampler fg_lin(coord::normalized, address::clamp_to_edge, filter::linear);\n"
"constant sampler fg_px(coord::pixel, address::clamp_to_edge, filter::nearest);\n"
"struct fg_const_params { float value; };\n"
"kernel void np_fg_const(texture2d<float, access::write> dst [[texture(0)]],\n"
"                        constant fg_const_params &p [[buffer(0)]],\n"
"                        uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;\n"
"    dst.write(float4(p.value), gid);\n"
"}\n"
// Luma at 1/scale of the resolution, each output pixel a scale x scale box of the input
"struct fg_luma_params { uint scale; };\n"
"kernel void np_fg_luma(texture2d<float, access::sample> src [[texture(0)]],\n"
"                       texture2d<float, access::write> dst [[texture(1)]],\n"
"                       constant fg_luma_params &p [[buffer(0)]],\n"
"                       uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;\n"
"    float2 inv = 1.0 / float2(src.get_width(), src.get_height());\n"
"    float2 base = (float2(gid) * float(p.scale) + 1.0) * inv;\n"
"    int n = max(int(p.scale / 2), 1);\n"
"    float l = 0.0;\n"
"    for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) {\n"
"        float3 c = src.sample(fg_lin, base + float2(x, y) * 2.0 * inv).rgb;\n"
"        l += dot(c, float3(0.299, 0.587, 0.114));\n"
"    }\n"
"    dst.write(float4(l / float(n * n)), gid);\n"
"}\n"
// One pyramid level of block matching: a -> b. Flow is in this level's pixels.
// The radius is a template parameter so the cost window stays in registers. A
// tiny penalty on the displacement breaks ties towards the coarser estimate, so
// flat areas carry their neighbourhood's motion instead of the first candidate.
"template <int R, int HALF>\n"
"static inline float2 fg_flow_search(texture2d<float, access::sample> a,\n"
"                                    texture2d<float, access::sample> b,\n"
"                                    float2 pos, float2 base) {\n"
"    float cost[2 * R + 1][2 * R + 1];\n"
"    float best = 1e30; int bi = R, bj = R;\n"
"    for (int dy = -R; dy <= R; dy++) for (int dx = -R; dx <= R; dx++) {\n"
"        float2 v = base + float2(dx, dy);\n"
"        float s = 1e-4 * float(dx * dx + dy * dy);\n"
"        for (int j = -HALF; j <= HALF; j++) for (int i = -HALF; i <= HALF; i++) {\n"
"            float2 q = pos + float2(i, j);\n"
"            s += abs(a.sample(fg_px, q).r - b.sample(fg_px, q + v).r);\n"
"        }\n"
"        cost[dy + R][dx + R] = s;\n"
"        if (s < best) { best = s; bi = dx + R; bj = dy + R; }\n"
"    }\n"
"    float2 sub = 0.0;\n"
"    if (bi > 0 && bi < 2 * R) {\n"
"        float l = cost[bj][bi - 1], rr = cost[bj][bi + 1];\n"
"        float d = l + rr - 2.0 * best;\n"
"        if (d > 1e-5) sub.x = clamp(0.5 * (l - rr) / d, -0.5, 0.5);\n"
"    }\n"
"    if (bj > 0 && bj < 2 * R) {\n"
"        float u = cost[bj - 1][bi], dn = cost[bj + 1][bi];\n"
"        float d = u + dn - 2.0 * best;\n"
"        if (d > 1e-5) sub.y = clamp(0.5 * (u - dn) / d, -0.5, 0.5);\n"
"    }\n"
"    return base + float2(bi - R, bj - R) + sub;\n"
"}\n"
"kernel void np_fg_flow3(texture2d<float, access::sample> a [[texture(0)]],\n"
"                        texture2d<float, access::sample> b [[texture(1)]],\n"
"                        texture2d<float, access::write> out [[texture(3)]],\n"
"                        uint2 gid [[thread_position_in_grid]]) {\n"
"    uint w = out.get_width(), h = out.get_height();\n"
"    if (gid.x >= w || gid.y >= h) return;\n"
"    float2 pos = float2(gid) + 0.5;\n"
"    out.write(float4(fg_flow_search<3, 2>(a, b, pos, float2(0.0)), 0.0, 0.0), gid);\n"
"}\n"
"kernel void np_fg_flow1(texture2d<float, access::sample> a [[texture(0)]],\n"
"                        texture2d<float, access::sample> b [[texture(1)]],\n"
"                        texture2d<float, access::sample> prev [[texture(2)]],\n"
"                        texture2d<float, access::write> out [[texture(3)]],\n"
"                        uint2 gid [[thread_position_in_grid]]) {\n"
"    uint w = out.get_width(), h = out.get_height();\n"
"    if (gid.x >= w || gid.y >= h) return;\n"
"    float2 pos = float2(gid) + 0.5;\n"
"    float2 base = round(2.0 * prev.sample(fg_lin, pos / float2(w, h)).xy);\n"
"    out.write(float4(fg_flow_search<1, 2>(a, b, pos, base), 0.0, 0.0), gid);\n"
"}\n"
// The finest level with a 3x3 window: it carries most of the cost
"kernel void np_fg_flow1f(texture2d<float, access::sample> a [[texture(0)]],\n"
"                         texture2d<float, access::sample> b [[texture(1)]],\n"
"                         texture2d<float, access::sample> prev [[texture(2)]],\n"
"                         texture2d<float, access::write> out [[texture(3)]],\n"
"                         uint2 gid [[thread_position_in_grid]]) {\n"
"    uint w = out.get_width(), h = out.get_height();\n"
"    if (gid.x >= w || gid.y >= h) return;\n"
"    float2 pos = float2(gid) + 0.5;\n"
"    float2 base = round(2.0 * prev.sample(fg_lin, pos / float2(w, h)).xy);\n"
"    out.write(float4(fg_flow_search<1, 1>(a, b, pos, base), 0.0, 0.0), gid);\n"
"}\n"
// Per pair, over the finest flow level: how much of the textured area has a flow
// that disagrees with its reverse or sits at the edge of the search range, and the
// mean motion. counts[0] textured pixels, [1] bad ones, [2] sum of |flow| in 1/4 px.
"struct fg_stats_params { float range; float grad; };\n"
"kernel void np_fg_stats(texture2d<float, access::sample> la [[texture(0)]],\n"
"                        texture2d<float, access::sample> fab [[texture(1)]],\n"
"                        texture2d<float, access::sample> fba [[texture(2)]],\n"
"                        constant fg_stats_params &p [[buffer(0)]],\n"
"                        device atomic_uint *counts [[buffer(1)]],\n"
"                        uint2 gid [[thread_position_in_grid]],\n"
"                        uint tid [[thread_index_in_threadgroup]],\n"
"                        uint lane [[thread_index_in_simdgroup]]) {\n"
"    threadgroup atomic_uint local[3];\n"
"    if (tid == 0) for (int i = 0; i < 3; i++) atomic_store_explicit(&local[i], 0u, memory_order_relaxed);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint w = fab.get_width(), h = fab.get_height();\n"
"    uint tex = 0, bad = 0, mag = 0;\n"
"    if (gid.x < w && gid.y < h) {\n"
"        float2 pos = float2(gid) + 0.5;\n"
"        float gx = la.sample(fg_px, pos + float2(1.0, 0.0)).r - la.sample(fg_px, pos - float2(1.0, 0.0)).r;\n"
"        float gy = la.sample(fg_px, pos + float2(0.0, 1.0)).r - la.sample(fg_px, pos - float2(0.0, 1.0)).r;\n"
"        if (max(abs(gx), abs(gy)) > p.grad) {\n"
"            tex = 1;\n"
"            float2 f = fab.sample(fg_px, pos).xy;\n"
"            float2 g = fba.sample(fg_lin, (pos + f) / float2(w, h)).xy;\n"
"            if (length(f + g) > 2.0 || max(abs(f.x), abs(f.y)) > p.range) bad = 1;\n"
"            mag = uint(min(length(f), 255.0) * 4.0);\n"
"        }\n"
"    }\n"
"    tex = simd_sum(tex); bad = simd_sum(bad); mag = simd_sum(mag);\n"
"    if (lane == 0) {\n"
"        atomic_fetch_add_explicit(&local[0], tex, memory_order_relaxed);\n"
"        atomic_fetch_add_explicit(&local[1], bad, memory_order_relaxed);\n"
"        atomic_fetch_add_explicit(&local[2], mag, memory_order_relaxed);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0) for (int i = 0; i < 3; i++)\n"
"        atomic_fetch_add_explicit(&counts[i], atomic_load_explicit(&local[i], memory_order_relaxed), memory_order_relaxed);\n"
"}\n"
// The fallback verdict from those counts; fg_verdict on the CPU side must agree.
"static inline bool fg_fallback(device const uint *counts, uint total, float range) {\n"
"    uint tex = counts[0];\n"
"    if (tex * 100u < total) return false;\n"
"    if (counts[1] * 4u > tex) return true;\n"
"    return float(counts[2]) > 0.6 * range * 4.0 * float(tex);\n"
"}\n"
"struct fg_synth_params { float t; float scale; float range; uint ui; uint fallback; uint total; };\n"
// Flow-resolution flow to full-resolution motion vectors in pixels, the layout
// MetalFX wants: each pixel of the new frame points to where it was.
"kernel void np_fg_motion(texture2d<float, access::sample> flow [[texture(0)]],\n"
"                         texture2d<float, access::write> out [[texture(1)]],\n"
"                         constant fg_synth_params &p [[buffer(0)]],\n"
"                         uint2 gid [[thread_position_in_grid]]) {\n"
"    uint w = out.get_width(), h = out.get_height();\n"
"    if (gid.x >= w || gid.y >= h) return;\n"
"    float2 uv = (float2(gid) + 0.5) / float2(w, h);\n"
"    out.write(float4(flow.sample(fg_lin, uv).xy * p.scale, 0.0, 0.0), gid);\n"
"}\n"
// Pixels the two real frames agree on exactly: HUD, menus, text, letterbox
"static inline bool fg_static(float4 a0, float4 b0) {\n"
"    float3 d = abs(a0.rgb - b0.rgb);\n"
"    float peak = max(max(a0.r, a0.g), max(a0.b, 1.0));\n"
"    return max(max(d.r, d.g), d.b) < 0.006 * peak;\n"
"}\n"
// The frame at t between a and b, from the forward and backward flows. Where
// neither flow explains a pixel, or the flows contradict each other, lean on the
// nearer real frame.
"kernel void np_fg_synth(texture2d<float, access::sample> a [[texture(0)]],\n"
"                        texture2d<float, access::sample> b [[texture(1)]],\n"
"                        texture2d<float, access::sample> fab [[texture(2)]],\n"
"                        texture2d<float, access::sample> fba [[texture(3)]],\n"
"                        texture2d<float, access::write> out [[texture(4)]],\n"
"                        constant fg_synth_params &p [[buffer(0)]],\n"
"                        device const uint *counts [[buffer(1)]],\n"
"                        uint2 gid [[thread_position_in_grid]]) {\n"
"    uint w = out.get_width(), h = out.get_height();\n"
"    if (gid.x >= w || gid.y >= h) return;\n"
"    float4 a0 = a.read(gid), b0 = b.read(gid);\n"
"    float t = p.t;\n"
"    if (p.fallback != 0 && fg_fallback(counts, p.total, p.range)) {\n"
"        out.write(t < 0.5 ? a0 : b0, gid);\n"
"        return;\n"
"    }\n"
"    if (p.ui != 0 && fg_static(a0, b0)) {\n"
"        out.write(b0, gid);\n"
"        return;\n"
"    }\n"
"    float2 size = float2(w, h);\n"
"    float2 uv = (float2(gid) + 0.5) / size;\n"
"    float2 fpx = fab.sample(fg_lin, uv).xy * p.scale;\n"
"    float2 gpx = fba.sample(fg_lin, uv).xy * p.scale;\n"
"    float2 f = fpx / size, g = gpx / size;\n"
"    float4 a1 = a.sample(fg_lin, uv - t * f), b1 = b.sample(fg_lin, uv + (1.0 - t) * f);\n"
"    float4 b2 = b.sample(fg_lin, uv - (1.0 - t) * g), a2 = a.sample(fg_lin, uv + t * g);\n"
"    float e1 = dot(abs(a1.rgb - b1.rgb), float3(1.0 / 3.0));\n"
"    float e2 = dot(abs(a2.rgb - b2.rgb), float3(1.0 / 3.0));\n"
"    float4 c, nearer; float e, inconsistent;\n"
"    if (e1 <= e2) {\n"
"        c = mix(a1, b1, t); nearer = t < 0.5 ? a1 : b1; e = e1;\n"
"        inconsistent = length(fpx + fba.sample(fg_lin, uv + f).xy * p.scale);\n"
"    } else {\n"
"        c = mix(a2, b2, t); nearer = t < 0.5 ? a2 : b2; e = e2;\n"
"        inconsistent = length(gpx + fab.sample(fg_lin, uv + g).xy * p.scale);\n"
"    }\n"
"    float k = smoothstep(0.08, 0.25, e);\n"
"    if (p.ui != 0) k = max(k, smoothstep(2.0 * p.scale, 6.0 * p.scale, inconsistent));\n"
"    out.write(mix(c, nearer, k), gid);\n"
"}\n"
// UI protection and the fallback over MetalFX's output
"kernel void np_fg_post(texture2d<float, access::sample> a [[texture(0)]],\n"
"                       texture2d<float, access::sample> b [[texture(1)]],\n"
"                       texture2d<float, access::sample> fx [[texture(2)]],\n"
"                       texture2d<float, access::write> out [[texture(3)]],\n"
"                       constant fg_synth_params &p [[buffer(0)]],\n"
"                       device const uint *counts [[buffer(1)]],\n"
"                       uint2 gid [[thread_position_in_grid]]) {\n"
"    uint w = out.get_width(), h = out.get_height();\n"
"    if (gid.x >= w || gid.y >= h) return;\n"
"    float4 a0 = a.read(gid), b0 = b.read(gid);\n"
"    if (p.fallback != 0 && fg_fallback(counts, p.total, p.range)) out.write(p.t < 0.5 ? a0 : b0, gid);\n"
"    else if (p.ui != 0 && fg_static(a0, b0)) out.write(b0, gid);\n"
"    else out.write(fx.read(gid), gid);\n"
"}\n";

#define fg_levels_max 6
#define fg_stats_ring 4

struct fg_synth_params {
	float t, scale, range;
	unsigned ui, fallback, total;
};

struct fg_engine {
	id<MTLDevice> device;
	NSUInteger width, height, format;
	int kind;
	int quality, ui, fallback;
	// own
	unsigned scale; // luma at 1/scale
	int levels; // pyramid levels
	int fine_half2; // 5x5 window at the finest level instead of 3x3
	float range; // reach of the search at the finest level, flow pixels
	id<MTLComputePipelineState> ps_const, ps_luma, ps_flow1, ps_flow1f, ps_flow3, ps_stats, ps_motion,
	        ps_synth, ps_post;
	id<MTLTexture> luma[2];
	id<MTLTexture> luma_view[2][fg_levels_max];
	id<MTLTexture> flow_ab[fg_levels_max], flow_ba[fg_levels_max];
	id<MTLBuffer> stats[fg_stats_ring];
	int stats_next;
	id<MTLBuffer> stats_cur; // unretained; the pair's counts, from fg_engine_prepare on
	id<MTLTexture> out;
	// metalfx
	id interpolator;
	id<MTLTexture> depth, motion, fx_out;
	int reset_pending;
	int warm; // MetalFX encodes since the last reset; the first two echo the new frame
	int luma_valid[2];
};

// MetalFX output is a real interpolation only from this many encodes after a reset
#define fg_metalfx_warmup 2

static NSString *fg_nsstring(const char *text) { return [NSString stringWithUTF8String:text]; }

static id<MTLTexture> fg_make_texture(id<MTLDevice> device, NSUInteger format, NSUInteger width,
                                      NSUInteger height, MTLTextureUsage usage, int mipmapped)
{
	MTLTextureDescriptor *descriptor =
	        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)format
	                                                           width:width
	                                                          height:height
	                                                       mipmapped:mipmapped ? YES : NO];
	descriptor.usage = usage;
	descriptor.storageMode = MTLStorageModePrivate;
	return [device newTextureWithDescriptor:descriptor];
}

static void fg_release(id *slot)
{
	if (*slot != nil) {
		[*slot release];
		*slot = nil;
	}
}

static void fg_engine_destroy(struct fg_engine *engine)
{
	fg_release((id *)&engine->ps_const);
	fg_release((id *)&engine->ps_luma);
	fg_release((id *)&engine->ps_flow1);
	fg_release((id *)&engine->ps_flow1f);
	fg_release((id *)&engine->ps_flow3);
	fg_release((id *)&engine->ps_stats);
	fg_release((id *)&engine->ps_motion);
	fg_release((id *)&engine->ps_synth);
	fg_release((id *)&engine->ps_post);
	for (int i = 0; i < 2; i++) {
		fg_release((id *)&engine->luma[i]);
		for (int l = 0; l < fg_levels_max; l++)
			fg_release((id *)&engine->luma_view[i][l]);
	}
	for (int l = 0; l < fg_levels_max; l++) {
		fg_release((id *)&engine->flow_ab[l]);
		fg_release((id *)&engine->flow_ba[l]);
	}
	for (int i = 0; i < fg_stats_ring; i++)
		fg_release((id *)&engine->stats[i]);
	fg_release((id *)&engine->out);
	fg_release(&engine->interpolator);
	fg_release((id *)&engine->depth);
	fg_release((id *)&engine->motion);
	fg_release((id *)&engine->fx_out);
	fg_release((id *)&engine->device);
	memset(engine, 0, sizeof(*engine));
}

static id<MTLComputePipelineState> fg_pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                               const char *name)
{
	id<MTLFunction> function = [library newFunctionWithName:fg_nsstring(name)];
	if (function == nil)
		return nil;

	NSError *error = nil;
	id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function
	                                                                          error:&error];
	[function release];
	if (state == nil)
		fg_log("Rum FG: pipeline %s failed: %s\n", name,
		        error != nil ? [[error localizedDescription] UTF8String] : "no reason given");
	return state;
}

// Quality presets: where motion is estimated and how hard the finest level looks
static void fg_engine_apply_quality(struct fg_engine *engine)
{
	switch (engine->quality) {
	case fg_quality_performance:
		engine->scale = 8;
		engine->levels = 5;
		engine->fine_half2 = 0;
		break;
	case fg_quality_quality:
		engine->scale = 2;
		engine->levels = 6;
		engine->fine_half2 = 0; // 5x5 here doubles the cost again (measured 4 ms vs 2 ms)
		break;
	default:
		engine->scale = 4;
		engine->levels = 5;
		engine->fine_half2 = 0;
		break;
	}
	// Coarsest level searches +-3, each finer one +-1 around the doubled estimate
	engine->range = (float)(4 * (1 << (engine->levels - 1)) - 1);
}

static int fg_engine_build_own(struct fg_engine *engine)
{
	id<MTLDevice> device = engine->device;
	NSError *error = nil;
	MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
	id<MTLLibrary> library =
	        [device newLibraryWithSource:fg_nsstring(fg_shader_source)
	                             options:options
	                               error:&error];
	[options release];
	if (library == nil) {
		fg_log("Rum FG: shader compile failed: %s\n",
		        error != nil ? [[error localizedDescription] UTF8String] : "no reason given");
		return 0;
	}

	engine->ps_const = fg_pipeline(device, library, "np_fg_const");
	engine->ps_luma = fg_pipeline(device, library, "np_fg_luma");
	engine->ps_flow1 = fg_pipeline(device, library, "np_fg_flow1");
	engine->ps_flow1f = fg_pipeline(device, library, "np_fg_flow1f");
	engine->ps_flow3 = fg_pipeline(device, library, "np_fg_flow3");
	engine->ps_stats = fg_pipeline(device, library, "np_fg_stats");
	engine->ps_motion = fg_pipeline(device, library, "np_fg_motion");
	engine->ps_synth = fg_pipeline(device, library, "np_fg_synth");
	engine->ps_post = fg_pipeline(device, library, "np_fg_post");
	[library release];
	if (engine->ps_const == nil || engine->ps_luma == nil || engine->ps_flow1 == nil ||
	    engine->ps_flow1f == nil || engine->ps_flow3 == nil || engine->ps_stats == nil ||
	    engine->ps_motion == nil || engine->ps_synth == nil || engine->ps_post == nil)
		return 0;

	fg_engine_apply_quality(engine);
	NSUInteger s = engine->scale;
	NSUInteger lw = (engine->width + s - 1) / s, lh = (engine->height + s - 1) / s;
	int levels = engine->levels;
	while (levels > 1 && ((lw >> (levels - 1)) < 4 || (lh >> (levels - 1)) < 4))
		levels--; // tiny frames: keep the coarsest level at least 4x4
	engine->levels = levels;
	engine->range = (float)(4 * (1 << (levels - 1)) - 1);
	for (int i = 0; i < 2; i++) {
		MTLTextureDescriptor *descriptor =
		        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
		                                                           width:lw
		                                                          height:lh
		                                                       mipmapped:YES];
		descriptor.mipmapLevelCount = levels;
		descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
		descriptor.storageMode = MTLStorageModePrivate;
		engine->luma[i] = [device newTextureWithDescriptor:descriptor];
		if (engine->luma[i] == nil)
			return 0;
		for (int l = 0; l < levels; l++) {
			engine->luma_view[i][l] =
			        [engine->luma[i] newTextureViewWithPixelFormat:MTLPixelFormatR16Float
			                                           textureType:MTLTextureType2D
			                                                levels:NSMakeRange(l, 1)
			                                                slices:NSMakeRange(0, 1)];
			if (engine->luma_view[i][l] == nil)
				return 0;
		}
	}
	for (int l = 0; l < levels; l++) {
		NSUInteger w = lw >> l, h = lh >> l;
		if (w == 0)
			w = 1;
		if (h == 0)
			h = 1;
		engine->flow_ab[l] = fg_make_texture(device, MTLPixelFormatRG16Float, w, h,
		                                     MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 0);
		engine->flow_ba[l] = fg_make_texture(device, MTLPixelFormatRG16Float, w, h,
		                                     MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 0);
		if (engine->flow_ab[l] == nil || engine->flow_ba[l] == nil)
			return 0;
	}
	for (int i = 0; i < fg_stats_ring; i++) {
		engine->stats[i] = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
		if (engine->stats[i] == nil)
			return 0;
		memset(engine->stats[i].contents, 0, 16);
	}
	engine->out = fg_make_texture(device, engine->format, engine->width, engine->height,
	                              MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, 0);
	return engine->out != nil;
}

static void fg_dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state,
                        NSUInteger width, NSUInteger height)
{
	NSUInteger tw = state.threadExecutionWidth;
	NSUInteger th = state.maxTotalThreadsPerThreadgroup / tw;
	if (th > 16)
		th = 16;
	[encoder setComputePipelineState:state];
	[encoder dispatchThreads:MTLSizeMake(width, height, 1)
	        threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}

static void fg_fill_constant(struct fg_engine *engine, id<MTLCommandBuffer> buffer,
                             id<MTLTexture> texture, float value)
{
	id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
	struct { float value; } params = { value };
	[encoder setTexture:texture atIndex:0];
	[encoder setBytes:&params length:sizeof(params) atIndex:0];
	fg_dispatch(encoder, engine->ps_const, texture.width, texture.height);
	[encoder endEncoding];
}

static int fg_engine_build_metalfx(struct fg_engine *engine)
{
    if (![MTLFXFrameInterpolatorDescriptor supportsDevice:engine->device]) return 0;
    MTLFXFrameInterpolatorDescriptor *descriptor = [MTLFXFrameInterpolatorDescriptor new];
	if (descriptor == nil)
		return 0;
	[descriptor setColorTextureFormat:engine->format];
	[descriptor setOutputTextureFormat:engine->format];
	[descriptor setDepthTextureFormat:MTLPixelFormatR32Float];
	[descriptor setMotionTextureFormat:MTLPixelFormatRG16Float];
	[descriptor setUITextureFormat:MTLPixelFormatInvalid];
	[descriptor setInputWidth:engine->width];
	[descriptor setInputHeight:engine->height];
	[descriptor setOutputWidth:engine->width];
	[descriptor setOutputHeight:engine->height];
	// macOS 27 defaults to managing the previous colour itself, which would
	// pair the new frame with a stale copy. Use KVC so this source also builds
	// with SDKs that predate the optional descriptor property.
	if (@available(macOS 27, *)) {
		SEL selector = NSSelectorFromString(@"setRequiresPrevColorTexture:");
		if ([descriptor respondsToSelector:selector]) {
			[descriptor setValue:@YES forKey:@"requiresPrevColorTexture"];
		}
	}
    id<MTLFXFrameInterpolator> interpolator = [descriptor newFrameInterpolatorWithDevice:engine->device];
	[descriptor release];
	if (interpolator == nil) {
		fg_log("Rum FG: MetalFX interpolator refused %lux%lu %s\n",
		        (unsigned long)engine->width, (unsigned long)engine->height,
		        "BGRA");
		return 0;
	}
	engine->interpolator = interpolator;

	engine->depth = fg_make_texture(engine->device, MTLPixelFormatR32Float, engine->width,
	                                engine->height,
	                                [interpolator depthTextureUsage] | MTLTextureUsageShaderWrite, 0);
	engine->motion = fg_make_texture(engine->device, MTLPixelFormatRG16Float, engine->width,
	                                 engine->height,
	                                 [interpolator motionTextureUsage] | MTLTextureUsageShaderWrite, 0);
	engine->fx_out = fg_make_texture(engine->device, engine->format, engine->width, engine->height,
	                                 [interpolator outputTextureUsage] | MTLTextureUsageShaderRead, 0);
	if (engine->depth == nil || engine->motion == nil || engine->fx_out == nil)
		return 0;

	id<MTLCommandQueue> queue = [engine->device newCommandQueue];
	id<MTLCommandBuffer> buffer = [queue commandBuffer];
	fg_fill_constant(engine, buffer, engine->depth, 0.5f);
	fg_fill_constant(engine, buffer, engine->motion, 0.0f);
	[buffer commit];
	[buffer waitUntilCompleted];
	int ok = buffer.error == nil;
	[queue release];
	engine->reset_pending = 1;
	return ok;
}

static int fg_engine_create(struct fg_engine *engine, id<MTLDevice> device, NSUInteger width,
                            NSUInteger height, NSUInteger format, int pref, int quality, int ui,
                            int fallback)
{
	memset(engine, 0, sizeof(*engine));
	engine->device = [device retain];
	engine->width = width;
	engine->height = height;
	engine->format = format;
	engine->quality = quality;
	engine->ui = ui ? 1 : 0;
	engine->fallback = fallback ? 1 : 0;

	// The own path's kernels are needed for MetalFX's motion vectors and post pass too
	if (!fg_engine_build_own(engine)) {
		fg_engine_destroy(engine);
		return 0;
	}
	engine->kind = 1;

	// MetalFX only on request: it needs our motion vectors anyway and costs
	// 2-3x the in-house path (measured 2.6-4.5 ms against 1.4 ms at 3024x1964)
	if (pref == 2 && fg_engine_build_metalfx(engine)) {
		engine->kind = 2;
	} else {
		fg_release(&engine->interpolator);
		fg_release((id *)&engine->depth);
		fg_release((id *)&engine->motion);
		fg_release((id *)&engine->fx_out);
		if (pref == 2)
			fg_log("Rum FG: metalfx requested but unavailable, using own\n");
	}
	return 1;
}

// Call once per real frame before interpolating against it (own engine)
static void fg_engine_ingest(struct fg_engine *engine, id<MTLCommandBuffer> buffer,
                             id<MTLTexture> frame, int slot)
{
	id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
	struct { unsigned scale; } params = { engine->scale };
	[encoder setTexture:frame atIndex:0];
	[encoder setTexture:engine->luma_view[slot][0] atIndex:1];
	[encoder setBytes:&params length:sizeof(params) atIndex:0];
	fg_dispatch(encoder, engine->ps_luma, engine->luma[slot].width, engine->luma[slot].height);
	[encoder endEncoding];

	if (engine->levels > 1) {
		id<MTLBlitCommandEncoder> blit = [buffer blitCommandEncoder];
		[blit generateMipmapsForTexture:engine->luma[slot]];
		[blit endEncoding];
	}
	engine->luma_valid[slot] = 1;
}

static void fg_flow_pass(struct fg_engine *engine, id<MTLComputeCommandEncoder> encoder,
                         int from, int to, id<MTLTexture> *flows)
{
	int top = engine->levels - 1;
	for (int l = top; l >= 0; l--) {
		id<MTLComputePipelineState> state;
		if (l == top)
			state = engine->ps_flow3;
		else if (l == 0 && !engine->fine_half2)
			state = engine->ps_flow1f;
		else
			state = engine->ps_flow1;
		[encoder setTexture:engine->luma_view[from][l] atIndex:0];
		[encoder setTexture:engine->luma_view[to][l] atIndex:1];
		[encoder setTexture:l == top ? nil : flows[l + 1] atIndex:2];
		[encoder setTexture:flows[l] atIndex:3];
		fg_dispatch(encoder, state, flows[l].width, flows[l].height);
	}
}

static struct fg_synth_params fg_engine_params(struct fg_engine *engine, float t)
{
	struct fg_synth_params params;
	params.t = t;
	params.scale = (float)engine->scale;
	params.range = engine->range;
	params.ui = (unsigned)engine->ui;
	params.fallback = (unsigned)engine->fallback;
	params.total = (unsigned)(engine->flow_ab[0].width * engine->flow_ab[0].height);
	return params;
}

// CPU twin of the shader's fg_fallback, over a stats buffer the GPU has finished with
// What the verdict needs from the engine, taken when the work is encoded: the completed
// handler runs on Metal's thread and must not read engine objects a reconfigure may free.
struct fg_verdict_args {
	int fallback;
	unsigned total;
	float range;
};

static struct fg_verdict_args fg_verdict_args(struct fg_engine *engine)
{
	struct fg_verdict_args args = { engine->fallback, 0, engine->range };
	if (engine->flow_ab[0] != nil)
		args.total = (unsigned)(engine->flow_ab[0].width * engine->flow_ab[0].height);
	return args;
}

static int fg_verdict(struct fg_verdict_args args, id<MTLBuffer> stats)
{
	if (!args.fallback || stats == nil || args.total == 0)
		return 0;
	const unsigned *counts = stats.contents;
	unsigned tex = counts[0];
	if (tex * 100u < args.total)
		return 0;
	if (counts[1] * 4u > tex)
		return 1;
	return (float)counts[2] > 0.6f * args.range * 4.0f * (float)tex;
}

// Once per pair: luma for new frames, the flows, their statistics and, for
// MetalFX, the motion vectors. Returns the stats buffer the pair uses.
static id<MTLBuffer> fg_engine_prepare(struct fg_engine *engine, id<MTLCommandBuffer> buffer,
                                       id<MTLTexture> prev, int prev_slot, id<MTLTexture> cur,
                                       int cur_slot)
{
	if (!engine->luma_valid[prev_slot])
		fg_engine_ingest(engine, buffer, prev, prev_slot);
	if (!engine->luma_valid[cur_slot])
		fg_engine_ingest(engine, buffer, cur, cur_slot);

	id<MTLBuffer> stats = engine->stats[engine->stats_next];
	engine->stats_next = (engine->stats_next + 1) % fg_stats_ring;
	engine->stats_cur = stats;
	id<MTLBlitCommandEncoder> clear = [buffer blitCommandEncoder];
	[clear fillBuffer:stats range:NSMakeRange(0, 16) value:0];
	[clear endEncoding];

	id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
	fg_flow_pass(engine, encoder, prev_slot, cur_slot, engine->flow_ab);
	fg_flow_pass(engine, encoder, cur_slot, prev_slot, engine->flow_ba);

	struct { float range, grad; } stats_params = { engine->range * 0.9f, 0.03f };
	[encoder setTexture:engine->luma_view[prev_slot][0] atIndex:0];
	[encoder setTexture:engine->flow_ab[0] atIndex:1];
	[encoder setTexture:engine->flow_ba[0] atIndex:2];
	[encoder setBytes:&stats_params length:sizeof(stats_params) atIndex:0];
	[encoder setBuffer:stats offset:0 atIndex:1];
	fg_dispatch(encoder, engine->ps_stats, engine->flow_ab[0].width, engine->flow_ab[0].height);

	if (engine->kind == 2) {
		// MetalFX does not estimate motion; it gets ours, new frame to previous
		struct fg_synth_params params = fg_engine_params(engine, 0.5f);
		[encoder setTexture:engine->flow_ba[0] atIndex:0];
		[encoder setTexture:engine->motion atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:0];
		fg_dispatch(encoder, engine->ps_motion, engine->width, engine->height);
	}
	[encoder endEncoding];
	return stats;
}

// After fg_engine_prepare: the frame at t between prev and cur into engine->out
static void fg_engine_synth(struct fg_engine *engine, id<MTLCommandBuffer> buffer,
                            id<MTLTexture> prev, id<MTLTexture> cur, float t, float delta)
{
	struct fg_synth_params params = fg_engine_params(engine, t);

	if (engine->kind == 2) {
		id<MTLFXFrameInterpolator> interpolator = engine->interpolator;
		[interpolator setColorTexture:cur];
		[interpolator setPrevColorTexture:prev];
		[interpolator setDepthTexture:engine->depth];
		[interpolator setMotionTexture:engine->motion];
		[interpolator setOutputTexture:engine->fx_out];
		[interpolator setMotionVectorScaleX:1.0f];
		[interpolator setMotionVectorScaleY:1.0f];
		[interpolator setJitterOffsetX:0.0f];
		[interpolator setJitterOffsetY:0.0f];
		[interpolator setDeltaTime:delta > 0 ? delta : 1.0f / 60.0f];
		[interpolator setNearPlane:0.1f];
		[interpolator setFarPlane:1000.0f];
		[interpolator setFieldOfView:60.0f];
		[interpolator setAspectRatio:(float)engine->width / (float)engine->height];
		[interpolator setDepthReversed:YES];
		[interpolator setShouldResetHistory:engine->reset_pending ? YES : NO];
		if (engine->reset_pending)
			engine->warm = 0;
		engine->reset_pending = 0;
		engine->warm++;
		[interpolator encodeToCommandBuffer:buffer];

		id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
		[encoder setTexture:prev atIndex:0];
		[encoder setTexture:cur atIndex:1];
		[encoder setTexture:engine->fx_out atIndex:2];
		[encoder setTexture:engine->out atIndex:3];
		[encoder setBytes:&params length:sizeof(params) atIndex:0];
		[encoder setBuffer:engine->stats_cur offset:0 atIndex:1];
		fg_dispatch(encoder, engine->ps_post, engine->width, engine->height);
		[encoder endEncoding];
		return;
	}

	id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
	[encoder setTexture:prev atIndex:0];
	[encoder setTexture:cur atIndex:1];
	[encoder setTexture:engine->flow_ab[0] atIndex:2];
	[encoder setTexture:engine->flow_ba[0] atIndex:3];
	[encoder setTexture:engine->out atIndex:4];
	[encoder setBytes:&params length:sizeof(params) atIndex:0];
	[encoder setBuffer:engine->stats_cur offset:0 atIndex:1];
	fg_dispatch(encoder, engine->ps_synth, engine->width, engine->height);
	[encoder endEncoding];
}


RumFGEngine *RumFGCreate(id<MTLDevice> device, NSUInteger width, NSUInteger height, int quality, bool metalFX,
                           bool protectUI, bool fallback) {
    if (width < 64 || height < 64 || width > 4096 || height > 4096) return NULL;
    RumFGEngine *engine = calloc(1, sizeof(*engine));
    if (!engine) return NULL;
    if (!fg_engine_create(engine, device, width, height, MTLPixelFormatBGRA8Unorm,
                          metalFX ? 2 : 1, quality, protectUI, fallback)) {
        free(engine);
        return NULL;
    }
    return engine;
}

void RumFGDestroy(RumFGEngine *engine) {
    fg_engine_destroy(engine);
    free(engine);
}
void RumFGReset(RumFGEngine *engine) {
    engine->luma_valid[0] = engine->luma_valid[1] = 0;
    engine->reset_pending = 1;
}
bool RumFGUsesMetalFX(RumFGEngine *engine) { return engine->kind == 2; }

void RumFGBegin(RumFGEngine *engine, id<MTLCommandBuffer> command, id<MTLTexture> previous, id<MTLTexture> current) {
    engine->luma_valid[0] = engine->luma_valid[1] = 0;
    fg_engine_prepare(engine, command, previous, 0, current, 1);
}
void RumFGGenerate(RumFGEngine *engine, id<MTLCommandBuffer> command, id<MTLTexture> previous, id<MTLTexture> current,
                   id<MTLTexture> output, float phase, float seconds) {
    fg_engine_synth(engine, command, previous, current, phase, seconds);
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    [blit copyFromTexture:engine->out toTexture:output];
    [blit endEncoding];
}
bool RumFGValid(RumFGEngine *engine) {
    // Only evaluate the stats after the containing command buffer completed.
    return (engine->kind != 2 || engine->warm > fg_metalfx_warmup) &&
           !fg_verdict(fg_verdict_args(engine), engine->stats_cur);
}
