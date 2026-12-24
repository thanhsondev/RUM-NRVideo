// Turns the LSFG 4 shaders in the user's own Lossless.dll into Metal source for Rum. SPDX: GPL-3.0-or-later
// The DLL is read as data and never run. The output holds third-party code: keep it private, never commit it.
// Usage: node convert.js Lossless.dll output-folder
"use strict";
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const dx = require("./dxbc2glsl.js");

const HEAD=`#include <metal_stdlib>
using namespace metal;
typedef float2 vec2; typedef float3 vec3; typedef float4 vec4;
typedef int2 ivec2; typedef int3 ivec3; typedef int4 ivec4;
typedef uint2 uvec2; typedef uint3 uvec3; typedef uint4 uvec4;
typedef bool2 bvec2; typedef bool3 bvec3; typedef bool4 bvec4;
#define DX static inline __attribute__((always_inline))
#define DX_CAST(N) \\
DX vec##N uintBitsToFloat(uvec##N v) { return as_type<vec##N>(v); } \\
DX vec##N intBitsToFloat(ivec##N v) { return as_type<vec##N>(v); } \\
DX uvec##N floatBitsToUint(vec##N v) { return as_type<uvec##N>(v); } \\
DX ivec##N floatBitsToInt(vec##N v) { return as_type<ivec##N>(v); } \\
DX vec##N mix(vec##N a, vec##N b, bvec##N c) { return select(a, b, c); } \\
DX uvec##N mix(uvec##N a, uvec##N b, bvec##N c) { return select(a, b, c); } \\
DX bvec##N equal(ivec##N a, ivec##N b) { return a == b; } \\
DX bvec##N equal(uvec##N a, uvec##N b) { return a == b; } \\
DX bvec##N notEqual(uvec##N a, uvec##N b) { return a != b; } \\
DX bvec##N notEqual(ivec##N a, ivec##N b) { return a != b; } \\
DX bvec##N lessThan(uvec##N a, uvec##N b) { return a < b; } \\
DX bvec##N lessThan(vec##N a, vec##N b) { return a < b; } \\
DX bvec##N greaterThanEqual(uvec##N a, uvec##N b) { return a >= b; } \\
DX bvec##N greaterThanEqual(vec##N a, vec##N b) { return a >= b; }
DX_CAST(2) DX_CAST(3) DX_CAST(4)
DX float uintBitsToFloat(uint v) { return as_type<float>(v); }
DX float intBitsToFloat(int v) { return as_type<float>(v); }
DX uint floatBitsToUint(float v) { return as_type<uint>(v); }
DX int floatBitsToInt(float v) { return as_type<int>(v); }
DX float mix(float a, float b, bool c) { return c ? b : a; }
struct Block { uvec2 I; uint A; uint H; float R; float T; uvec2 pad; };
#define textureLod(t, uv, l) t.sample(t##_s, uv, level(l))
#define textureLodOffset(t, uv, l, o) t.sample(t##_s, uv, level(l), o)
#define texelFetch(t, p, l) t.read(uint2(p), uint(l))
#define textureSize(t, l) ivec2(t.get_width(uint(l)), t.get_height(uint(l)))
#define textureQueryLevels(t) t.get_num_mip_levels()
#define imageSize(t) ivec2(t.get_width(), t.get_height())
#define imageStore(t, p, v) t.write(v, uint2(p))
#define barrier() threadgroup_barrier(mem_flags::mem_threadgroup)
kernel void lsfg_clear(texture2d<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(float4(0), p); }
`;
function convert(name,glsl){
 let s=glsl.replace(/\/\/.*$/gm,'').replace(/^#version.*$/m,''),group;
 s=s.replace(/layout\(local_size_x = (\d+), local_size_y = (\d+), local_size_z = (\d+)\) in;/,(_,...g)=>{group=g.slice(0,3).map(Number);return ''});
 const mem=[],args=['uvec3 gid [[thread_position_in_grid]]','uvec3 lid [[thread_position_in_threadgroup]]'],init=[],locals=[];
 s=s.replace(/layout\(set = 0, binding = 0, std140\) uniform Cb0 \{[\s\S]*?\} cb0;/,()=>{mem.push('constant Block &cb0;');args.push('constant Block &cb0 [[buffer(0)]]');init.push('cb0');return ''});
 s=s.replace(/layout\(set = 0, binding = (\d+)\) uniform sampler2D (\w+);/g,(_,b,n)=>{mem.push(`texture2d<float> ${n}; sampler ${n}_s;`);args.push(`texture2d<float> ${n} [[texture(${b})]]`,`sampler ${n}_s [[sampler(${b})]]`);init.push(n,n+'_s');return ''});
 s=s.replace(/layout\(set = 0, binding = (\d+), \w+\) uniform writeonly image2D (\w+);/g,(_,b,n)=>{mem.push(`texture2d<float, access::write> ${n};`);args.push(`texture2d<float, access::write> ${n} [[texture(${b})]]`);init.push(n);return ''});
 s=s.replace(/shared uint (\w+)\[(\d+)\];/g,(_,n,c)=>{mem.push(`threadgroup uint *${n};`);locals.push(`threadgroup uint ${n}[${c}];`);init.push(n);return ''});
 let pre='';
 s=s.replace(/const uvec4 (\w+)\[(\d+)\] = uvec4\[\d+\]\(([\s\S]*?)\n\);/g,(_,n,c,b)=>{pre+=`constant uvec4 ${n}[${c}] = {${b}\n};\n`;return ''});
 if(/\b(layout|uniform|shared)\b/.test(s)||!group) throw Error('unhandled GLSL in '+name);
 mem.push('uvec3 gl_GlobalInvocationID; uvec3 gl_LocalInvocationID;');init.push('gid','lid');
 s=s.replace('void main()','void run()');
 return [`namespace k${name} {\n${pre}struct S {\n${mem.join('\n')}\n${s}\n};\n}\n[[max_total_threads_per_threadgroup(${group[0]*group[1]*group[2]})]]\nkernel void lsfg_${name}(${args.join(',\n ')}) {\n ${locals.join('\n ')}\n k${name}::S s{${init.join(', ')}};\n s.run();\n}\n`,group];
}

// RCDATA resources of a 64-bit PE file, by number.
function resources(d) {
  const pe = d.readUInt32LE(0x3c);
  if (d.toString("latin1", 0, 2) !== "MZ" || d.readUInt32LE(pe) !== 0x4550 || d.readUInt16LE(pe + 24) !== 0x20b)
    throw Error("not a 64-bit Windows DLL");
  const table = pe + 24 + d.readUInt16LE(pe + 20), sections = [];
  for (let i = 0; i < d.readUInt16LE(pe + 6); i++) {
    const s = table + 40 * i;
    sections.push({ va: d.readUInt32LE(s + 12), size: d.readUInt32LE(s + 16), raw: d.readUInt32LE(s + 20) });
  }
  const at = (rva) => {
    const s = sections.find((s) => rva >= s.va && rva < s.va + s.size);
    if (!s) throw Error("damaged resource table");
    return rva - s.va + s.raw;
  };
  const base = at(d.readUInt32LE(pe + 24 + 112 + 16)), out = new Map();
  const entries = (o) => Array.from({ length: d.readUInt16LE(o + 12) + d.readUInt16LE(o + 14) }, (_, i) =>
    [d.readUInt32LE(o + 16 + 8 * i), base + (d.readUInt32LE(o + 20 + 8 * i) & 0x7fffffff)]);
  for (const [type, names] of entries(base)) if (type === 10)
    for (const [id, languages] of entries(names)) for (const [, leaf] of entries(languages)) {
      const start = at(d.readUInt32LE(leaf));
      out.set(id, d.subarray(start, start + d.readUInt32LE(leaf + 4)));
    }
  return out;
}

const [, , dll, output] = process.argv;
if (!dll || !output) { console.error("usage: node convert.js Lossless.dll output-folder"); process.exit(2); }
const table = (name) => fs.readFileSync(path.join(__dirname, name), "utf8").trim().split("\n").map((l) => l.split(" "));
try {
  const found = resources(fs.readFileSync(dll)), formats = new Map(table("formats.txt"));
  let source = HEAD;
  for (const [sum, id] of table("shaders.sha256")) {
    const code = found.get(Number(id));
    if (!code || crypto.createHash("sha256").update(code).digest("hex") !== sum)
      throw Error("shader " + id + " is not the one from Lossless Scaling 3.3.0.0 (LSFG 4.0, December 2026)");
    const glsl = dx.translate(dx.asmOfDxbc(code), { input: id, output: id, uavFormat: formats.get(id) });
    source += convert(id, glsl)[0];
  }
  fs.mkdirSync(output, { recursive: true });
  for (const name of fs.readdirSync(path.join(__dirname, "graphs")))
    fs.copyFileSync(path.join(__dirname, "graphs", name), path.join(output, name));
  // The shaders come last: Rum offers the engine once this file exists.
  fs.writeFileSync(path.join(output, "shaders.metal"), source);
} catch (e) {
  console.error("No pack was made: " + e.message);
  process.exit(1);
}
