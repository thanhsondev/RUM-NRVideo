/* dxbc2glsl.js - the kit's tools/dxbc2glsl.py in JavaScript, with the disassembly it reads made here.
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * The LSFG 4 pack kit has Windows disassemble each shader (D3DDisassemble with hexadecimal literals) and translates
 * that text to GLSL with tools/dxbc2glsl.py. A browser has no D3DDisassemble, so asmOfDxbc() reads the D3D bytecode
 * (DXBC: the RDEF and SHEX chunks) and writes the lines dxbc2glsl.py reads, as Windows writes them; translate() is
 * dxbc2glsl.py, statement for statement, and gives the same GLSL text, byte for byte. Only what the kit's shaders use
 * is known; anything else fails with a message (nothing is guessed).
 */
(function (root, factory) {
    if (typeof module === "object" && module.exports)
        module.exports = factory();
    else
        root.NGDxbc = factory();
})(typeof self !== "undefined" ? self : this, function () {
    "use strict";

    const XYZW = "xyzw";

    class Fail extends Error {
        constructor(message) {
            super(message);
            this.name = "Fail";
        }
    }

    // ============================================================================== the disassembly (D3DDisassemble)

    const OPS = {
        0: "add", 1: "and", 14: "div", 15: "dp2", 16: "dp3", 17: "dp4", 18: "else", 21: "endif", 24: "eq", 25: "exp",
        26: "frc", 27: "ftoi", 28: "ftou", 29: "ge", 30: "iadd", 31: "if", 32: "ieq", 33: "ige", 34: "ilt", 35: "imad",
        36: "imax", 37: "imin", 38: "imul", 39: "ine", 40: "ineg", 41: "ishl", 42: "ishr", 43: "itof", 45: "ld", 47: "log",
        49: "lt", 50: "mad", 51: "min", 52: "max", 54: "mov", 55: "movc", 56: "mul", 57: "ne", 59: "not", 60: "or",
        61: "resinfo", 62: "ret", 64: "round_ne", 65: "round_ni", 66: "round_pi", 67: "round_z", 68: "rsq",
        72: "sample_l", 75: "sqrt", 79: "ult", 80: "uge", 83: "umax", 84: "umin", 85: "ushr", 86: "utof", 87: "xor",
        138: "ubfe", 140: "bfi", 164: "store_uav_typed", 167: "ld_structured", 168: "store_structured", 190: "sync",
    };
    const SAT_OK = new Set([0, 14, 15, 16, 17, 25, 26, 47, 50, 51, 52, 54, 55, 56, 64, 65, 66, 67, 68, 75]);
    const RETURN_TYPES = { 1: "unorm", 2: "snorm", 3: "sint", 4: "uint", 5: "float", 6: "mixed", 7: "double", 8: "continued" };
    const DIMS = { 1: "buffer", 2: "texture1d", 3: "texture2d", 4: "texture2dms", 5: "texture3d", 6: "texturecube",
                   7: "texture1darray", 8: "texture2darray", 9: "texture2dmsarray", 10: "texturecubearray",
                   11: "raw_buffer", 12: "structured_buffer" };
    const GLOBAL_FLAGS = ["refactoringAllowed", "enableDoublePrecisionFloatOps", "forceEarlyDepthStencil",
                          "enableRawAndStructuredBuffers", "skipOptimization", "enableMinimumPrecision",
                          "enable11_1DoubleExtensions", "enable11_1ShaderExtensions"];
    const INPUTS = { 32: "vThreadID", 33: "vThreadGroupID", 34: "vThreadIDInGroup", 36: "vThreadIDInGroupFlattened" };

    function hex8(v) {
        return "0x" + (v >>> 0).toString(16).padStart(8, "0");
    }

    function chunks(bytes) {
        const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
        const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
        if (u8.length < 32 || String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== "DXBC")
            throw new Fail("not D3D shader bytecode (no DXBC header)");
        const total = dv.getUint32(24, true), count = dv.getUint32(28, true);
        if (total !== u8.length)
            throw new Fail("the bytecode's size is not its file's");
        const out = {};
        for (let i = 0; i < count; i++) {
            const at = dv.getUint32(32 + i * 4, true);
            const tag = String.fromCharCode(u8[at], u8[at + 1], u8[at + 2], u8[at + 3]);
            const size = dv.getUint32(at + 4, true);
            if (at + 8 + size > u8.length)
                throw new Fail("chunk " + tag + " runs past the end");
            out[tag] = new DataView(u8.buffer, u8.byteOffset + at + 8, size);
        }
        return out;
    }

    function cstr(dv, at) {
        let s = "";
        for (let i = at; i < dv.byteLength; i++) {
            const c = dv.getUint8(i);
            if (!c)
                break;
            s += String.fromCharCode(c);
        }
        return s;
    }

    /* The reflection comments dxbc2glsl.py reads (Buffer Definitions, Resource Bindings), from the RDEF chunk. */
    function reflectionLines(rdef) {
        const u32 = (at) => rdef.getUint32(at, true);
        const u16 = (at) => rdef.getUint16(at, true);
        const cbCount = u32(0), cbAt = u32(4), bindCount = u32(8), bindAt = u32(12);
        const major = rdef.getUint8(17);
        if (major !== 5)
            throw new Fail("reflection of shader model " + major + " (5 is known)");
        const isRd11 = rdef.byteLength >= 32 && u32(28) === 0x31314452;
        // RD11: the sizes of the header, a constant buffer, a binding, a variable, a type (60 24 32 40 36 in SM 5.0)
        const sizes = isRd11 ? [1, 2, 3, 4, 5].map((k) => u32(28 + 4 * k)) : [60, 24, 32, 40, 36];
        if (sizes[1] !== 24 || sizes[2] !== 32 || sizes[3] !== 40 || sizes[4] < 36)
            throw new Fail("reflection with other record sizes (" + sizes.join(" ") + ")");
        const typeName = (at) => {
            const cls = u16(at), base = u16(at + 2), cols = u16(at + 6), elements = u16(at + 8);
            if (elements)
                throw new Fail("an array in a constant buffer");
            const names = { 1: "bool", 2: "int", 3: "float", 19: "uint" };
            if (!(base in names) || (cls !== 0 && cls !== 1))
                throw new Fail("constant buffer member of class " + cls + " type " + base);
            return names[base] + (cls === 1 && cols > 1 ? String(cols) : "");
        };
        const lines = ["//", "// Buffer Definitions: ", "//"];
        for (let i = 0; i < cbCount; i++) {
            const c = cbAt + i * 24;
            const name = cstr(rdef, u32(c)), vars = u32(c + 4), varAt = u32(c + 8);
            lines.push("// cbuffer " + name, "// {", "//");
            for (let k = 0; k < vars; k++) {
                const v = varAt + k * 40;
                lines.push("//   " + typeName(u32(v + 16)) + " " + cstr(rdef, u32(v)) + "; // Offset: " + u32(v + 4) +
                           " Size: " + u32(v + 8));
            }
            lines.push("//", "// }", "//");
        }
        lines.push("//", "// Resource Bindings:", "//");
        for (let i = 0; i < bindCount; i++) {
            const b = bindAt + i * 32;
            const name = cstr(rdef, u32(b)), type = u32(b + 4), ret = u32(b + 8), dim = u32(b + 12);
            const point = u32(b + 20), count = u32(b + 24), flags = u32(b + 28);
            const comps = ((flags >>> 2) & 3) + 1;
            let kind, fmt, dimText, bind;
            const format = () => RETURN_TYPES[ret] + (comps > 1 ? String(comps) : "");
            const dimName = { 1: "buf", 4: "2d", 2: "1d", 8: "3d" };
            if (type === 0) {
                kind = "cbuffer"; fmt = "NA"; dimText = "NA"; bind = "cb" + point;
            } else if (type === 3) {
                kind = "sampler"; fmt = "NA"; dimText = "NA"; bind = "s" + point;
            } else if (type === 2) {
                kind = "texture"; fmt = format(); dimText = dimName[dim] || "dim" + dim; bind = "t" + point;
            } else if (type === 4) {
                kind = "UAV"; fmt = format(); dimText = dimName[dim] || "dim" + dim; bind = "u" + point;
            } else {
                throw new Fail("resource binding of type " + type);
            }
            lines.push("// " + name + " " + kind + " " + fmt + " " + dimText + " " + bind + " " + count + " ");
        }
        lines.push("//");
        return lines;
    }

    class Tokens {
        constructor(dv) {
            this.dv = dv;
            this.n = dv.byteLength >>> 2;
        }
        at(i) {
            if (i >= this.n)
                throw new Fail("the shader code ends in the middle of an instruction");
            return this.dv.getUint32(i * 4, true);
        }
    }

    function sel(t, ncomp) {
        if (ncomp !== 2)
            return "";
        const mode = (t >>> 2) & 3;
        if (mode === 0) {
            const mask = (t >>> 4) & 0xf;
            let s = "";
            for (let c = 0; c < 4; c++)
                if (mask & (1 << c))
                    s += XYZW[c];
            return s ? "." + s : "";
        }
        if (mode === 1) {
            let s = ".";
            for (let c = 0; c < 4; c++)
                s += XYZW[(t >>> (4 + 2 * c)) & 3];
            return s;
        }
        if (mode === 2)
            return "." + XYZW[(t >>> 4) & 3];
        throw new Fail("component selection mode " + mode);
    }

    /* one operand at token i: [text, next index, info]. `tight`: a literal's values without spaces (D3DDisassemble
     * prints mov's that way, every other instruction's with ", ") */
    function operand(tok, i, tight) {
        const t = tok.at(i++);
        const ncomp = t & 3;
        const type = (t >>> 12) & 0xff;
        const dims = (t >>> 20) & 3;
        const reps = [(t >>> 22) & 7, (t >>> 25) & 7, (t >>> 28) & 7];
        let mod = 0, prec = 0;
        if (t >>> 31) {
            const e = tok.at(i++);
            if ((e & 0x3f) === 1) {
                mod = (e >>> 6) & 0xff;
                prec = (e >>> 14) & 7;
            } else
                throw new Fail("extended operand of type " + (e & 0x3f));
            if (e >>> 31)
                throw new Fail("a second extended operand token");
        }
        if (type === 4) {
            const n = ncomp === 1 ? 1 : 4;
            const vals = [];
            for (let k = 0; k < n; k++)
                vals.push(hex8(tok.at(i++)));
            return ["l(" + vals.join(tight ? "," : ", ") + ")", i, { type }];
        }
        const idx = [];
        for (let d = 0; d < dims; d++) {
            const rep = reps[d];
            if (rep === 0) {
                idx.push(String(tok.at(i++)));
            } else if (rep === 2) {
                const [txt, next] = operand(tok, i);
                i = next;
                idx.push(txt + " + 0");
            } else if (rep === 3) {
                const imm = tok.at(i++);
                const [txt, next] = operand(tok, i);
                i = next;
                idx.push(txt + " + " + imm);
            } else {
                throw new Fail("operand index representation " + rep);
            }
        }
        let name;
        switch (type) {
        case 0: name = "r" + idx[0]; break;
        case 6: name = "s" + idx[0]; break;
        case 7: name = "t" + idx[0]; break;
        case 8: name = "cb" + idx[0] + "[" + idx[1] + "]"; break;
        case 9: name = "icb[" + idx[0] + "]"; break;
        case 13: name = "null"; break;
        case 30: name = "u" + idx[0]; break;
        case 31: name = "g" + idx[0]; break;
        default:
            if (type in INPUTS)
                name = INPUTS[type];
            else
                throw new Fail("operand type " + type);
        }
        // an operand's own minimum precision is printed after it, inside |x| (dxbc2glsl.py drops the note, the space stays)
        const PREC = { 0: "", 1: " {min16f}", 2: " {min10f}", 4: " {min16i}", 5: " {min16u}" };
        if (!(prec in PREC))
            throw new Fail("operand precision " + prec);
        let text = name + sel(t, ncomp) + PREC[prec];
        if (mod === 2 || mod === 3)
            text = "|" + text + "|";
        if (mod === 1 || mod === 3)
            text = "-" + text;
        if (mod > 3)
            throw new Fail("operand modifier " + mod);
        return [text, i, { type, idx, t, ncomp }];
    }

    function retType(v) {
        const out = [];
        for (let c = 0; c < 4; c++) {
            const r = (v >>> (4 * c)) & 0xf;
            if (!(r in RETURN_TYPES))
                throw new Fail("return type " + r);
            out.push(RETURN_TYPES[r]);
        }
        return "(" + out.join(",") + ")";
    }

    /* The code lines of the SHEX chunk as D3DDisassemble prints them (hexadecimal literals). */
    function codeLines(shex) {
        const tok = new Tokens(shex);
        const version = tok.at(0);
        if (version >>> 16 !== 5 || ((version >>> 4) & 0xf) !== 5 || (version & 0xf) !== 0)
            throw new Fail("not a cs_5_0 shader (version token " + hex8(version) + ")");
        const length = tok.at(1);
        if (length > tok.n)
            throw new Fail("the shader code is longer than its chunk");
        const lines = ["cs_5_0"];
        let i = 2;
        while (i < length) {
            const t = tok.at(i);
            const op = t & 0x7ff;
            if (op === 53) { // customdata
                const cls = t >>> 11;
                const n = tok.at(i + 1);
                if (cls !== 3)
                    throw new Fail("custom data of class " + cls);
                if ((n - 2) % 4)
                    throw new Fail("immediate constant buffer of " + (n - 2) + " values");
                const rows = [];
                for (let k = i + 2; k < i + n; k += 4)
                    rows.push("{ " + [0, 1, 2, 3].map((c) => hex8(tok.at(k + c))).join(", ") + "}");
                lines.push("dcl_immediateConstantBuffer { " + rows.join(",\n                              ") + " }");
                i += n;
                continue;
            }
            const len = (t >>> 24) & 0x7f;
            if (!len)
                throw new Fail("an instruction of length 0 (opcode " + op + ")");
            const end = i + len;
            let j = i + 1;
            let ext = t >>> 31;
            let offset = null, dim = null, ret = null;
            while (ext) {
                const e = tok.at(j++);
                const et = e & 0x3f;
                if (et === 1) {
                    const s4 = (v) => (v & 8 ? v - 16 : v);
                    offset = [s4((e >>> 9) & 0xf), s4((e >>> 13) & 0xf), s4((e >>> 17) & 0xf)];
                } else if (et === 2) {
                    dim = (e >>> 6) & 0x1f;
                } else if (et === 3) {
                    ret = (e >>> 6) & 0xffff;
                } else {
                    throw new Fail("extended opcode of type " + et);
                }
                ext = e >>> 31;
            }
            const ops = [];
            const opsFrom = (k) => {
                while (k < end) {
                    const [txt, next] = operand(tok, k, op === 54);
                    ops.push(txt);
                    k = next;
                }
                if (k !== end)
                    throw new Fail("an instruction's operands run past it (opcode " + op + ")");
            };
            let line;
            if (op === 106) {
                const names = GLOBAL_FLAGS.filter((_, b) => t & (1 << (11 + b)));
                if ((t >>> 11) & ~0xff & 0x1fff)
                    throw new Fail("unknown global flags");
                line = "dcl_globalFlags " + names.join(" | ");
            } else if (op === 89) {
                const [txt, next, info] = operand(tok, j);
                if (next !== end || info.type !== 8)
                    throw new Fail("constant buffer declaration");
                line = "dcl_constantbuffer CB" + info.idx[0] + "[" + info.idx[1] + "], " + (((t >>> 11) & 1) ? "dynamicIndexed" : "immediateIndexed");
            } else if (op === 90) {
                const [txt, next] = operand(tok, j);
                const mode = (t >>> 11) & 0xf;
                if (next !== end || mode > 2)
                    throw new Fail("sampler declaration");
                line = "dcl_sampler " + txt + ", " + ["mode_default", "mode_comparison", "mode_mono"][mode];
            } else if (op === 88 || op === 156) {
                const d = (t >>> 11) & 0x1f;
                const [txt, next] = operand(tok, j);
                if (next + 1 !== end || !(d in DIMS))
                    throw new Fail("resource declaration");
                const glc = op === 156 && (t & (1 << 16)) ? "_glc" : "";
                line = (op === 88 ? "dcl_resource_" : "dcl_uav_typed_") + DIMS[d] + glc + " " + retType(tok.at(next)) + " " + txt;
            } else if (op === 95) {
                opsFrom(j);
                line = "dcl_input " + ops.join(", ");
            } else if (op === 104) {
                line = "dcl_temps " + tok.at(j);
            } else if (op === 160) {
                const [txt, next] = operand(tok, j);
                if (next + 2 !== end)
                    throw new Fail("shared memory declaration");
                line = "dcl_tgsm_structured " + txt + ", " + tok.at(next) + ", " + tok.at(next + 1);
            } else if (op === 155) {
                line = "dcl_thread_group " + tok.at(j) + ", " + tok.at(j + 1) + ", " + tok.at(j + 2);
            } else if (op in OPS) {
                let name = OPS[op];
                if (op === 31)
                    name = (t & (1 << 18)) ? "if_nz" : "if_z";
                if (op === 190) {
                    const f = t >>> 11;
                    name = "sync" + (f & 8 ? "_uglobal" : f & 4 ? "_ugroup" : "") + (f & 2 ? "_g" : "") + (f & 1 ? "_t" : "");
                }
                if ((t & (1 << 13)) && op !== 31 && op !== 190) {
                    if (!SAT_OK.has(op))
                        throw new Fail(name + " with _sat");
                    name += "_sat";
                }
                if (op === 61) {
                    const v = (t >>> 11) & 3;
                    name += ["", "_rcpFloat", "_uint"][v] || "";
                }
                let groups = "";
                if (offset) {
                    name += "_aoffimmi";
                    groups += "(" + offset.join(",") + ")";
                }
                if (dim !== null) {
                    if (!(dim in DIMS) || ret === null)
                        throw new Fail("an indexable instruction without its dimension and type");
                    name += "_indexable";
                    groups += "(" + DIMS[dim] + ")" + retType(ret);
                } else if (ret !== null) {
                    throw new Fail("a return type without a dimension");
                }
                opsFrom(j);
                line = name + groups + (ops.length ? " " + ops.join(", ") : "");
            } else {
                throw new Fail("opcode " + op + " is not known");
            }
            lines.push(line);
            i = end;
        }
        return lines;
    }

    /* The D3D bytecode as the text dxbc2glsl.py reads: the reflection comments and the code. */
    function asmOfDxbc(bytes) {
        const c = chunks(bytes);
        const shex = c.SHEX || c.SHDR;
        if (!c.RDEF || !shex)
            throw new Fail("no RDEF or no SHEX chunk");
        return reflectionLines(c.RDEF).concat(codeLines(shex)).join("\n") + "\n";
    }

    // ============================================================================== tools/dxbc2glsl.py

    const ANNOT = /\{\s*(?:min16f|min16i|min16u|min12i|min10f|def32|def64)(?:\s+as\s+\w+)?\s*\}/g;
    const GLSL_WORDS = new Set(("attribute const uniform varying buffer shared coherent volatile restrict readonly writeonly layout " +
        "centroid flat smooth noperspective patch sample break continue do for while switch case default if else subroutine " +
        "in out inout float double int void bool true false invariant precise discard return mat2 mat3 mat4 vec2 vec3 vec4 " +
        "ivec2 ivec3 ivec4 bvec2 bvec3 bvec4 uint uvec2 uvec3 uvec4 lowp mediump highp precision sampler2D image2D struct " +
        "common partition active asm class union enum typedef template this resource goto inline noinline public static " +
        "extern external interface long short half fixed unsigned superp input output filter sizeof cast namespace using " +
        "main").split(/\s+/));

    const f32 = new DataView(new ArrayBuffer(4));

    function bitsOfFloat(f) {
        f32.setFloat32(0, f, true);
        return f32.getUint32(0, true);
    }

    function floatOfBits(b) {
        f32.setUint32(0, b >>> 0, true);
        return f32.getFloat32(0, true);
    }

    /* Python's "%.*g" % (digits, x): correctly rounded, half to even (as Python's float formatting) */
    function formatG(x, digits) {
        if (x === 0)
            return Object.is(x, -0) ? "-0" : "0";
        const neg = x < 0;
        const a = Math.abs(x);
        // the exact decimal value of the double: D * 10^k
        const dv = new DataView(new ArrayBuffer(8));
        dv.setFloat64(0, a);
        const hi = dv.getUint32(0), lo = dv.getUint32(4);
        const ex = (hi >>> 20) & 0x7ff;
        let m = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo);
        let e2;
        if (ex === 0) {
            e2 = -1074;
        } else {
            m |= 1n << 52n;
            e2 = ex - 1075;
        }
        let D, k;
        if (e2 >= 0) {
            D = (m << BigInt(e2)).toString();
            k = 0;
        } else {
            D = (m * 5n ** BigInt(-e2)).toString();
            k = e2;
        }
        D = D.replace(/0+$/, (z) => {
            k += z.length;
            return "";
        });
        const P = Math.max(digits, 1);
        let X = D.length - 1 + k;
        let kept;
        if (D.length <= P) {
            kept = D.padEnd(P, "0");
        } else {
            kept = D.slice(0, P);
            const rest = D.slice(P);
            let up;
            if (rest[0] > "5")
                up = true;
            else if (rest[0] < "5")
                up = false;
            else if (/[1-9]/.test(rest.slice(1)))
                up = true;
            else
                up = (Number(kept[P - 1]) & 1) === 1;
            if (up) {
                const inc = (BigInt(kept) + 1n).toString();
                if (inc.length > P) {
                    X += 1;
                    kept = inc.slice(0, P);
                } else {
                    kept = inc;
                }
            }
        }
        let s;
        if (X < -4 || X >= P) {
            let mant = kept[0] + (P > 1 ? "." + kept.slice(1) : "");
            if (mant.includes("."))
                mant = mant.replace(/0+$/, "").replace(/\.$/, "");
            s = mant + "e" + (X < 0 ? "-" : "+") + String(Math.abs(X)).padStart(2, "0");
        } else {
            let intPart, frac;
            if (X >= 0) {
                intPart = kept.slice(0, X + 1);
                frac = kept.slice(X + 1);
            } else {
                intPart = "0";
                frac = "0".repeat(-X - 1) + kept;
            }
            frac = frac.replace(/0+$/, "");
            s = intPart + (frac ? "." + frac : "");
        }
        return (neg ? "-" : "") + s;
    }

    function fmt(template, args) {
        let k = 0;
        return template.replace(/%s/g, () => args[k++]);
    }

    class Operand {
        constructor() {
            this.kind = null;
            this.num = 0;
            this.sel = null;
            this.neg = false;
            this.abs = false;
            this.imm = null;
            this.exact = null;
            this.cbreg = 0;
            this.index = null;
            this.name = null;
            this.text = "";
        }
    }

    function parseSel(s) {
        if (s === undefined || s === null)
            return null;
        if (!/^[xyzw]{1,4}$/.test(s))
            throw new Fail("component selector ." + s);
        return [...s].map((c) => XYZW.indexOf(c));
    }

    function parseImmValue(tok) {
        tok = tok.trim();
        if (/^0x[0-9a-fA-F]{1,8}$/.test(tok))
            return [parseInt(tok.slice(2), 16) >>> 0, true];
        if (/^-?\d+$/.test(tok)) {
            const v = Number(tok);
            if (!(v >= -0x80000000 && v <= 0xffffffff))
                throw new Fail("integer literal out of range: " + tok);
            return [v >>> 0, true];
        }
        if (/^-?\d+\.\d+(?:[eE][-+]?\d+)?$/.test(tok))
            return [bitsOfFloat(Number(tok)), false];
        throw new Fail("literal " + tok);
    }

    function splitOperands(s) {
        const out = [];
        let depth = 0, cur = "";
        for (const ch of s) {
            if (ch === "(" || ch === "[")
                depth++;
            else if (ch === ")" || ch === "]")
                depth--;
            if (ch === "," && depth === 0) {
                out.push(cur.trim());
                cur = "";
            } else {
                cur += ch;
            }
        }
        if (cur.trim())
            out.push(cur.trim());
        return out;
    }

    function parseOperand(text) {
        const o = new Operand();
        o.text = text;
        let t = text.trim();
        let m;
        if (t.startsWith("-")) {
            o.neg = true;
            t = t.slice(1).trim();
        }
        if (t.startsWith("|")) {
            if (!t.endsWith("|"))
                throw new Fail("operand " + text);
            o.abs = true;
            t = t.slice(1, -1).trim();
        }
        if (t === "null") {
            o.kind = "null";
            return o;
        }
        if ((m = /^l\((.*)\)$/.exec(t))) {
            const vals = m[1].split(",").map(parseImmValue);
            if (vals.length !== 1 && vals.length !== 4)
                throw new Fail("literal with " + vals.length + " values: " + text);
            o.kind = "imm";
            o.imm = vals.map((v) => v[0]);
            o.exact = vals.map((v) => v[1]);
            return o;
        }
        if ((m = /^r(\d+)(?:\.([xyzw]+))?$/.exec(t))) {
            o.kind = "reg";
            o.num = Number(m[1]);
            o.sel = parseSel(m[2]);
            return o;
        }
        if ((m = /^cb(\d+)\[(\d+)\](?:\.([xyzw]+))?$/.exec(t))) {
            o.kind = "cb";
            o.num = Number(m[1]);
            o.cbreg = Number(m[2]);
            o.sel = parseSel(m[3]);
            return o;
        }
        if ((m = /^icb\[(.+)\](?:\.([xyzw]+))?$/.exec(t))) {
            const inner = m[1].trim();
            let mi;
            if ((mi = /^(r\d+\.[xyzw])\s*\+\s*(\d+)$/.exec(inner)))
                o.index = [parseOperand(mi[1]), Number(mi[2])];
            else if (/^\d+$/.test(inner))
                o.index = [null, Number(inner)];
            else
                throw new Fail("icb index " + inner);
            o.kind = "icb";
            o.sel = parseSel(m[2]);
            return o;
        }
        if ((m = /^(vThreadIDInGroupFlattened|vThreadIDInGroup|vThreadGroupID|vThreadID)(?:\.([xyzw]+))?$/.exec(t))) {
            o.kind = "in";
            o.name = m[1];
            o.sel = parseSel(m[2]);
            return o;
        }
        if ((m = /^([tsug])(\d+)(?:\.([xyzw]+))?$/.exec(t))) {
            o.kind = { t: "tex", s: "samp", u: "uav", g: "tgsm" }[m[1]];
            o.num = Number(m[2]);
            o.sel = parseSel(m[3]);
            return o;
        }
        throw new Fail("operand " + text);
    }

    class Instr {
        constructor() {
            this.op = "";
            this.sat = false;
            this.offset = null;
            this.variant = "";
            this.dim = null;
            this.ops = [];
            this.text = "";
            this.line = 0;
        }
    }

    class Shader {
        constructor() {
            this.temps = 0;
            this.group = null;
            this.cbs = new Map();
            this.cb_members = new Map();
            this.cb_names = [];
            this.cb_slots = [];
            this.cb_bytes = new Map();
            this.samplers = [];
            this.textures = [];
            this.uavs = [];
            this.tgsm = new Map();
            this.icb = null;
            this.inputs = [];
            this.instrs = [];
            this.res_names = new Map();
            this.flags = "";
        }
    }

    function parse(textIn) {
        const sh = new Shader();
        const raw = textIn.replace(/\r/g, "").split("\n");
        let inCb = false, cbName = null;
        for (const line of raw) {
            if (!line.startsWith("//"))
                continue;
            const body = line.slice(2).trim();
            let m;
            if ((m = /^cbuffer\s+(\w+)$/.exec(body))) {
                cbName = sh.cb_names.length;
                sh.cb_names.push(m[1]);
                sh.cb_members.set(cbName, []);
                continue;
            }
            if (body === "{" && cbName !== null) {
                inCb = true;
                continue;
            }
            if (body === "}" && inCb) {
                inCb = false;
                cbName = null;
                continue;
            }
            if (inCb && body) {
                m = /^(.+?)\s+(\w+)((?:\[\d+\])*)\s*;\s*\/\/\s*Offset:\s*(\d+)\s+Size:\s*(\d+)(.*)$/.exec(body);
                if (!m)
                    throw new Fail("constant buffer member not understood: " + body);
                sh.cb_members.get(cbName).push([m[2], m[1].trim() + m[3], Number(m[4]), Number(m[5])]);
                continue;
            }
            m = /^(\S+)\s+(sampler|texture|UAV|cbuffer)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)$/.exec(body);
            if (m) {
                sh.res_names.set(m[5], [m[1], m[3]]);
                if (m[2] === "cbuffer") {
                    const mm = /^cb(\d+)$/.exec(m[5]);
                    if (!mm)
                        throw new Fail("constant buffer binding " + body);
                    sh.cb_slots.push(Number(mm[1]));
                }
            }
        }
        const lines = [];
        let i = 0;
        while (i < raw.length) {
            const line = raw[i];
            i++;
            if (line.startsWith("//") || !line.trim())
                continue;
            if (line.trim().startsWith("dcl_immediateConstantBuffer")) {
                let text = line;
                const count = (s, c) => s.split(c).length - 1;
                while (count(text, "{") !== count(text, "}")) {
                    text += " " + raw[i];
                    i++;
                }
                lines.push([i, text]);
                continue;
            }
            lines.push([i, line]);
        }
        for (const [no, line] of lines) {
            let text = line.replace(ANNOT, "").trim();
            text = text.replace(/\s+,/g, ",");
            text = text.replace(/\s+/g, " ");
            const m = /^(\S+)\s*(.*)$/.exec(text);
            const head = m[1], rest = m[2].trim();
            try {
                if (head === "cs_5_0")
                    continue;
                if (/^[a-z]s_\d_\d$/.test(head))
                    throw new Fail("not a cs_5_0 shader: " + head);
                if (head.startsWith("dcl_")) {
                    parseDcl(sh, head, rest);
                    continue;
                }
                const ins = new Instr();
                ins.text = text;
                ins.line = no;
                const mh = /^([A-Za-z0-9_]+)((?:\([^()]*\))*)$/.exec(head);
                if (!mh)
                    throw new Fail("instruction " + head);
                let name = mh[1];
                let groups = [...mh[2].matchAll(/\(([^()]*)\)/g)].map((g) => g[1]);
                if (name.endsWith("_indexable")) {
                    name = name.slice(0, -"_indexable".length);
                    if (groups.length < 2)
                        throw new Fail("indexable without dimension and type");
                    ins.dim = groups[groups.length - 2];
                    groups = groups.slice(0, -2);
                }
                if (name.endsWith("_aoffimmi")) {
                    name = name.slice(0, -"_aoffimmi".length);
                    if (groups.length !== 1)
                        throw new Fail("aoffimmi without offsets");
                    ins.offset = groups[0].split(",").map((x) => {
                        if (!/^\s*[+-]?\d+\s*$/.test(x))
                            throw new Fail("offset " + x);
                        return Number(x);
                    });
                    groups = [];
                }
                if (groups.length)
                    throw new Fail("instruction " + head);
                if (name.endsWith("_sat")) {
                    name = name.slice(0, -4);
                    ins.sat = true;
                }
                for (const v of ["_uint", "_rcpFloat"]) {
                    if (name === "resinfo" + v) {
                        name = "resinfo";
                        ins.variant = v.slice(1);
                    }
                }
                ins.op = name;
                ins.ops = splitOperands(rest).map(parseOperand);
                sh.instrs.push(ins);
            } catch (e) {
                if (e instanceof Fail)
                    throw new Fail("line " + no + ": " + e.message + "\n    " + text);
                throw e;
            }
        }
        return sh;
    }

    function parseDcl(sh, head, rest) {
        let m;
        if (head === "dcl_globalFlags") {
            sh.flags = rest;
        } else if (head === "dcl_constantbuffer") {
            m = /^(?:CB|cb)(\d+)\[(\d+)\], immediateIndexed$/.exec(rest);
            if (!m)
                throw new Fail("constant buffer declaration " + rest);
            sh.cbs.set(Number(m[1]), Number(m[2]));
        } else if (head === "dcl_sampler") {
            m = /^s(\d+), mode_default$/.exec(rest);
            if (!m)
                throw new Fail("sampler declaration " + rest);
            sh.samplers.push(Number(m[1]));
        } else if (head === "dcl_resource_texture2d") {
            m = /^\((\w+),(\w+),(\w+),(\w+)\) t(\d+)$/.exec(rest);
            if (!m || m[1] !== "float")
                throw new Fail("texture declaration " + rest);
            sh.textures.push(Number(m[5]));
        } else if (head === "dcl_uav_typed_texture2d") {
            m = /^\((\w+),(\w+),(\w+),(\w+)\) u(\d+)$/.exec(rest);
            if (!m || m[1] !== "float")
                throw new Fail("UAV declaration " + rest);
            sh.uavs.push(Number(m[5]));
        } else if (head === "dcl_input") {
            sh.inputs.push(rest);
        } else if (head === "dcl_temps") {
            if (!/^\s*[+-]?\d+\s*$/.test(rest))
                throw new Fail("temps " + rest);
            sh.temps = Number(rest);
        } else if (head === "dcl_tgsm_structured") {
            m = /^g(\d+), (\d+), (\d+)$/.exec(rest);
            if (!m)
                throw new Fail("shared memory declaration " + rest);
            sh.tgsm.set(Number(m[1]), ["structured", Number(m[2]), Number(m[3])]);
        } else if (head === "dcl_thread_group") {
            sh.group = rest.split(",").map((x) => {
                if (!/^\s*[+-]?\d+\s*$/.test(x))
                    throw new Fail("thread group " + rest);
                return Number(x);
            });
        } else if (head === "dcl_immediateConstantBuffer") {
            const rows = [...rest.matchAll(/\{\s*([^{}]*?)\s*\}/g)].map((r) => r[1]);
            sh.icb = [];
            for (const r of rows) {
                const vals = r.split(",").map(parseImmValue);
                if (vals.length !== 4)
                    throw new Fail("immediate constant buffer row " + r);
                sh.icb.push(vals);
            }
        } else {
            throw new Fail("declaration " + head);
        }
    }

    function eqList(a, b) {
        return a.length === b.length && a.every((v, i) => v === b[i]);
    }

    function swz(comps) {
        return eqList(comps, [0, 1, 2, 3]) ? "" : "." + comps.map((c) => XYZW[c]).join("");
    }

    function tname(ctx, n) {
        return { F: ["float", "vec2", "vec3", "vec4"], I: ["int", "ivec2", "ivec3", "ivec4"],
                 U: ["uint", "uvec2", "uvec3", "uvec4"], B: ["bool", "bvec2", "bvec3", "bvec4"] }[ctx][n - 1];
    }

    function floatText(bits) {
        bits >>>= 0;
        if (bits === 0)
            return "0.0";
        const e = (bits >>> 23) & 0xff;
        if (e === 0 || e === 0xff)
            return null;
        const f = floatOfBits(bits);
        for (let digits = 1; digits < 18; digits++) {
            let s = formatG(f, digits);
            if (bitsOfFloat(Number(s)) === bits) {
                if (!/[.eE]/.test(s))
                    s += ".0";
                return s;
            }
        }
        return null;
    }

    function intText(bits) {
        const v = bits & 0x80000000 ? (bits >>> 0) - 0x100000000 : bits >>> 0;
        return v === -0x80000000 ? "int(0x80000000u)" : String(v);
    }

    function uintText(bits) {
        bits >>>= 0;
        return bits < 0x10000 ? bits + "u" : hex8(bits) + "u";
    }

    function joinVec(ctx, scalars) {
        const n = scalars.length;
        if (n === 1)
            return scalars[0];
        if (scalars.every((s) => s === scalars[0]))
            return tname(ctx, n) + "(" + scalars[0] + ")";
        return tname(ctx, n) + "(" + scalars.join(", ") + ")";
    }

    function convert(expr, have, want, n) {
        if (have === want)
            return expr;
        if (have === "F")
            return (want === "I" ? "floatBitsToInt(" : "floatBitsToUint(") + expr + ")";
        if (want === "F")
            return (have === "I" ? "intBitsToFloat(" : "uintBitsToFloat(") + expr + ")";
        return tname(want, n) + "(" + expr + ")";
    }

    const numSort = (a, b) => a - b;

    class Emitter {
        constructor(sh, args) {
            this.sh = sh;
            this.args = args;
            this.out = [];
            this.depth = 1;
            this.helpers = new Set();
            this.float_literals = new Set();
            this.folded = new Set();
            this.inexact = 0;
            this.pairs = [];
            this.pair_name = new Map(); // "t,s" -> name; s is "" for none
            this.uav_used = [];
            this.cb_layout = new Map();
            this.tex_comps = new Map();
            this.barriers = 0;
        }

        static key(t, s) {
            return t + "," + (s === null ? "" : s);
        }

        selFor(o, idxs) {
            if (o.kind === "imm")
                return idxs.map((i) => (o.imm.length === 4 ? i : 0));
            if (o.sel === null)
                throw new Fail("operand without components: " + o.text);
            if (o.sel.length === 4)
                return idxs.map((i) => o.sel[i]);
            if (o.sel.length === 1)
                return idxs.map(() => o.sel[0]);
            throw new Fail("a source with " + o.sel.length + " components: " + o.text);
        }

        imm(o, comps, ctx) {
            const vals = comps.map((c) => o.imm[c]);
            const exact = comps.map((c) => o.exact[c]);
            if (ctx === "F") {
                const texts = [];
                vals.forEach((v, k) => {
                    if (!exact[k])
                        this.inexact++;
                    texts.push(floatText(v));
                });
                if (texts.every((t) => t !== null)) {
                    for (const v of vals)
                        this.float_literals.add(v >>> 0);
                    return joinVec("F", texts);
                }
                if (!exact.every(Boolean))
                    throw new Fail("a six-decimal literal that is no ordinary float: " + o.text);
                if (vals.every((v) => v < 0x00800000 || v >= 0xff800000))
                    return "intBitsToFloat(" + joinVec("I", vals.map(intText)) + ")";
                return "uintBitsToFloat(" + joinVec("U", vals.map((v) => hex8(v) + "u")) + ")";
            }
            if (!exact.every(Boolean))
                throw new Fail("a literal printed as a float is read as an integer (use the hex disassembly): " + o.text);
            if (ctx === "I")
                return joinVec("I", vals.map(intText));
            return joinVec("U", vals.map(uintText));
        }

        cbScalar(o, comp, ctx) {
            const layout = this.cb_layout.get(o.num);
            const off = o.cbreg * 16 + comp * 4;
            for (const [name, base, ncomp, moff] of layout) {
                if (moff <= off && off < moff + 4 * ncomp) {
                    let e = "cb" + o.num + "." + name;
                    if (ncomp > 1)
                        e += "." + XYZW[(off - moff) / 4 | 0];
                    return convert(e, base, ctx, 1);
                }
            }
            throw new Fail("cb" + o.num + " byte " + off + " is in no member of the buffer");
        }

        src(o, idxs, ctx) {
            const comps = this.selFor(o, idxs);
            const n = comps.length;
            let e;
            if (o.kind === "imm") {
                if (o.neg || o.abs)
                    throw new Fail("modifier on a literal");
                return this.imm(o, comps, ctx);
            }
            if (o.kind === "reg") {
                if (o.num >= this.sh.temps)
                    throw new Fail("r" + o.num + " is not declared");
                e = convert("r" + o.num + swz(comps), "F", ctx, n);
            } else if (o.kind === "cb") {
                if (!this.cb_layout.has(o.num))
                    throw new Fail("cb" + o.num + " is not declared");
                e = joinVec(ctx, comps.map((c) => this.cbScalar(o, c, ctx)));
            } else if (o.kind === "icb") {
                this.helpers.add("icb");
                const [reg, cnst] = o.index;
                const idx = reg === null ? uintText(cnst) : this.src(reg, [0], "U") + " + " + uintText(cnst);
                e = joinVec(ctx, comps.map((c) => convert("dx_icb(" + idx + ")." + XYZW[c], "U", ctx, 1)));
            } else if (o.kind === "in") {
                const g = { vThreadID: "gl_GlobalInvocationID", vThreadIDInGroup: "gl_LocalInvocationID",
                            vThreadGroupID: "gl_WorkGroupID", vThreadIDInGroupFlattened: "gl_LocalInvocationIndex" }[o.name];
                if (o.name === "vThreadIDInGroupFlattened") {
                    e = convert(joinVec("U", Array(n).fill(g)), "U", ctx, n);
                } else {
                    if (comps.some((c) => c > 2))
                        throw new Fail("component w of " + o.name);
                    e = convert(g + swz(comps), "U", ctx, n);
                }
            } else {
                throw new Fail("operand " + o.text + " cannot be read as a value");
            }
            if (o.abs) {
                if (ctx === "U")
                    throw new Fail("|x| on an unsigned operand: " + o.text);
                e = "abs(" + e + ")";
            }
            if (o.neg)
                e = "-" + e;
            return e;
        }

        maskIdxs(o) {
            if (o.kind !== "reg")
                throw new Fail("destination is not a temp: " + o.text);
            if (o.neg || o.abs)
                throw new Fail("modifier on a destination");
            const idxs = o.sel !== null ? o.sel : [0, 1, 2, 3];
            const sorted = [...new Set(idxs)].sort(numSort);
            if (!eqList(idxs, sorted))
                throw new Fail("write mask " + o.text);
            if (o.num >= this.sh.temps)
                throw new Fail("r" + o.num + " is not declared");
            return idxs;
        }

        assign(ins, dst, expr, have = "F") {
            const idxs = this.maskIdxs(dst);
            this.stmt("r" + dst.num + swz(idxs) + " = " + convert(expr, have, "F", idxs.length) + ";", ins);
        }

        stmt(text, ins = null) {
            const pad = "    ".repeat(this.depth);
            if (ins !== null && !this.args.no_annotate)
                this.out.push(pad + text + " // " + ins.text);
            else
                this.out.push(pad + text);
        }

        scan() {
            const sh = this.sh;
            const usedT = new Map(), usedU = new Set();
            const texOps = new Set(["sample_l", "ld", "resinfo", "sample", "sample_b", "sample_c", "sample_c_lz", "sample_d", "gather4"]);
            for (const ins of sh.instrs) {
                if (texOps.has(ins.op)) {
                    for (const o of ins.ops) {
                        if (o.kind === "tex") {
                            if (!sh.textures.includes(o.num))
                                throw new Fail("t" + o.num + " is not declared");
                            let s = null;
                            if (ins.op === "sample_l") {
                                const ss = ins.ops.filter((x) => x.kind === "samp");
                                if (ss.length !== 1 || !sh.samplers.includes(ss[0].num))
                                    throw new Fail("line " + ins.line + ": sampler of " + ins.text);
                                s = ss[0].num;
                            }
                            if (!usedT.has(o.num))
                                usedT.set(o.num, new Set());
                            usedT.get(o.num).add(s);
                        }
                    }
                }
                for (const o of ins.ops) {
                    if (o.kind === "uav") {
                        if (!sh.uavs.includes(o.num))
                            throw new Fail("u" + o.num + " is not declared");
                        usedU.add(o.num);
                    }
                }
            }
            for (const t of [...usedT.keys()].sort(numSort)) {
                const ss = [...usedT.get(t)].filter((x) => x !== null).sort(numSort);
                for (const s of (ss.length ? ss : [null])) {
                    this.pairs.push([t, s]);
                    this.pair_name.set(Emitter.key(t, s), s === null ? "t" + t : "t" + t + "_s" + s);
                }
            }
            this.uav_used = [...usedU].sort(numSort);
            for (const [index, regs] of [...sh.cbs.entries()].sort((a, b) => a[0] - b[0])) {
                if (!sh.cb_slots.includes(index) || sh.cb_slots.length !== sh.cb_names.length)
                    throw new Fail("cb" + index + " has no reflection data");
                const layout = [];
                for (const [name, typ, off, size] of sh.cb_members.get(sh.cb_slots.indexOf(index))) {
                    const m = /^(float|int|uint|bool|dword)([234])?$/.exec(typ);
                    if (!m)
                        throw new Fail("constant buffer member type " + typ + " " + name);
                    const base = { float: "F", int: "I", uint: "U", bool: "U", dword: "U" }[m[1]];
                    const ncomp = Number(m[2] || 1);
                    if (size !== 4 * ncomp || off % 4)
                        throw new Fail("constant buffer member " + name + ": size or offset");
                    const gname = /^[A-Za-z_]\w*$/.test(name) && !GLSL_WORDS.has(name) && !name.startsWith("gl_") &&
                        !name.includes("__") ? name : "m" + off;
                    layout.push([gname, base, ncomp, off]);
                }
                const extent = Math.max(...layout.map(([, , n, off]) => off + 4 * n), regs * 16);
                sh.cb_bytes.set(index, Math.floor((extent + 15) / 16) * 16);
                this.cb_layout.set(index, layout);
            }
        }

        sampled(t, s) {
            const k = Emitter.key(t, s);
            if (this.pair_name.has(k))
                return this.pair_name.get(k);
            throw new Fail("t" + t + " with s" + (s === null ? "None" : s) + " is not bound");
        }

        anySamplerOf(t) {
            const items = [];
            for (const [t2, s] of this.pairs)
                items.push([t2, s === null ? -1 : s, this.pair_name.get(Emitter.key(t2, s))]);
            items.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
            for (const [tt, , name] of items)
                if (tt === t)
                    return name;
            throw new Fail("t" + t + " is not bound");
        }

        uavFormat(u) {
            const f = this.args.formats;
            if (Object.prototype.hasOwnProperty.call(f, "u" + u))
                return f["u" + u];
            return Object.prototype.hasOwnProperty.call(f, "*") ? f["*"] : null;
        }

        emitInstr(ins) {
            const op = ins.op, o = ins.ops;
            const f = this["i_" + op];
            if (typeof f !== "function" || !Object.prototype.hasOwnProperty.call(Emitter.prototype, "i_" + op))
                throw new Fail("instruction " + op + " is not handled");
            const satOk = ["add", "mul", "mad", "mov", "div", "min", "max", "dp2", "dp3", "dp4", "exp", "log", "sqrt", "rsq", "frc", "movc"];
            if (ins.sat && !satOk.includes(op))
                throw new Fail("_sat on " + op);
            f.call(this, ins, o);
        }

        sat(ins, e) {
            return ins.sat ? "clamp(" + e + ", 0.0, 1.0)" : e;
        }

        need(ins, n) {
            if (ins.ops.length !== n)
                throw new Fail(ins.op + " with " + ins.ops.length + " operands");
        }

        floatOp(ins, template, nsrc) {
            this.need(ins, 1 + nsrc);
            const idxs = this.maskIdxs(ins.ops[0]);
            const a = ins.ops.slice(1).map((x) => this.src(x, idxs, "F"));
            this.assign(ins, ins.ops[0], this.sat(ins, fmt(template, a)));
        }

        i_mov(ins) { this.floatOp(ins, "%s", 1); }
        i_add(ins) { this.floatOp(ins, "%s + %s", 2); }
        i_mul(ins) { this.floatOp(ins, "%s * %s", 2); }
        i_div(ins) { this.floatOp(ins, "%s / %s", 2); }
        i_mad(ins) { this.floatOp(ins, "%s * %s + %s", 3); }
        i_min(ins, o) {
            this.need(ins, 3);
            const idxs = this.maskIdxs(o[0]);
            const a = o.slice(1).map((x) => this.src(x, idxs, "F"));
            this.assign(ins, o[0], this.sat(ins, "min(" + a[1] + ", " + a[0] + ")"));
        }
        i_max(ins) { this.floatOp(ins, "max(%s, %s)", 2); }
        i_exp(ins) { this.floatOp(ins, "exp2(%s)", 1); }
        i_log(ins) { this.floatOp(ins, "log2(%s)", 1); }
        i_sqrt(ins) { this.floatOp(ins, "sqrt(%s)", 1); }
        i_rsq(ins) { this.floatOp(ins, "inversesqrt(%s)", 1); }
        i_frc(ins) { this.floatOp(ins, "fract(%s)", 1); }
        i_round_ni(ins) { this.floatOp(ins, "floor(%s)", 1); }
        i_round_pi(ins) { this.floatOp(ins, "ceil(%s)", 1); }
        i_round_z(ins) { this.floatOp(ins, "trunc(%s)", 1); }
        i_round_ne(ins) { this.floatOp(ins, "roundEven(%s)", 1); }

        dot(ins, n) {
            this.need(ins, 3);
            const idxs = this.maskIdxs(ins.ops[0]);
            const r = [...Array(n).keys()];
            const a = this.src(ins.ops[1], r, "F");
            const b = this.src(ins.ops[2], r, "F");
            const e = this.sat(ins, "dot(" + a + ", " + b + ")");
            this.assign(ins, ins.ops[0], idxs.length === 1 ? e : tname("F", idxs.length) + "(" + e + ")");
        }
        i_dp2(ins) { this.dot(ins, 2); }
        i_dp3(ins) { this.dot(ins, 3); }
        i_dp4(ins) { this.dot(ins, 4); }

        compare(ins, ctx, scalarOp, vectorFn) {
            this.need(ins, 3);
            const idxs = this.maskIdxs(ins.ops[0]);
            const a = this.src(ins.ops[1], idxs, ctx), b = this.src(ins.ops[2], idxs, ctx);
            this.helpers.add("mask" + idxs.length);
            const e = idxs.length === 1 ? "dx_mask(" + a + " " + scalarOp + " " + b + ")" : "dx_mask(" + vectorFn + "(" + a + ", " + b + "))";
            this.assign(ins, ins.ops[0], e, "U");
        }
        i_lt(ins) { this.compare(ins, "F", "<", "lessThan"); }
        i_ge(ins) { this.compare(ins, "F", ">=", "greaterThanEqual"); }
        i_eq(ins) { this.compare(ins, "F", "==", "equal"); }
        i_ne(ins) { this.compare(ins, "F", "!=", "notEqual"); }
        i_ieq(ins) { this.compare(ins, "I", "==", "equal"); }
        i_ine(ins) { this.compare(ins, "I", "!=", "notEqual"); }
        i_ilt(ins) { this.compare(ins, "I", "<", "lessThan"); }
        i_ige(ins) { this.compare(ins, "I", ">=", "greaterThanEqual"); }
        i_ult(ins) { this.compare(ins, "U", "<", "lessThan"); }
        i_uge(ins) { this.compare(ins, "U", ">=", "greaterThanEqual"); }

        uintOp(ins, template, nsrc) {
            this.need(ins, 1 + nsrc);
            const idxs = this.maskIdxs(ins.ops[0]);
            const a = ins.ops.slice(1).map((x) => this.src(x, idxs, "U"));
            this.assign(ins, ins.ops[0], fmt(template, a), "U");
        }
        i_and(ins) { this.uintOp(ins, "%s & %s", 2); }
        i_or(ins) { this.uintOp(ins, "%s | %s", 2); }
        i_xor(ins) { this.uintOp(ins, "%s ^ %s", 2); }
        i_not(ins) { this.uintOp(ins, "~%s", 1); }
        i_iadd(ins) { this.uintOp(ins, "%s + %s", 2); }
        i_imad(ins) { this.uintOp(ins, "%s * %s + %s", 3); }
        i_ineg(ins) { this.uintOp(ins, "-%s", 1); }
        i_umin(ins) { this.uintOp(ins, "min(%s, %s)", 2); }
        i_umax(ins) { this.uintOp(ins, "max(%s, %s)", 2); }

        i_imul(ins, o) {
            this.need(ins, 4);
            if (o[0].kind !== "null")
                throw new Fail("imul with a high half");
            const idxs = this.maskIdxs(o[1]);
            this.assign(ins, o[1], this.src(o[2], idxs, "U") + " * " + this.src(o[3], idxs, "U"), "U");
        }

        shift(ins, ctx, sym) {
            this.need(ins, 3);
            const idxs = this.maskIdxs(ins.ops[0]);
            const n = idxs.length;
            const a = this.src(ins.ops[1], idxs, ctx);
            const cnt = ins.ops[2];
            let b;
            if (cnt.kind === "imm") {
                const comps = this.selFor(cnt, idxs);
                const vals = comps.map((c) => cnt.imm[c] & 31);
                b = joinVec(ctx === "U" ? "U" : "I", vals.map((v) => (ctx === "U" ? v + "u" : String(v))));
            } else {
                b = "(" + this.src(cnt, idxs, "U") + " & 31u)";
                if (ctx === "I")
                    b = tname("I", n) + b;
            }
            this.assign(ins, ins.ops[0], a + " " + sym + " " + b, ctx);
        }
        i_ishl(ins) { this.shift(ins, "U", "<<"); }
        i_ushr(ins) { this.shift(ins, "U", ">>"); }
        i_ishr(ins) { this.shift(ins, "I", ">>"); }

        foldNote(o, idxs, signed) {
            if (o.kind === "imm") {
                for (const c of this.selFor(o, idxs)) {
                    let v = o.imm[c] >>> 0;
                    if (signed && (v & 0x80000000))
                        v -= 0x100000000;
                    this.folded.add(bitsOfFloat(v));
                }
            }
        }
        i_itof(ins, o) {
            this.need(ins, 2);
            const idxs = this.maskIdxs(o[0]);
            this.foldNote(o[1], idxs, true);
            this.assign(ins, o[0], tname("F", idxs.length) + "(" + this.src(o[1], idxs, "I") + ")");
        }
        i_utof(ins, o) {
            this.need(ins, 2);
            const idxs = this.maskIdxs(o[0]);
            this.foldNote(o[1], idxs, false);
            this.assign(ins, o[0], tname("F", idxs.length) + "(" + this.src(o[1], idxs, "U") + ")");
        }
        i_ftou(ins, o) {
            this.need(ins, 2);
            const idxs = this.maskIdxs(o[0]);
            this.helpers.add("ftou" + idxs.length);
            this.assign(ins, o[0], "dx_ftou(" + this.src(o[1], idxs, "F") + ")", "U");
        }
        i_ftoi(ins, o) {
            this.need(ins, 2);
            const idxs = this.maskIdxs(o[0]);
            this.helpers.add("ftoi" + idxs.length);
            this.assign(ins, o[0], "dx_ftoi(" + this.src(o[1], idxs, "F") + ")", "I");
        }
        i_movc(ins, o) {
            this.need(ins, 4);
            const idxs = this.maskIdxs(o[0]);
            const n = idxs.length;
            const c = this.src(o[1], idxs, "U");
            const a = this.src(o[2], idxs, "F"), b = this.src(o[3], idxs, "F");
            const cond = n === 1 ? c + " != 0u" : "notEqual(" + c + ", " + tname("U", n) + "(0u))";
            this.assign(ins, o[0], this.sat(ins, "mix(" + b + ", " + a + ", " + cond + ")"));
        }
        i_ubfe(ins, o) {
            this.need(ins, 4);
            const idxs = this.maskIdxs(o[0]);
            this.helpers.add("ubfe" + idxs.length);
            this.assign(ins, o[0], "dx_ubfe(" + o.slice(1).map((x) => this.src(x, idxs, "U")).join(", ") + ")", "U");
        }
        i_bfi(ins, o) {
            this.need(ins, 5);
            const idxs = this.maskIdxs(o[0]);
            this.helpers.add("bfi" + idxs.length);
            this.assign(ins, o[0], "dx_bfi(" + o.slice(1).map((x) => this.src(x, idxs, "U")).join(", ") + ")", "U");
        }

        texResult(ins, dst, tex, call) {
            const idxs = this.maskIdxs(dst);
            if (tex.sel === null || tex.sel.length !== 4)
                throw new Fail("texture swizzle " + tex.text);
            const comps = idxs.map((i) => tex.sel[i]);
            if (!this.tex_comps.has(tex.num))
                this.tex_comps.set(tex.num, new Set());
            for (const c of comps)
                this.tex_comps.get(tex.num).add(c);
            this.assign(ins, dst, call + swz(comps));
        }
        i_sample_l(ins, o) {
            this.need(ins, 5);
            const [dst, coord, tex, samp, lod] = o;
            if (tex.kind !== "tex" || samp.kind !== "samp" || ins.dim !== "texture2d")
                throw new Fail("sample_l operands");
            const name = this.sampled(tex.num, samp.num);
            const uv = this.src(coord, [0, 1], "F");
            const l = this.src(lod, [0], "F");
            let call;
            if (ins.offset !== null) {
                if (!ins.offset.every((v) => v >= -8 && v <= 7))
                    throw new Fail("texel offset out of range");
                call = "textureLodOffset(" + name + ", " + uv + ", " + l + ", ivec2(" + ins.offset[0] + ", " + ins.offset[1] + "))";
            } else {
                call = "textureLod(" + name + ", " + uv + ", " + l + ")";
            }
            this.texResult(ins, dst, tex, call);
        }
        i_ld(ins, o) {
            this.need(ins, 3);
            const [dst, addr, tex] = o;
            if (tex.kind !== "tex" || ins.dim !== "texture2d")
                throw new Fail("ld of something that is no 2D texture");
            this.helpers.add("ld_t" + tex.num);
            let p = this.src(addr, [0, 1], "I");
            if (ins.offset !== null)
                p = p + " + ivec2(" + ins.offset[0] + ", " + ins.offset[1] + ")";
            const lod = this.src(addr, [3], "I");
            this.texResult(ins, dst, tex, "dx_ld_t" + tex.num + "(" + p + ", " + lod + ")");
        }
        i_resinfo(ins, o) {
            this.need(ins, 3);
            const [dst, mip, res] = o;
            const idxs = this.maskIdxs(dst);
            if (res.sel === null || res.sel.length !== 4)
                throw new Fail("resinfo swizzle " + res.text);
            const comps = idxs.map((i) => res.sel[i]);
            let size, levels;
            if (res.kind === "tex") {
                size = "textureSize(" + this.anySamplerOf(res.num) + ", " + this.src(mip, [0], "I") + ")";
                levels = "textureQueryLevels(" + this.anySamplerOf(res.num) + ")";
            } else if (res.kind === "uav") {
                if (!(mip.kind === "imm" && mip.imm[0] === 0))
                    throw new Fail("resinfo of a UAV at a mip level that is not the literal 0");
                size = "imageSize(u" + res.num + ")";
                levels = null;
            } else {
                throw new Fail("resinfo of " + res.text);
            }
            const ctx = ins.variant === "uint" ? "U" : "F";
            let e;
            if (comps.every((c) => c < 2)) {
                const sz = !eqList(comps, [0, 1]) ? size + swz(comps) : size;
                if (ins.variant === "rcpFloat")
                    e = "1.0 / " + tname("F", comps.length) + "(" + sz + ")";
                else
                    e = tname(ctx, comps.length) + "(" + sz + ")";
            } else {
                const parts = [];
                for (const c of comps) {
                    if (c < 2) {
                        const v = size + "." + XYZW[c];
                        parts.push(ins.variant === "rcpFloat" ? "1.0 / float(" + v + ")" : tname(ctx, 1) + "(" + v + ")");
                    } else if (c === 2) {
                        parts.push(ctx === "U" ? "0u" : "0.0");
                    } else {
                        if (levels === null)
                            throw new Fail("mip count of a UAV");
                        parts.push(tname(ctx, 1) + "(" + levels + ")");
                    }
                }
                e = joinVec(ctx, parts);
            }
            this.assign(ins, dst, e, ctx);
        }
        i_store_uav_typed(ins, o) {
            this.need(ins, 3);
            const [dst, addr, val] = o;
            if (dst.kind !== "uav" || dst.sel === null || !eqList(dst.sel, [0, 1, 2, 3]))
                throw new Fail("store_uav_typed destination " + dst.text);
            const p = "ivec2(" + this.src(addr, [0, 1], "U") + ")";
            const v = this.src(val, [0, 1, 2, 3], "F");
            if (this.args.no_store_guard) {
                this.stmt("imageStore(u" + dst.num + ", " + p + ", " + v + ");", ins);
            } else {
                this.helpers.add("store_u" + dst.num);
                this.stmt("dx_store_u" + dst.num + "(" + p + ", " + v + ");", ins);
            }
        }
        tgsmOf(o) {
            if (o.kind !== "tgsm" || !this.sh.tgsm.has(o.num))
                throw new Fail("structured access to something that is no thread-group shared memory: " + o.text);
            return this.sh.tgsm.get(o.num);
        }
        i_ld_structured(ins, o) {
            this.need(ins, 4);
            const [dst, index, offset, mem] = o;
            this.tgsmOf(mem);
            const idxs = this.maskIdxs(dst);
            if (mem.sel === null || mem.sel.length !== 4)
                throw new Fail("ld_structured swizzle " + mem.text);
            this.helpers.add("g" + mem.num);
            const i = this.src(index, [0], "U"), off = this.src(offset, [0], "U");
            const parts = idxs.map((k) => "dx_g" + mem.num + "_load(" + i + ", " + off + ", " + mem.sel[k] + "u)");
            this.assign(ins, dst, joinVec("U", parts), "U");
        }
        i_store_structured(ins, o) {
            this.need(ins, 4);
            const [mem, index, offset, val] = o;
            this.tgsmOf(mem);
            const mask = mem.sel !== null ? mem.sel : [0, 1, 2, 3];
            if (!eqList(mask, [...new Set(mask)].sort(numSort)))
                throw new Fail("store_structured mask " + mem.text);
            this.helpers.add("g" + mem.num);
            const i = this.src(index, [0], "U"), off = this.src(offset, [0], "U");
            const vals = this.src(val, mask, "U");
            const n = mask.length;
            if (n === 1) {
                this.stmt("dx_g" + mem.num + "_store(" + i + ", " + off + ", " + mask[0] + "u, " + vals + ");", ins);
                return;
            }
            this.stmt("{ " + tname("U", n) + " v = " + vals + "; uint i = " + i + "; uint o = " + off + "; " +
                      mask.map((k, j) => "dx_g" + mem.num + "_store(i, o, " + k + "u, v." + XYZW[j] + ");").join(" ") + " }", ins);
        }
        i_sync_g_t(ins) {
            this.need(ins, 0);
            if (this.depth !== 1)
                throw new Fail("sync_g_t inside flow control");
            this.barriers++;
            this.stmt("barrier();", ins);
        }
        i_if_nz(ins, o) {
            this.need(ins, 1);
            this.stmt("if (" + this.src(o[0], [0], "U") + " != 0u) {", ins);
            this.depth++;
        }
        i_if_z(ins, o) {
            this.need(ins, 1);
            this.stmt("if (" + this.src(o[0], [0], "U") + " == 0u) {", ins);
            this.depth++;
        }
        i_else() {
            if (this.depth < 2)
                throw new Fail("else without if");
            this.depth--;
            this.stmt("} else {");
            this.depth++;
        }
        i_endif() {
            if (this.depth < 2)
                throw new Fail("endif without if");
            this.depth--;
            this.stmt("}");
        }
        i_ret(ins) {
            if (this.depth === 1 && ins === this.sh.instrs[this.sh.instrs.length - 1])
                return;
            if (this.sh.instrs.some((x) => x.op === "sync_g_t"))
                throw new Fail("ret before the end of a shader with sync_g_t");
            this.stmt("return;", ins);
        }

        helperText() {
            const h = [];
            const sh = this.sh;
            const V = tname;
            const perComponent = (name, ret, argtypes, n) => {
                const args = argtypes.map((t, i) => V(t, n) + " a" + i).join(", ");
                const calls = [...Array(n).keys()].map((c) => name + "(" + argtypes.map((_, i) => "a" + i + "." + XYZW[c]).join(", ") + ")").join(", ");
                return V(ret, n) + " " + name + "(" + args + ") { return " + V(ret, n) + "(" + calls + "); }";
            };
            const has = (p) => [1, 2, 3, 4].some((n) => this.helpers.has(p + n));
            for (const n of [1, 2, 3, 4]) {
                if (this.helpers.has("mask" + n)) {
                    if (n === 1)
                        h.push("uint dx_mask(bool b) { return b ? 0xffffffffu : 0u; }");
                    else
                        h.push(V("U", n) + " dx_mask(" + V("B", n) + " b) { return mix(" + V("U", n) + "(0u), " + V("U", n) + "(0xffffffffu), b); }");
                }
            }
            if (has("ftou")) {
                h.push("// ftou as D3D defines it: toward zero, NaN and negatives 0, too large 0xffffffff");
                h.push("uint dx_ftou(float f) { return f >= 4294967296.0 ? 0xffffffffu : (f > 0.0 ? uint(f) : 0u); }");
                for (const n of [2, 3, 4])
                    if (this.helpers.has("ftou" + n))
                        h.push(perComponent("dx_ftou", "U", ["F"], n));
            }
            if (has("ftoi")) {
                h.push("// ftoi as D3D defines it: toward zero, NaN 0, clamped to the int range");
                h.push("int dx_ftoi(float f) { return f >= 2147483648.0 ? 2147483647 : (f <= -2147483648.0 ? int(0x80000000u) : " +
                       "(f == f ? int(f) : 0)); }");
                for (const n of [2, 3, 4])
                    if (this.helpers.has("ftoi" + n))
                        h.push(perComponent("dx_ftoi", "I", ["F"], n));
            }
            if (has("ubfe")) {
                h.push("// ubfe dest, width, offset, src (D3D11.3 functional specification 22.14.4)");
                h.push("uint dx_ubfe(uint width, uint offset, uint v)");
                h.push("{");
                h.push("    width &= 31u;");
                h.push("    offset &= 31u;");
                h.push("    if (width == 0u) return 0u;");
                h.push("    if (width + offset < 32u) return (v << (32u - (width + offset))) >> (32u - width);");
                h.push("    return v >> offset;");
                h.push("}");
                for (const n of [2, 3, 4])
                    if (this.helpers.has("ubfe" + n))
                        h.push(perComponent("dx_ubfe", "U", ["U", "U", "U"], n));
            }
            if (has("bfi")) {
                h.push("// bfi dest, width, offset, src2, src3 (D3D11.3 functional specification 22.14.2)");
                h.push("uint dx_bfi(uint width, uint offset, uint ins, uint base)");
                h.push("{");
                h.push("    width &= 31u;");
                h.push("    offset &= 31u;");
                h.push("    uint mask = ((1u << width) - 1u) << offset;");
                h.push("    return ((ins << offset) & mask) | (base & ~mask);");
                h.push("}");
                for (const n of [2, 3, 4])
                    if (this.helpers.has("bfi" + n))
                        h.push(perComponent("dx_bfi", "U", ["U", "U", "U", "U"], n));
            }
            if (this.helpers.has("icb")) {
                h.push("// the immediate constant buffer; an index past its end reads 0, as in D3D");
                h.push("uvec4 dx_icb(uint i) { return i < " + sh.icb.length + "u ? icb[i] : uvec4(0u); }");
            }
            for (const t of sh.textures) {
                if (this.helpers.has("ld_t" + t)) {
                    const name = this.anySamplerOf(t);
                    h.push("// ld on t" + t + ": a coordinate or a mip level outside the texture reads 0, as in D3D");
                    h.push("vec4 dx_ld_t" + t + "(ivec2 p, int lod)");
                    h.push("{");
                    h.push("    if (uint(lod) >= uint(textureQueryLevels(" + name + "))) return vec4(0.0);");
                    h.push("    if (any(greaterThanEqual(uvec2(p), uvec2(textureSize(" + name + ", lod))))) return vec4(0.0);");
                    h.push("    return texelFetch(" + name + ", p, lod);");
                    h.push("}");
                }
            }
            for (const u of sh.uavs) {
                if (this.helpers.has("store_u" + u)) {
                    h.push("// a store outside u" + u + " is dropped, as in D3D");
                    h.push("void dx_store_u" + u + "(ivec2 p, vec4 v)");
                    h.push("{");
                    h.push("    if (all(lessThan(uvec2(p), uvec2(imageSize(u" + u + "))))) imageStore(u" + u + ", p, v);");
                    h.push("}");
                }
            }
            for (const [g, [, stride, count]] of [...sh.tgsm.entries()].sort((a, b) => a[0] - b[0])) {
                if (this.helpers.has("g" + g)) {
                    const words = Math.floor(stride / 4);
                    h.push("// g" + g + ": " + count + " structures of " + stride + " bytes; word k at byte offset `offset` of structure `index`.");
                    h.push("// An access outside the memory reads 0 and writes nothing");
                    h.push("uint dx_g" + g + "_load(uint index, uint offset, uint k)");
                    h.push("{");
                    h.push("    uint w = (offset >> 2) + k;");
                    h.push("    return index < " + count + "u && w < " + words + "u ? g" + g + "[index * " + words + "u + w] : 0u;");
                    h.push("}");
                    h.push("void dx_g" + g + "_store(uint index, uint offset, uint k, uint v)");
                    h.push("{");
                    h.push("    uint w = (offset >> 2) + k;");
                    h.push("    if (index < " + count + "u && w < " + words + "u) g" + g + "[index * " + words + "u + w] = v;");
                    h.push("}");
                }
            }
            return h;
        }

        run() {
            const sh = this.sh;
            if (sh.group === null)
                throw new Fail("no dcl_thread_group");
            this.scan();
            for (const ins of sh.instrs) {
                try {
                    this.emitInstr(ins);
                } catch (e) {
                    if (e instanceof Fail)
                        throw new Fail("line " + ins.line + ": " + e.message + "\n    " + ins.text);
                    throw e;
                }
            }
            if (this.depth !== 1)
                throw new Fail("if without endif");
            const body = this.out;
            let number = 0;
            const decl = [], meta = [];
            for (const index of [...sh.cbs.keys()].sort(numSort)) {
                const layout = this.cb_layout.get(index);
                const members = layout.map(([name, base, n, off]) => name + ":" + tname(base, n) + "@" + off).join(" ");
                meta.push("//@bind " + number + " block cb" + index + " " + sh.cb_bytes.get(index) + " " + members);
                decl.push("layout(set = 0, binding = " + number + ", std140) uniform Cb" + index + " {");
                for (const [name, base, n, off] of layout)
                    decl.push("    layout(offset = " + off + ") " + tname(base, n) + " " + name + ";");
                decl.push("} cb" + index + ";");
                number++;
            }
            number = Math.max(number, 1);
            for (const [t, s] of this.pairs) {
                const name = this.pair_name.get(Emitter.key(t, s));
                const rn = sh.res_names.get("t" + t) || ["", ""];
                meta.push("//@bind " + number + " sampled t" + t + " " + (s !== null ? "s" + s : "-"));
                decl.push("layout(set = 0, binding = " + number + ") uniform sampler2D " + name + "; // " + rn[0] + " (" + rn[1] + ")" +
                          (s !== null ? "" : ", read with texelFetch only"));
                number++;
            }
            for (const u of this.uav_used) {
                const f = this.uavFormat(u);
                const rn = sh.res_names.get("u" + u) || ["", ""];
                meta.push("//@bind " + number + " storage u" + u + " " + (f || "-"));
                decl.push("layout(set = 0, binding = " + number + (f ? ", " + f : "") + ") uniform writeonly image2D u" + u + "; // " + rn[0] + " (" + rn[1] + ")");
                number++;
            }
            for (const [g, [, stride, count]] of [...sh.tgsm.entries()].sort((a, b) => a[0] - b[0])) {
                meta.push("//@shared g" + g + " " + Math.floor(stride / 4) * count + " words (" + count + " structures of " + stride + " bytes)");
                decl.push("shared uint g" + g + "[" + Math.floor(stride / 4) * count + "];");
            }
            if (sh.icb !== null) {
                if (!sh.icb.every((row) => row.every((v) => v[1])))
                    throw new Fail("the immediate constant buffer is printed as floats (use the hex disassembly)");
                const rows = sh.icb.map((row) => "uvec4(" + row.map((v) => hex8(v[0]) + "u").join(", ") + ")");
                decl.push("const uvec4 icb[" + rows.length + "] = uvec4[" + rows.length + "](");
                rows.forEach((r, k) => decl.push("    " + r + (k + 1 < rows.length ? "," : "")));
                decl.push(");");
            }
            const base = (p) => String(p).split(/[\\/]/).pop();
            const head = ["#version 450",
                "// " + base(this.args.output || "-") + " - translated from " + base(this.args.input) + " by tools/dxbc2glsl.py. Do not edit: translate again.",
                "// Third-party shader code (Lossless Scaling): private, stays in this folder.",
                "//@source " + base(this.args.input),
                "//@literals " + (this.inexact === 0 ? "exact" : "DECIMAL: " + this.inexact + " float literals have six decimals only"),
                "//@instructions " + sh.instrs.length,
                "//@group " + sh.group.join(" "),
                "//@temps " + sh.temps];
            head.push(...meta);
            head.push("//@barriers " + this.barriers);
            head.push("//@floats " + [...this.float_literals].sort(numSort).map((b) => (b >>> 0).toString(16).padStart(8, "0")).join(" "));
            head.push("//@folded " + [...this.folded].sort(numSort).map((b) => (b >>> 0).toString(16).padStart(8, "0")).join(" "));
            head.push("layout(local_size_x = " + sh.group[0] + ", local_size_y = " + sh.group[1] + ", local_size_z = " + sh.group[2] + ") in;");
            const text = head.concat(decl, [""], this.helperText(), ["", "void main()", "{"]);
            for (let k = 0; k < sh.temps; k += 8) {
                const names = [];
                for (let j = k; j < Math.min(k + 8, sh.temps); j++)
                    names.push("r" + j);
                text.push("    vec4 " + names.join(", ") + ";");
            }
            return text.concat(body, ["}", ""]).join("\n");
        }
    }

    const KNOWN_FORMATS = ["rgba8", "rgba16f", "rg16f", "r16f", "r8", "rg8", "r32f", "rgba32f", "rg32f", "rgb10_a2"];

    /* dxbc2glsl.py <input> -o <output> --uav-format <formats>: the GLSL text of a disassembly */
    function translate(asmText, opts) {
        const args = { input: opts.input, output: opts.output || null, no_store_guard: !!opts.noStoreGuard,
                       no_annotate: !!opts.noAnnotate, formats: {} };
        for (const part of (opts.uavFormat || "").split(",").filter(Boolean)) {
            const at = part.indexOf("=");
            if (at >= 0)
                args.formats[part.slice(0, at)] = part.slice(at + 1);
            else
                args.formats["*"] = part;
        }
        for (const v of Object.values(args.formats))
            if (!KNOWN_FORMATS.includes(v))
                throw new Fail("image format " + v + " is not known");
        const sh = parse(asmText);
        return new Emitter(sh, args).run();
    }

    return { Fail, asmOfDxbc, translate, formatG, floatText };
});
