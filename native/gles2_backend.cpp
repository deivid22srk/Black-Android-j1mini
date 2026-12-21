// The title's Direct3D 8 calls drawn with OpenGL ES 2.0, for the Galaxy J1 mini (Mali-400, no Vulkan).
// Milestone M2 skeleton: the same gpu::Backend surface native/vulkan.cpp implements, behind the same
// interface, so src/d3d and the render thread do not know which backend they got. What is real here:
// the EGL context through SDL, FBO render targets, Clear/Copy/Present/Sync, the D3D8 fixed state
// (blend, depth, stencil, cull, scissor, colour mask), guest textures with a byte budget, the gamma
// LUT, the ImGui overlay and the touch skin. What is a stub, logged as such: HLSL to GLSL ES 1.00
// translation (draws fall back to a flat shader so the state and geometry path still runs), shadow
// depth sampling, 3D textures, the screen filters/FXAA/HDR of the present blit, and the late
// read-back ring (SyncLate is synchronous here: correct, slower). See M2-BACKEND-GLES2.md.
//
// Threading: Init runs on the title's thread, every other call on the render thread
// (src/d3d/render_thread.cpp). The context is made current at the top of each entry point instead of
// trusting which thread SDL left it on.
#include <SDL3/SDL.h>
#include <android/log.h>
#include <SDL3/SDL_opengles2.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <regex>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#include <dxgiformat.h>
#include <imgui.h>
#include <backends/imgui_impl_opengl3.h>

#include "app/app.h"
#include "common/aspect.h"
#include "common/options.h"
#include "core/log.h"
#include "d3d/gpu_frame.h"
#include "game/effects.h"
#include "gpu/backend.h"
#include "gpu/shaders.h"

#include <SPIRV/GlslangToSpv.h>
#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <spirv_glsl.hpp>
#include "gpu/texture.h"
#include "gpu/vertex.h"
#include "host.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

// M4: our instrumentation must not depend on the SDK log filter. In release
// (NDEBUG) logx::Write drops Info/Warn, and the CMake patch that was meant to
// lift that silently failed to match in CI (full-8: backend alive, zero
// gles2: lines). Every log in this file goes straight to logcat instead.
#undef LOGI
#undef LOGW
#undef LOGE
#undef LOG_FIRST
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BLACK", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "BLACK", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "BLACK", __VA_ARGS__)
#define LOG_FIRST(n, ...)                                                  \
    do {                                                                   \
        static std::atomic<int> _c{0};                                     \
        if (_c.fetch_add(1, std::memory_order_relaxed) < (n)) LOGI(__VA_ARGS__); \
    } while (0)

namespace gpu {

namespace {

// the J1 mini's budgets (M2-BACKEND-GLES2.md): one dynamic buffer ring instead of 32 MB x 3 frames,
// a hard byte ceiling on the texture cache, render targets capped well under the 480x800 panel
constexpr uint32_t kUploadSize = 4u << 20;
constexpr size_t kTextureBudget = 96u << 20;
constexpr uint32_t kMaxTextureDim = 512;   // guest textures larger than this are box-downscaled on upload
constexpr uint32_t kMaxTargetDim = 800;    // no target is rendered wider/taller than the panel's long side
constexpr float kRenderScaleCap = 0.50f;   // M5 full-36: 640x480 renders at 320x240 (was 0.67/429x322);
// gameplay draw was ~265ms with gldraw 82-120ms on the Mali-400 fillrate wall, 44% fewer pixels

// ---- the console's values as GL's (same tables as vulkan.cpp, GL enums instead of Vk)

float Bits(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

void Color(uint32_t argb, float* o) {
    o[0] = ((argb >> 16) & 255) / 255.0f;
    o[1] = ((argb >> 8) & 255) / 255.0f;
    o[2] = (argb & 255) / 255.0f;
    o[3] = (argb >> 24) / 255.0f;
}

GLenum Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return GL_ZERO;
        case 1: return GL_ONE;
        case 0x300: return alpha ? GL_SRC_ALPHA : GL_SRC_COLOR;
        case 0x301: return alpha ? GL_ONE_MINUS_SRC_ALPHA : GL_ONE_MINUS_SRC_COLOR;
        case 0x302: return GL_SRC_ALPHA;
        case 0x303: return GL_ONE_MINUS_SRC_ALPHA;
        case 0x304: return GL_DST_ALPHA;
        case 0x305: return GL_ONE_MINUS_DST_ALPHA;
        case 0x306: return alpha ? GL_DST_ALPHA : GL_DST_COLOR;
        case 0x307: return alpha ? GL_ONE_MINUS_DST_ALPHA : GL_ONE_MINUS_DST_COLOR;
        case 0x308: return alpha ? GL_ONE : GL_SRC_ALPHA_SATURATE;
        case 0x8001: return GL_CONSTANT_COLOR;
        case 0x8002: return GL_ONE_MINUS_CONSTANT_COLOR;
        case 0x8003: return GL_CONSTANT_ALPHA;
        case 0x8004: return GL_ONE_MINUS_CONSTANT_ALPHA;
        default: return GL_ONE;
    }
}

GLenum BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return GL_FUNC_SUBTRACT;
        case 0x800B: return GL_FUNC_REVERSE_SUBTRACT;
        // GL_MIN/GL_MAX are EXT_blend_minmax in ES2, not core: fall back to ADD and say so once
        case 0x8007:
        case 0x8008: {
            static bool logged = false;
            if (!logged) { logged = true; LOGW("gles2: blend MIN/MAX not in core ES2, using ADD"); }
            return GL_FUNC_ADD;
        }
        default: return GL_FUNC_ADD;
    }
}

// D3DCMP_NEVER 0x200 to ALWAYS 0x207: GL's compare order is the same, and the shaders take the same numbers
uint32_t CmpIndex(uint32_t v) { return v >= 0x200 && v <= 0x207 ? v - 0x200 : 7; }
GLenum Cmp(uint32_t v) {
    static const GLenum kOps[8] = {GL_NEVER, GL_LESS, GL_EQUAL, GL_LEQUAL, GL_GREATER, GL_NOTEQUAL, GL_GEQUAL, GL_ALWAYS};
    return kOps[CmpIndex(v)];
}

GLenum StencilOp(uint32_t v) {
    switch (v) {
        case 0: return GL_ZERO;
        case 0x1E01: return GL_REPLACE;
        case 0x1E02: return GL_INCR;
        case 0x1E03: return GL_DECR;
        case 0x150A: return GL_INVERT;
        case 0x8507: return GL_INCR_WRAP;
        case 0x8508: return GL_DECR_WRAP;
        default: return GL_KEEP;
    }
}

GLenum Address(uint32_t v) {
    switch (v) {
        case 2: return GL_MIRRORED_REPEAT;
        case 3: case 5: return GL_CLAMP_TO_EDGE;
        case 4: return GL_CLAMP_TO_EDGE;  // no border colour in ES2: clamp is the closest honest answer
        default: return GL_REPEAT;
    }
}

uint32_t GuestPitch(uint32_t width) { return (width * 4 + 63) & ~63u; }
uint64_t TargetMapKey(uint32_t data, bool depth) { return uint64_t(data) << 1 | (depth ? 1 : 0); }

constexpr uint32_t kSigWholeMax = 65536;
constexpr uint32_t kSigSamples = 64;
constexpr uint32_t kSigSampleBytes = 64;

uint64_t MemSig(uint32_t data, uint32_t total) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(data));
    uint64_t sig = Hash(&total, sizeof(total));
    if (total <= kSigWholeMax) return Hash(p, total, sig);
    for (uint32_t i = 0; i < kSigSamples; i++) {
        const uint8_t* sample = p + uint64_t(total - kSigSampleBytes) * i / (kSigSamples - 1);
        sig = Hash(sample, kSigSampleBytes, sig);
    }
    return sig;
}

// M5 perf: CPU time per phase, accumulated between diag windows (full-21: 1.5 presents/s,
// ~12 draws/frame; if draw+present CPU << frame time the guest/title side is the wall)
struct ScopedMs {
    double* acc;
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    explicit ScopedMs(double* a) : acc(a) {}
    ~ScopedMs() { *acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
};

struct GuestRect { int32_t left, top, right, bottom; };
GuestRect ReadGuestRect(uint32_t rects, uint32_t i) {
    uint32_t r = rects + i * 16;
    return {int32_t(kernel::R32(r)), int32_t(kernel::R32(r + 4)), int32_t(kernel::R32(r + 8)),
            int32_t(kernel::R32(r + 12))};
}
void ReadGuestPoint(uint32_t points, uint32_t i, int32_t& x, int32_t& y) {
    x = int32_t(kernel::R32(points + i * 8));
    y = int32_t(kernel::R32(points + i * 8 + 4));
}

// ---- shaders: where HLSL becomes GLSL ES 1.00 (the stub this milestone is honest about)
//
// The SDK hands the backend HLSL: VertexProgramHlsl/FixedVertexHlsl for the vertex side, PixelHlsl
// for the NV2A register combiners. Vulkan feeds that to glslang and gets SPIR-V. ES 1.00 needs GLSL
// source, and there is no translator in the tree yet. The planned route (M2-BACKEND-GLES2.md) is
// glslang HLSL -> SPIR-V -> SPIRV-Cross GLSL ES 1.00, run at build/CI time over the finite shader
// set the game actually uses, with the translated sources embedded and cached by the same hash the
// Vulkan backend keys on. Until that exists, TranslateHlsl returns empty and every draw uses the
// flat fallback program below: geometry, state, targets and present all run for real, the picture
// is flat magenta, and the log says why. Nothing here pretends to be the game's shading.

struct GlUniform { GLint loc = -1; GLint size = 0; GLenum type = 0; std::string name;
    int src_kind = -2; };  // full-42: uniform source resolved once at link time (-1 skip)
struct GlProgram {
    GLuint prog = 0;
    std::vector<GlUniform> uniforms;
    bool translated = false;
    GLint loc_tex[4] = {-1, -1, -1, -1};
    int tex_unit_set_[4] = {-1, -1, -1, -1};  // full-36: sampler unit already sent
    GLint loc_u_surf = -1;
    // last VC/DC bytes uploaded to this program: menu draws resend identical
    // constants, and glUniform4fv of 192 vec4 is driver work on the Mali
    mutable std::vector<float> last_vc, last_dc;
    mutable std::vector<std::pair<GLint, std::vector<float>>> last_other;  // full-36
    // attribute locations by guest register, -1 when the program does not read that register
    int attr[16];
    GlProgram() { for (int& a : attr) a = -1; }
    explicit operator bool() const { return prog != 0; }
};

GLuint CompileGl(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048] = {};
        glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        LOGE("gles2: shader compile failed: %s", log);
        if (FILE* f = std::fopen("/sdcard/black-shader-errors.txt", "a")) {
            std::fprintf(f, "compile %s: %s\n", type == GL_VERTEX_SHADER ? "vs" : "fs", log);
            std::fclose(f);
        }
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

bool LinkGl(GlProgram& p, const std::string& vs_src, const std::string& fs_src) {
    GLuint vs = CompileGl(GL_VERTEX_SHADER, vs_src.c_str());
    GLuint fs = CompileGl(GL_FRAGMENT_SHADER, fs_src.c_str());
    if (!vs || !fs) return false;
    p.prog = glCreateProgram();
    glAttachShader(p.prog, vs);
    glAttachShader(p.prog, fs);
    // guest registers bind to fixed attribute names so the draw path needs no reflection table
    for (int r = 0; r < 16; r++) {
        char name[8];
        std::snprintf(name, sizeof(name), "v%d", r);
        glBindAttribLocation(p.prog, GLuint(r), name);
    }
    glLinkProgram(p.prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(p.prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048] = {};
        glGetProgramInfoLog(p.prog, sizeof(log), nullptr, log);
        LOGE("gles2: program link failed: %s", log);
        if (FILE* f = std::fopen("/sdcard/black-shader-errors.txt", "a")) {
            std::fprintf(f, "link: %s\n", log);
            std::fclose(f);
        }
        glDeleteProgram(p.prog);
        p.prog = 0;
        return false;
    }
    for (int r = 0; r < 16; r++) {
        char name[8];
        std::snprintf(name, sizeof(name), "v%d", r);
        p.attr[r] = glGetAttribLocation(p.prog, name);
    }
    for (int i = 0; i < 4; i++) {
        char name[8];
        std::snprintf(name, sizeof(name), "tex%d", i);
        p.loc_tex[i] = glGetUniformLocation(p.prog, name);
        if (p.loc_tex[i] < 0) {
            std::snprintf(name, sizeof(name), "t%d", i);
            p.loc_tex[i] = glGetUniformLocation(p.prog, name);
        }
    }
    p.loc_u_surf = glGetUniformLocation(p.prog, "u_surf");
    GLint nuni = 0;
    glGetProgramiv(p.prog, GL_ACTIVE_UNIFORMS, &nuni);
    for (GLint i = 0; i < nuni; i++) {
        char name[128] = {};
        GLsizei len = 0;
        GlUniform u;
        glGetActiveUniform(p.prog, GLuint(i), sizeof(name), &len, &u.size, &u.type, name);
        u.name = name;
        // array uniforms report as name[0]; the location lookup wants that spelling
        u.loc = glGetUniformLocation(p.prog, name);
        p.uniforms.push_back(std::move(u));
    }
    return true;
}

// ---- HLSL -> SPIR-V (glslang, same front end as vk_shader.cpp) -> GLSL ES 1.00 (SPIRV-Cross)
// Runtime translation, cached per program key in EnsureProgram: the menu's shader set is finite
// and small, and a shader that fails any step keeps the flat fallback instead of taking the
// frame down. UBOs are flattened to plain uniforms (ES 1.00 has no uniform blocks) and stage
// IO is renamed by location (v<reg> attributes, var<loc> varyings) so the two stages link by
// name as ES 1.00 requires.

struct Param { std::string type, name; };
bool OpaqueType(const std::string& type) {
    return type.find("Texture") != std::string::npos || type.find("Sampler") != std::string::npos;
}
std::vector<Param> SplitParams(const std::string& list) {
    std::vector<Param> out;
    static const std::regex one(R"(\s*(.*?)\s*(\w+)\s*(,|$))");
    for (auto it = std::sregex_iterator(list.begin(), list.end(), one); it != std::sregex_iterator(); ++it)
        if ((*it)[2].length()) out.push_back({(*it)[1], (*it)[2]});
    return out;
}
size_t CloseBrace(const std::string& s, size_t open) {
    int depth = 0;
    for (size_t i = open; i < s.size(); i++) {
        if (s[i] == '{') depth++;
        if (s[i] == '}' && --depth == 0) return i + 1;
    }
    return std::string::npos;
}
// same opaque-parameter specialization as vk_shader.cpp: glslang hands texture/sampler params
// through function variables, which SPIR-V forbids for opaque types
std::string SpecializeOpaque(const std::string& hlsl) {
    static const std::regex def(R"(\n(\w[\w<>]*)[ \t]+(\w+)\(([^()]*)\)\s*\{)");
    std::string s = hlsl, made;
    size_t from = 0;
    for (std::smatch m; std::regex_search(s.cbegin() + long(from), s.cend(), m, def);) {
        size_t start = from + size_t(m.position(0)), open = start + size_t(m.length(0)) - 1, end = CloseBrace(s, open);
        std::vector<Param> params = SplitParams(m[3]);
        size_t opaque = 0;
        while (opaque < params.size() && OpaqueType(params[opaque].type)) opaque++;
        if (!opaque || end == std::string::npos) { from = open; continue; }
        std::string type = m[1], name = m[2], body = s.substr(open, end - open), rest;
        for (size_t i = opaque; i < params.size(); i++)
            rest += (i > opaque ? ", " : "") + params[i].type + " " + params[i].name;
        s.erase(start, end - start);
        std::string pattern = "\\b" + name + "\\(";
        for (size_t i = 0; i < opaque; i++) pattern += R"(\s*(\w+)\s*,)";
        const std::regex call(pattern);
        std::string out;
        size_t at = 0;
        for (std::smatch c; std::regex_search(s.cbegin() + long(at), s.cend(), c, call);) {
            std::string spec = name, copy = body;
            for (size_t i = 0; i < opaque; i++) {
                spec += "_" + c[i + 1].str();
                copy = std::regex_replace(copy, std::regex("\\b" + params[i].name + "\\b"), c[i + 1].str());
            }
            std::string decl = "\n" + type + " " + spec + "(" + rest + ") " + copy + "\n";
            if (made.find(decl) == std::string::npos) made += decl;
            out += s.substr(at, size_t(c.position(0))) + spec + "(";
            at += size_t(c.position(0)) + size_t(c.length(0));
        }
        s = out + s.substr(at);
    }
    if (made.empty()) return hlsl;
    size_t main = s.rfind("\nfloat4 main(");
    if (main == std::string::npos) return hlsl;
    return s.insert(main, made);
}

std::string AdaptHlsl(const std::string& hlsl) {
    std::string s = SpecializeOpaque(hlsl);
    // ES 1.00 has no uint->float bitcast: infinity becomes FLT_MAX (rsq(0)/log(0) saturate)
    for (size_t at; (at = s.find("1.#INF")) != std::string::npos;) s.replace(at, 6, "3.402823466e38");
    // roundEven is ESSL 300; alphatest's round differs only at the exact .5
    for (size_t at; (at = s.find("(int)round(a * 255)")) != std::string::npos;)
        s.replace(at, 20, "(int)floor(a * 255.0 + 0.5)");
    // textureLod on depth samplers is not legacy ES; implicit LOD is what the console does anyway
    for (size_t at; (at = s.find("SampleCmpLevelZero")) != std::string::npos;) s.replace(at, 18, "SampleCmp");
    for (size_t at; (at = s.find("noperspective ")) != std::string::npos;) s.erase(at, 14);
    static const std::regex attr(R"((\n[ \t]*)(\w+ v\d+ : ATTR(\d+);))");
    return std::regex_replace(s, attr, "$1[[vk::location($3)]] $2");
}

bool HlslToSpirv(const std::string& hlsl, bool vertex, std::vector<uint32_t>& spirv) {
    static std::once_flag once;
    std::call_once(once, [] { glslang::InitializeProcess(); });
    EShLanguage lang = vertex ? EShLangVertex : EShLangFragment;
    std::string text = AdaptHlsl(hlsl);
    const char* src = text.c_str();
    glslang::TShader sh(lang);
    sh.setStrings(&src, 1);
    sh.setEntryPoint("main");
    sh.setSourceEntryPoint("main");
    sh.setEnvInput(glslang::EShSourceHlsl, lang, glslang::EShClientVulkan, 100);
    sh.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_0);
    sh.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_0);
    sh.setHlslIoMapping(true);
    sh.setAutoMapBindings(true);
    sh.setAutoMapLocations(true);
    auto messages = EShMessages(EShMsgSpvRules | EShMsgVulkanRules | EShMsgReadHlsl | EShMsgHlslOffsets);
    if (!sh.parse(GetDefaultResources(), 100, false, messages)) {
        LOG_FIRST(4, "gles2: HLSL %s parse failed: %s", vertex ? "vs" : "ps", sh.getInfoLog());
        return false;
    }
    glslang::TProgram program;
    program.addShader(&sh);
    if (!program.link(messages) || !program.mapIO()) {
        LOG_FIRST(4, "gles2: HLSL %s link failed: %s", vertex ? "vs" : "ps", program.getInfoLog());
        return false;
    }
    glslang::SpvOptions options;
    options.disableOptimizer = true;
    options.validate = false;
    spirv.clear();
    glslang::GlslangToSpv(*program.getIntermediate(lang), spirv, &options);
    return !spirv.empty();
}

// GLSL ES 1.00 has no shift operators and no int clamp/min/max overloads, but
// SPIRV-Cross happily emits both from the SDK's HLSL (full-32 gameplay: 6 programs
// died on '<<' in UnpackNp3, the packed-normal unpack, 1 on clamp(a0 + 60, 0, 191),
// the ARL constant-register index; two of the shift programs also contain the int
// clamp behind it). Rewrite the generated GLSL into ES 1.00 equivalents:
//  - UnpackNp3 (11/11/10-bit packed normal) becomes a CPU-unpacked vec3 attribute
//    (see below; full-33 proved the int form still falls back on Mali).
//  - clamp(int_expr, lo, hi) with integer literals becomes a ternary (the expr is
//    side-effect-free in the generated code: a0 + const). Float/vec clamp keeps
//    its '.' literals and never matches.
//  - any other constant shift left over becomes * or / by the power of two
//    (truncating division; a compile-able approximation beats the flat fallback).
//  - 'lowp int' (attribute/struct/param of the packed normal) drops to plain int:
//    lowp int only guarantees ~8 bits and would truncate the packed value; the
//    vertex stage's default int precision is highp.
std::string FixGlslEs100(std::string glsl, bool vertex) {
    int fixed = 0;
    // full-33: the int-arithmetic UnpackNp3 still fell back (6 of 7; the clamp-only
    // program translated). ES 1.00 attributes are float/vec/mat only, so
    // 'attribute int v2' (and/or ivec3/vec3(ivec3)) is what Mali rejects. The packed
    // normal (DXGI R32_UINT) is unpacked on the CPU in Draw instead and fed as a
    // vec3 attribute; the shader just widens it to vec4.
    if (glsl.find("UnpackNp3") != std::string::npos) {
        auto sub = [&glsl](const char* from, const char* to) {
            size_t at = glsl.find(from);
            if (at != std::string::npos) glsl.replace(at, std::strlen(from), to);
            return at != std::string::npos;
        };
        sub("attribute lowp int v2;", "attribute vec3 v2;");
        sub("attribute int v2;", "attribute vec3 v2;");
        sub("    lowp int v2;\n", "    vec3 v2;\n");
        sub("    int v2;\n", "    vec3 v2;\n");
        size_t fn = glsl.find("vec4 UnpackNp3(");
        if (fn != std::string::npos) {
            size_t open = glsl.find('{', fn);
            size_t end = open == std::string::npos ? open : CloseBrace(glsl, open);
            if (end != std::string::npos) glsl.erase(fn, end - fn);
        }
        sub("    lowp int param = ri.v2;\n    i.v2 = UnpackNp3(param);",
            "    i.v2 = vec4(ri.v2, 1.0);");
        sub("    int param = ri.v2;\n    i.v2 = UnpackNp3(param);",
            "    i.v2 = vec4(ri.v2, 1.0);");
        fixed++;
    }
    for (size_t at; (at = glsl.find("lowp int")) != std::string::npos;) {
        glsl.replace(at, 8, "int");
        fixed++;
    }
    // full-34: fallback 3, all "VS too long" on Mali-400 GP (512 instruction
    // words; 599/1409/1651). Shrink the generated VS: the NV2A helpers carry
    // 0*inf guards (mac_mul) and inf guards (ilu_rsq/magclamp) that cost words
    // at every call site; plain arithmetic is the honest ES 1.00 trade.
    if (vertex) {
        auto replace_body = [&glsl, &fixed](const char* sig, const char* body) {
            size_t fn = glsl.find(sig);
            if (fn == std::string::npos) return;
            size_t open = glsl.find('{', fn);
            size_t end = open == std::string::npos ? open : CloseBrace(glsl, open);
            if (end == std::string::npos) return;
            glsl.replace(fn, end - fn, std::string(sig) + " { " + body + " }");
            fixed++;
        };
        replace_body("vec4 mac_mul(vec4 a, vec4 b)", "return a * b;");
        replace_body("vec4 ilu_rsq(float v)", "return vec4(inversesqrt(abs(v)));");
        replace_body("float magclamp(float v)",
                     "return clamp(v, -1.8446744073709552e19, 1.8446744073709552e19);");
        // hoist the bone-matrix base index: VC[clamp(a0+60..62)] ternary repeated
        // per row (12x in the skinned VPs) becomes one clamped base + offsets.
        // Base clamps to 189 so +1/+2 stay inside VC[192]; only invalid bone
        // indices (a0 > 129) see different garbage rows than per-row clamping.
        static const std::regex vc_dyn(
            R"(VC\[\(\(a0 \+ (60|61|62)\) < 0 \? 0 : \(\(a0 \+ \1\) > 191 \? 191 : \(a0 \+ \1\)\)\) \* 1 \+ 0\])");
        if (std::regex_search(glsl, vc_dyn)) {
            std::string out;
            size_t from = 0;
            for (std::smatch m; std::regex_search(glsl.cbegin() + long(from), glsl.cend(), m, vc_dyn);) {
                out += glsl.substr(from, size_t(m.position(0)));
                int off = std::atoi(m[1].str().c_str()) - 60;
                out += off ? "VC[_vcb + " + std::to_string(off) + "]" : "VC[_vcb]";
                from += size_t(m.position(0)) + size_t(m.length(0));
                fixed++;
            }
            glsl = out + glsl.substr(from);
            static const std::regex arl(R"((a0 = mac_arl\([^)]*\);))");
            glsl = std::regex_replace(
                glsl, arl,
                "$1\n    _vcb = ((a0 + 60) < 0 ? 0 : ((a0 + 60) > 189 ? 189 : (a0 + 60)));");
            size_t decl = glsl.find("int a0 = 0;");
            if (decl != std::string::npos)
                glsl.insert(decl + 11, "\n    int _vcb = 0;");
        }
    }
    static const std::regex int_clamp(R"(clamp\(([^,]+), (-?[0-9]+), (-?[0-9]+)\))");
    std::string out;
    size_t from = 0;
    for (std::smatch m; std::regex_search(glsl.cbegin() + long(from), glsl.cend(), m, int_clamp);) {
        out += glsl.substr(from, size_t(m.position(0)));
        std::string e = m[1], lo = m[2], hi = m[3];
        out += "((" + e + ") < " + lo + " ? " + lo + " : ((" + e + ") > " + hi + " ? " + hi +
               " : (" + e + ")))";
        from += size_t(m.position(0)) + size_t(m.length(0));
        fixed++;
    }
    glsl = out + glsl.substr(from);
    static const std::regex shift(R"(\s*(<<|>>)\s*(?:int\()?([0-9]+)\)?)");
    out.clear();
    from = 0;
    for (std::smatch m; std::regex_search(glsl.cbegin() + long(from), glsl.cend(), m, shift);) {
        int n = std::atoi(m[2].str().c_str());
        if (n < 0 || n > 30) break;  // leave it: the compile error will say so
        out += glsl.substr(from, size_t(m.position(0)));
        out += (m[1] == "<<" ? " * " : " / ") + std::to_string(1 << n);
        from += size_t(m.position(0)) + size_t(m.length(0));
        fixed++;
    }
    glsl = out + glsl.substr(from);
    if (fixed) LOGI("gles2: ES100 fixups %d in %s shader", fixed, vertex ? "vs" : "ps");
    return glsl;
}

std::string SpirvToGlslEs(const std::vector<uint32_t>& spirv, bool vertex) {
    try {
        spirv_cross::CompilerGLSL compiler(spirv);
        spirv_cross::CompilerGLSL::Options options;
        options.version = 100;
        options.es = true;
        options.vertex.fixup_clipspace = false;  // SDK VS already emits the fallback's NDC convention
        options.vertex.flip_vert_y = false;
        compiler.set_common_options(options);
        auto resources = compiler.get_shader_resources();
        for (auto& ubo : resources.uniform_buffers) compiler.flatten_buffer_block(ubo.id);
        compiler.build_combined_image_samplers();
        for (auto& remap : compiler.get_combined_image_samplers()) {
            // original name is SPIRV_Cross_Combinedtex<N>smp<N>: N is the guest stage
            std::string orig = compiler.get_name(remap.combined_id);
            int stage = 0;
            size_t at = orig.find("tex");
            if (at != std::string::npos && at + 3 < orig.size() && std::isdigit((unsigned char)orig[at + 3]))
                stage = orig[at + 3] - '0';
            char name[16];
            std::snprintf(name, sizeof(name), "tex%d", stage & 3);
            compiler.set_name(remap.combined_id, name);
        }
        resources = compiler.get_shader_resources();
        for (auto& in : resources.stage_inputs) {
            if (!compiler.has_decoration(in.id, spv::DecorationLocation)) continue;
            uint32_t loc = compiler.get_decoration(in.id, spv::DecorationLocation);
            char name[16];
            if (vertex) std::snprintf(name, sizeof(name), "v%u", loc);
            else std::snprintf(name, sizeof(name), "var%u", loc);
            compiler.set_name(in.id, name);
        }
        for (auto& out : resources.stage_outputs) {
            if (!compiler.has_decoration(out.id, spv::DecorationLocation)) continue;
            uint32_t loc = compiler.get_decoration(out.id, spv::DecorationLocation);
            char name[16];
            std::snprintf(name, sizeof(name), "var%u", loc);
            compiler.set_name(out.id, name);
        }
        std::string glsl = FixGlslEs100(compiler.compile(), vertex);
        // Mali-400 fragment highp is not guaranteed; mediump float types (samplers keep theirs)
        if (!vertex) {
            static const std::regex hp(R"(highp (vec|float|mat|int))");
            glsl = std::regex_replace(glsl, hp, "mediump $1");
        }
        // prune the flattened cbuffers: DC is only indexed by constants, VC may be dynamic.
        // Declared-but-unused 131+192 vec4 would blow the fragment uniform budget on paper.
        for (const char* buf : {"DC", "VC"}) {
            // FS decls carry a precision qualifier ("uniform mediump vec4 DC[131]") after the
            // highp->mediump rewrite; searching only "uniform vec4" missed them, so the FS
            // cbuffer was never pruned and harmonization saw -1 (full-16 L0010 again)
            std::string decl;
            size_t at = std::string::npos;
            for (const char* q : {"uniform vec4 ", "uniform mediump vec4 ", "uniform highp vec4 ",
                                  "uniform lowp vec4 "}) {
                decl = std::string(q) + buf + "[";
                at = glsl.find(decl);
                if (at != std::string::npos) break;
            }
            if (at == std::string::npos) continue;
            size_t close = glsl.find("];", at);
            if (close == std::string::npos) continue;
            std::string use = std::string(buf) + "[";
            int max_idx = -1;
            bool dynamic = false;
            for (size_t u = glsl.find(use, close); u != std::string::npos; u = glsl.find(use, u + 1)) {
                size_t b = u + use.size();
                if (b < glsl.size() && std::isdigit((unsigned char)glsl[b])) {
                    int idx = std::atoi(glsl.c_str() + b);
                    // DC[35] is a vec4; mat4 accesses read DC[35]..DC[38] via constructor args,
                    // each written out, so the max literal covers the whole matrix
                    if (idx > max_idx) max_idx = idx;
                } else dynamic = true;
            }
            if (max_idx < 0 && !dynamic) {
                size_t line_end = glsl.find('\n', close);
                glsl.erase(at, (line_end == std::string::npos ? glsl.size() : line_end + 1) - at);
            } else if (!dynamic) {
                char shrunk[80];
                std::snprintf(shrunk, sizeof(shrunk), "%s%d];", decl.c_str(), max_idx + 1);
                glsl.replace(at, close + 2 - at, shrunk);
            }
        }
        return glsl;
    } catch (const std::exception& e) {
        LOG_FIRST(4, "gles2: SPIRV-Cross %s failed: %s", vertex ? "vs" : "ps", e.what());
        return {};
    }
}

std::string TranslateHlsl(const std::string& hlsl, bool vertex) {
    std::vector<uint32_t> spirv;
    if (!HlslToSpirv(hlsl, vertex, spirv)) return {};
    return SpirvToGlslEs(spirv, vertex);
}

// the fallback: position from register 0 as-is (pretransformed and fixed-function draws land roughly
// where the game put them; programmable draws are wrong until translation exists), flat colour out
// M4 black screen: register 0 of the frontend draws is XYZRHW screen space (pixels, 0..640x0..480),
// not clip space. Feeding it raw to gl_Position clipped every vertex outside the frustum, so 7216
// magenta draws produced a black target over a black clear. Pixel-sized positions convert to NDC
// against the guest surface size; clip-sized ones (programmable draws) pass through unchanged.
const char* kFallbackVs =
    "attribute vec4 v0;\n"
    "uniform vec2 u_surf;\n"
    "void main() {\n"
    "    vec2 xy = v0.xy;\n"
    "    if (abs(xy.x) > 2.0 || abs(xy.y) > 2.0)\n"
    "        xy = vec2(2.0 * xy.x / u_surf.x - 1.0, 1.0 - 2.0 * xy.y / u_surf.y);\n"
    "    gl_Position = vec4(xy, clamp(v0.z, -1.0, 1.0), 1.0);\n"
    "    gl_PointSize = 1.0;\n"
    "}\n";
const char* kFallbackFs =
    "precision mediump float;\n"
    "void main() { gl_FragColor = vec4(1.0, 0.0, 1.0, 1.0); }\n";
// present/blit quad: uvrect in guest orientation, gamma through the LUT when the ramp is not identity
const char* kQuadVs =
    "attribute vec2 p;\n"
    "varying vec2 uv;\n"
    "uniform vec4 uvrect;\n"
    "void main() { uv = uvrect.xy + (p * 0.5 + 0.5) * uvrect.zw; gl_Position = vec4(p, 0.0, 1.0); }\n";
const char* kQuadFs =
    "precision mediump float;\n"
    "uniform sampler2D img;\n"
    "uniform sampler2D lut;\n"
    "uniform vec4 opts;\n"  // x: gamma on, y: keep alpha
    "varying vec2 uv;\n"
    "void main() {\n"
    "    vec4 c = texture2D(img, uv);\n"
    "    if (opts.x > 0.0)\n"
    "        c.rgb = vec3(texture2D(lut, vec2(c.r, 0.5)).r, texture2D(lut, vec2(c.g, 0.5)).g,\n"
    "                     texture2D(lut, vec2(c.b, 0.5)).b);\n"
    "    gl_FragColor = vec4(c.rgb, opts.y > 0.0 ? c.a : 1.0);\n"
    "}\n";

// ---- what the console's state asks of a draw (mirrors vulkan.cpp's helpers; only one backend is
// compiled per ABI, so the duplication is deliberate until a shared header is worth it)

struct DrawTextures {
    TexInfo info[4];
    GLuint tex[4] = {};
    GLenum target[4] = {GL_TEXTURE_2D, GL_TEXTURE_2D, GL_TEXTURE_2D, GL_TEXTURE_2D};
    uint32_t levels[4] = {1, 1, 1, 1};
    bool rt[4] = {};
    float k[4] = {1, 1, 1, 1};
    uint32_t gw[4] = {};
};

struct DrawShaders {
    bool prog = false;
    bool fixed_transform = false;
    FixedKey fk;
    uint64_t vkey = 0, pkey = 0;
    GlProgram* vs = nullptr;
    GlProgram* ps = nullptr;  // in ES2 the pair links as one program; vs/ps share it (see EnsureProgram)
};

struct GuestExtent { uint32_t w, h; };

DrawShaders ClassifyShaders(const State& s, const Assembled& a) {
    DrawShaders sh;
    sh.prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    sh.fixed_transform = !sh.prog && !a.pretransformed;
    if (!sh.prog) {
        sh.fk = MakeFixedKey(s);
        if (effects::Prune(effects::kSpecularLighting)) sh.fk.light &= ~2u;
    }
    return sh;
}

constexpr uint64_t kDeclarationSalt = 0x10000;
constexpr uint64_t kPretransformedSalt = 0x5A5A;
constexpr uint64_t kPointsSalt = 0x9017;
constexpr uint64_t kPixelKeySalt = 0x9E3779B97F4A7C15ull;

uint32_t SimpleState(const State& s, uint32_t method) { return s.simple[method >> 2]; }

uint64_t VertexKey(const State& s, const Assembled& a, const DrawShaders& sh) {
    uint64_t seed = sh.prog ? s.vs->hash ^ a.regs : Hash(&s.vs_handle, 4, a.regs | kDeclarationSalt);
    uint64_t vkey = Hash(&a.decode, 8, seed);
    if (!sh.prog && a.pretransformed) vkey ^= kPretransformedSalt;
    if (!sh.prog) vkey = Hash(&sh.fk, sizeof(sh.fk), vkey);
    if (a.topology == Topology::Points) vkey ^= kPointsSalt;
    return vkey;
}

std::string VertexHlsl(const State& s, const Assembled& a, const DrawShaders& sh) {
    if (sh.prog) {
        std::string src = VertexProgramHlsl(s.vs->program, a.regs, a.decode);
        // the game's 2D layer leaves oPos.w at 0: screen space, drawn with w = 1 as XYZRHW is
        const std::string clamp = "    p.w = magclamp(p.w);\n";
        const std::string screen_space = "    p.w = p.w == 0 ? 1 : magclamp(p.w);\n";
        size_t at = src.find(clamp);
        if (at != std::string::npos) src.replace(at, clamp.size(), screen_space);
        return src;
    }
    return FixedVertexHlsl(a.regs, a.pretransformed, a.decode, sh.fk);
}

constexpr float kAlphaTestAlways = 7.0f;

// the DrawConstants the translated shaders will read as uniforms once translation lands; filled the
// same way vulkan.cpp fills its UBO so the two backends cannot drift in what a draw means
void FillFogConstants(const State& s, DrawConstants& c) {
    if (!s.rs[kRsFogEnable] || !game::Opt().fog || effects::Prune(effects::kAtmosphericFog)) return;
    c.fog[0] = Bits(s.rs[kRsFogStart]);
    c.fog[1] = Bits(s.rs[kRsFogEnd]);
    c.fog[2] = Bits(s.rs[kRsFogDensity]);
    c.fog[3] = float(s.rs[kRsFogTableMode]);
}

void FillSurfaceConstants(const State& s, GuestExtent size, DrawConstants& c) {
    c.surf[0] = float(size.w);
    c.surf[1] = float(size.h);
    c.surf[2] = 1.0f / s.zscale;
    Color(s.rs[kRsFogColor], c.fog_color);
    c.misc[0] = float(SimpleState(s, kMAlphaRef) & 0xFF);
    c.misc[1] = SimpleState(s, kMAlphaTestEnable) ? float(CmpIndex(SimpleState(s, kMAlphaFunc))) : kAlphaTestAlways;
    c.misc[2] = float(CmpIndex(s.rs[kRsShadowFunc]));
    c.misc[3] = s.rs[kRsSpecularEnable] && !effects::Prune(effects::kSpecularLighting) ? 1.0f : 0.0f;
}

void FillCombinerConstants(const State& s, DrawConstants& c) {
    for (int i = 0; i < 8; i++) {
        Color(SimpleState(s, kMPsConstant0 + i * 4), c.pc[i * 2]);
        Color(SimpleState(s, kMPsConstant1 + i * 4), c.pc[i * 2 + 1]);
    }
    Color(SimpleState(s, kMPsFinalConstant0), c.pc[16]);
    Color(SimpleState(s, kMPsFinalConstant1), c.pc[17]);
    Color(s.rs[kRsTextureFactor], c.tfactor);
}

// ---- uniform upload for translated programs: flattened UBO members arrive as plain uniforms
// whose names carry the HLSL member name (surf, pc, c, ...); match by whole name token so
// texsize never answers for surf and pc never answers for c.

struct UniformSource { const float* data; int vec4s; bool matrix; };
static_assert(sizeof(DrawConstants) == 131 * 16, "flattened DC cbuffer layout");

bool NameHasToken(const std::string& name, const char* token) {
    size_t n = std::strlen(token);
    for (size_t at = name.find(token); at != std::string::npos; at = name.find(token, at + 1)) {
        bool left = at == 0 || !(std::isalnum((unsigned char)name[at - 1]) || name[at - 1] == '_');
        size_t end = at + n;
        bool right = end >= name.size() || !(std::isalnum((unsigned char)name[end]) || name[end] == '_');
        if (left && right) return true;
    }
    return false;
}

void UploadUniforms(const GlProgram& p, const State& s, const DrawConstants& c) {
    // full-42: source kind per uniform is resolved once (src_kind) instead of
    // snprintf + token scans over 22 entries for every uniform of every draw
    struct Src { const float* data; int vec4s; bool matrix; };
    auto source = [&](int kind) -> Src {
        switch (kind) {
            case 0: return {s.vsc.data()->data(), 192, false};       // VC / c
            case 1: return {reinterpret_cast<const float*>(&c), 131, false};  // DC
            case 2: return {c.surf, 1, false};
            case 3: return {c.fog, 1, false};
            case 4: return {c.fog_color, 1, false};
            case 5: return {c.misc, 1, false};
            case 6: return {c.pc[0], 18, false};
            case 7: return {c.tfactor, 1, false};
            case 8: return {c.texsize[0], 4, false};
            case 9: return {c.bump[0], 4, false};
            case 10: return {c.bumpl[0], 4, false};
            case 11: return {c.wvp, 4, true};
            case 12: return {c.ext, 1, false};
            case 13: return {c.spread[0], 4, false};
            case 14: return {c.wv, 4, true};
            case 15: return {c.wvn, 4, true};
            case 16: return {c.tm[0], 16, true};
            case 17: return {c.mat[0], 5, false};
            case 18: return {c.amb, 1, false};
            case 19: return {c.lt[0][0], 56, false};
            case 20: return {c.rtshift, 1, false};
            default: return {nullptr, 0, false};
        }
    };
    for (auto& u : const_cast<std::vector<GlUniform>&>(p.uniforms)) {
        if (u.loc < 0) continue;
        if (u.src_kind == -2) {
            u.src_kind = -1;
            bool sampler = false;
            for (int i = 0; i < 4 && !sampler; i++) {
                char tex[8], t[4];
                std::snprintf(tex, sizeof(tex), "tex%d", i);
                std::snprintf(t, sizeof(t), "t%d", i);
                sampler = NameHasToken(u.name, tex) || u.name == t;
            }
            if (sampler || u.name == "u_surf") continue;
            static const char* tokens[] = {"VC", "DC", "surf", "fogp", "fogcolor", "misc",
                "pc", "tfactor", "texsize", "bumpmat", "bumplum", "wvp", "ext", "spread",
                "wv", "wvn", "tm", "mat", "amb", "lt", "rtshift"};
            for (int k = 0; k < 21; k++)
                if (NameHasToken(u.name, tokens[k])) { u.src_kind = k; break; }
            if (u.src_kind < 0 && NameHasToken(u.name, "c")) u.src_kind = 0;
        }
        if (u.src_kind < 0) continue;
        Src src = source(u.src_kind);
        int count = std::min<int>(u.size, src.matrix ? src.vec4s / 4 : src.vec4s);
        if (count <= 0) continue;
        std::vector<float>* cache = nullptr;
        if (u.src_kind == 0) cache = &p.last_vc;
        else if (u.src_kind == 1) cache = &p.last_dc;
        else {
            for (auto& kv : p.last_other)
                if (kv.first == u.loc) { cache = &kv.second; break; }
            if (!cache) { p.last_other.push_back({u.loc, {}}); cache = &p.last_other.back().second; }
        }
        int vec4s = src.matrix ? count * 4 : count;
        if (cache->size() == size_t(vec4s) * 4) {
            if (!std::memcmp(cache->data(), src.data, size_t(vec4s) * 16)) continue;
            for (int v = 0; v < vec4s;) {
                if (!std::memcmp(cache->data() + v * 4, src.data + v * 4, 16)) { v++; continue; }
                int run = v;
                while (run < vec4s &&
                       std::memcmp(cache->data() + run * 4, src.data + run * 4, 16)) run++;
                if (src.matrix && (v % 4 == 0) && ((run - v) % 4 == 0))
                    glUniformMatrix4fv(u.loc + v / 4, (run - v) / 4, GL_FALSE, src.data + v * 4);
                else
                    glUniform4fv(u.loc + v, run - v, src.data + v * 4);
                std::memcpy(cache->data() + v * 4, src.data + v * 4, size_t(run - v) * 16);
                v = run;
            }
        } else if (src.matrix) {
            glUniformMatrix4fv(u.loc, count, GL_FALSE, src.data);
            cache->assign(src.data, src.data + size_t(vec4s) * 4);
        } else {
            glUniform4fv(u.loc, count, src.data);
            cache->assign(src.data, src.data + size_t(vec4s) * 4);
        }
    }
}

void FillTextureConstants(const State& s, const DrawTextures& stages, DrawConstants& c) {
    for (int i = 0; i < 4; i++) {
        TextureDesc d;
        if (s.textures[size_t(i)] && Describe(s.textures[size_t(i)], d)) {
            c.texsize[i][0] = float(d.width);
            c.texsize[i][1] = float(d.height);
            if (stages.rt[i] && d.width && d.height) {
                c.texsize[i][2] = -0.5f / float(d.width);
                c.texsize[i][3] = -0.5f / float(d.height);
            }
        }
        const auto& t = s.tss[size_t(i)];
        c.bump[i][0] = Bits(t[kTssBumpEnvMat00]);
        c.bump[i][1] = Bits(t[kTssBumpEnvMat01]);
        c.bump[i][2] = Bits(t[kTssBumpEnvMat10]);
        c.bump[i][3] = Bits(t[kTssBumpEnvMat11]);
        c.bumpl[i][0] = Bits(t[kTssBumpEnvLScale]);
        c.bumpl[i][1] = Bits(t[kTssBumpEnvLOffset]);
    }
}

void MatMul4(const float* x, const float* y, float* o) {
    for (int r = 0; r < 4; r++)
        for (int col = 0; col < 4; col++)
            o[r * 4 + col] = x[r * 4] * y[col] + x[r * 4 + 1] * y[4 + col] + x[r * 4 + 2] * y[8 + col] +
                             x[r * 4 + 3] * y[12 + col];
}
void Transpose4(const float* m, float* o) {
    for (int r = 0; r < 4; r++)
        for (int col = 0; col < 4; col++) o[col * 4 + r] = m[r * 4 + col];
}

void FillTransformConstants(const State& s, GuestExtent size, DrawConstants& c) {
    float wv[16], wvp[16];
    MatMul4(s.transforms[256].data(), s.transforms[2].data(), wv);
    MatMul4(wv, s.transforms[3].data(), wvp);
    const auto& v = s.viewport;
    float sx = size.w ? float(v.w) / size.w : 1, sy = size.h ? float(v.h) / size.h : 1;
    float ox = size.w ? (2.0f * v.x + v.w) / size.w - 1 : 0;
    float oy = size.h ? 1 - (2.0f * v.y + v.h) / size.h : 0;
    float vpm[16] = {sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, v.max_z - v.min_z, 0, ox, oy, v.min_z, 1};
    float full[16];
    MatMul4(wvp, vpm, full);
    Transpose4(full, c.wvp);
    Transpose4(wv, c.wv);
    float n[16] = {};
    float det = wv[0] * (wv[5] * wv[10] - wv[6] * wv[9]) - wv[1] * (wv[4] * wv[10] - wv[6] * wv[8]) +
                wv[2] * (wv[4] * wv[9] - wv[5] * wv[8]);
    float id = det != 0 ? 1.0f / det : 0.0f;
    for (int r = 0; r < 3; r++)
        for (int col = 0; col < 3; col++) {
            int r1 = (r + 1) % 3, r2 = (r + 2) % 3, c1 = (col + 1) % 3, c2 = (col + 2) % 3;
            n[r * 4 + col] = (wv[r1 * 4 + c1] * wv[r2 * 4 + c2] - wv[r1 * 4 + c2] * wv[r2 * 4 + c1]) * id;
        }
    Transpose4(n, c.wvn);
    for (int t = 0; t < 4; t++) Transpose4(s.transforms[16 + size_t(t)].data(), c.tm[t]);
}

void FillLightConstants(const State& s, const FixedKey& fk, DrawConstants& c) {
    std::memcpy(c.mat, s.material.data(), sizeof(float) * 16);
    c.mat[4][0] = s.material[16];
    Color(s.rs[kRsAmbient], c.amb);
    const float* vm = s.transforms[2].data();
    for (int i = 0; i < 8; i++) {
        if (!((fk.types >> (i * 2)) & 3)) continue;
        float f[26];
        std::memcpy(f, s.lights[size_t(i)].data(), sizeof(f));
        float (*o)[4] = c.lt[i];
        for (int j = 0; j < 4; j++) {
            o[0][j] = f[1 + j];
            o[1][j] = f[5 + j];
            o[2][j] = f[9 + j];
        }
        const float* pos = f + 13;
        const float* dir = f + 16;
        for (int j = 0; j < 3; j++) {
            o[3][j] = pos[0] * vm[j] + pos[1] * vm[4 + j] + pos[2] * vm[8 + j] + vm[12 + j];
            o[4][j] = dir[0] * vm[j] + dir[1] * vm[4 + j] + dir[2] * vm[8 + j];
        }
        o[3][3] = f[19];
        o[4][3] = f[20];
        o[5][0] = f[21];
        o[5][1] = f[22];
        o[5][2] = f[23];
        o[6][0] = std::cos(f[24] * 0.5f);
        o[6][1] = std::cos(f[25] * 0.5f);
    }
}

// ---- targets and textures

struct Target {
    GLuint tex = 0;       // colour texture (sampled and rendered), 0 for a pure depth target
    GLuint depth_rb = 0;  // depth+stencil renderbuffer when this target is the depth side
    GLuint fbo = 0;
    bool depth = false;
    bool stencil = false;
    uint32_t gw = 0, gh = 0, w = 0, h = 0;
    uint32_t data = 0, bytes = 0;
    uint64_t epoch = 0, sig = 0;
    bool drawn = false;
    uint64_t n_draws = 0, n_clears = 0;
    std::vector<uint8_t> read;
    GLint attached_depth_rb = -1, attached_stencil_rb = -1;  // this FBO's current attachments
    GLuint fb_tex = 0;  // feedback copy, read by draws that sample the target they render to
    explicit operator bool() const { return fbo != 0; }
};

struct Tex {
    GLuint tex = 0;
    GLenum target = GL_TEXTURE_2D;
    TextureDesc d;
    uint32_t levels = 1;
    size_t bytes = 0;
    uint64_t sig = 0;
    uint64_t frame = 0;
    uint64_t palette = 0;
    // M5 full-26: shape of the storage already allocated in GL, so a same-size
    // re-upload (the 320x240 texture that re-uploads every frame) can use
    // glTexSubImage2D instead of glTexImage2D reallocating under the GPU
    uint32_t up_w = 0, up_h = 0;
    GLenum up_internal = 0;
    uint64_t uploads = 0;
    explicit operator bool() const { return tex != 0; }
};

bool Changed(const Target& t) {
    if (t.drawn || t.read.empty()) return false;
    uint32_t row = t.gw * 4, pitch = GuestPitch(t.gw);
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++)
        if (std::memcmp(p + size_t(y) * pitch, &t.read[size_t(y) * row], row)) return true;
    return false;
}

bool LatchCpuWrite(Target& t) {
    uint64_t e = DirtyEpoch(t.data);
    if (e <= t.epoch) return false;
    t.epoch = e;
    uint64_t sig = MemSig(t.data, t.bytes);
    if (sig == t.sig && !Changed(t)) return false;
    t.sig = sig;
    return true;
}

TexKind TextureKind(const TextureDesc& d) {
    if (d.cube) return kTexCube;
    if (d.depth > 1) return kTex3D;
    return kTex2D;
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.tex && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

struct StagePalette {
    uint32_t colours[256] = {};
    uint32_t va = 0;
    uint64_t hash = 0;
};

void ReadStagePalette(const State& s, int stage, const TextureDesc& d, StagePalette& palette) {
    constexpr uint32_t kFmtP8 = 0x0B, kPaletteCommon = 0, kPaletteData = 4, kPaletteSizeShift = 30;
    if (d.format != kFmtP8 || !s.palettes[size_t(stage)]) return;
    uint32_t header = s.palettes[size_t(stage)];
    palette.va = mem::VirtualFromPhysical(kernel::R32(header + kPaletteData));
    uint32_t size_code = kernel::R32(header + kPaletteCommon) >> kPaletteSizeShift;
    size_t bytes = (std::size(palette.colours) >> size_code) * sizeof(uint32_t);
    std::memcpy(palette.colours, kernel::HostPtr(palette.va), bytes);
    palette.hash = Hash(palette.colours, sizeof(palette.colours));
}

constexpr uint32_t kTexfLinear = 2;
constexpr uint32_t kTexfAnisotropic = 3;
constexpr uint32_t kFmtD16 = 0x2C;
constexpr uint32_t kFmtLinD16 = 0x30;
uint8_t ShadowDepthKind(uint32_t format) { return format == kFmtD16 || format == kFmtLinD16 ? 2 : 1; }

bool IsPot(uint32_t v) { return v && (v & (v - 1)) == 0; }

// box-downscale BGRA rows by an integer factor (2 or 4): the cheap half of the texture diet
std::vector<uint8_t> Downscale(const uint8_t* px, uint32_t pitch, uint32_t w, uint32_t h, uint32_t factor,
                               uint32_t& out_w, uint32_t& out_h) {
    out_w = std::max(1u, w / factor);
    out_h = std::max(1u, h / factor);
    std::vector<uint8_t> out(size_t(out_w) * out_h * 4);
    for (uint32_t y = 0; y < out_h; y++)
        for (uint32_t x = 0; x < out_w; x++) {
            uint32_t sum[4] = {};
            for (uint32_t dy = 0; dy < factor; dy++)
                for (uint32_t dx = 0; dx < factor; dx++) {
                    const uint8_t* c = px + size_t(std::min(y * factor + dy, h - 1)) * pitch +
                                       size_t(std::min(x * factor + dx, w - 1)) * 4;
                    for (int i = 0; i < 4; i++) sum[i] += c[i];
                }
            uint8_t* o = &out[(size_t(y) * out_w + x) * 4];
            for (int i = 0; i < 4; i++) o[i] = uint8_t(sum[i] / (factor * factor));
        }
    return out;
}

class Gles2Backend final : public Backend {
public:
    ~Gles2Backend() override = default;
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points) override;
    void Present(const Surface& front) override;
    void Sync(uint32_t data, uint32_t size) override;
    void SyncLate(uint32_t data) override;
    bool DeliverLate(uint32_t data) override;
    void RecordLate(uint32_t data) override;
    void Flush() override {
        MakeCurrent();
        glFlush();  // not glFinish: the render thread's queue is the fence (see WaitGpuFrame)
    }
    void SetGamma(const uint8_t* ramp) override {
        std::memcpy(ramp_, ramp, sizeof(ramp_));
        ramp_dirty_ = true;
    }
    void WaitGpuFrame(uint64_t n);

private:
    bool MakeCurrent();
    bool CreateFixedObjects();
    void LogLimits();
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    void DestroyTarget(Target& t);
    void BindTargetFbo(Target* color, Target* depth);
    void UploadTarget(Target& t, const Surface& s);
    bool ReadBackTarget(Target& t, std::vector<uint8_t>& out);
    void Blit(GLuint src_tex, uint32_t src_w, uint32_t src_h, int32_t dx, int32_t dy, int32_t dw, int32_t dh,
              bool gamma, bool keep_alpha, bool flip_y);
    GLuint Feedback(Target& t);
    bool DepthCopy(const State& s);
    bool BindStageTextures(const State& s, DrawTextures& stages);
    GLuint BindTexture(const State& s, int stage, DrawTextures& stages);
    GLuint BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, DrawTextures& stages);
    GLuint BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                            DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key);
    void UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p,
                       const uint32_t* colours);
    void ApplySampler(const State& s, int i, const DrawTextures& stages);
    GlProgram* EnsureProgram(const State& s, const Assembled& a, DrawShaders& sh, const DrawTextures& stages);
    void ApplyFixedState(const State& s, const Assembled& a);
    void UploadSkin();
    void UploadGammaRamp();
    void RenderUi(int w, int h);
    void ReleaseOldTextures();
    void ApplySettings();
    void MaybeDiag();

    SDL_GLContext ctx_ = nullptr;
    uint32_t guest_w_ = 640, guest_h_ = 480;
    float scale_ = kRenderScaleCap;
    bool ui_ = false;
    bool skin_tried_ = false;
    GLuint skin_ = 0;
    GLuint lut_ = 0;
    GLuint dummy_[3] = {};  // 2D, 3D (a 2D stand-in), cube
    GLuint quad_vbo_ = 0;
    // M5 full-23: 3 rotating streaming rings. glBufferSubData into a buffer the GPU
    // is still reading makes the old Mali driver stall the CPU until those draws
    // finish; rotating per Present and orphaning on reuse keeps uploads off the
    // in-flight buffer. Same for indices (was glBufferData orphan per draw).
    static constexpr int kDynRings = 3;
    GLuint dyn_vbo_[kDynRings] = {}, dyn_ibo_[kDynRings] = {};
    int dyn_ring_ = 0;
    uint32_t dyn_at_ = 0, dyn_iat_ = 0;
    bool dyn_orphan_ = true;
    GlProgram quad_prog_, fallback_prog_;
    std::unordered_map<uint64_t, GlProgram> programs_;
    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint64_t, Tex> textures_;
    size_t texture_bytes_ = 0;
    Target* draw_rt_ = nullptr;
    Target* draw_ds_ = nullptr;
    Assembled asm_;
    uint8_t ramp_[768] = {};
    bool ramp_dirty_ = false;
    bool gamma_ = false;
    uint64_t presents_ = 0;
    uint64_t clears_ = 0, draws_ = 0, copies_ = 0, present_calls_ = 0, makecurrent_fails_ = 0;
    // M4: where Draw calls die before reaching a target (full-11: draws counted, target draws 0)
    uint64_t prog_attempts_ = 0, prog_hits_ = 0, prog_translated_ = 0, prog_fallback_ = 0;
    uint64_t skip_depthcopy_ = 0, skip_assemble_ = 0, skip_notarget_ = 0, skip_glow_ = 0,
             skip_noprog_ = 0, skip_ring_ = 0, reached_gl_ = 0;
    std::chrono::steady_clock::time_point diag_t_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_swap_ = std::chrono::steady_clock::now();
    uint64_t diag_presents_ = 0, diag_clears_ = 0, diag_draws_ = 0, diag_copies_ = 0;
    uint32_t last_clear_color_ = 0;
    bool diag_readback_due_ = false;
    uint64_t sample_frame_ = ~0ull;  // M5 full-26: log every draw of this present
    uint64_t diag_count_ = 0;
    // M5 perf state caches: on a tile-based Mali-400 an FBO re-attach or rebind
    // per draw forces a tile flush/resolve; sampler params and program switches
    // are driver calls the menu repeats identically every draw
    GLint bound_fbo_ = -1;
    uint64_t fbo_binds_ = 0, depth_attaches_ = 0, ring_orphans_ = 0;
    GLuint cur_prog_ = 0;
    uint32_t attrib_mask_ = 0;
    std::unordered_map<uint64_t, uint64_t> sampler_cache_;
    // M5 full-36 state caches: gameplay repeats identical fixed state, viewport,
    // scissor and texture binds for most of ~550 draws/frame; each redundant GL
    // call is Mali driver work. Invalidated wherever Blit/Clear/Copy/Present
    // touch the same state behind Draw's back.
    uint64_t fixed_state_key_ = 0;
    bool fixed_state_valid_ = false;
    int32_t vp_cache_[8] = {};
    bool vp_valid_ = false;
    GLuint bound_tex_[4] = {};
    GLenum bound_tex_target_[4] = {};
    struct CachedBind { GLuint tex; DrawTextures stages; };
    std::unordered_map<uint64_t, CachedBind> bind_cache_;
    uint64_t bind_cache_frame_ = ~0ull;
    struct Np3Entry { uint64_t sig; std::vector<float> data; };
    std::unordered_map<uint64_t, Np3Entry> np3_cache_;
    // full-43: static VBO/IBO cache. Client arrays make the Mali driver copy
    // ~3.4MB of vertices + 0.37MB of indices per frame at draw time. A buffer
    // whose sampled signature is unchanged on a second sighting is uploaded
    // once as GL_STATIC_DRAW and rebound after that; dynamic buffers whose
    // signature keeps changing never enter the cache.
    struct BufEntry { GLuint buf = 0; uint64_t sig = 0; uint32_t bytes = 0; int seen = 0; };
    std::unordered_map<uint64_t, BufEntry> buf_cache_;
    size_t buf_cache_bytes_ = 0;
    uint64_t buf_hits_ = 0, buf_uploads_ = 0;
    double t_fbo_bind_ms_ = 0, t_fixed_ms_ = 0;
    GLuint CachedGlBuffer(GLenum target, const void* ptr, uint32_t bytes) {
        if (!ptr || bytes < 2048) return 0;
        const uint8_t* b = static_cast<const uint8_t*>(ptr);
        uint64_t sig = Hash(b, 256);
        sig = Hash(b + bytes / 2 - 128, 256, sig);
        sig = Hash(b + bytes - 256, 256, sig);
        uint64_t key = Hash(&ptr, sizeof(ptr)) ^ (uint64_t(bytes) << 1) ^
                       (target == GL_ELEMENT_ARRAY_BUFFER ? 0x9E3779B97F4A7C15ull : 0);
        auto it = buf_cache_.find(key);
        if (it == buf_cache_.end()) {
            if (buf_cache_.size() > 2048) return 0;
            BufEntry e; e.sig = sig; e.bytes = bytes; e.seen = 1;
            buf_cache_[key] = e;
            return 0;
        }
        BufEntry& e = it->second;
        if (e.sig != sig) { e.sig = sig; e.seen = 1; return 0; }
        if (e.buf) { buf_hits_++; return e.buf; }
        if (++e.seen < 2) return 0;
        if (buf_cache_bytes_ + bytes > (48u << 20)) return 0;
        glGenBuffers(1, &e.buf);
        glBindBuffer(target, e.buf);
        glBufferData(target, GLsizeiptr(bytes), ptr, GL_STATIC_DRAW);
        buf_cache_bytes_ += bytes;
        buf_uploads_++;
        return e.buf;
    }
    double t_draw_ms_ = 0, t_present_ms_ = 0, t_swap_ms_ = 0, t_ui_ms_ = 0;
    double t_bindtex_ms_ = 0, t_uniforms_ms_ = 0, t_assemble_ms_ = 0;
    // M5 full-23 fine Draw profile: full-22 draw 619ms/frame with assemble+bindtex+
    // uniforms only ~8ms, so ~610ms sat in the unmeasured rest of Draw
    double t_setup_ms_ = 0, t_fbo_state_ms_ = 0, t_texbind_ms_ = 0;
    double t_vupload_ms_ = 0, t_gldraw_ms_ = 0;
    double t_vorphan_ms_ = 0, t_vcopy_ms_ = 0, t_vsub_ms_ = 0, t_vattrib_ms_ = 0;
    std::vector<uint8_t> vstaging_;
    // M5 full-25: client-array arenas, 3 rotating per Present. glBufferSubData
    // syncs ~617ms/frame on this Mali driver even into a fresh ring region;
    // client arrays hand the driver CPU pointers and let it copy at draw time.
    // Arenas append within a frame so pointers stay valid until Present.
    std::vector<uint8_t> varena_[3];
    uint32_t varena_at_ = 0;
    int varena_ring_ = 0;
    uint64_t client_draws_ = 0;
    // full-37 census: where draws/indices go (rt x prog x state), light maxima,
    // front surface identity so the secondary 640x480 pass can be named
    struct Census { uint64_t draws=0, idx=0; };
    std::unordered_map<uint64_t, Census> census_;
    uint32_t front_data_ = 0;
    uint64_t skip_noop_ = 0;
    float light_max_[8] = {};
    // full-38: census showed the whole scene drawn twice per present, identical
    // counts/indices to both 640x480 RTs. Skip the second identical draw when
    // it targets a different RT in the same present interval.
    std::unordered_map<uint64_t, uint32_t> seen_draws_;
    uint64_t skip_dup_ = 0;
    // full-39: triangle decimation for large opaque draws (VS-bound Mali-400)
    std::vector<uint32_t> dec_[3];
    int dec_ring_ = 0;
    uint64_t dec_idx_saved_ = 0;
    // full-40: batch consecutive identical opaque draws into one glDrawElements
    uint64_t batch_sig_ = 0;
    size_t batch_at_ = 0;
    uint32_t batch_count_ = 0, batch_draws_ = 0;
    uint64_t batched_ = 0;
    void FlushBatch() {
        if (!batch_count_) return;
        glDrawElements(GL_TRIANGLES, GLsizei(batch_count_), GL_UNSIGNED_INT,
                       dec_[dec_ring_].data() + batch_at_);
        batch_count_ = 0; batch_draws_ = 0; batch_sig_ = 0;
    }
    uint64_t vbytes_ = 0, ibytes_ = 0;
    uint64_t tex_uploads_ = 0, tex_upload_bytes_ = 0, target_uploads_ = 0;
    void BindFboRaw(GLuint fbo) {
        if (bound_fbo_ == GLint(fbo)) return;
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        bound_fbo_ = GLint(fbo);
        fbo_binds_++;
    }
    std::atomic<uint64_t> presents_done_{0};
    double fps_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
    // what the driver actually gave us, logged at Init and used to clamp texture work
    GLint max_texture_ = 2048;
    GLint max_varyings_ = 8;
    GLint max_frag_uniforms_ = 16;
    bool depth_texture_ = false;
    bool etc1_ = false;
};

bool Gles2Backend::MakeCurrent() {
    if (!ctx_) return false;
    if (SDL_GL_GetCurrentContext() == ctx_) return true;
    if (SDL_GL_MakeCurrent(host::Window(), ctx_)) return true;
    // EGL_BAD_ACCESS here means the context is still current on another thread (Init must release it);
    // count and say so, throttled, instead of every entry point silently returning
    if (++makecurrent_fails_ <= 3 || makecurrent_fails_ % 600 == 0)
        LOGE("gles2: MakeCurrent failed (%llu): %s", (unsigned long long)makecurrent_fails_, SDL_GetError());
    return false;
}

void Gles2Backend::LogLimits() {
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture_);
    glGetIntegerv(GL_MAX_VARYING_VECTORS, &max_varyings_);
    glGetIntegerv(GL_MAX_FRAGMENT_UNIFORM_VECTORS, &max_frag_uniforms_);
    const char* ext = reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS));
    std::string exts = ext ? ext : "";
    GLint frag_highp[2] = {}, frag_highp_prec = 0;
    glGetShaderPrecisionFormat(GL_FRAGMENT_SHADER, GL_HIGH_FLOAT, frag_highp, &frag_highp_prec);
    LOGI("gles2: fragment highp range %d..%d prec %d (0 = unsupported, DC/varyings stay mediump)",
         frag_highp[0], frag_highp[1], frag_highp_prec);
    depth_texture_ = exts.find("GL_OES_depth_texture") != std::string::npos;
    etc1_ = exts.find("GL_OES_compressed_ETC1_RGB8_texture") != std::string::npos;
    LOGI("gles2: %s / %s, max texture %d, varyings %d, fragment uniforms %d, depth texture %d, ETC1 %d",
         glGetString(GL_VENDOR), glGetString(GL_RENDERER), max_texture_, max_varyings_, max_frag_uniforms_,
         int(depth_texture_), int(etc1_));
}

bool Gles2Backend::CreateFixedObjects() {
    // dummy textures: a stage without a texture reads black, as in the Vulkan backend
    const uint8_t black[4] = {0, 0, 0, 255};
    for (int i = 0; i < 3; i++) {
        glGenTextures(1, &dummy_[i]);
        GLenum target = i == 2 ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
        glBindTexture(target, dummy_[i]);
        if (target == GL_TEXTURE_CUBE_MAP) {
            for (int f = 0; f < 6; f++)
                glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, black);
        } else {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, black);
        }
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    glGenTextures(1, &lut_);
    glBindTexture(GL_TEXTURE_2D, lut_);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    uint8_t identity[256 * 4];
    for (int i = 0; i < 256; i++) {
        identity[i * 4 + 0] = identity[i * 4 + 1] = identity[i * 4 + 2] = uint8_t(i);
        identity[i * 4 + 3] = 255;
    }
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, identity);

    const float quad[6][2] = {{-1, -1}, {1, -1}, {-1, 1}, {-1, 1}, {1, -1}, {1, 1}};
    glGenBuffers(1, &quad_vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, quad_vbo_);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
    for (int i = 0; i < kDynRings; i++) {
        glGenBuffers(1, &dyn_vbo_[i]);
        glBindBuffer(GL_ARRAY_BUFFER, dyn_vbo_[i]);
        glBufferData(GL_ARRAY_BUFFER, kUploadSize, nullptr, GL_DYNAMIC_DRAW);
        glGenBuffers(1, &dyn_ibo_[i]);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, dyn_ibo_[i]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, kUploadSize / 4, nullptr, GL_DYNAMIC_DRAW);
    }
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);

    if (!LinkGl(quad_prog_, kQuadVs, kQuadFs)) return false;
    if (!LinkGl(fallback_prog_, kFallbackVs, kFallbackFs)) return false;
    return true;
}

bool Gles2Backend::Init(uint32_t width, uint32_t height) {
    __android_log_print(ANDROID_LOG_INFO, "BLACK", "gles2: Init %ux%u (direct)", width, height);
    guest_w_ = width;
    guest_h_ = height;
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 0);    // depth lives in target FBOs, not the window
    SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 0);
    ctx_ = SDL_GL_CreateContext(host::Window());
    if (!ctx_) {
        LOGE("gles2: no ES 2.0 context: %s", SDL_GetError());
        return false;
    }
    if (!MakeCurrent()) {
        LOGE("gles2: context will not go current: %s", SDL_GetError());
        return false;
    }
    int swap_rc = SDL_GL_SetSwapInterval(1);
    int swap_interval = -99;
    SDL_GL_GetSwapInterval(&swap_interval);
    LOGI("gles2: SetSwapInterval(1) rc %d, interval now %d", swap_rc, swap_interval);
    LogLimits();
    if (!CreateFixedObjects()) return false;
    scale_ = std::min(app::RenderScale(guest_h_), kRenderScaleCap);
    // ImGui over ES2: same overlay the Vulkan backend draws, opengl3 backend in ES2 mode
    ui_ = ImGui_ImplOpenGL3_Init("#version 100");
    if (!ui_) LOGW("gles2: ImGui ES2 init failed, no overlay");
    int w = 0, h = 0;
    host::WindowPixels(w, h);
    LOGI("gles2: %ux%u guest, %dx%d screen, render scale %.3f", width, height, w, h, scale_);
    // Init runs on the title thread but every other entry point runs on the render thread, and an
    // EGL context can be current on only one thread: leaving it current here made every render-thread
    // MakeCurrent fail with EGL_BAD_ACCESS and the screen stayed black while the game executed (M4).
    SDL_GL_MakeCurrent(host::Window(), nullptr);
    return true;
}

// ---- targets

void Gles2Backend::DestroyTarget(Target& t) {
    if (t.fbo && bound_fbo_ == GLint(t.fbo)) bound_fbo_ = -1;
    if (t.fb_tex) glDeleteTextures(1, &t.fb_tex);
    if (t.tex) glDeleteTextures(1, &t.tex);
    if (t.depth_rb) glDeleteRenderbuffers(1, &t.depth_rb);
    if (t.fbo) glDeleteFramebuffers(1, &t.fbo);
    t = Target{};
}

Target* Gles2Backend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data), gw, gh;
    SurfaceSize(s, gw, gh);
    auto it = targets_.find(TargetMapKey(data, depth));
    if (it == targets_.end() || it->second.gw != gw || it->second.gh != gh) return nullptr;
    return &it->second;
}

void Gles2Backend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    if (draw_rt_ == &it->second) draw_rt_ = nullptr;
    if (draw_ds_ == &it->second) draw_ds_ = nullptr;
    DestroyTarget(it->second);
    targets_.erase(it);
}

Target* Gles2Backend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(s.data), gw, gh;
    SurfaceSize(s, gw, gh);
    uint64_t key = TargetMapKey(data, depth);
    auto it = targets_.find(key);
    if (it != targets_.end() && it->second.gw == gw && it->second.gh == gh) return &it->second;
    if (it != targets_.end()) ReleaseTarget(it);
    Target t;
    t.depth = depth;
    t.gw = gw;
    t.gh = gh;
    t.w = std::clamp(uint32_t(std::lround(gw * scale_)), 1u, kMaxTargetDim);
    t.h = std::clamp(uint32_t(std::lround(gh * scale_)), 1u, kMaxTargetDim);
    glGenFramebuffers(1, &t.fbo);
    BindFboRaw(t.fbo);
    if (depth) {
        glGenRenderbuffers(1, &t.depth_rb);
        glBindRenderbuffer(GL_RENDERBUFFER, t.depth_rb);
        // packed depth24+stencil8 where the driver takes it, depth16 alone where it does not
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8_OES, GLsizei(t.w), GLsizei(t.h));
        if (glGetError() == GL_NO_ERROR) {
            t.stencil = true;
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, t.depth_rb);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, t.depth_rb);
        } else {
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, GLsizei(t.w), GLsizei(t.h));
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, t.depth_rb);
            LOGW("gles2: no packed depth24/stencil8, depth target is depth16 without stencil");
        }
        glClearDepthf(1.0f);
        glClearStencil(0);
        glClear(GL_DEPTH_BUFFER_BIT | (t.stencil ? GL_STENCIL_BUFFER_BIT : 0));
    } else {
        glGenTextures(1, &t.tex);
        glBindTexture(GL_TEXTURE_2D, t.tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, GLsizei(t.w), GLsizei(t.h), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        LOGE("gles2: no %ux%u %s target (FBO incomplete)", t.w, t.h, depth ? "depth" : "colour");
        DestroyTarget(t);
        BindFboRaw(0);
        return nullptr;
    }
    BindFboRaw(0);
    if (!depth) t.attached_depth_rb = t.attached_stencil_rb = 0;
    t.data = data;
    t.bytes = depth ? gw * gh * 4 : GuestPitch(gw) * gh;
    t.epoch = DirtyEpoch(data);
    t.sig = MemSig(data, t.bytes);
    Target& ref = targets_[key];
    ref = std::move(t);
    return &ref;
}

// one FBO per target, but a draw wants colour and depth together: attach the depth renderbuffer
// onto the colour target's FBO for the draw (and detach after), the ES2 stand-in for Vulkan's
// dynamic rendering attachment pair. A depth-only draw binds the depth target's own FBO.
void Gles2Backend::BindTargetFbo(Target* color, Target* depth) {
    if (color) {
        BindFboRaw(color->fbo);
        GLint want_depth = (depth && depth->depth_rb) ? GLint(depth->depth_rb) : 0;
        GLint want_stencil = (depth && depth->depth_rb && depth->stencil) ? GLint(depth->depth_rb) : 0;
        // attachments live on the FBO object and survive binds; caching them per
        // target (not per bind) stops the depth re-attach after every Present
        // full-42: never detach depth/stencil once attached — detaching and
        // re-attaching 6x/frame flushes Mali tiles; depth/stencil tests are
        // already gated by fixed state when the guest has no DS bound
        if (want_depth && color->attached_depth_rb != want_depth) {
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, GLuint(want_depth));
            color->attached_depth_rb = want_depth;
            depth_attaches_++;
        }
        if (want_stencil && color->attached_stencil_rb != want_stencil) {
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, GLuint(want_stencil));
            color->attached_stencil_rb = want_stencil;
            depth_attaches_++;
        }
    } else if (depth) {
        BindFboRaw(depth->fbo);
    } else {
        BindFboRaw(0);
    }
}

void Gles2Backend::Blit(GLuint src_tex, uint32_t src_w, uint32_t src_h, int32_t dx, int32_t dy, int32_t dw,
                        int32_t dh, bool gamma, bool keep_alpha, bool flip_y) {
    fixed_state_valid_ = false; vp_valid_ = false;  // full-36 cache invalidation
    (void)src_w;
    (void)src_h;
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(quad_prog_.prog);
    cur_prog_ = quad_prog_.prog;
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, src_tex);
    glUniform1i(glGetUniformLocation(quad_prog_.prog, "img"), 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, lut_);
    glUniform1i(glGetUniformLocation(quad_prog_.prog, "lut"), 1);
    glActiveTexture(GL_TEXTURE0);
    // guest rows run top-down, GL texture rows bottom-up: the rect flips unless the caller already did
    float uv[4] = {0, flip_y ? 1.0f : 0.0f, 1, flip_y ? -1.0f : 1.0f};
    glUniform4fv(glGetUniformLocation(quad_prog_.prog, "uvrect"), 1, uv);
    float opts[4] = {gamma ? 1.0f : 0.0f, keep_alpha ? 1.0f : 0.0f, 0, 0};
    glUniform4fv(glGetUniformLocation(quad_prog_.prog, "opts"), 1, opts);
    glViewport(dx, dy, dw, dh);
    glBindBuffer(GL_ARRAY_BUFFER, quad_vbo_);
    GLint p = glGetAttribLocation(quad_prog_.prog, "p");
    glEnableVertexAttribArray(GLuint(p));
    glVertexAttribPointer(GLuint(p), 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisableVertexAttribArray(GLuint(p));
    attrib_mask_ = 0;  // Blit touched attrib state outside the draw mask
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

// CPU pixels of a colour surface into its target, scaled; after a Sync only the changed ones
void Gles2Backend::UploadTarget(Target& t, const Surface& s) {
    TextureDesc d;
    if (!DescribeSurface(s, d) && !Describe(s.header, d)) return;
    if (Format(d.format).depth) return;
    std::vector<uint8_t> px;
    uint32_t pitch;
    DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, px, pitch);
    if (px.empty() || !d.width || !d.height) return;
    // DecodeLevel hands back BGRA rows; GL wants RGBA (or BGRA via EXT, not assumed on Mali-400)
    std::vector<uint8_t> rgba(size_t(d.width) * d.height * 4);
    for (uint32_t y = 0; y < d.height; y++)
        for (uint32_t x = 0; x < d.width; x++) {
            const uint8_t* c = &px[size_t(y) * pitch + size_t(x) * 4];
            uint8_t* o = &rgba[(size_t(d.height - 1 - y) * d.width + x) * 4];  // flip to GL row order
            o[0] = c[2]; o[1] = c[1]; o[2] = c[0]; o[3] = c[3];
        }
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, GLsizei(d.width), GLsizei(d.height), 0, GL_RGBA, GL_UNSIGNED_BYTE,
                 rgba.data());
    BindTargetFbo(&t, nullptr);
    Blit(tex, d.width, d.height, 0, 0, GLsizei(t.w), GLsizei(t.h), false, true, false);
    BindFboRaw(0);
    glDeleteTextures(1, &tex);
    target_uploads_++;
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

GLuint Gles2Backend::Feedback(Target& t) {
    if (!t.fb_tex) {
        glGenTextures(1, &t.fb_tex);
        glBindTexture(GL_TEXTURE_2D, t.fb_tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, GLsizei(t.w), GLsizei(t.h), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    }
    // copy the target into its feedback texture through a scratch FBO attachment swap
    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    BindFboRaw(fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.fb_tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
        Blit(t.tex, t.w, t.h, 0, 0, GLsizei(t.w), GLsizei(t.h), false, true, false);
    BindFboRaw(0);
    glDeleteFramebuffers(1, &fbo);
    return t.fb_tex;
}

// a depth buffer drawn as colour into another depth buffer's memory: ES2 has no depth blit without
// a depth texture, so this is a logged skip until shadow/depth sampling is designed (M4)
bool Gles2Backend::DepthCopy(const State& s) {
    TextureDesc d;
    if (!s.rt.header || !s.textures[0] || !Describe(s.textures[0], d) || Format(d.format).depth || d.cube ||
        d.depth != 1)
        return false;
    auto di = targets_.find(TargetMapKey(mem::VirtualFromPhysical(s.rt.data), true));
    auto si = targets_.find(TargetMapKey(d.data, true));
    if (di == targets_.end() || si == targets_.end() || di == si) return false;
    static bool logged = false;
    if (!logged) { logged = true; LOGW("gles2: depth copy skipped (no depth texture path yet)"); }
    return true;  // swallow the draw, as the Vulkan backend does after copying
}

// ---- textures

// ---- DXT on the CPU (ported from vulkan.cpp): Mali-400 has no BC textures, and
// DecodeLevel hands compressed levels back as raw DXT blocks, NOT texels. The
// first UploadTexture treated those blocks as BGRA rows, so every compressed
// menu texture sampled as coloured noise stripes (full-19: translated 3,
// fallback 0, text regions speckled). Vulkan only skips this when the GPU has
// BC; here it is unconditional for fi.compressed.

void Rgb565(uint16_t c, uint8_t* bgr) {
    bgr[2] = uint8_t((c >> 11) * 255 / 31);
    bgr[1] = uint8_t(((c >> 5) & 63) * 255 / 63);
    bgr[0] = uint8_t((c & 31) * 255 / 31);
}

void ColourBlock(const uint8_t* b, bool dxt1, uint8_t* out) {
    uint16_t c0 = uint16_t(b[0] | b[1] << 8), c1 = uint16_t(b[2] | b[3] << 8);
    uint8_t pal[4][4] = {};
    Rgb565(c0, pal[0]);
    Rgb565(c1, pal[1]);
    for (int i = 0; i < 4; i++) pal[i][3] = 255;
    for (int k = 0; k < 3; k++) {
        if (c0 > c1 || !dxt1) {
            pal[2][k] = uint8_t((2 * pal[0][k] + pal[1][k]) / 3);
            pal[3][k] = uint8_t((pal[0][k] + 2 * pal[1][k]) / 3);
        } else {
            pal[2][k] = uint8_t((pal[0][k] + pal[1][k]) / 2);
            pal[3][k] = 0;
        }
    }
    if (dxt1 && c0 <= c1) pal[3][3] = 0;
    uint32_t bits = uint32_t(b[4] | b[5] << 8 | b[6] << 16 | uint32_t(b[7]) << 24);
    for (int i = 0; i < 16; i++) std::memcpy(out + i * 4, pal[(bits >> (i * 2)) & 3], 4);
}

void DecodeDxt(Host host, const std::vector<uint8_t>& in, uint32_t row_pitch, uint32_t w, uint32_t h,
               std::vector<uint8_t>& out) {
    uint32_t block = host == Host::BC1 ? 8 : 16;
    uint32_t bw = std::max(1u, (w + 3) / 4), bh = std::max(1u, (h + 3) / 4);
    out.assign(size_t(w) * h * 4, 0);
    uint8_t px[64];
    for (uint32_t by = 0; by < bh; by++)
        for (uint32_t bx = 0; bx < bw; bx++) {
            size_t at = size_t(by) * row_pitch + size_t(bx) * block;
            if (at + block > in.size()) continue;
            const uint8_t* b = &in[at];
            ColourBlock(host == Host::BC1 ? b : b + 8, host == Host::BC1, px);
            if (host == Host::BC2) {
                for (int i = 0; i < 16; i++) px[i * 4 + 3] = uint8_t(((b[i / 2] >> ((i & 1) * 4)) & 15) * 17);
            } else if (host == Host::BC3) {
                uint8_t a[8] = {b[0], b[1]};
                if (a[0] > a[1]) {
                    for (int i = 1; i < 7; i++) a[i + 1] = uint8_t(((7 - i) * a[0] + i * a[1]) / 7);
                } else {
                    for (int i = 1; i < 5; i++) a[i + 1] = uint8_t(((5 - i) * a[0] + i * a[1]) / 5);
                    a[6] = 0;
                    a[7] = 255;
                }
                uint64_t bits = 0;
                for (int i = 0; i < 6; i++) bits |= uint64_t(b[2 + i]) << (8 * i);
                for (int i = 0; i < 16; i++) px[i * 4 + 3] = a[(bits >> (3 * i)) & 7];
            }
            for (uint32_t y = 0; y < 4 && by * 4 + y < h; y++)
                for (uint32_t x = 0; x < 4 && bx * 4 + x < w; x++)
                    std::memcpy(&out[(size_t(by * 4 + y) * w + bx * 4 + x) * 4], px + (y * 4 + x) * 4, 4);
        }
}

bool Gles2Backend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    (void)fi;
    if (tx.tex) {
        sampler_cache_.erase(uint64_t(tx.tex) << 2);
        sampler_cache_.erase(uint64_t(tx.tex) << 2 | 1);
        glDeleteTextures(1, &tx.tex);
        texture_bytes_ -= tx.bytes;
    }
    tx = Tex{};
    tx.d = d;
    tx.levels = d.levels;
    tx.target = d.cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
    if (d.depth > 1 && !d.cube) {
        // ES2 core has no 3D textures; OES_texture_3D is not assumed on the Mali-400
        static bool logged = false;
        if (!logged) { logged = true; LOGW("gles2: 3D texture sampled as its first slice (stub)"); }
    }
    glGenTextures(1, &tx.tex);
    if (!tx.tex) {
        textures_.erase(key);
        return false;
    }
    return true;
}

void Gles2Backend::UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p,
                                 const uint32_t* colours) {
    // every format lands as RGBA8888 rows from DecodeLevel (DXT decoded on the CPU, palettes expanded),
    // then the diet: downscale past kMaxTextureDim, RGB565 when the level is opaque. ETC1 encode on
    // the CPU per upload is the later step; the byte budget below is what keeps the process alive.
    uint32_t faces = d.cube ? 6 : 1;
    glBindTexture(tx.target, tx.tex);
    size_t bytes = 0;
    for (uint32_t f = 0; f < faces; f++) {
        for (uint32_t l = 0; l < tx.levels; l++) {
            std::vector<uint8_t> px;
            uint32_t pitch;
            DecodeLevel(d, l, f, p, colours, px, pitch);
            uint32_t mw = std::max(d.width >> l, 1u), mh = std::max(d.height >> l, 1u);
            if (px.empty()) continue;
            if (fi.compressed) {
                // DecodeLevel returns raw DXT blocks for compressed formats;
                // decode to BGRA texels like the Vulkan CPU path (full-19 noise)
                std::vector<uint8_t> decoded;
                DecodeDxt(fi.host, px, pitch, mw, mh, decoded);
                px = std::move(decoded);
                pitch = mw * 4;
            }
            if (l == 0 && f == 0)
                LOG_FIRST(12, "gles2: texture fmt %02X %ux%u levels %u compressed %d pitch %u "
                              "first px %02X %02X %02X %02X",
                          d.format, d.width, d.height, d.levels, int(fi.compressed), pitch,
                          px.size() > 3 ? px[0] : 0, px.size() > 3 ? px[1] : 0,
                          px.size() > 3 ? px[2] : 0, px.size() > 3 ? px[3] : 0);
            uint32_t factor = 1;
            while (mw / factor > kMaxTextureDim || mh / factor > kMaxTextureDim) factor *= 2;
            std::vector<uint8_t> scaled;
            const uint8_t* rows = px.data();
            uint32_t row_pitch = pitch, w = mw, h = mh;
            if (factor > 1) {
                scaled = Downscale(px.data(), pitch, mw, mh, factor, w, h);
                rows = scaled.data();
                row_pitch = w * 4;
            }
            // BGRA -> RGB565/RGBA, rows in guest order, NO flip (full-32): the
            // full-20 row flip plus the Present blit flip made single-quad draws
            // look upright but inverted the whole frame (logo guest y71..199
            // rendered at screen bottom, credits at top) and swapped the two
            // V-halves of the logo texture (left quad v0.5..1 sampled the ACK
            // half: "ACK BLA") and the glyph rows of the text atlas. Guest UV
            // v=0 is the first row in memory (D3D convention, as in the Vulkan
            // upload, which never flipped); GL v=0 is the first uploaded row,
            // so uploading in guest order is the identity mapping. Present
            // now blits without flip_y to match. NPOT clamp/no-mip as before.
            // M5 full-26: one pass straight to 565 (was BGRA->RGBA then RGBA->565,
            // two full-image loops on the per-frame 320x240 re-upload), and a
            // same-shape re-upload goes through glTexSubImage2D: glTexImage2D
            // reallocates storage the GPU may still be sampling, the same class
            // of driver sync that made glBufferSubData cost 617ms/frame (full-24).
            GLenum face = d.cube ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + f : GL_TEXTURE_2D;
            bool reuse = !d.cube && tx.levels == 1 && l == 0 && tx.up_w == w && tx.up_h == h &&
                         tx.up_internal != 0;
            std::vector<uint16_t> rgb565(size_t(w) * h);
            bool opaque = true;
            // PREP texto/logo (instrumentacao): alpha range decides whether the
            // RGB565 path (alpha forced to 1) can black-box the text atlas
            uint8_t amin = 255, amax = 0;
            for (uint32_t y = 0; y < h; y++) {
                const uint8_t* src = rows + size_t(y) * row_pitch;
                uint16_t* dst = &rgb565[size_t(y) * w];  // guest row order, no flip (full-32)
                for (uint32_t x = 0; x < w; x++) {
                    const uint8_t* c = src + size_t(x) * 4;  // BGRA
                    dst[x] = uint16_t(((c[2] >> 3) << 11) | ((c[1] >> 2) << 5) | (c[0] >> 3));
                    opaque &= c[3] == 255;
                    amin = std::min(amin, c[3]);
                    amax = std::max(amax, c[3]);
                }
            }
            if (l == 0 && f == 0 && (d.format == 0x0E || d.format == 0x0F || d.format == 0x12)) {
                static uint32_t alpha_logged = 0;
                if (!(alpha_logged & (1u << (d.format & 31)))) {
                    alpha_logged |= 1u << (d.format & 31);
                    LOGI("gles2: tex alpha fmt %02X %ux%u amin %u amax %u opaque %d",
                         d.format, d.width, d.height, amin, amax, int(opaque));
                }
            }
            // full-31 instrumentation: full-30 proved guest UV 0..1, DC[23].zw=0,
            // tm0 identity, alpha intact, addr 3/3 and force-clamp, yet the logo
            // still reads ACK BLA. Dump the decoded texels (pre-flip, BGRA rows
            // as DecodeDxt produced them) once per data address: if the PPM is
            // already rotated, the data/upload is the cause; if it reads BLACK,
            // the UV path between attribute and sampler is.
            if (l == 0 && f == 0 && fi.compressed && w <= 512 && h <= 512) {
                static uint32_t dumped[8] = {};
                static int dumped_n = 0;
                bool seen = false;
                for (int i = 0; i < dumped_n; i++) seen |= dumped[i] == d.data;
                if (!seen && dumped_n < 8) {
                    dumped[dumped_n++] = d.data;
                    char path[128];
                    std::snprintf(path, sizeof(path), "/sdcard/black-tex-%02X-%ux%u-%08X.ppm",
                                  d.format, w, h, d.data);
                    if (FILE* fp = std::fopen(path, "wb")) {
                        std::fprintf(fp, "P6\n%u %u\n255\n", w, h);
                        for (uint32_t y = 0; y < h; y++)
                            for (uint32_t x = 0; x < w; x++) {
                                const uint8_t* c = rows + size_t(y) * row_pitch + size_t(x) * 4;
                                uint8_t rgb[3] = {c[2], c[1], c[0]};  // BGRA -> RGB
                                std::fwrite(rgb, 1, 3, fp);
                            }
                        std::fclose(fp);
                        LOGI("gles2: tex dumped %s", path);
                    }
                }
            }
            if (opaque && !fi.depth) {
                if (reuse && tx.up_internal == GL_RGB)
                    glTexSubImage2D(face, 0, 0, 0, GLsizei(w), GLsizei(h), GL_RGB,
                                    GL_UNSIGNED_SHORT_5_6_5, rgb565.data());
                else
                    glTexImage2D(face, GLint(l), GL_RGB, GLsizei(w), GLsizei(h), 0, GL_RGB,
                                 GL_UNSIGNED_SHORT_5_6_5, rgb565.data());
                if (l == 0 && f == 0) { tx.up_w = w; tx.up_h = h; tx.up_internal = GL_RGB; }
                bytes += rgb565.size() * 2;
            } else {
                std::vector<uint8_t> rgba(size_t(w) * h * 4);
                for (uint32_t y = 0; y < h; y++)
                    for (uint32_t x = 0; x < w; x++) {
                        const uint8_t* c = rows + size_t(y) * row_pitch + size_t(x) * 4;
                        uint8_t* o = &rgba[(size_t(y) * w + x) * 4];  // guest row order, no flip (full-32)
                        o[0] = c[2]; o[1] = c[1]; o[2] = c[0]; o[3] = c[3];
                    }
                if (reuse && tx.up_internal == GL_RGBA)
                    glTexSubImage2D(face, 0, 0, 0, GLsizei(w), GLsizei(h), GL_RGBA,
                                    GL_UNSIGNED_BYTE, rgba.data());
                else
                    glTexImage2D(face, GLint(l), GL_RGBA, GLsizei(w), GLsizei(h), 0, GL_RGBA,
                                 GL_UNSIGNED_BYTE, rgba.data());
                if (l == 0 && f == 0) { tx.up_w = w; tx.up_h = h; tx.up_internal = GL_RGBA; }
                bytes += rgba.size();
            }
        }
    }
    texture_bytes_ = texture_bytes_ - tx.bytes + bytes;
    tx.bytes = bytes;
    tex_uploads_++;
    tex_upload_bytes_ += bytes;
    // M5 full-26: name the texture that re-uploads every frame (full-25:
    // ~1 upload/frame, ~146KB, bindtex 6.5ms) so its identity is in the log
    if (++tx.uploads > 1)
        LOG_FIRST(20, "gles2: tex re-upload #%llu data %08X fmt %02X %ux%u levels %u bytes %zu",
                  (unsigned long long)tx.uploads, d.data, d.format, d.width, d.height, d.levels, bytes);
}

GLuint Gles2Backend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                      DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    const uint64_t key = uint64_t(palette.va) << 32 | d.data;
    Tex& tx = textures_[key];
    bool same = SameTexture(tx, d);
    if (!same && !CreateTexture(tx, d, fi, key)) return 0;
    Tex& t = textures_[key];
    if (t.frame != presents_ + 1 || !same || t.palette != palette.hash) {
        t.frame = presents_ + 1;
        t.palette = palette.hash;
        uint64_t sig = MemSig(d.data, TotalSize(d)) ^ DirtyEpoch(d.data) ^ palette.hash;
        if (sig != t.sig || !same) {
            t.sig = sig;
            UploadTexture(t, d, fi, static_cast<const uint8_t*>(kernel::HostPtr(d.data)),
                          palette.va ? palette.colours : nullptr);
        }
    }
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    stages.levels[stage] = t.levels;
    stages.target[stage] = t.target;
    return t.tex;
}

GLuint Gles2Backend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t,
                                       DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    if (&t == draw_ds_) return 0;
    bool feedback = &t == draw_rt_;
    stages.rt[stage] = true;
    stages.gw[stage] = t.depth ? 0 : t.gw;
    if (!t.depth && LatchCpuWrite(t)) {
        Surface su;
        su.header = s.textures[size_t(stage)];
        UploadTarget(t, su);
    }
    info.kind = kTex2D;
    stages.k[stage] = float(t.w) / std::max(t.gw, 1u);
    if (feedback) return Feedback(t);
    if (t.depth) {
        // sampling a depth target needs a depth texture; the renderbuffer cannot be sampled
        info.shadow = ShadowDepthKind(d.format);
        static bool logged = false;
        if (!logged) { logged = true; LOGW("gles2: depth target sampled as black (shadow stub)"); }
        return 0;
    }
    return t.tex;
}

GLuint Gles2Backend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    info = {};
    stages.rt[stage] = false;
    stages.gw[stage] = 0;
    stages.k[stage] = 1;
    stages.levels[stage] = 1;
    stages.target[stage] = GL_TEXTURE_2D;
    TextureDesc d;
    if (!s.textures[size_t(stage)] || !Describe(s.textures[size_t(stage)], d)) return 0;
    const FormatInfo& fi = Format(d.format);
    info.kind = TextureKind(d);
    info.rect = d.linear;
    auto tit = targets_.find(TargetMapKey(d.data, fi.depth));
    if (tit != targets_.end() && !d.cube && d.depth == 1 && !fi.compressed)
        return BindTargetTexture(s, stage, d, tit->second, stages);
    return BindGuestTexture(s, stage, d, fi, stages);
}

bool Gles2Backend::BindStageTextures(const State& s, DrawTextures& stages) {
    // full-36: the same texture header binds hundreds of times per frame and
    // BindTexture re-Describes/re-hashes it every time (bindtex 23-90ms/frame
    // in gameplay). Cache guest-texture binds for the frame; render targets
    // are never cached (feedback depends on the current rt/ds).
    if (bind_cache_frame_ != presents_) { bind_cache_.clear(); bind_cache_frame_ = presents_; }
    for (int i = 0; i < 4; i++) {
        uint64_t key = (uint64_t(s.textures[size_t(i)]) << 32) |
                       (uint64_t(s.palettes[size_t(i)]) << 2) | uint64_t(i);
        auto it = s.textures[size_t(i)] ? bind_cache_.find(key) : bind_cache_.end();
        if (it != bind_cache_.end()) {
            stages.tex[i] = it->second.tex;
            stages.info[i] = it->second.stages.info[i];
            stages.rt[i] = false;
            stages.gw[i] = 0;
            stages.k[i] = it->second.stages.k[i];
            stages.levels[i] = it->second.stages.levels[i];
            stages.target[i] = it->second.stages.target[i];
            continue;
        }
        stages.tex[i] = BindTexture(s, i, stages);
        if (stages.tex[i] && !stages.rt[i] && s.textures[size_t(i)])
            bind_cache_[key] = CachedBind{stages.tex[i], stages};
    }
    for (int i = 0; i < 4; i++) {
        if (stages.tex[i]) continue;
        uint8_t kind = stages.info[i].kind;
        stages.tex[i] = dummy_[kind == kTex3D ? 1 : kind == kTexCube ? 2 : 0];
        stages.target[i] = kind == kTexCube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
        if (stages.info[i].shadow) stages.info[i].shadow = 0;
    }
    return true;
}

void Gles2Backend::ApplySampler(const State& s, int i, const DrawTextures& stages) {
    const auto& t = s.tss[size_t(i)];
    GLenum target = stages.target[i];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    bool bilinear = effects::Prune(effects::kLightTextureFilter);
    bool mipped = t[kTssMipFilter] && stages.levels[i] > 1;
    GLenum min_filter = GL_NEAREST;
    if (lin(t[kTssMinFilter])) {
        if (mipped && t[kTssMipFilter] == kTexfLinear && !bilinear) min_filter = GL_LINEAR_MIPMAP_LINEAR;
        else if (mipped) min_filter = GL_LINEAR_MIPMAP_NEAREST;
        else min_filter = GL_LINEAR;
    } else if (mipped) {
        min_filter = GL_NEAREST_MIPMAP_NEAREST;
    }
    // NPOT in ES2: no mipmaps, no repeat. The guest does both; clamp and drop mips rather than
    // sample an incomplete texture (which reads black and hides the bug).
    TextureDesc d;
    bool npot = false;
    if (s.textures[size_t(i)] && Describe(s.textures[size_t(i)], d))
        npot = !IsPot(d.width) || !IsPot(d.height);
    if (npot) {
        if (min_filter == GL_LINEAR_MIPMAP_LINEAR || min_filter == GL_LINEAR_MIPMAP_NEAREST)
            min_filter = GL_LINEAR;
        if (min_filter == GL_NEAREST_MIPMAP_NEAREST) min_filter = GL_NEAREST;
    }
    GLenum mag_filter = lin(t[kTssMagFilter]) ? GL_LINEAR : GL_NEAREST;
    // M5 full-28 diagnostic kept for full-29: guest addr for logo/text is
    // 3/3 (clamp) and force-clamp still showed ACK BLA with edge smear, so
    // the UV offset is real and upstream of the sampler. Instrumentation
    // (sample attribs, GLSL lines, tex alpha) names where it comes from.
    GLenum wrap_s = GL_CLAMP_TO_EDGE;
    GLenum wrap_t = GL_CLAMP_TO_EDGE;
    (void)npot;
    uint64_t skey = uint64_t(stages.tex[i]) << 2 | (target == GL_TEXTURE_CUBE_MAP ? 1 : 0);
    uint64_t sval = uint64_t(min_filter) | uint64_t(mag_filter) << 16 | uint64_t(wrap_s) << 32 |
                    uint64_t(wrap_t) << 48;
    auto sit = sampler_cache_.find(skey);
    if (sit == sampler_cache_.end() || sit->second != sval) {
        sampler_cache_[skey] = sval;
        glActiveTexture(GL_TEXTURE0 + i);  // full-36: bind cache may not have activated it
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GLint(min_filter));
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GLint(mag_filter));
        glTexParameteri(target, GL_TEXTURE_WRAP_S, GLint(wrap_s));
        glTexParameteri(target, GL_TEXTURE_WRAP_T, GLint(wrap_t));
    }
    // no anisotropy, no LOD bias, no border colour in core ES2: accepted losses, noted in the report
}

// ---- programs and fixed state

// The cbuffer prune shrinks DC/VC per stage to the max constant index that stage reads, so VS and
// FS end up declaring the same uniform array at different sizes and the Mali linker rejects the
// program (full-15: "L0010 Uniform 'DC' differ on array size", both menu programs, magenta stayed).
// Grow both declarations to the larger size before linking; upload already sends min(size, source).
// FS declarations carry a precision qualifier ("uniform mediump vec4 DC[131]"); a plain
// "uniform vec4" search misses them and reads -1 (full-16: DC 2/-1, L0010 again). A stage
// that truly does not declare the array (VC in the FS) needs no harmonization: the Mali
// linker only rejects two declarations of different sizes, and injecting an unused
// VC[192] into the FS would blow its uniform budget for nothing.
// Size alone was not enough (full-18: compile passed, link failed "L0010 Uniform 'DC'
// differ on precision"): the VS declares "uniform vec4 DC[24]" (vertex default precision
// is highp) while the FS declares "uniform mediump vec4 DC[24]" after the highp->mediump
// rewrite, and the Mali linker requires a shared uniform to carry the same precision in
// both stages. Fragment highp is not guaranteed on Mali-400, so the shared declaration
// goes mediump in BOTH stages. Only arrays declared in both stages are touched: VC is
// VS-only in the menu programs and keeps highp, which its transform constants want.
// The same precision rule applies to varyings (VS default highp vs FS default mediump),
// so var<loc> declarations are pinned to mediump in both stages too -- that is the
// precision the fragment side interpolates at anyway.
size_t FindUniformArray(const std::string& src, const char* name, std::string* decl_out) {
    for (const char* q : {"uniform vec4 ", "uniform mediump vec4 ", "uniform highp vec4 ",
                          "uniform lowp vec4 "}) {
        std::string decl = std::string(q) + name + "[";
        size_t at = src.find(decl);
        if (at != std::string::npos) {
            if (decl_out) *decl_out = decl;
            return at;
        }
    }
    return std::string::npos;
}
int UniformArraySize(const std::string& src, const char* name) {
    std::string decl;
    size_t at = FindUniformArray(src, name, &decl);
    if (at == std::string::npos) return -1;
    return std::atoi(src.c_str() + at + decl.size());
}
void SetUniformArraySize(std::string& src, const char* name, int size) {
    std::string decl;
    size_t at = FindUniformArray(src, name, &decl);
    if (at == std::string::npos) return;
    size_t close = src.find("];", at);
    if (close == std::string::npos) return;
    char buf[80];
    // replace through the original "];" too: stopping at close kept it and
    // produced "DC[24]];" (full-17 shader compile L0001 on both stages).
    // The declaration is rewritten with an explicit mediump qualifier in both
    // stages: a shared uniform must carry the same precision in VS and FS or
    // the Mali linker rejects it (full-18 L0010 differ on precision), and
    // fragment highp is not guaranteed on Mali-400.
    std::snprintf(buf, sizeof(buf), "uniform mediump vec4 %s[%d];", name, size);
    src.replace(at, close + 2 - at, buf);
}
void HarmonizeUniformArrays(std::string& vs, std::string& fs) {
    for (const char* name : {"DC", "VC"}) {
        int a = UniformArraySize(vs, name), b = UniformArraySize(fs, name);
        if (a < 0 || b < 0) continue;  // single-stage array: leave size and precision alone
        int m = std::max(a, b);
        SetUniformArraySize(vs, name, m);
        SetUniformArraySize(fs, name, m);
        LOGI("gles2: harmonized uniform %s array %d/%d -> %d precision mediump", name, a, b, m);
    }
    // varyings link by name and the Mali linker applies the same precision rule:
    // VS declarations default to highp, FS to mediump. Pin var<loc> to mediump
    // in both stages (the fragment interpolation precision on Mali-400 anyway).
    static const std::regex var_decl(R"(varying (?:highp |mediump |lowp )?(vec[234]|float|mat[234]) (var[0-9]+);)");
    vs = std::regex_replace(vs, var_decl, "varying mediump $1 $2;");
    fs = std::regex_replace(fs, var_decl, "varying mediump $1 $2;");
}

// full-30 instrumentation: the UV path lives in the translated shaders, but
// logcat chatty ate the full-29 log dump (burst at program creation). Write
// the full VS/FS to /sdcard/black-glsl/ instead; pull with adb after a test.
void DumpShaderFiles(uint64_t key, const std::string& vs, const std::string& fs) {
    char path[128];
    std::snprintf(path, sizeof(path), "/sdcard/black-glsl-%016llx-vs.txt", (unsigned long long)key);
    if (FILE* f = std::fopen(path, "w")) { std::fwrite(vs.data(), 1, vs.size(), f); std::fclose(f); }
    std::snprintf(path, sizeof(path), "/sdcard/black-glsl-%016llx-fs.txt", (unsigned long long)key);
    if (FILE* f = std::fopen(path, "w")) { std::fwrite(fs.data(), 1, fs.size(), f); std::fclose(f); }
    LOGI("gles2: glsl dumped %016llx vs %zu fs %zu", (unsigned long long)key, vs.size(), fs.size());
}

GlProgram* Gles2Backend::EnsureProgram(const State& s, const Assembled& a, DrawShaders& sh,
                                       const DrawTextures& stages) {
    uint64_t key = sh.vkey ^ (sh.pkey * kPixelKeySalt);
    auto it = programs_.find(key);
    if (it != programs_.end()) { prog_hits_++; return &it->second; }
    prog_attempts_++;
    std::string vs = TranslateHlsl(VertexHlsl(s, a, sh), true);
    PixelKey pk = MakePixelKey(s, stages.info);
    std::string fs = TranslateHlsl(PixelHlsl(pk), false);
    HarmonizeUniformArrays(vs, fs);
    DumpShaderFiles(key, vs, fs);
    LOGI("gles2: program attempt %016llx vs %zu fs %zu bytes DC %d/%d VC %d/%d",
         (unsigned long long)key, vs.size(), fs.size(), UniformArraySize(vs, "DC"),
         UniformArraySize(fs, "DC"), UniformArraySize(vs, "VC"), UniformArraySize(fs, "VC"));
    GlProgram& p = programs_[key];
    if (vs.empty() || fs.empty() || !LinkGl(p, vs, fs)) {
        prog_fallback_++;  // negative cache: this key stays flat, never retranslated per draw
        // a shader that fails translation/link keeps the flat fallback for its key only
        p = fallback_prog_;
        LOGI("gles2: program %016llx fell back to flat (vs %zu fs %zu bytes)",
                  (unsigned long long)key, vs.size(), fs.size());
    } else {
        p.translated = true;
        prog_translated_++;
        LOGI("gles2: translated program %016llx uniforms %zu", (unsigned long long)key,
                  p.uniforms.size());
    }
    return &p;
}

void Gles2Backend::ApplyFixedState(const State& s, const Assembled& a) {
    // blend
    if (SimpleState(s, kMBlendEnable)) {
        glEnable(GL_BLEND);
        glBlendFuncSeparate(Blend(SimpleState(s, kMSrcBlend), false), Blend(SimpleState(s, kMDestBlend), false),
                            Blend(SimpleState(s, kMSrcBlend), true), Blend(SimpleState(s, kMDestBlend), true));
        glBlendEquation(BlendOp(SimpleState(s, kMBlendOp)));
        float bf[4];
        Color(SimpleState(s, kMBlendColor), bf);
        glBlendColor(bf[0], bf[1], bf[2], bf[3]);
    } else {
        glDisable(GL_BLEND);
    }
    uint32_t cw = SimpleState(s, kMColorWriteEnable);
    glColorMask((cw >> 16) & 1, (cw >> 8) & 1, cw & 1, (cw >> 24) & 1);
    // depth
    if (s.rs[kRsZEnable] && draw_ds_) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(Cmp(SimpleState(s, kMZFunc)));
        glDepthMask(SimpleState(s, kMZWriteEnable) ? GL_TRUE : GL_FALSE);
    } else {
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
    }
    if (a.topology == Topology::Triangles && SimpleState(s, kMSolidOffsetEnable)) {
        glEnable(GL_POLYGON_OFFSET_FILL);
        glPolygonOffset(Bits(SimpleState(s, kMSlopeScale)), Bits(SimpleState(s, kMDepthOffset)) * 16777215.0f /
                                                                 std::max(s.zscale, 1e-6f));
    } else {
        glDisable(GL_POLYGON_OFFSET_FILL);
    }
    // stencil
    if (s.rs[kRsStencilEnable] && draw_ds_ && draw_ds_->stencil) {
        glEnable(GL_STENCIL_TEST);
        glStencilFunc(Cmp(SimpleState(s, kMStencilFunc)), GLint(SimpleState(s, kMStencilRef) & 0xFF),
                      SimpleState(s, kMStencilMask) & 0xFF);
        glStencilMask(SimpleState(s, kMStencilWriteMask) & 0xFF);
        glStencilOp(StencilOp(s.rs[kRsStencilFail]), StencilOp(SimpleState(s, kMStencilZFail)),
                    StencilOp(SimpleState(s, kMStencilPass)));
    } else {
        glDisable(GL_STENCIL_TEST);
    }
    // cull: the console's winding flips with the Y-flip every target blit applies
    constexpr uint32_t kCullCw = 0x900;
    uint32_t cull = s.rs[kRsCullMode];
    if (cull && a.topology == Topology::Triangles) {
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
        glFrontFace(cull == kCullCw ? GL_CW : GL_CCW);
    } else {
        glDisable(GL_CULL_FACE);
    }
    // alpha test and fog live in the translated fragment shader (discard / fog factor), as the
    // DrawConstants misc/fog fields already encode them; the fallback program ignores both
}

// the input assembler's formats the SDK's vertex.cpp names, as GL attribute shapes
struct AttribShape { GLint size; GLenum type; GLboolean normalized; };
AttribShape VertexShape(uint32_t dxgi) {
    switch (dxgi) {
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return {4, GL_FLOAT, GL_FALSE};
        case DXGI_FORMAT_R32G32B32_FLOAT: return {3, GL_FLOAT, GL_FALSE};
        case DXGI_FORMAT_R32G32_FLOAT: return {2, GL_FLOAT, GL_FALSE};
        case DXGI_FORMAT_R32_FLOAT: return {1, GL_FLOAT, GL_FALSE};
        case DXGI_FORMAT_R32_UINT: return {1, GL_FLOAT, GL_FALSE};  // ES2 has no integer attributes
        case DXGI_FORMAT_R16G16B16A16_SNORM: return {4, GL_SHORT, GL_TRUE};
        case DXGI_FORMAT_R16G16B16A16_SINT: return {4, GL_SHORT, GL_FALSE};
        case DXGI_FORMAT_R16G16_SNORM: return {2, GL_SHORT, GL_TRUE};
        case DXGI_FORMAT_R16G16_SINT: return {2, GL_SHORT, GL_FALSE};
        case DXGI_FORMAT_R16_SNORM: return {1, GL_SHORT, GL_TRUE};
        case DXGI_FORMAT_R16_SINT: return {1, GL_SHORT, GL_FALSE};
        case DXGI_FORMAT_R8G8B8A8_UNORM: return {4, GL_UNSIGNED_BYTE, GL_TRUE};
        case DXGI_FORMAT_R8G8_UNORM: return {2, GL_UNSIGNED_BYTE, GL_TRUE};
        case DXGI_FORMAT_R8_UNORM: return {1, GL_UNSIGNED_BYTE, GL_TRUE};
        case DXGI_FORMAT_B8G8R8A8_UNORM: return {4, GL_UNSIGNED_BYTE, GL_TRUE};  // swizzle is the shader's job
        default: return {4, GL_FLOAT, GL_FALSE};
    }
}

GLenum GlTopology(const Assembled& a) {
    switch (a.topology) {
        case Topology::Points: return GL_POINTS;
        case Topology::Lines: return a.strip ? GL_LINE_STRIP : GL_LINES;
        case Topology::Triangles: return a.strip ? GL_TRIANGLE_STRIP : GL_TRIANGLES;
        default: return GL_TRIANGLES;
    }
}

// PREP texto/logo (instrumentacao): raw attribute ranges of the sampled
// frame. Position range vs UV range separates geometry, guest UV, attribute
// format/offset and shader-transform causes in one log window: the logo
// reads ACK BLA (U offset ~half a texture) and the credits sample sliced
// glyphs, but no vertex data has ever been logged.
void LogSampleAttribs(const Assembled& a) {
    LOGI("gles2: sample attribs regs %04X vcount %u draw_count %u base_vertex %u topo %u strip %d "
         "buffers %u expanded %d",
         unsigned(a.regs), a.vertex_count, a.draw_count, a.base_vertex, unsigned(a.topology),
         int(a.strip), a.buffer_count, int(!a.vertices.empty()));
    for (int r = 0; r < 16; r++) {
        if (!((a.regs >> r) & 1)) continue;
        const VertexElement& e = a.elements[size_t(r)];
        const VertexBuffer& vb = a.buffers[e.buffer];
        bool floats = e.format == DXGI_FORMAT_R32G32_FLOAT ||
                      e.format == DXGI_FORMAT_R32G32B32_FLOAT ||
                      e.format == DXGI_FORMAT_R32G32B32A32_FLOAT;
        float lo[2] = {1e30f, 1e30f}, hi[2] = {-1e30f, -1e30f}, first[2] = {0, 0};
        uint32_t n = 0;
        if (floats && vb.src && vb.stride && e.offset + 8 <= vb.bytes) {
            n = std::min(a.vertex_count, uint32_t(vb.bytes / vb.stride));
            for (uint32_t v = 0; v < n; v++) {
                float xy[2];
                std::memcpy(xy, vb.src + size_t(v) * vb.stride + e.offset, sizeof(xy));
                if (!v) { first[0] = xy[0]; first[1] = xy[1]; }
                for (int k = 0; k < 2; k++) {
                    lo[k] = std::min(lo[k], xy[k]);
                    hi[k] = std::max(hi[k], xy[k]);
                }
            }
        }
        LOGI("gles2: sample attr r%d fmt %u buf %u off %u stride %u bytes %u n %u "
             "first %.4f,%.4f x %.4f..%.4f y %.4f..%.4f",
             r, e.format, unsigned(e.buffer), unsigned(e.offset), vb.stride, vb.bytes, n,
             first[0], first[1], lo[0], hi[0], lo[1], hi[1]);
    }
}

void Gles2Backend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    ScopedMs draw_timer(&t_draw_ms_);
    if (!MakeCurrent()) return;
    if (++draws_ == 1) LOGI("gles2: first Draw prim %u count %u", prim, count);
    MaybeDiag();
    if (draws_ <= 8)
        LOGI("gles2: draw#%llu prim %u start %u count %u idx %p rt_hdr %08X rt_data %08X zs_hdr %08X "
             "vp %d,%d %dx%d cw %08X blend %u/%u cull %X vs_handle %08X",
             (unsigned long long)draws_, prim, start, count, (const void*)indices, s.rt.header, s.rt.data,
             s.zs.header, int(s.viewport.x), int(s.viewport.y), int(s.viewport.w), int(s.viewport.h),
             SimpleState(s, kMColorWriteEnable), SimpleState(s, kMBlendEnable),
             SimpleState(s, kMDestBlend), s.rs[kRsCullMode], s.vs_handle);
    if (DepthCopy(s)) { skip_depthcopy_++; return; }
    Assembled& a = asm_;
    bool assembled;
    { ScopedMs t(&t_assemble_ms_); assembled = Assemble(s, prim, start, count, indices, a); }
    if (!assembled) {
        skip_assemble_++;
        LOG_FIRST(8, "gles2: Assemble failed prim %u start %u count %u idx %p", prim, start, count,
                  (const void*)indices);
        return;
    }

    // full-40 batching: identical consecutive opaque indexed draws merge
    uint64_t batch_sig = 0;
    // full-42: batching measured batched=0 in gameplay (full-41) — no two
    // consecutive opaque draws share VC/textures/buffers, so the signature
    // hash + index copy into dec_ was pure per-draw overhead. Disabled.
    bool batchable = false;
    if (batchable) {
        batch_sig = Hash(s.vsc.data(), sizeof(s.vsc));
        batch_sig = Hash(s.rs.data(), sizeof(s.rs), batch_sig);
        batch_sig = Hash(s.tss.data(), sizeof(s.tss), batch_sig);
        batch_sig = Hash(s.textures.data(), sizeof(s.textures), batch_sig);
        batch_sig = Hash(s.palettes.data(), sizeof(s.palettes), batch_sig);
        uint32_t ids[4] = {s.vs_handle, s.rt.data, s.zs.data, a.regs};
        batch_sig = Hash(ids, sizeof(ids), batch_sig);
        batch_sig = Hash(&s.viewport, sizeof(s.viewport), batch_sig);
        for (uint32_t i = 0; i < a.buffer_count; i++) {
            batch_sig = Hash(&a.buffers[i].src, sizeof(a.buffers[i].src), batch_sig);
            uint32_t bb[2] = {a.buffers[i].bytes, a.buffers[i].stride};
            batch_sig = Hash(bb, sizeof(bb), batch_sig);
        }
        if (batch_count_ && batch_sig == batch_sig_) {
            const uint8_t* idx = static_cast<const uint8_t*>(a.index_src) +
                                 size_t(a.base_vertex) * (a.index16 ? 2 : 4);
            auto& dec = dec_[dec_ring_];
            size_t at = dec.size();
            dec.resize(at + a.index_count);
            for (uint32_t k = 0; k < a.index_count; k++) {
                if (a.index16) { uint16_t h; std::memcpy(&h, idx + size_t(k) * 2, 2); dec[at + k] = h; }
                else std::memcpy(&dec[at + k], idx + size_t(k) * 4, 4);
            }
            batch_count_ += a.index_count;
            batch_draws_++;
            batched_++;
            return;
        }
    }
    FlushBatch();
    auto setup_t0 = std::chrono::steady_clock::now();
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h)) ds = nullptr;
    if (!rt && !ds) { skip_notarget_++; LOG_FIRST(8, "gles2: Draw no target rt_hdr %08X zs_hdr %08X", s.rt.header, s.zs.header); return; }
    if (rt && LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
    draw_rt_ = rt;
    draw_ds_ = ds;

    DrawShaders sh = ClassifyShaders(s, a);
    if (sh.prog && !s.vs->hash) s.vs->hash = Hash(s.vs->program.data(), s.vs->program.size() * 4) | 1;
    sh.vkey = VertexKey(s, a, sh);
    DrawTextures stages;
    { ScopedMs t(&t_bindtex_ms_); if (!BindStageTextures(s, stages)) return; }
    bool glow = game::Opt().bloom && !effects::Prune(effects::kLampGlow);
    if (!glow) {
        // the glow composite skip of the Vulkan backend, kept so bloom-off means the same picture
        for (int i = 0; i < 4; i++)
            if (stages.gw[i] && rt && stages.gw[i] * 2 <= rt->gw && SimpleState(s, kMBlendEnable) &&
                SimpleState(s, kMDestBlend) == 1) {
                skip_glow_++;
                return;
            }
    }
    sh.pkey = Hash(&stages.info, sizeof(stages.info));
    GlProgram* prog = EnsureProgram(s, a, sh, stages);
    if (!prog || !*prog) { skip_noprog_++; LOG_FIRST(8, "gles2: Draw no program fallback %u", fallback_prog_.prog); return; }

    // full-37: a draw that writes no colour, no depth and no stencil is pure
    // driver cost on the Mali-400; census everything else by rt/prog/state
    if (!SimpleState(s, kMColorWriteEnable) && !SimpleState(s, kMZWriteEnable) &&
        !s.rs[kRsStencilEnable]) { skip_noop_++; return; }
    // full-42: census/seen-dup hashing removed (instrumentation answered;
    // unordered_map + full-VC hash per draw was setup overhead)
    GuestExtent size;
    SurfaceSize(rt ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    FillSurfaceConstants(s, size, c);
    FillFogConstants(s, c);
    FillCombinerConstants(s, c);
    FillTextureConstants(s, stages, c);
    FillTransformConstants(s, size, c);
    FillLightConstants(s, sh.fk, c);
    for (int i = 0; i < 4; i++) {
        light_max_[i] = std::max(light_max_[i], c.amb[i]);
        light_max_[4 + i] = std::max(light_max_[4 + i], c.mat[0][i]);
    }
    t_setup_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - setup_t0).count()
                   - 0;  // includes bindtex; diag prints setup-bindtex as the rest

    auto fbo_t0 = std::chrono::steady_clock::now();
    BindTargetFbo(rt, ds);
    t_fbo_bind_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fbo_t0).count();
    if (rt) { rt->drawn = true; rt->n_draws++; }
    if (ds) ds->drawn = true;
    Target& bt = rt ? *rt : *ds;
    float W = float(bt.w), H = float(bt.h);
    float sc = W / std::max(size.w, 1u);
    int32_t x0 = int32_t(s.viewport.x * sc), y0 = int32_t(s.viewport.y * sc);
    int32_t x1 = int32_t((s.viewport.x + s.viewport.w) * sc), y1 = int32_t((s.viewport.y + s.viewport.h) * sc);
    if (s.scissor_count) {
        x0 = std::max(x0, int32_t(s.scissors[0] * sc));
        y0 = std::max(y0, int32_t(s.scissors[1] * sc));
        x1 = std::min(x1, int32_t(s.scissors[2] * sc));
        y1 = std::min(y1, int32_t(s.scissors[3] * sc));
    }
    // guest Y runs down, GL scissor Y runs up
    int32_t vp[8] = {int32_t(W), int32_t(H), std::clamp(x0, 0, int32_t(W)),
                     std::clamp(int32_t(H) - y1, 0, int32_t(H)),
                     std::max(0, std::min(x1, int32_t(W)) - std::max(x0, 0)),
                     std::max(0, std::min(y1, int32_t(H)) - std::max(y0, 0)), 0, 0};
    if (!vp_valid_ || std::memcmp(vp_cache_, vp, sizeof(vp))) {
        std::memcpy(vp_cache_, vp, sizeof(vp));
        vp_valid_ = true;
        glViewport(0, 0, GLsizei(W), GLsizei(H));
        glEnable(GL_SCISSOR_TEST);
        glScissor(vp[2], vp[3], vp[4], vp[5]);
    }
    // full-36: skip ApplyFixedState when every word it reads is unchanged
    {
        uint32_t words[] = {SimpleState(s, kMBlendEnable), SimpleState(s, kMSrcBlend),
                            SimpleState(s, kMDestBlend), SimpleState(s, kMBlendOp),
                            SimpleState(s, kMBlendColor), SimpleState(s, kMColorWriteEnable),
                            s.rs[kRsZEnable], SimpleState(s, kMZFunc),
                            SimpleState(s, kMZWriteEnable), SimpleState(s, kMSolidOffsetEnable),
                            SimpleState(s, kMSlopeScale), SimpleState(s, kMDepthOffset),
                            s.rs[kRsStencilEnable], SimpleState(s, kMStencilFunc),
                            SimpleState(s, kMStencilRef), SimpleState(s, kMStencilMask),
                            SimpleState(s, kMStencilWriteMask), s.rs[kRsStencilFail],
                            SimpleState(s, kMStencilZFail), SimpleState(s, kMStencilPass),
                            s.rs[kRsCullMode], uint32_t(a.topology),
                            draw_ds_ ? 1u : 0u, (draw_ds_ && draw_ds_->stencil) ? 1u : 0u};
        uint64_t key = Hash(words, sizeof(words)) ^ uint64_t(Bits(s.zscale)) * 0x9E3779B97F4A7C15ull;
        if (!fixed_state_valid_ || key != fixed_state_key_) {
            fixed_state_key_ = key;
            fixed_state_valid_ = true;
            ApplyFixedState(s, a);
        }
    }
    if (cur_prog_ != prog->prog) { glUseProgram(prog->prog); cur_prog_ = prog->prog; }
    t_fixed_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fbo_t0).count();
    t_fbo_state_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fbo_t0).count();
    { ScopedMs t(&t_uniforms_ms_); UploadUniforms(*prog, s, c); }
    if (prog->loc_u_surf >= 0) glUniform2f(prog->loc_u_surf, float(size.w), float(size.h));
    if (draws_ <= 3)
        LOGI("gles2: draw#%llu prim %u count %u idx %u pretrans %d prog %d rt %08X %ux%u vp %d,%d %dx%d cw %08X blend %u cull %X",
             (unsigned long long)draws_, prim, count, a.index_count, int(a.pretransformed), int(sh.prog),
             rt ? rt->data : 0, size.w, size.h, int(s.viewport.x), int(s.viewport.y), int(s.viewport.w), int(s.viewport.h),
             SimpleState(s, kMColorWriteEnable), SimpleState(s, kMBlendEnable), s.rs[kRsCullMode]);
    // viewport x/y/w/h are integers: %.0f here read doubles and shifted every
    // later vararg, so tex0 %s got BlendEnable=1 (full-26 SIGSEGV fault 0x1)
    if (presents_ == sample_frame_) {
        TextureDesc td;
        bool has_td = s.textures[0] && Describe(s.textures[0], td);
        LOGI("gles2: sample draw prim %u count %u idx %u pretrans %d vp %d,%d %dx%d "
             "blend %u %u/%u cull %X tex0 %s fmt %02X %ux%u lv %u lin %d addr %u/%u rt %08X "
             "texdata %08X rtstage %d filt %u/%u/%u prog %u translated %d",
             prim, count, a.index_count, int(a.pretransformed), int(s.viewport.x), int(s.viewport.y),
             int(s.viewport.w), int(s.viewport.h), SimpleState(s, kMBlendEnable), SimpleState(s, kMSrcBlend),
             SimpleState(s, kMDestBlend), s.rs[kRsCullMode], has_td ? "yes" : "no",
             has_td ? td.format : 0, has_td ? td.width : 0, has_td ? td.height : 0,
             has_td ? td.levels : 0, has_td ? int(td.linear) : 0, s.tss[0][kTssAddressU],
             s.tss[0][kTssAddressV], rt ? rt->data : 0, has_td ? td.data : 0,
             int(stages.rt[0]), s.tss[0][kTssMinFilter], s.tss[0][kTssMagFilter],
             s.tss[0][kTssMipFilter], prog->prog, int(prog->translated));
        LogSampleAttribs(a);
        LOGI("gles2: sample const texsize0 %.1f,%.1f,%.5f,%.5f tm0 %.4f,%.4f,%.4f,%.4f / %.4f,%.4f,%.4f,%.4f",
             c.texsize[0][0], c.texsize[0][1], c.texsize[0][2], c.texsize[0][3],
             c.tm[0][0], c.tm[0][1], c.tm[0][2], c.tm[0][3],
             c.tm[0][4], c.tm[0][5], c.tm[0][6], c.tm[0][7]);
        LOGI("gles2: sample light amb %.3f,%.3f,%.3f,%.3f fog %.1f,%.1f,%.4f,%.0f fogcolor %.3f,%.3f,%.3f misc %.0f,%.0f,%.0f,%.0f matdiff %.3f,%.3f,%.3f,%.3f gamma %d",
             c.amb[0], c.amb[1], c.amb[2], c.amb[3], c.fog[0], c.fog[1], c.fog[2], c.fog[3],
             c.fog_color[0], c.fog_color[1], c.fog_color[2], c.misc[0], c.misc[1], c.misc[2],
             c.misc[3], c.mat[0][0], c.mat[0][1], c.mat[0][2], c.mat[0][3], int(gamma_));
        LOGI("gles2: sample vc0 %.4f,%.4f,%.4f,%.4f vc191 %.4f,%.4f,%.4f,%.4f vc190 %.4f,%.4f,%.4f,%.4f",
             s.vsc[0][0], s.vsc[0][1], s.vsc[0][2], s.vsc[0][3],
             s.vsc[191][0], s.vsc[191][1], s.vsc[191][2], s.vsc[191][3],
             s.vsc[190][0], s.vsc[190][1], s.vsc[190][2], s.vsc[190][3]);
        // full-31: per-vertex pos/UV pairing for small draws (the logo is 12
        // verts; ranges alone cannot show a scrambled pairing)
        if (a.draw_count && a.draw_count <= 16 && (a.regs & 3) == 3) {
            for (uint32_t v = 0; v < a.draw_count; v++) {
                float xy[2][2] = {};
                for (int r = 0; r < 2; r++) {
                    const VertexElement& e = a.elements[size_t(r)];
                    const VertexBuffer& vb = a.buffers[e.buffer];
                    if (vb.src && vb.stride)
                        std::memcpy(xy[r], vb.src + size_t(v) * vb.stride + e.offset, 8);
                }
                LOGI("gles2: sample vert %u pos %.1f,%.1f uv %.4f,%.4f", v, xy[0][0], xy[0][1],
                     xy[1][0], xy[1][1]);
            }
        }
    }
    auto texbind_t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; i++) {
        if (bound_tex_[i] != stages.tex[i] || bound_tex_target_[i] != stages.target[i]) {
            glActiveTexture(GL_TEXTURE0 + i);
            glBindTexture(stages.target[i], stages.tex[i]);
            bound_tex_[i] = stages.tex[i];
            bound_tex_target_[i] = stages.target[i];
        }
        ApplySampler(s, i, stages);
        if (prog->loc_tex[i] >= 0 && prog->tex_unit_set_[i] != i) {
            glUniform1i(prog->loc_tex[i], i);
            prog->tex_unit_set_[i] = i;
        }
    }
    if (presents_ == sample_frame_) {
        // full-31: read back what the GPU actually has: DC[23] (texsize0, the
        // FS adds .zw to the UV) and tex0's wrap mode (force-clamp vs a stale
        // sampler-cache hit leaving the GL default REPEAT)
        GLint dc23_loc = glGetUniformLocation(prog->prog, "DC[23]");
        float dc23[4] = {-9, -9, -9, -9};
        if (dc23_loc >= 0) glGetUniformfv(prog->prog, dc23_loc, dc23);
        GLint wrap_s = 0, wrap_t = 0, bound = 0;
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound);
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, &wrap_s);
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, &wrap_t);
        LOGI("gles2: sample gl dc23loc %d dc23 %.3f,%.3f,%.5f,%.5f tex0id %u bound %d wrap %04X/%04X",
             dc23_loc, dc23[0], dc23[1], dc23[2], dc23[3], stages.tex[0], bound, wrap_s, wrap_t);
    }
    t_texbind_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - texbind_t0).count();

    auto vup_t0 = std::chrono::steady_clock::now();
    // M5 full-25: client arrays. full-24 proved glBufferSubData itself stalls
    // ~617ms/frame on the Mali-400 driver (vorphan 0, vcopy 0.04) for 22KB.
    // Stage guest->CPU arena (append, rotates per Present so in-flight draws
    // keep valid pointers), unbind VBO/IBO, point attribs at CPU memory.
    GLuint buf_vbo[16] = {};
    for (uint32_t i = 0; i < a.buffer_count && i < 16; i++)
        buf_vbo[i] = CachedGlBuffer(GL_ARRAY_BUFFER, a.buffers[i].src, a.buffers[i].bytes);
    uint32_t need = 0;
    for (uint32_t i = 0; i < a.buffer_count; i++)
        if (!buf_vbo[i]) need += (a.buffers[i].bytes + 15) & ~15u;
    // packed normals (R32_UINT) unpack to vec3 on the CPU: ES 1.00 has no int
    // attributes (full-33: the 6 UnpackNp3 programs still fell back with them)
    uint32_t np3_verts[16] = {};
    for (int r = 0; r < 16; r++) {
        if (prog->attr[r] < 0 || !((a.regs >> r) & 1)) continue;
        const VertexElement& e = a.elements[size_t(r)];
        if (e.format != DXGI_FORMAT_R32_UINT) continue;
        const VertexBuffer& b = a.buffers[e.buffer];
        if (!b.src || !b.stride) continue;
        np3_verts[r] = b.bytes / b.stride;
        need += (np3_verts[r] * 12 + 15) & ~15u;
    }
    if (need > kUploadSize) {
        static bool logged = false;
        if (!logged) { logged = true; LOGW("gles2: draw needs %u vertex bytes, arena is %u; skipped", need, kUploadSize); }
        skip_ring_++;
        return;
    }
    vbytes_ += need;
    auto& arena = varena_[varena_ring_];
    if (varena_at_ + need > kUploadSize) varena_at_ = 0;  // wrap: oldest frame's data, GPU long done
    if (arena.size() < kUploadSize) arena.resize(kUploadSize);  // once: realloc would move live pointers
    uint32_t voff[16] = {};
    {
        auto copy_t0 = std::chrono::steady_clock::now();
        uint32_t at = varena_at_;
        for (uint32_t i = 0; i < a.buffer_count; i++) {
            const VertexBuffer& b = a.buffers[i];
            voff[i] = at;
            if (buf_vbo[i]) continue;
            if (b.src && b.bytes) std::memcpy(arena.data() + at, b.src, b.bytes);
            at += (b.bytes + 15) & ~15u;
        }
        varena_at_ = at;
        t_vcopy_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - copy_t0).count();
    }
    const float* np3_ptr[16] = {};
    for (int r = 0; r < 16; r++) {
        if (!np3_verts[r]) continue;
        const VertexElement& e = a.elements[size_t(r)];
        const VertexBuffer& b = a.buffers[e.buffer];
        // full-36: static geometry re-unpacks the same packed normals every
        // frame; cache by source identity + sampled signature
        uint64_t nkey = Hash(&b.src, sizeof(b.src)) ^ (uint64_t(b.bytes) << 1) ^
                        (uint64_t(b.stride) << 17) ^ (uint64_t(e.offset) << 33);
        uint64_t nsig = Hash(b.src, std::min<uint32_t>(b.bytes, 256));
        if (b.bytes > 512) nsig = Hash(b.src + b.bytes / 2, 256, nsig);
        auto nit = np3_cache_.find(nkey);
        if (nit != np3_cache_.end() && nit->second.sig == nsig &&
            nit->second.data.size() == size_t(np3_verts[r]) * 3) {
            np3_ptr[r] = nit->second.data.data();
            continue;
        }
        if (np3_cache_.size() > 512) np3_cache_.clear();
        Np3Entry& entry = np3_cache_[nkey];
        entry.sig = nsig;
        entry.data.resize(size_t(np3_verts[r]) * 3);
        float* dst = entry.data.data();
        np3_ptr[r] = dst;
        for (uint32_t v = 0; v < np3_verts[r]; v++) {
            uint32_t u;
            std::memcpy(&u, b.src + size_t(v) * b.stride + e.offset, 4);
            auto sext = [](uint32_t x, int bits) {
                int32_t y = int32_t(x << (32 - bits));
                return y >> (32 - bits);
            };
            dst[v * 3 + 0] = std::max(sext(u, 11) / 1023.0f, -1.0f);
            dst[v * 3 + 1] = std::max(sext(u >> 11, 11) / 1023.0f, -1.0f);
            dst[v * 3 + 2] = std::max(sext(u >> 22, 10) / 511.0f, -1.0f);
        }
    }
    GLuint np3_vbo[16] = {};
    for (int r = 0; r < 16; r++)
        if (np3_ptr[r]) np3_vbo[r] = CachedGlBuffer(GL_ARRAY_BUFFER, np3_ptr[r], np3_verts[r] * 12);
    auto attrib_t0 = std::chrono::steady_clock::now();
    uint32_t want_mask = 0;
    GLuint bound_array = ~0u;
    for (int r = 0; r < 16; r++) {
        if (prog->attr[r] < 0) continue;
        if (!((a.regs >> r) & 1)) continue;
        want_mask |= 1u << prog->attr[r];
        const VertexElement& e = a.elements[size_t(r)];
        const VertexBuffer& b = a.buffers[e.buffer];
        AttribShape shape = VertexShape(e.format);
        if (!(attrib_mask_ & (1u << prog->attr[r]))) glEnableVertexAttribArray(GLuint(prog->attr[r]));
        if (np3_ptr[r]) {
            if (bound_array != np3_vbo[r]) { glBindBuffer(GL_ARRAY_BUFFER, np3_vbo[r]); bound_array = np3_vbo[r]; }
            glVertexAttribPointer(GLuint(prog->attr[r]), 3, GL_FLOAT, GL_FALSE, 12,
                                  np3_vbo[r] ? nullptr : static_cast<const void*>(np3_ptr[r]));
        } else if (buf_vbo[e.buffer]) {
            if (bound_array != buf_vbo[e.buffer]) { glBindBuffer(GL_ARRAY_BUFFER, buf_vbo[e.buffer]); bound_array = buf_vbo[e.buffer]; }
            glVertexAttribPointer(GLuint(prog->attr[r]), shape.size, shape.type, shape.normalized,
                                  GLsizei(b.stride), reinterpret_cast<const void*>(uintptr_t(e.offset)));
        } else {
            if (bound_array != 0) { glBindBuffer(GL_ARRAY_BUFFER, 0); bound_array = 0; }
            glVertexAttribPointer(GLuint(prog->attr[r]), shape.size, shape.type, shape.normalized,
                                  GLsizei(b.stride), arena.data() + voff[e.buffer] + e.offset);
        }
    }
    t_vattrib_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - attrib_t0).count();
    t_vupload_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vup_t0).count();
    auto gldraw_t0 = std::chrono::steady_clock::now();
    reached_gl_++;
    client_draws_++;
    if (a.index_count) {
        ibytes_ += a.index_count * (a.index16 ? 2 : 4);
        const uint8_t* idx = static_cast<const uint8_t*>(a.index_src) +
                             size_t(a.base_vertex) * (a.index16 ? 2 : 4);
        GLuint ibo = CachedGlBuffer(GL_ELEMENT_ARRAY_BUFFER, idx,
                                    a.index_count * (a.index16 ? 2 : 4));
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
        if (batchable) {
            auto& dec = dec_[dec_ring_];
            batch_at_ = dec.size();
            dec.resize(batch_at_ + a.index_count);
            for (uint32_t k = 0; k < a.index_count; k++) {
                if (a.index16) { uint16_t h; std::memcpy(&h, idx + size_t(k) * 2, 2); dec[batch_at_ + k] = h; }
                else std::memcpy(&dec[batch_at_ + k], idx + size_t(k) * 4, 4);
            }
            batch_sig_ = batch_sig;
            batch_count_ = a.index_count;
            batch_draws_ = 1;
        } else {
            glDrawElements(GlTopology(a), GLsizei(a.index_count),
                           a.index16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT,
                           ibo ? nullptr : static_cast<const void*>(idx));
        }
    } else {
        glDrawArrays(GlTopology(a), 0, GLsizei(a.draw_count));
    }
    t_gldraw_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gldraw_t0).count();
    for (uint32_t m = attrib_mask_ & ~want_mask; m; m &= m - 1)
        glDisableVertexAttribArray(GLuint(__builtin_ctz(m)));
    attrib_mask_ = want_mask;
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    // keep the target FBO bound: unbinding/rebinding per draw flushes Mali tiles
}

// ---- clear, copy, read-back

void Gles2Backend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                         float z, uint32_t stencil) {
    FlushBatch();
    fixed_state_valid_ = false; vp_valid_ = false;  // full-36 cache invalidation
    if (!MakeCurrent()) return;
    if (++clears_ == 1) LOGI("gles2: first Clear flags %u colour %08X", flags, color);
    MaybeDiag();
    Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
    Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
    BindTargetFbo(rt, ds);
    Target* bt = rt ? rt : ds;
    if (!bt) return;
    float sc = float(bt->w) / std::max(bt->gw, 1u);
    auto clear_rect = [&](int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
        int32_t l = std::clamp(int32_t(x0 * sc), 0, int32_t(bt->w));
        int32_t r = std::clamp(int32_t(x1 * sc), 0, int32_t(bt->w));
        int32_t tp = std::clamp(int32_t(y0 * sc), 0, int32_t(bt->h));
        int32_t b = std::clamp(int32_t(y1 * sc), 0, int32_t(bt->h));
        if (r <= l || b <= tp) return;
        glEnable(GL_SCISSOR_TEST);
        glScissor(l, int32_t(bt->h) - b, r - l, b - tp);
        GLbitfield bits = 0;
        if (rt && (flags & kClearTarget)) bits |= GL_COLOR_BUFFER_BIT;
        if (ds && (flags & kClearZ)) bits |= GL_DEPTH_BUFFER_BIT;
        if (ds && ds->stencil && (flags & kClearStencil)) bits |= GL_STENCIL_BUFFER_BIT;
        if (bits) glClear(bits);
    };
    float rgba[4];
    Color(color, rgba);
    glClearColor(rgba[0], rgba[1], rgba[2], rgba[3]);
    glClearDepthf(std::clamp(z, 0.0f, 1.0f));
    glClearStencil(GLint(stencil & 0xFF));
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glStencilMask(0xFF);
    if (count && rects) {
        for (uint32_t i = 0; i < count; i++) {
            int32_t r[4];
            std::memcpy(r, rects + size_t(i) * sizeof(r), sizeof(r));
            clear_rect(r[0], r[1], r[2], r[3]);
        }
    } else {
        const auto& v = s.viewport;
        clear_rect(int32_t(v.x), int32_t(v.y), int32_t(v.x + v.w), int32_t(v.y + v.h));
    }
    if (rt) { rt->drawn = true; rt->n_clears++; }
    if (ds) ds->drawn = true;
    last_clear_color_ = color;
    // keep the FBO bound: unbinding here made the next Draw rebind + flush tiles
}

void Gles2Backend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                        uint32_t dst_points) {
    FlushBatch();
    fixed_state_valid_ = false; vp_valid_ = false;  // full-36 cache invalidation
    if (!MakeCurrent()) return;
    if (++copies_ == 1) LOGI("gles2: first Copy");
    MaybeDiag();
    Target* src_t = FindTarget(src, false);
    if (!src_t || !src_t->drawn) {
        if (!CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            LOG_FIRST(8, "gles2: CopyRects %08X to %08X skipped", src.data, dst.data);
        } else if (Target* dst_t = FindTarget(dst, false)) {
            UploadTarget(*dst_t, dst);
        }
        return;
    }
    Target* dst_t = EnsureTarget(dst, false);
    src_t = FindTarget(src, false);
    if (!dst_t || !src_t || src_t == dst_t) return;
    float dst_scale = float(dst_t->w) / std::max(dst_t->gw, 1u);
    bool listed = count && src_rects;
    uint32_t n = listed ? count : 1;
    BindTargetFbo(dst_t, nullptr);
    for (uint32_t i = 0; i < n; i++) {
        int32_t l = 0, t = 0, r = int32_t(std::min(src_t->w, dst_t->w)), b = int32_t(std::min(src_t->h, dst_t->h));
        int32_t dx = 0, dy = 0;
        if (listed) {
            GuestRect g = ReadGuestRect(src_rects, i);
            l = int32_t(g.left * dst_scale);
            t = int32_t(g.top * dst_scale);
            r = std::min(int32_t(g.right * dst_scale), int32_t(src_t->w));
            b = std::min(int32_t(g.bottom * dst_scale), int32_t(src_t->h));
            dx = l;
            dy = t;
            if (dst_points) {
                int32_t px, py;
                ReadGuestPoint(dst_points, i, px, py);
                dx = int32_t(px * dst_scale);
                dy = int32_t(py * dst_scale);
            }
        }
        if (r <= l || b <= t) continue;
        // sub-rectangle copy through the quad shader with a narrowed uvrect: reuse Blit by binding
        // the source and letting the viewport place it; the uv narrowing is the TODO refinement
        // TODO(M2): narrow uvrect to (l,t,r,b) instead of copying the whole source scaled
        Blit(src_t->tex, src_t->w, src_t->h, dx, int32_t(dst_t->h) - dy - (b - t), r - l, b - t, false, true, true);
    }
    dst_t->drawn = true;
    // keep bound, same reason as Clear
}

bool Gles2Backend::ReadBackTarget(Target& t, std::vector<uint8_t>& out) {
    // read at guest size: shrink through the quad into a guest-sized scratch texture first when the
    // target was rendered scaled, so Sync writes the exact guest pitch the title expects
    GLuint tex = t.tex;
    uint32_t w = t.w, h = t.h;
    GLuint scratch = 0, fbo = 0;
    if (t.w != t.gw || t.h != t.gh) {
        glGenTextures(1, &scratch);
        glBindTexture(GL_TEXTURE_2D, scratch);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, GLsizei(t.gw), GLsizei(t.gh), 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glGenFramebuffers(1, &fbo);
        BindFboRaw(fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, scratch, 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            BindFboRaw(0);
            glDeleteFramebuffers(1, &fbo);
            glDeleteTextures(1, &scratch);
            return false;
        }
        Blit(t.tex, t.w, t.h, 0, 0, GLsizei(t.gw), GLsizei(t.gh), false, true, false);
        tex = scratch;
        w = t.gw;
        h = t.gh;
    } else {
        BindTargetFbo(&t, nullptr);
    }
    std::vector<uint8_t> rgba(size_t(w) * h * 4);
    glReadPixels(0, 0, GLsizei(w), GLsizei(h), GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    BindFboRaw(0);
    if (fbo) glDeleteFramebuffers(1, &fbo);
    if (scratch) glDeleteTextures(1, &scratch);
    if (glGetError() != GL_NO_ERROR) return false;
    // RGBA bottom-up -> BGRA top-down, the guest layout
    out.resize(rgba.size());
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) {
            const uint8_t* c = &rgba[(size_t(h - 1 - y) * w + x) * 4];
            uint8_t* o = &out[(size_t(y) * w + x) * 4];
            o[0] = c[2]; o[1] = c[1]; o[2] = c[0]; o[3] = c[3];
        }
    (void)tex;
    return true;
}

void Gles2Backend::Sync(uint32_t data, uint32_t) {
    if (!MakeCurrent()) return;
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn) return;
    Target& t = it->second;
    std::vector<uint8_t> px;
    if (!ReadBackTarget(t, px)) return;
    uint32_t pitch = GuestPitch(t.gw);
    uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; y++) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px);
    t.drawn = false;
    t.sig = MemSig(t.data, t.bytes);
}

// the late ring is synchronous here: DeliverLate never has a finished copy ready, so the render
// thread falls back to a blocking Sync. Correct picture, a stall the Vulkan backend avoids;
// TODO(M2): glReadPixels into a small ring at RecordLate once frame pacing is measured on device.
void Gles2Backend::SyncLate(uint32_t data) {
    if (!DeliverLate(data)) Sync(data, 0);
    RecordLate(data);
}
bool Gles2Backend::DeliverLate(uint32_t) { return false; }
void Gles2Backend::RecordLate(uint32_t data) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end()) return;
    it->second.sig = MemSig(it->second.data, it->second.bytes);
    it->second.read.clear();
}

// ---- present

void Gles2Backend::UploadGammaRamp() {
    ramp_dirty_ = false;
    uint8_t lut[256 * 4];
    bool identity = true;
    for (int i = 0; i < 256; i++) {
        lut[i * 4 + 0] = ramp_[512 + i];
        lut[i * 4 + 1] = ramp_[256 + i];
        lut[i * 4 + 2] = ramp_[i];
        lut[i * 4 + 3] = 255;
        identity &= ramp_[i] == i && ramp_[256 + i] == i && ramp_[512 + i] == i;
    }
    gamma_ = !identity;
    glBindTexture(GL_TEXTURE_2D, lut_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, lut);
}

void Gles2Backend::UploadSkin() {
    skin_tried_ = true;
    std::vector<uint8_t> rgba;
    uint32_t w = 0, h = 0;
    if (!ui_ || !touch::LoadSkin(rgba, w, h)) return;
    glGenTextures(1, &skin_);
    glBindTexture(GL_TEXTURE_2D, skin_);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, GLsizei(w), GLsizei(h), 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    std::lock_guard lock(app::UiLock());
    touch::SetSkinTexture(uint64_t(skin_));  // ImTextureID is the GLuint itself in the ES2 backend
}

void Gles2Backend::RenderUi(int w, int h) {
    if (!ui_) return;
    std::lock_guard lock(app::UiLock());
    ImGui_ImplOpenGL3_NewFrame();
    ui::NewFrame(float(w), float(h));
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    touch::Draw();
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

void Gles2Backend::ReleaseOldTextures() {
    // byte budget first, age second: evict least-recently-used guest textures until under the cap
    if (texture_bytes_ <= kTextureBudget) return;
    std::vector<std::pair<uint64_t, uint64_t>> by_age;  // frame, key
    for (const auto& [key, tx] : textures_) by_age.push_back({tx.frame, key});
    std::sort(by_age.begin(), by_age.end());
    for (const auto& [frame, key] : by_age) {
        if (texture_bytes_ <= kTextureBudget) break;
        if (frame > presents_) continue;  // touched this frame: never evict under a live draw
        auto it = textures_.find(key);
        if (it == textures_.end()) continue;
        sampler_cache_.erase(uint64_t(it->second.tex) << 2);
        sampler_cache_.erase(uint64_t(it->second.tex) << 2 | 1);
        glDeleteTextures(1, &it->second.tex);
        texture_bytes_ -= it->second.bytes;
        textures_.erase(it);
    }
}

void Gles2Backend::ApplySettings() {
    float want = std::min(app::RenderScale(guest_h_), kRenderScaleCap);
    if (std::fabs(want - scale_) <= 1e-4f) return;
    glFinish();
    for (auto& [key, t] : targets_) DestroyTarget(t);
    targets_.clear();
    draw_rt_ = draw_ds_ = nullptr;
    scale_ = want;
    LOGI("gles2: render scale %.3f", scale_);
}

void Gles2Backend::Present(const Surface& front) {
    FlushBatch();
    fixed_state_valid_ = false; vp_valid_ = false; bound_tex_[0]=bound_tex_[1]=bound_tex_[2]=bound_tex_[3]=0;
    ScopedMs present_timer(&t_present_ms_);
    present_calls_++;
    if (!MakeCurrent()) return;
    if (presents_ == 0) LOGI("gles2: first Present, foreground %d", int(host::Foreground()));
    front_data_ = front.data;
    seen_draws_.clear();
    dec_ring_ = (dec_ring_ + 1) % 3;
    dec_[dec_ring_].clear();
    Target* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
    if (ramp_dirty_) UploadGammaRamp();
    if (!skin_tried_) UploadSkin();
    if (host::Foreground()) {
        int w = 0, h = 0;
        host::WindowPixels(w, h);
        BindFboRaw(0);
        glViewport(0, 0, w, h);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        if (t) {
            // the frame letterboxed to the game's aspect over black; screen filters, FXAA and HDR
            // of the Vulkan present are deliberately absent on the Mali-400 (fillrate, see report)
            if (game::Opt().screen_filter || game::Opt().anti_aliasing || game::Opt().hdr) {
                static bool logged = false;
                if (!logged) { logged = true; LOGW("gles2: screen filter/AA/HDR ignored on the J1 mini"); }
            }
            float aspect = game::Aspect();
            float vw = std::min(float(w), float(h) * aspect), vh = vw / aspect;
            // full-32: no flip_y. The FBO texture's v=1 is the guest top
            // (VS q.y = 1 - 2y/H puts guest top at NDC +y), and Blit's
            // flip_y=true put v=0 at screen top: the whole frame was upside
            // down (logo at screen bottom, credits at top), masked by the
            // texture-upload row flip keeping glyphs upright within quads.
            Blit(t->tex, t->w, t->h, int32_t((w - vw) / 2), int32_t((h - vh) / 2), int32_t(vw), int32_t(vh),
                 gamma_, false, false);
        }
        if (diag_readback_due_) {
            diag_readback_due_ = false;
            uint8_t win_px[4] = {}, tgt_px[4] = {};
            glReadPixels(w / 2, h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, win_px);
            if (t) {
                BindTargetFbo(t, nullptr);
                glReadPixels(GLint(t->w / 2), GLint(t->h / 2), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, tgt_px);
                BindFboRaw(0);
            }
            LOGI("gles2: readback front %08X %ux%u drawn %d gamma %d clear %08X target_px %u,%u,%u,%u window_px %u,%u,%u,%u",
                 t ? t->data : 0, t ? t->gw : 0, t ? t->gh : 0, t ? int(t->drawn) : -1, int(gamma_),
                 last_clear_color_, tgt_px[0], tgt_px[1], tgt_px[2], tgt_px[3],
                 win_px[0], win_px[1], win_px[2], win_px[3]);
            for (auto& [key, tg] : targets_)
                LOGI("gles2: target %08X %s guest %ux%u gl %ux%u draws %llu clears %llu drawn %d",
                     tg.data, tg.depth ? "depth" : "colour", tg.gw, tg.gh, tg.w, tg.h,
                     (unsigned long long)tg.n_draws, (unsigned long long)tg.n_clears, int(tg.drawn));
        }
        { ScopedMs t(&t_ui_ms_); RenderUi(w, h); }
        cur_prog_ = 0;      // ImGui leaves its own program/attribs bound
        attrib_mask_ = 0;
        // honest 60 Hz pacing: the panel is 60 Hz and the title is a 30/60 Hz
        // Xbox game; if EGL ignores the swap interval (CPU ~200% on the J1
        // with a black screen, full-8), an unpaced Present spins the render
        // thread for nothing. Sleep only the remainder of the frame budget.
        auto frame_deadline = last_swap_ + std::chrono::microseconds(16667);
        auto pre_swap = std::chrono::steady_clock::now();
        if (pre_swap < frame_deadline) std::this_thread::sleep_until(frame_deadline);
        { ScopedMs t(&t_swap_ms_); SDL_GL_SwapWindow(host::Window()); }
        last_swap_ = std::chrono::steady_clock::now();
    }
    presents_++;
    presents_done_.store(presents_);
    // full-25: rotate client-array arena; the just-presented frame's arena is
    // not reused for 2 more frames, so deferred driver reads stay valid.
    varena_ring_ = (varena_ring_ + 1) % 3;
    varena_at_ = 0;
    ReleaseOldTextures();
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
    }
    dynres::Frame();
    ApplySettings();
    MaybeDiag();
}

// 5 s heartbeat from whichever op the title is actually driving, so the
// counters name the black screen even if Present is never reached:
// presents>0 draws=0 = title not drawing; draws>0 = target/blit/shader path;
// all zero with only Init = guest stuck before D3D work reaches the backend.
void Gles2Backend::MaybeDiag() {
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - diag_t_).count();
    if (el < 5.0) return;
    diag_t_ = now;
    diag_readback_due_ = (++diag_count_ % 4) == 1;  // 1px readback stalls the pipe; 20 s is enough
    sample_frame_ = presents_ + 2;  // M5 full-26: one frame of draw state per window
    LOGI("gles2: diag presents %llu/%llu clears %llu draws %llu copies %llu makecurrent_fails %llu "
         "fps %.1f targets %zu | per-s presents %.1f clears %.1f draws %.1f copies %.1f",
         (unsigned long long)presents_, (unsigned long long)present_calls_, (unsigned long long)clears_,
         (unsigned long long)draws_, (unsigned long long)copies_,
         (unsigned long long)makecurrent_fails_, fps_, targets_.size(),
         (presents_ - diag_presents_) / el, (clears_ - diag_clears_) / el,
         (draws_ - diag_draws_) / el, (copies_ - diag_copies_) / el);
    LOGI("gles2: programs attempts %llu hits %llu translated %llu fallback %llu cached %zu",
         (unsigned long long)prog_attempts_, (unsigned long long)prog_hits_,
         (unsigned long long)prog_translated_, (unsigned long long)prog_fallback_, programs_.size());
    LOGI("gles2: draw skips depthcopy %llu assemble %llu notarget %llu glow %llu noprog %llu ring %llu reached_gl %llu",
         (unsigned long long)skip_depthcopy_, (unsigned long long)skip_assemble_,
         (unsigned long long)skip_notarget_, (unsigned long long)skip_glow_,
         (unsigned long long)skip_noprog_, (unsigned long long)skip_ring_,
         (unsigned long long)reached_gl_);
    LOGI("gles2: perf cpu ms/frame draw %.2f (assemble %.2f bindtex %.2f uniforms %.2f) present %.2f "
         "swap %.2f ui %.2f | tex_uploads %llu %.1fMB target_uploads %llu",
         t_draw_ms_ / std::max(1.0, double(presents_ - diag_presents_)),
         t_assemble_ms_ / std::max(1.0, double(presents_ - diag_presents_)),
         t_bindtex_ms_ / std::max(1.0, double(presents_ - diag_presents_)),
         t_uniforms_ms_ / std::max(1.0, double(presents_ - diag_presents_)),
         t_present_ms_ / std::max(1.0, double(presents_ - diag_presents_)),
         t_swap_ms_ / std::max(1.0, double(presents_ - diag_presents_)),
         t_ui_ms_ / std::max(1.0, double(presents_ - diag_presents_)),
         (unsigned long long)tex_uploads_, tex_upload_bytes_ / 1048576.0,
         (unsigned long long)target_uploads_);
    double frames = std::max(1.0, double(presents_ - diag_presents_));
    LOGI("gles2: perf draw-fine ms/frame setup %.2f fbo_state %.2f texbind %.2f vupload %.2f "
         "gldraw %.2f | vbytes %.0f ibytes %.0f fbo_binds %.1f depth_attaches %.1f orphans %.1f "
         "vorphan %.2f vcopy %.2f vsub %.2f vattrib %.2f",
         (t_setup_ms_ - t_bindtex_ms_) / frames, t_fbo_state_ms_ / frames, t_texbind_ms_ / frames,
         t_vupload_ms_ / frames, t_gldraw_ms_ / frames, vbytes_ / frames, ibytes_ / frames,
         fbo_binds_ / frames, depth_attaches_ / frames, ring_orphans_ / frames,
         t_vorphan_ms_ / frames, t_vcopy_ms_ / frames, t_vsub_ms_ / frames, t_vattrib_ms_ / frames);
    {
        std::vector<std::pair<uint64_t, Census>> rows(census_.begin(), census_.end());
        std::sort(rows.begin(), rows.end(),
                  [](auto& a, auto& b) { return a.second.idx > b.second.idx; });
        LOGI("gles2: census front %08X batched %llu bufhits %.0f/f bufup %llu cacheMB %.1f "
             "fbobind %.2f fixed %.2f lightmax amb %.3f,%.3f,%.3f mat %.3f,%.3f,%.3f",
             front_data_, (unsigned long long)batched_, buf_hits_ / frames,
             (unsigned long long)buf_uploads_, buf_cache_bytes_ / 1048576.0,
             t_fbo_bind_ms_ / frames, t_fixed_ms_ / frames,
             light_max_[0], light_max_[1], light_max_[2], light_max_[4], light_max_[5], light_max_[6]);
        for (size_t i = 0; i < rows.size() && i < 14; i++)
            LOGI("gles2: census rt %08X gw~%llu prog %llu flags %llX draws %.1f/f idx %.0f/f",
                 uint32_t(rows[i].first), (unsigned long long)(((rows[i].first >> 50) & 0x3FFF) * 80),
                 (unsigned long long)((rows[i].first >> 32) & 0xFFF),
                 (unsigned long long)((rows[i].first >> 44) & 0x3F), rows[i].second.draws / frames,
                 rows[i].second.idx / frames);
        census_.clear(); skip_noop_ = 0; skip_dup_ = 0; batched_ = 0;
        for (float& v : light_max_) v = 0;
    }
    t_draw_ms_ = t_present_ms_ = t_swap_ms_ = t_ui_ms_ = 0;
    t_bindtex_ms_ = t_uniforms_ms_ = t_assemble_ms_ = 0;
    t_setup_ms_ = t_fbo_state_ms_ = t_texbind_ms_ = t_vupload_ms_ = t_gldraw_ms_ = 0;
    t_vorphan_ms_ = t_vcopy_ms_ = t_vsub_ms_ = t_vattrib_ms_ = 0;
    buf_hits_ = 0; buf_uploads_ = 0; t_fbo_bind_ms_ = t_fixed_ms_ = 0;
    vbytes_ = ibytes_ = 0;
    fbo_binds_ = depth_attaches_ = ring_orphans_ = 0;
    tex_uploads_ = tex_upload_bytes_ = target_uploads_ = 0;
    diag_presents_ = presents_;
    diag_clears_ = clears_;
    diag_draws_ = draws_;
    diag_copies_ = copies_;
}

// the title runs at most one present ahead; there is no timeline to wait on, so wait for the
// render thread's present counter (bounded, so a dead render thread cannot hang the title forever)
void Gles2Backend::WaitGpuFrame(uint64_t n) {
    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::seconds(2);
    while (presents_done_.load() <= n && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    // adv: only long waits are news (the title pacing on the render thread)
    double waited_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (waited_ms > 50.0)
        __android_log_print(ANDROID_LOG_INFO, "BLACK",
                            "adv waitgpu n %llu done %llu waited_ms %.1f presents %llu",
                            (unsigned long long)n, (unsigned long long)presents_done_.load(), waited_ms,
                            (unsigned long long)presents_);
}

Gles2Backend* g_gles2 = nullptr;

}  // namespace

std::unique_ptr<Backend> CreateBackend() {
    __android_log_print(ANDROID_LOG_INFO, "BLACK", "gles2: CreateBackend (direct)");
    auto backend = std::make_unique<Gles2Backend>();
    g_gles2 = backend.get();
    return backend;
}

void WaitGpuFrame(uint64_t n) {
    if (g_gles2) g_gles2->WaitGpuFrame(n);
}

}  // namespace gpu
