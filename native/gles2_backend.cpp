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
constexpr float kRenderScaleCap = 0.67f;   // of the guest size: 640x480 renders at ~429x322, then upscales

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

struct GlProgram {
    GLuint prog = 0;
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
        char log[512] = {};
        glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        LOGE("gles2: shader compile failed: %s", log);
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
        char log[512] = {};
        glGetProgramInfoLog(p.prog, sizeof(log), nullptr, log);
        LOGE("gles2: program link failed: %s", log);
        glDeleteProgram(p.prog);
        p.prog = 0;
        return false;
    }
    for (int r = 0; r < 16; r++) {
        char name[8];
        std::snprintf(name, sizeof(name), "v%d", r);
        p.attr[r] = glGetAttribLocation(p.prog, name);
    }
    return true;
}

// TODO(M2): the real translator. Returns empty until the SPIRV-Cross route lands; callers fall back.
std::string TranslateHlsl(const std::string& hlsl, bool vertex) {
    (void)hlsl;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true))
        LOGW("gles2: HLSL->GLSL ES translation is a stub (M2); draws use the flat fallback program");
    (void)vertex;
    return {};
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
    GLuint dyn_vbo_ = 0, dyn_ibo_ = 0;
    uint32_t dyn_at_ = 0;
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
    uint64_t skip_depthcopy_ = 0, skip_assemble_ = 0, skip_notarget_ = 0, skip_glow_ = 0,
             skip_noprog_ = 0, skip_ring_ = 0, reached_gl_ = 0;
    std::chrono::steady_clock::time_point diag_t_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_swap_ = std::chrono::steady_clock::now();
    uint64_t diag_presents_ = 0, diag_clears_ = 0, diag_draws_ = 0, diag_copies_ = 0;
    uint32_t last_clear_color_ = 0;
    bool diag_readback_due_ = false;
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
    glGenBuffers(1, &dyn_vbo_);
    glBindBuffer(GL_ARRAY_BUFFER, dyn_vbo_);
    glBufferData(GL_ARRAY_BUFFER, kUploadSize, nullptr, GL_DYNAMIC_DRAW);
    glGenBuffers(1, &dyn_ibo_);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, dyn_ibo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, kUploadSize / 4, nullptr, GL_DYNAMIC_DRAW);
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
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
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
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        return nullptr;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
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
        glBindFramebuffer(GL_FRAMEBUFFER, color->fbo);
        if (depth && depth->depth_rb) {
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth->depth_rb);
            if (depth->stencil)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth->depth_rb);
        } else {
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, 0);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, 0);
        }
    } else if (depth) {
        glBindFramebuffer(GL_FRAMEBUFFER, depth->fbo);
    } else {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }
}

void Gles2Backend::Blit(GLuint src_tex, uint32_t src_w, uint32_t src_h, int32_t dx, int32_t dy, int32_t dw,
                        int32_t dh, bool gamma, bool keep_alpha, bool flip_y) {
    (void)src_w;
    (void)src_h;
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glUseProgram(quad_prog_.prog);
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
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteTextures(1, &tex);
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
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.fb_tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
        Blit(t.tex, t.w, t.h, 0, 0, GLsizei(t.w), GLsizei(t.h), false, true, false);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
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

bool Gles2Backend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    (void)fi;
    if (tx.tex) {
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
            // BGRA -> RGBA, flipping rows for GL; NPOT levels keep clamp/no-mip at sampler time
            std::vector<uint8_t> rgba(size_t(w) * h * 4);
            bool opaque = true;
            for (uint32_t y = 0; y < h; y++)
                for (uint32_t x = 0; x < w; x++) {
                    const uint8_t* c = rows + size_t(y) * row_pitch + size_t(x) * 4;
                    uint8_t* o = &rgba[(size_t(h - 1 - y) * w + x) * 4];
                    o[0] = c[2]; o[1] = c[1]; o[2] = c[0]; o[3] = c[3];
                    opaque &= c[3] == 255;
                }
            GLenum face = d.cube ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + f : GL_TEXTURE_2D;
            if (opaque && !fi.depth) {
                std::vector<uint16_t> rgb565(size_t(w) * h);
                for (size_t i = 0; i < rgb565.size(); i++) {
                    const uint8_t* c = &rgba[i * 4];
                    rgb565[i] = uint16_t(((c[0] >> 3) << 11) | ((c[1] >> 2) << 5) | (c[2] >> 3));
                }
                glTexImage2D(face, GLint(l), GL_RGB, GLsizei(w), GLsizei(h), 0, GL_RGB, GL_UNSIGNED_SHORT_5_6_5,
                             rgb565.data());
                bytes += rgb565.size() * 2;
            } else {
                glTexImage2D(face, GLint(l), GL_RGBA, GLsizei(w), GLsizei(h), 0, GL_RGBA, GL_UNSIGNED_BYTE,
                             rgba.data());
                bytes += rgba.size();
            }
        }
    }
    texture_bytes_ = texture_bytes_ - tx.bytes + bytes;
    tx.bytes = bytes;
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
    for (int i = 0; i < 4; i++) stages.tex[i] = BindTexture(s, i, stages);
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
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GLint(min_filter));
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, lin(t[kTssMagFilter]) ? GL_LINEAR : GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_WRAP_S, GLint(npot ? GL_CLAMP_TO_EDGE : Address(t[kTssAddressU])));
    glTexParameteri(target, GL_TEXTURE_WRAP_T, GLint(npot ? GL_CLAMP_TO_EDGE : Address(t[kTssAddressV])));
    // no anisotropy, no LOD bias, no border colour in core ES2: accepted losses, noted in the report
}

// ---- programs and fixed state

GlProgram* Gles2Backend::EnsureProgram(const State& s, const Assembled& a, DrawShaders& sh,
                                       const DrawTextures& stages) {
    uint64_t key = sh.vkey ^ (sh.pkey * kPixelKeySalt);
    auto it = programs_.find(key);
    if (it != programs_.end()) return &it->second;
    std::string vs = TranslateHlsl(VertexHlsl(s, a, sh), true);
    PixelKey pk = MakePixelKey(s, stages.info);
    std::string fs = TranslateHlsl(PixelHlsl(pk), false);
    GlProgram& p = programs_[key];
    if (vs.empty() || fs.empty() || !LinkGl(p, vs, fs)) {
        // stub path: every key shares the fallback's shape but keeps its own cache slot, so the day
        // translation lands, only TranslateHlsl changes
        p = fallback_prog_;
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

void Gles2Backend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if (!MakeCurrent()) return;
    if (++draws_ == 1) LOGI("gles2: first Draw prim %u count %u", prim, count);
    MaybeDiag();
    if (draws_ <= 8)
        LOGI("gles2: draw#%llu prim %u start %u count %u idx %p rt_hdr %08X rt_data %08X zs_hdr %08X "
             "vp %.0f,%.0f %.0fx%.0f cw %08X blend %u/%u cull %X vs_handle %08X",
             (unsigned long long)draws_, prim, start, count, (const void*)indices, s.rt.header, s.rt.data,
             s.zs.header, s.viewport.x, s.viewport.y, s.viewport.w, s.viewport.h,
             SimpleState(s, kMColorWriteEnable), SimpleState(s, kMBlendEnable),
             SimpleState(s, kMDestBlend), s.rs[kRsCullMode], s.vs_handle);
    if (DepthCopy(s)) { skip_depthcopy_++; return; }
    Assembled& a = asm_;
    if (!Assemble(s, prim, start, count, indices, a)) {
        skip_assemble_++;
        LOG_FIRST(8, "gles2: Assemble failed prim %u start %u count %u idx %p", prim, start, count,
                  (const void*)indices);
        return;
    }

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
    if (!BindStageTextures(s, stages)) return;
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

    GuestExtent size;
    SurfaceSize(rt ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    FillSurfaceConstants(s, size, c);
    FillFogConstants(s, c);
    FillCombinerConstants(s, c);
    // TODO(M2): upload c and s.vsc as uniforms once translated shaders name them; filled above so
    // the values are already right when that lands
    (void)c;

    BindTargetFbo(rt, ds);
    if (rt) { rt->drawn = true; rt->n_draws++; }
    if (ds) ds->drawn = true;
    Target& bt = rt ? *rt : *ds;
    float W = float(bt.w), H = float(bt.h);
    glViewport(0, 0, GLsizei(W), GLsizei(H));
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
    glEnable(GL_SCISSOR_TEST);
    glScissor(std::clamp(x0, 0, int32_t(W)), std::clamp(int32_t(H) - y1, 0, int32_t(H)),
              std::max(0, std::min(x1, int32_t(W)) - std::max(x0, 0)),
              std::max(0, std::min(y1, int32_t(H)) - std::max(y0, 0)));

    ApplyFixedState(s, a);
    glUseProgram(prog->prog);
    {
        GLint loc = glGetUniformLocation(prog->prog, "u_surf");
        if (loc >= 0) glUniform2f(loc, float(size.w), float(size.h));
    }
    if (draws_ <= 3)
        LOGI("gles2: draw#%llu prim %u count %u idx %u pretrans %d prog %d rt %08X %ux%u vp %.0f,%.0f %.0fx%.0f cw %08X blend %u cull %X",
             (unsigned long long)draws_, prim, count, a.index_count, int(a.pretransformed), int(sh.prog),
             rt ? rt->data : 0, size.w, size.h, s.viewport.x, s.viewport.y, s.viewport.w, s.viewport.h,
             SimpleState(s, kMColorWriteEnable), SimpleState(s, kMBlendEnable), s.rs[kRsCullMode]);
    for (int i = 0; i < 4; i++) {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(stages.target[i], stages.tex[i]);
        ApplySampler(s, i, stages);
        char name[4];
        std::snprintf(name, sizeof(name), "t%d", i);
        GLint loc = glGetUniformLocation(prog->prog, name);
        if (loc >= 0) glUniform1i(loc, i);
    }
    glActiveTexture(GL_TEXTURE0);

    // vertex data: one dynamic ring, orphaned when it wraps; client arrays would stall the Mali
    // driver on every draw, a VBO upload at least batches
    uint32_t need = 0;
    for (uint32_t i = 0; i < a.buffer_count; i++) need += (a.buffers[i].bytes + 15) & ~15u;
    if (need > kUploadSize) {
        static bool logged = false;
        if (!logged) { logged = true; LOGW("gles2: draw needs %u vertex bytes, ring is %u; skipped", need, kUploadSize); }
        skip_ring_++;
        return;
    }
    if (dyn_at_ + need > kUploadSize) {
        glBindBuffer(GL_ARRAY_BUFFER, dyn_vbo_);
        glBufferData(GL_ARRAY_BUFFER, kUploadSize, nullptr, GL_DYNAMIC_DRAW);  // orphan
        dyn_at_ = 0;
    }
    uint32_t voff[16] = {};
    glBindBuffer(GL_ARRAY_BUFFER, dyn_vbo_);
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        voff[i] = dyn_at_;
        if (b.src && b.bytes)
            glBufferSubData(GL_ARRAY_BUFFER, GLintptr(dyn_at_), GLsizeiptr(b.bytes), b.src);
        dyn_at_ += (b.bytes + 15) & ~15u;
    }
    for (int r = 0; r < 16; r++) {
        if (prog->attr[r] < 0) continue;
        if (!((a.regs >> r) & 1)) {
            glDisableVertexAttribArray(GLuint(prog->attr[r]));
            continue;
        }
        const VertexElement& e = a.elements[size_t(r)];
        const VertexBuffer& b = a.buffers[e.buffer];
        AttribShape shape = VertexShape(e.format);
        glEnableVertexAttribArray(GLuint(prog->attr[r]));
        glVertexAttribPointer(GLuint(prog->attr[r]), shape.size, shape.type, shape.normalized,
                              GLsizei(b.stride),
                              reinterpret_cast<const void*>(uintptr_t(voff[e.buffer] + e.offset)));
    }
    reached_gl_++;
    if (a.index_count) {
        uint32_t ibytes = a.index_count * (a.index16 ? 2 : 4);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, dyn_ibo_);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, GLsizeiptr(ibytes), a.index_src, GL_DYNAMIC_DRAW);
        glDrawElements(GlTopology(a), GLsizei(a.index_count), a.index16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT,
                       reinterpret_cast<const void*>(uintptr_t(a.base_vertex * (a.index16 ? 2 : 4))));
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    } else {
        glDrawArrays(GlTopology(a), 0, GLsizei(a.draw_count));
    }
    for (int r = 0; r < 16; r++)
        if (prog->attr[r] >= 0) glDisableVertexAttribArray(GLuint(prog->attr[r]));
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// ---- clear, copy, read-back

void Gles2Backend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                         float z, uint32_t stencil) {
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
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Gles2Backend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                        uint32_t dst_points) {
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
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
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
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, scratch, 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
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
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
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
    present_calls_++;
    if (!MakeCurrent()) return;
    if (presents_ == 0) LOGI("gles2: first Present, foreground %d", int(host::Foreground()));
    Target* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
    if (ramp_dirty_) UploadGammaRamp();
    if (!skin_tried_) UploadSkin();
    if (host::Foreground()) {
        int w = 0, h = 0;
        host::WindowPixels(w, h);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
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
            Blit(t->tex, t->w, t->h, int32_t((w - vw) / 2), int32_t((h - vh) / 2), int32_t(vw), int32_t(vh),
                 gamma_, false, true);
        }
        if (diag_readback_due_) {
            diag_readback_due_ = false;
            uint8_t win_px[4] = {}, tgt_px[4] = {};
            glReadPixels(w / 2, h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, win_px);
            if (t) {
                BindTargetFbo(t, nullptr);
                glReadPixels(GLint(t->w / 2), GLint(t->h / 2), 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, tgt_px);
                glBindFramebuffer(GL_FRAMEBUFFER, 0);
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
        RenderUi(w, h);
        // honest 60 Hz pacing: the panel is 60 Hz and the title is a 30/60 Hz
        // Xbox game; if EGL ignores the swap interval (CPU ~200% on the J1
        // with a black screen, full-8), an unpaced Present spins the render
        // thread for nothing. Sleep only the remainder of the frame budget.
        auto frame_deadline = last_swap_ + std::chrono::microseconds(16667);
        auto pre_swap = std::chrono::steady_clock::now();
        if (pre_swap < frame_deadline) std::this_thread::sleep_until(frame_deadline);
        SDL_GL_SwapWindow(host::Window());
        last_swap_ = std::chrono::steady_clock::now();
    }
    presents_++;
    presents_done_.store(presents_);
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
    diag_readback_due_ = true;
    LOGI("gles2: diag presents %llu/%llu clears %llu draws %llu copies %llu makecurrent_fails %llu "
         "fps %.1f targets %zu | per-s presents %.1f clears %.1f draws %.1f copies %.1f",
         (unsigned long long)presents_, (unsigned long long)present_calls_, (unsigned long long)clears_,
         (unsigned long long)draws_, (unsigned long long)copies_,
         (unsigned long long)makecurrent_fails_, fps_, targets_.size(),
         (presents_ - diag_presents_) / el, (clears_ - diag_clears_) / el,
         (draws_ - diag_draws_) / el, (copies_ - diag_copies_) / el);
    LOGI("gles2: draw skips depthcopy %llu assemble %llu notarget %llu glow %llu noprog %llu ring %llu reached_gl %llu",
         (unsigned long long)skip_depthcopy_, (unsigned long long)skip_assemble_,
         (unsigned long long)skip_notarget_, (unsigned long long)skip_glow_,
         (unsigned long long)skip_noprog_, (unsigned long long)skip_ring_,
         (unsigned long long)reached_gl_);
    diag_presents_ = presents_;
    diag_clears_ = clears_;
    diag_draws_ = draws_;
    diag_copies_ = copies_;
}

// the title runs at most one present ahead; there is no timeline to wait on, so wait for the
// render thread's present counter (bounded, so a dead render thread cannot hang the title forever)
void Gles2Backend::WaitGpuFrame(uint64_t n) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (presents_done_.load() <= n && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::microseconds(200));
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
