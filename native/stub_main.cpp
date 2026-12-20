// J1 mini fork, milestone M1 stub: built instead of the whole host when there is no recompiled game code
// (generated/game absent), so the APK still installs and opens on the device. It proves the chain that M2/M3
// will stand on -- armeabi-v7a libmain.so, SDL3 window/input, an OpenGL ES 2.0 context on the Mali-400 --
// and logs what the GPU reports. It contains no game code and no game assets.
#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <SDL3/SDL_opengles2.h>
#include <android/log.h>

#include <cmath>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BLACK-STUB", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "BLACK-STUB", __VA_ARGS__)

namespace {

GLuint Compile(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512] = {};
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        LOGE("shader: %s", log);
    }
    return s;
}

}  // namespace

int main(int, char**) {
    SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight");
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
        LOGE("SDL_Init: %s", SDL_GetError());
        return 1;
    }
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
    SDL_Window* window = SDL_CreateWindow("Black J1 mini (stub M1)", 0, 0,
                                          SDL_WINDOW_FULLSCREEN | SDL_WINDOW_OPENGL | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!window) {
        LOGE("SDL_CreateWindow: %s", SDL_GetError());
        return 1;
    }
    SDL_GLContext gl = SDL_GL_CreateContext(window);
    if (!gl) {
        LOGE("SDL_GL_CreateContext: %s", SDL_GetError());
        return 1;
    }
    LOGI("GL_VENDOR=%s GL_RENDERER=%s GL_VERSION=%s", glGetString(GL_VENDOR), glGetString(GL_RENDERER),
         glGetString(GL_VERSION));
    GLint max_texture = 0, max_varyings = 0, max_frag_uniforms = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture);
    glGetIntegerv(GL_MAX_VARYING_VECTORS, &max_varyings);
    glGetIntegerv(GL_MAX_FRAGMENT_UNIFORM_VECTORS, &max_frag_uniforms);
    LOGI("max texture %d, varying vectors %d, fragment uniform vectors %d", max_texture, max_varyings,
         max_frag_uniforms);

    const char* vs = "attribute vec2 p; uniform float t;"
                     "void main(){ float c=cos(t), s=sin(t);"
                     " gl_Position=vec4(mat2(c,-s,s,c)*p,0.0,1.0); }";
    const char* fs = "precision mediump float;"
                     "void main(){ gl_FragColor=vec4(1.0,0.85,0.0,1.0); }";
    GLuint program = glCreateProgram();
    glAttachShader(program, Compile(GL_VERTEX_SHADER, vs));
    glAttachShader(program, Compile(GL_FRAGMENT_SHADER, fs));
    glLinkProgram(program);
    const GLfloat tri[] = {0.0f, 0.8f, -0.8f, -0.6f, 0.8f, -0.6f};

    const Uint64 start = SDL_GetTicks();
    Uint64 window_start = start;
    int frames = 0;
    for (;;) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_EVENT_QUIT) return 0;
        }
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(window, &w, &h);
        glViewport(0, 0, w, h);
        glClearColor(0.02f, 0.02f, 0.05f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(program);
        glUniform1f(glGetUniformLocation(program, "t"), float(SDL_GetTicks() - start) / 1000.0f);
        GLint p = glGetAttribLocation(program, "p");
        glEnableVertexAttribArray(GLuint(p));
        glVertexAttribPointer(GLuint(p), 2, GL_FLOAT, GL_FALSE, 0, tri);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        SDL_GL_SwapWindow(window);
        if (++frames, SDL_GetTicks() - window_start >= 1000) {
            LOGI("stub running: %d fps at %dx%d (no game code in this build)", frames, w, h);
            frames = 0;
            window_start = SDL_GetTicks();
        }
    }
}
