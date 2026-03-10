// main.cpp
// Full GPU-based genetic algorithm for evolutionary image approximation.
// The entire evolution loop (population, fitness, genetic operators)
// is executed on the GPU using SSBOs, compute shaders and layered rendering.

#include <iostream>
#include <vector>
#include <random>
#include <string>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <chrono>

namespace fs = std::filesystem;

// ---------- GA / triangle configuration ----------

constexpr int POP_SIZE              = 64;

constexpr int TRIANGLES_INIT        = 400;
constexpr int TRIANGLES_MAX         = 1400;
constexpr int TRI_STRIDE_FLOATS     = 10;   // v0.xy, v1.xy, v2.xy, rgba
constexpr int TRI_FLOATS_PER_INDIV  = TRIANGLES_MAX * TRI_STRIDE_FLOATS;

// ---------- Stage configuration (same idea as CPU+GPU version) ----------

// coarse stage
constexpr int   POP_COARSE        = POP_SIZE;
constexpr int   MAX_GEN_COARSE    = 60000;
constexpr double TIME_COARSE_SEC  = 120.0;
constexpr int   DOWNSCALE_COARSE  = 4;

// fine stage
constexpr int   POP_FINE          = POP_SIZE;
constexpr int   MAX_GEN_FINE      = 60000;
constexpr double TIME_FINE_SEC    = 420.0;
constexpr int   DOWNSCALE_FINE    = 2;

// ---------- Image representation ----------

struct Pixel {
    unsigned char r, g, b;
};

struct Image {
    int width  = 0;
    int height = 0;
    std::vector<Pixel> pixels;
};

// ---------- Global naming / output prefixes ----------

std::string gNameSurname;
std::string gProgressDir;

// ---------- Image I/O (stb_image / stb_image_write) ----------

#define STB_IMAGE_IMPLEMENTATION
#include "external/stb/stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "external/stb/stb_image_write.h"

Image load_image(const std::string& path, bool quiet = false) {
    int w, h, ch;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!data) {
        if (!quiet) {
            std::cerr << "Failed to load image: " << path << "\n";
        }
        return {};
    }

    Image img;
    img.width  = w;
    img.height = h;
    img.pixels.resize(w * h);

    for (int i = 0; i < w * h; ++i) {
        img.pixels[i].r = data[i * 3 + 0];
        img.pixels[i].g = data[i * 3 + 1];
        img.pixels[i].b = data[i * 3 + 2];
    }

    stbi_image_free(data);

    if (!quiet) {
        std::cout << "Loaded image: " << path << " (" << w << "x" << h << ")\n";
    }
    return img;
}

void save_image_as_jpg(const Image& img, const std::string& path, int quality = 95) {
    if (img.width <= 0 || img.height <= 0 || img.pixels.empty()) {
        std::cerr << "Cannot save empty image: " << path << "\n";
        return;
    }

    std::vector<unsigned char> raw(img.width * img.height * 3);
    for (int i = 0; i < img.width * img.height; ++i) {
        raw[3 * i + 0] = img.pixels[i].r;
        raw[3 * i + 1] = img.pixels[i].g;
        raw[3 * i + 2] = img.pixels[i].b;
    }

    if (!stbi_write_jpg(path.c_str(), img.width, img.height, 3, raw.data(), quality)) {
        std::cerr << "Failed to write image: " << path << "\n";
    } else {
        std::cout << "Saved image: " << path << "\n";
    }
}

// ---------- Image downscaling (box filter) ----------

inline Pixel& get_pixel(Image& img, int x, int y) {
    int idx = y * img.width + x;
    return img.pixels[idx];
}

inline const Pixel& get_pixel_const(const Image& img, int x, int y) {
    int idx = y * img.width + x;
    return img.pixels[idx];
}

Image downscale_box(const Image& src, int factor) {
    if (factor <= 1) return src;

    Image dst;
    dst.width  = src.width  / factor;
    dst.height = src.height / factor;

    if (dst.width <= 0 || dst.height <= 0) {
        return src;
    }

    dst.pixels.resize(dst.width * dst.height);

    for (int y = 0; y < dst.height; ++y) {
        for (int x = 0; x < dst.width; ++x) {
            int r_sum = 0, g_sum = 0, b_sum = 0;
            int count = 0;

            for (int dy = 0; dy < factor; ++dy) {
                for (int dx = 0; dx < factor; ++dx) {
                    int sx = x * factor + dx;
                    int sy = y * factor + dy;
                    if (sx >= src.width || sy >= src.height) continue;
                    const Pixel& p = get_pixel_const(src, sx, sy);
                    r_sum += p.r;
                    g_sum += p.g;
                    b_sum += p.b;
                    ++count;
                }
            }

            if (count == 0) count = 1;

            Pixel& outP = get_pixel(dst, x, y);
            outP.r = static_cast<unsigned char>(r_sum / count);
            outP.g = static_cast<unsigned char>(g_sum / count);
            outP.b = static_cast<unsigned char>(b_sum / count);
        }
    }

    return dst;
}

// ---------- Importance map (luminance gradient magnitude) ----------

static Image compute_importance_map(const Image& src) {
    Image imp;
    imp.width  = src.width;
    imp.height = src.height;
    if (src.width <= 0 || src.height <= 0) return imp;

    imp.pixels.resize(src.width * src.height);

    const int W = src.width;
    const int H = src.height;

    auto luminance = [](const Pixel& p) -> float {
        // Standard perceptual luminance approximation
        return (0.299f * p.r + 0.587f * p.g + 0.114f * p.b) / 255.0f;
    };

    // Precompute luminance array
    std::vector<float> lum(W * H);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const Pixel& p = get_pixel_const(src, x, y);
            lum[y * W + x] = luminance(p);
        }
    }

    auto getLum = [&](int x, int y) -> float {
        // Clamp sample coordinates to image bounds
        if (x < 0)      x = 0;
        if (x >= W)     x = W - 1;
        if (y < 0)      y = 0;
        if (y >= H)     y = H - 1;
        return lum[y * W + x];
    };

    float maxGrad = 0.0f;
    std::vector<float> grad(W * H, 0.0f);

    // Sobel gradient magnitude on luminance
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float gx =
                    -1.0f * getLum(x - 1, y - 1) + 1.0f * getLum(x + 1, y - 1) +
                    -2.0f * getLum(x - 1, y    ) + 2.0f * getLum(x + 1, y    ) +
                    -1.0f * getLum(x - 1, y + 1) + 1.0f * getLum(x + 1, y + 1);

            float gy =
                    -1.0f * getLum(x - 1, y - 1) - 2.0f * getLum(x,     y - 1) - 1.0f * getLum(x + 1, y - 1) +
                    1.0f * getLum(x - 1, y + 1) + 2.0f * getLum(x,     y + 1) + 1.0f * getLum(x + 1, y + 1);

            float g = std::sqrt(gx * gx + gy * gy);
            grad[y * W + x] = g;
            if (g > maxGrad) maxGrad = g;
        }
    }

    if (maxGrad < 1e-6f) maxGrad = 1.0f;

    // Normalize gradient and pack it as grayscale image
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float v = grad[y * W + x] / maxGrad;
            // Mild gamma to emphasize strong edges
            v = std::sqrt(v);
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;

            unsigned char w = static_cast<unsigned char>(v * 255.0f + 0.5f);
            Pixel& outP = get_pixel(imp, x, y);
            outP.r = w;
            outP.g = w;
            outP.b = w;
        }
    }

    return imp;
}

// ---------- OpenGL / GLFW setup ----------

#include "external/glad/glad/gl.h"
#include "external/glfw/include/glfw3.h"

GLFWwindow* gWindow = nullptr;

// Shader programs
GLuint gProgTriangles        = 0;  // render a single individual (2D)
GLuint gProgTrianglesLayered = 0;  // batched layered rendering for a whole population
GLuint gProgError            = 0;  // layered error pass
GLuint gCsFitness            = 0;  // compute shader: fitness evaluation
GLuint gCsGaStep             = 0;  // compute shader: GA step

// Textures / FBOs
GLuint gFboRender            = 0;
GLuint gTexRender            = 0;  // GL_TEXTURE_2D_ARRAY: layer = individual

GLuint gFboError             = 0;
GLuint gTexError             = 0;  // GL_TEXTURE_2D_ARRAY: per-individual error

GLuint gTexTarget            = 0;  // GL_TEXTURE_2D (downscaled target)

// Importance map derived from the target image
GLuint gTexImportance        = 0;

// SSBOs
GLuint gSsboPopA             = 0;  // current population
GLuint gSsboPopB             = 0;  // next population
GLuint gSsboFitness          = 0;  // fitness values
GLuint gSsboTriMeta          = 0;  // per-individual triangle counts

GLuint gVAO                  = 0;  // dummy VAO for draw calls

int gTexW                    = 0;
int gTexH                    = 0;
// Highest mip level in gTexError (computed once in init_textures_and_fbos)
int gErrorMipLevel           = 0;

// ---------- Shader compilation helpers ----------

GLuint compile_shader(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);

    GLint ok;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint len;
        glGetShaderiv(sh, GL_INFO_LOG_LENGTH, &len);
        std::vector<char> log(len);
        glGetShaderInfoLog(sh, len, nullptr, log.data());
        std::cerr << "Shader compile error: " << log.data() << "\n";
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

GLuint link_program(GLuint vs, GLuint fs) {
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);

    GLint ok;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint len;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
        std::vector<char> log(len);
        glGetProgramInfoLog(prog, len, nullptr, log.data());
        std::cerr << "Program link error: " << log.data() << "\n";
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

GLuint link_program3(GLuint vs, GLuint gs, GLuint fs) {
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, gs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);

    GLint ok;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint len;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
        std::vector<char> log(len);
        glGetProgramInfoLog(prog, len, nullptr, log.data());
        std::cerr << "Program link error: " << log.data() << "\n";
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

GLuint link_compute(const char* src) {
    GLuint cs = compile_shader(GL_COMPUTE_SHADER, src);
    if (!cs) return 0;

    GLuint prog = glCreateProgram();
    glAttachShader(prog, cs);
    glLinkProgram(prog);
    glDeleteShader(cs);

    GLint ok;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint len;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
        std::vector<char> log(len);
        glGetProgramInfoLog(prog, len, nullptr, log.data());
        std::cerr << "Compute link error: " << log.data() << "\n";
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

// ---------- GLSL sources ----------

// === 1) Single-individual rendering into 2D texture (for progress / bestN) ===

const char* VS_TRIANGLES_SINGLE = R"(#version 430 core
layout(std430, binding = 0) buffer PopulationA {
    float popA[];
};

layout(std430, binding = 3) buffer TriMeta {
    int triCount[];
};

uniform int uIndividualIndex;

out vec4 vColor;

const int TRIANGLES_MAX     = 1400;
const int TRI_STRIDE_FLOATS = 10;

void main() {
    int globalVert = gl_VertexID;               // 0 .. TRIANGLES_MAX*3-1
    int triLocal   = globalVert / 3;            // triangle index
    int vertLocal  = globalVert % 3;            // vertex index inside triangle

    int count = triCount[uIndividualIndex];
    if (triLocal >= count) {
        // Discard unused triangles by moving them off-screen and zero alpha
        vColor = vec4(0.0, 0.0, 0.0, 0.0);
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    const int INDIV_STRIDE = TRIANGLES_MAX * TRI_STRIDE_FLOATS;

    int indivStride = INDIV_STRIDE;
    int base = uIndividualIndex * indivStride + triLocal * TRI_STRIDE_FLOATS;

    vec2 v0 = vec2(popA[base + 0], popA[base + 1]);
    vec2 v1 = vec2(popA[base + 2], popA[base + 3]);
    vec2 v2 = vec2(popA[base + 4], popA[base + 5]);
    vec4 col = vec4(popA[base + 6], popA[base + 7], popA[base + 8], popA[base + 9]);

    vec2 pos;
    if      (vertLocal == 0) pos = v0;
    else if (vertLocal == 1) pos = v1;
    else                     pos = v2;

    vColor = col;
    vec2 ndc = pos * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
)";

const char* FS_TRIANGLES = R"(#version 430 core
in vec4 vColor;
out vec4 FragColor;

void main() {
    FragColor = vColor;
}
)";

// === 2) Batched population rendering into 2D texture array (instanced + layered) ===

const char* VS_TRIANGLES_LAYERED = R"(#version 430 core
layout(std430, binding = 0) buffer PopulationA {
    float popA[];
};

layout(std430, binding = 3) buffer TriMeta {
    int triCount[];
};

out vec4 vColorVS;
out vec2 vPosVS;
flat out int vIndivIndexVS;

const int TRIANGLES_MAX     = 1400;
const int TRI_STRIDE_FLOATS = 10;

void main() {
    int indivIndex = gl_InstanceID;
    int globalVert = gl_VertexID;   // 0 .. TRIANGLES_MAX*3-1 per instance
    int triLocal   = globalVert / 3;
    int vertLocal  = globalVert % 3;

    int count = triCount[indivIndex];
    if (triLocal >= count) {
        // Skip triangles beyond current count
        vColorVS       = vec4(0.0);
        vPosVS         = vec2(2.0, 2.0);
        vIndivIndexVS  = indivIndex;
        gl_Position    = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    const int INDIV_STRIDE = TRIANGLES_MAX * TRI_STRIDE_FLOATS;
    int base = indivIndex * INDIV_STRIDE + triLocal * TRI_STRIDE_FLOATS;

    vec2 v0  = vec2(popA[base + 0], popA[base + 1]);
    vec2 v1  = vec2(popA[base + 2], popA[base + 3]);
    vec2 v2  = vec2(popA[base + 4], popA[base + 5]);
    vec4 col = vec4(popA[base + 6], popA[base + 7], popA[base + 8], popA[base + 9]);

    vec2 pos;
    if      (vertLocal == 0) pos = v0;
    else if (vertLocal == 1) pos = v1;
    else                     pos = v2;

    vColorVS       = col;
    vPosVS         = pos * 2.0 - 1.0;
    vIndivIndexVS  = indivIndex;
    gl_Position    = vec4(vPosVS, 0.0, 1.0);
}
)";

const char* GS_TRIANGLES_LAYERED = R"(#version 430 core
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;

in vec4 vColorVS[];
in vec2 vPosVS[];
flat in int vIndivIndexVS[];

out vec4 vColor;

void main() {
    int layer = vIndivIndexVS[0];
    for (int i = 0; i < 3; ++i) {
        gl_Layer    = layer;
        vColor      = vColorVS[i];
        gl_Position = vec4(vPosVS[i], 0.0, 1.0);
        EmitVertex();
    }
    EndPrimitive();
}
)";

// === 3) Error pass: instanced full-screen quad into layered error texture ===

const char* VS_ERROR = R"(#version 430 core
flat out int vLayerVS;

void main() {
    // One point per instance; position is generated in the geometry shader.
    vLayerVS   = gl_InstanceID;
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
)";

const char* GS_ERROR = R"(#version 430 core
layout(points) in;
layout(triangle_strip, max_vertices = 4) out;

flat in int vLayerVS[];

out vec2 vUV;
flat out int vLayer;

void main() {
    int layer = vLayerVS[0];

    const vec2 verts[4] = vec2[](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );
    const vec2 uvs[4] = vec2[](
        vec2(0.0, 0.0),
        vec2(1.0, 0.0),
        vec2(0.0, 1.0),
        vec2(1.0, 1.0)
    );

    for (int i = 0; i < 4; ++i) {
        gl_Layer    = layer;
        vUV         = uvs[i];
        vLayer      = layer;
        gl_Position = vec4(verts[i], 0.0, 1.0);
        EmitVertex();
    }
    EndPrimitive();
}
)";

const char* FS_ERROR = R"(#version 430 core
in vec2 vUV;
flat in int vLayer;
out float outError;

uniform sampler2DArray uRender;
uniform sampler2D      uTarget;
uniform sampler2D      uImportance;

vec3 toLinear(vec3 c) {
    // Simple sRGB to linear approximation
    return pow(c, vec3(2.2));
}

void main() {
    vec3 r = toLinear(texture(uRender, vec3(vUV, float(vLayer))).rgb);
    vec3 t = toLinear(texture(uTarget, vUV).rgb);
    vec3 d = r - t;
    float e = dot(d, d) / 3.0;

    // Importance map scales the local error:
    // strong edges get higher weight, flat regions contribute less.
    float w = texture(uImportance, vUV).r;
    w = pow(w, 0.6);                 // gamma < 1: emphasize stronger edges
    w = clamp(w * 1.5, 0.0, 1.0);

    outError = w * e;
}
)";

// === 4) Compute shader: fitness evaluation ===

const char* CS_FITNESS = R"(#version 430 core
layout(local_size_x = 64) in;

layout(binding = 0) uniform sampler2DArray uErrorTex;

layout(std430, binding = 2) buffer FitnessBuf {
    float fitness[];
};

layout(std430, binding = 3) buffer TriMeta {
    int triCount[];
};

uniform int   uMipLevel;
uniform float uPenaltyFactor;

const int POP_SIZE       = 64;
const int TRIANGLES_INIT = 400;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= POP_SIZE) return;

    // Each individual has its error summary stored in a single texel
    float mse = texelFetch(uErrorTex, ivec3(0, 0, int(i)), uMipLevel).r;
    if (isnan(mse) || isinf(mse)) {
        mse = 1e6;
    }

    // Quadratic penalty for using more triangles than initial count
    int extra = triCount[int(i)] - TRIANGLES_INIT;
    if (extra < 0) extra = 0;
    float penalty = uPenaltyFactor * float(extra);

    // Fitness is defined as negative error (GA maximizes fitness)
    float score = -(mse + penalty);
    fitness[i] = score;
}
)";

// === 5) Compute shader: GA step (selection, crossover, mutation) ===

const char* CS_GA_STEP = R"(#version 430 core
layout(local_size_x = 64) in;

layout(std430, binding = 0) buffer PopulationA {
    float popA[];
};
layout(std430, binding = 1) buffer PopulationB {
    float popB[];
};
layout(std430, binding = 2) buffer FitnessBuf {
    float fitness[];
};
layout(std430, binding = 3) buffer TriMeta {
    int triCount[];
};

// Importance-driven error texture: individual index = array layer
uniform sampler2DArray uErrorTex;

uniform float uProgress;  // 0..1, based on elapsed time in current stage
uniform uint  uSeed;
uniform int   uUseDynamic;    // 0 - fixed triangle count, 1 - dynamic add/remove

const int POP_SIZE          = 64;
const int TRIANGLES_INIT    = 400;
const int TRIANGLES_MAX     = 1400;
const int TRI_STRIDE_FLOATS = 10;
const int INDIV_STRIDE      = TRIANGLES_MAX * TRI_STRIDE_FLOATS;

// --------------------------------------------------
// Random number helpers (hash-based RNG)
// --------------------------------------------------

uint hash_u(uint x) {
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    x *= 3266489917u;
    x ^= x >> 16;
    return x;
}

float rnd01(uint seed, uint i, uint extra) {
    uint v = hash_u(seed ^ (i * 747796405u + extra * 2891336453u));
    return float(v) / 4294967295.0;
}

int rnd_int(uint seed, uint i, uint extra, int maxExclusive) {
    if (maxExclusive <= 0) return 0;
    return int(rnd01(seed, i, extra) * float(maxExclusive));
}

// Approximate N(0,1) using sum of three uniform variables
float gauss01(uint seed, uint i, uint extra) {
    float u1 = rnd01(seed, i, extra + 0u);
    float u2 = rnd01(seed, i, extra + 1u);
    float u3 = rnd01(seed, i, extra + 2u);
    float s  = (u1 + u2 + u3) - 1.5;  // mean ~0, variance ~0.25
    return s * 2.0;                   // std ≈ 0.5 -> scale to ~N(0,1)
}

float gauss_sigma(uint seed, uint i, uint extra, float sigma) {
    return gauss01(seed, i, extra) * sigma;
}

// --------------------------------------------------
// Error sampling from importance-weighted error texture
// --------------------------------------------------

float sample_error_tex(int indivIndex, float x, float y) {
    // x,y in [0,1], layer = individual index
    return texture(uErrorTex, vec3(x, y, float(indivIndex))).r;
}

// --------------------------------------------------
// Tournament selection (size = 3)
// --------------------------------------------------

int tournament_select(uint seed, uint baseIdx) {
    int   bestIdx = rnd_int(seed, baseIdx, 100u, POP_SIZE);
    float bestFit = fitness[bestIdx];

    for (int k = 1; k < 3; ++k) {
        int   idx = rnd_int(seed, baseIdx, 200u + uint(k), POP_SIZE);
        float f   = fitness[idx];
        if (f > bestFit) {
            bestFit = f;
            bestIdx = idx;
        }
    }
    return bestIdx;
}

// --------------------------------------------------
// Mutation operators
// --------------------------------------------------

// Importance-aware vertex move: local hill-climbing wrt error map
void mutate_move_vertex(int indivIndex, int curCount, uint seed, uint tid, float sigmaPos) {
    if (curCount <= 0) return;

    int triLocal = rnd_int(seed, tid, 300u, curCount);
    int vLocal   = rnd_int(seed, tid, 301u, 3);

    int base = indivIndex * INDIV_STRIDE + triLocal * TRI_STRIDE_FLOATS;
    int off  = base + vLocal * 2;

    float x0 = popB[off + 0];
    float y0 = popB[off + 1];

    float dx = gauss_sigma(seed, tid, 310u, sigmaPos);
    float dy = gauss_sigma(seed, tid, 320u, sigmaPos);

    float x1 = clamp(x0 + dx, 0.0, 1.0);
    float y1 = clamp(y0 + dy, 0.0, 1.0);

    float e0 = sample_error_tex(indivIndex, x0, y0);
    float e1 = sample_error_tex(indivIndex, x1, y1);

    // Prefer the position with higher local error (move triangle towards
    // regions that are still poorly approximated).
    if (e1 > e0 && rnd01(seed, tid, 333u) < 0.7) {
        popB[off + 0] = x0;
        popB[off + 1] = y0;
    } else {
        popB[off + 0] = x1;
        popB[off + 1] = y1;
    }
}

void mutate_color(int indivIndex, int curCount, uint seed, uint tid, float sigmaColor) {
    if (curCount <= 0) return;

    int triLocal = rnd_int(seed, tid, 400u, curCount);
    int base     = indivIndex * INDIV_STRIDE + triLocal * TRI_STRIDE_FLOATS;
    int cOff     = base + 6;

    for (int ch = 0; ch < 4; ++ch) {
        float val255 = popB[cOff + ch] * 255.0;
        float dv     = gauss_sigma(seed, tid, 410u + uint(ch), sigmaColor);
        val255 += dv;

        if (val255 < 0.0)   val255 = 0.0;
        if (val255 > 255.0) val255 = 255.0;

        // Alpha is restricted to keep triangles visually useful
        if (ch == 3) {
            if (val255 < 120.0) val255 = 120.0;
            if (val255 > 240.0) val255 = 240.0;
        }

        popB[cOff + ch] = val255 / 255.0;
    }
}

// Triangle order mutation (affects blending / layering)
void mutate_reorder(int indivIndex, int curCount, uint seed, uint tid) {
    if (curCount < 2) return;

    int i = rnd_int(seed, tid, 500u, curCount);
    int j = rnd_int(seed, tid, 501u, curCount);
    if (i == j) return;

    int baseI = indivIndex * INDIV_STRIDE + i * TRI_STRIDE_FLOATS;
    int baseJ = indivIndex * INDIV_STRIDE + j * TRI_STRIDE_FLOATS;

    for (int k = 0; k < TRI_STRIDE_FLOATS; ++k) {
        float tmp       = popB[baseI + k];
        popB[baseI + k] = popB[baseJ + k];
        popB[baseJ + k] = tmp;
    }
}

// Add a triangle guided by high-error regions in the error texture
void mutate_add_triangle(int indivIndex, inout int curCount, uint seed, uint tid, float progress) {
    if (curCount >= TRIANGLES_MAX) return;

    int baseIndiv = indivIndex * INDIV_STRIDE;

    // If there are no triangles yet, just create one with random geometry and color
    if (curCount == 0) {
        int base = baseIndiv;

        for (int v = 0; v < 3; ++v) {
            float x = rnd01(seed, tid, 600u + uint(v*2 + 0));
            float y = rnd01(seed, tid, 600u + uint(v*2 + 1));
            popB[base + v*2 + 0] = clamp(x, 0.0, 1.0);
            popB[base + v*2 + 1] = clamp(y, 0.0, 1.0);
        }

        for (int ch = 0; ch < 3; ++ch) {
            float c = rnd01(seed, tid, 610u + uint(ch));
            popB[base + 6 + ch] = c;
        }
        float aRaw = 120.0 + rnd01(seed, tid, 615u) * (230.0 - 120.0);
        if (aRaw > 240.0) aRaw = 240.0;
        popB[base + 9] = aRaw / 255.0;

        curCount = 1;
        return;
    }

    int newTri = curCount;
    if (newTri >= TRIANGLES_MAX) newTri = TRIANGLES_MAX - 1;
    int baseNew = baseIndiv + newTri * TRI_STRIDE_FLOATS;

    // Find a high-error region around which the new triangle will be placed
    vec2  bestUV  = vec2(rnd01(seed, tid, 620u), rnd01(seed, tid, 621u));
    float bestErr = sample_error_tex(indivIndex, bestUV.x, bestUV.y);

    for (int s = 0; s < 4; ++s) {
        float ux = rnd01(seed, tid, 622u + uint(s * 2));
        float uy = rnd01(seed, tid, 623u + uint(s * 2));
        float e  = sample_error_tex(indivIndex, ux, uy);
        if (e > bestErr) {
            bestErr = e;
            bestUV  = vec2(ux, uy);
        }
    }

    float cx = bestUV.x;
    float cy = bestUV.y;

    float prog = clamp(progress, 0.0, 1.0);

    // Triangle size shrinks as evolution progresses
    float rMinStart = 0.02;
    float rMaxStart = 0.08;
    float rMinEnd   = 0.005;
    float rMaxEnd   = 0.02;

    float rMin = mix(rMinStart, rMinEnd, prog);
    float rMax = mix(rMaxStart, rMaxEnd, prog);

    float rU     = rnd01(seed, tid, 625u);
    float radius = rMin + rU * (rMax - rMin);

    const float PI = 3.14159265;

    // Place vertices approximately around a circle with jitter
    for (int i = 0; i < 3; ++i) {
        float baseA   = float(i) / 3.0;
        float jitter  = (rnd01(seed, tid, 630u + uint(i)) - 0.5) * 0.3;
        float angle   = 2.0 * PI * (baseA + jitter);

        float rx = cos(angle) * radius;
        float ry = sin(angle) * radius;

        float x = clamp(cx + rx, 0.0, 1.0);
        float y = clamp(cy + ry, 0.0, 1.0);

        popB[baseNew + i*2 + 0] = x;
        popB[baseNew + i*2 + 1] = y;
    }

    // Reuse color from the closest existing triangle (in centroid space)
    int   bestIdx   = 0;
    float bestDist2 = 1e30;

    for (int i = 0; i < curCount; ++i) {
        int baseTri = baseIndiv + i * TRI_STRIDE_FLOATS;
        float x0 = popB[baseTri + 0];
        float y0 = popB[baseTri + 1];
        float x1 = popB[baseTri + 2];
        float y1 = popB[baseTri + 3];
        float x2 = popB[baseTri + 4];
        float y2 = popB[baseTri + 5];

        float sx = (x0 + x1 + x2) / 3.0;
        float sy = (y0 + y1 + y2) / 3.0;

        float dx = sx - cx;
        float dy = sy - cy;
        float d2 = dx*dx + dy*dy;
        if (d2 < bestDist2) {
            bestDist2 = d2;
            bestIdx   = i;
        }
    }

    int baseSrc = baseIndiv + bestIdx * TRI_STRIDE_FLOATS;

    float dR = gauss_sigma(seed, tid, 640u, 8.0);
    float dG = gauss_sigma(seed, tid, 641u, 8.0);
    float dB = gauss_sigma(seed, tid, 642u, 8.0);

    float srcR = popB[baseSrc + 6] * 255.0;
    float srcG = popB[baseSrc + 7] * 255.0;
    float srcB = popB[baseSrc + 8] * 255.0;

    float newR = clamp(srcR + dR, 0.0, 255.0);
    float newG = clamp(srcG + dG, 0.0, 255.0);
    float newB = clamp(srcB + dB, 0.0, 255.0);

    popB[baseNew + 6] = newR / 255.0;
    popB[baseNew + 7] = newG / 255.0;
    popB[baseNew + 8] = newB / 255.0;

    float srcA = popB[baseSrc + 9] * 255.0;
    float aBase = srcA + 5.0;
    if (aBase < 120.0) aBase = 120.0;
    if (aBase > 240.0) aBase = 240.0;
    popB[baseNew + 9] = aBase / 255.0;

    curCount++;
}

// Remove a random triangle (above initial count)
void mutate_remove_triangle(int indivIndex, inout int curCount, uint seed, uint tid) {
    if (curCount <= TRIANGLES_INIT) return;
    int k    = rnd_int(seed, tid, 700u, curCount);
    int last = curCount - 1;
    if (k != last) {
        int baseK    = indivIndex * INDIV_STRIDE + k    * TRI_STRIDE_FLOATS;
        int baseLast = indivIndex * INDIV_STRIDE + last * TRI_STRIDE_FLOATS;
        for (int i = 0; i < TRI_STRIDE_FLOATS; ++i) {
            popB[baseK + i] = popB[baseLast + i];
        }
    }
    curCount--;
}

// --------------------------------------------------
// Adaptive mutation wrapper (static or dynamic mode)
// --------------------------------------------------

void mutate_individual(int indivIndex, uint tid, float progress, uint seed, int useDynamic) {
    int cur = triCount[indivIndex];
    if (cur <= 0) return;

    // Base mutation intensities in coordinate and color space
    float basePos    = 0.06;
    float baseColor  = 14.0;

    // Mutation amplitude decays over time
    float minFactor  = 0.4;
    float factorBase = 1.0 - 0.7 * progress;
    float factor     = max(factorBase, minFactor);

    // Occasional "hyper-mutation" near the end of the run
    float hyper = 1.0;
    if (progress > 0.7) {
        if (rnd01(seed, tid, 830u) < 0.12) {
            hyper = 1.8;
        }
    }

    float sigmaPos   = basePos   * factor * hyper;
    float sigmaColor = baseColor * factor * hyper;

    float pMove  = rnd01(seed, tid, 800u);
    float pColor = rnd01(seed, tid, 801u);
    float pReord = rnd01(seed, tid, 802u);

    if (pMove < 0.7) {
        mutate_move_vertex(indivIndex, cur, seed, tid, sigmaPos);
    }
    if (pColor < 0.5) {
        mutate_color(indivIndex, cur, seed, tid, sigmaColor);
    }
    if (pReord < 0.3) {
        mutate_reorder(indivIndex, cur, seed, tid);
    }

    // Dynamic mode: adaptively change the triangle count
    if (useDynamic != 0) {
        float fill = 0.0;
        if (TRIANGLES_MAX > TRIANGLES_INIT) {
            fill = float(cur - TRIANGLES_INIT) /
                   float(TRIANGLES_MAX - TRIANGLES_INIT);
            fill = clamp(fill, 0.0, 1.0);
        }

        float addBase    = 0.35;
        float addProb    = addBase
                           * float(1.0 - 0.5 * progress)
                           * float(1.0 - 0.7 * fill);

        float removeBase = 0.04;
        float removeProb = removeBase
                           * float(0.2 + 0.8 * progress)
                           * float(0.2 + 0.8 * fill);

        float rAdd = rnd01(seed, tid, 810u);
        if (rAdd < addProb && cur < TRIANGLES_MAX) {
            mutate_add_triangle(indivIndex, cur, seed, tid, progress);
        }

        float rRem = rnd01(seed, tid, 820u);
        if (rRem < removeProb && cur > TRIANGLES_INIT) {
            mutate_remove_triangle(indivIndex, cur, seed, tid);
        }

        triCount[indivIndex] = cur;
    }
}

// --------------------------------------------------
// Main GA step: elitism + tournament selection + crossover + mutation
// --------------------------------------------------

void main() {
    uint tid = gl_GlobalInvocationID.x;
    if (tid >= POP_SIZE) return;

    int idx = int(tid);

    // Thread 0: copy two best individuals (elitism)
    if (idx == 0) {
        int   best1 = 0;
        int   best2 = 0;
        float f1    = fitness[0];
        float f2    = -1e30;

        for (int j = 1; j < POP_SIZE; ++j) {
            float f = fitness[j];
            if (f > f1) {
                f2 = f1; best2 = best1;
                f1 = f;  best1 = j;
            } else if (f > f2 && j != best1) {
                f2 = f; best2 = j;
            }
        }

        int src1 = best1 * INDIV_STRIDE;
        int src2 = best2 * INDIV_STRIDE;
        int dst1 = 0 * INDIV_STRIDE;
        int dst2 = 1 * INDIV_STRIDE;

        for (int i = 0; i < INDIV_STRIDE; ++i) {
            popB[dst1 + i] = popA[src1 + i];
            popB[dst2 + i] = popA[src2 + i];
        }

        triCount[0] = triCount[best1];
        triCount[1] = triCount[best2];

        return;
    }

    // Thread 1: reserved (already filled by thread 0)
    if (idx == 1) {
        return;
    }

    // Selection: tournament for two parents
    int p1 = tournament_select(uSeed, tid * 4u + 1u);
    int p2 = tournament_select(uSeed, tid * 4u + 2u);

    int base1 = p1 * INDIV_STRIDE;
    int base2 = p2 * INDIV_STRIDE;
    int baseC = idx * INDIV_STRIDE;

    int count1 = triCount[p1];
    int count2 = triCount[p2];

    // Child triangle count between parents' counts (inclusive)
    int nMin = min(count1, count2);
    int nMax = max(count1, count2);
    if (nMax < 1) {
        nMax = 1;
    }

    int lower = (nMin > 0) ? nMin : 1;
    if (lower > nMax) lower = nMax;

    int span = (nMax - lower + 1);
    if (span <= 0) span = 1;

    int n = lower + rnd_int(uSeed, tid, 900u, span);
    if (n < 1)           n = 1;
    if (n > TRIANGLES_MAX) n = TRIANGLES_MAX;

    int childCount = n;

    int cut = rnd_int(uSeed, tid, 901u, childCount + 1);

    // One-point-like crossover in triangle space
    for (int t = 0; t < childCount; ++t) {
        bool has1 = (t < count1);
        bool has2 = (t < count2);

        int srcBase;
        if (has1 && has2) {
            srcBase = (t < cut)
                    ? (base1 + t * TRI_STRIDE_FLOATS)
                    : (base2 + t * TRI_STRIDE_FLOATS);
        } else if (has1) {
            srcBase = base1 + t * TRI_STRIDE_FLOATS;
        } else if (has2) {
            srcBase = base2 + t * TRI_STRIDE_FLOATS;
        } else {
            srcBase = base1;
        }

        int dstBase = baseC + t * TRI_STRIDE_FLOATS;
        for (int k = 0; k < TRI_STRIDE_FLOATS; ++k) {
            popB[dstBase + k] = popA[srcBase + k];
        }
    }

    // Zero out unused triangle slots
    for (int t = childCount; t < TRIANGLES_MAX; ++t) {
        int dstBase = baseC + t * TRI_STRIDE_FLOATS;
        for (int k = 0; k < TRI_STRIDE_FLOATS; ++k) {
            popB[dstBase + k] = 0.0;
        }
    }

    triCount[idx] = childCount;

    mutate_individual(idx, tid, uProgress, uSeed, uUseDynamic);
}
)";

// ---------- GLFW / GL initialization ----------

bool init_glfw_gl() {
    if (!glfwInit()) {
        std::cerr << "Failed to init GLFW\n";
        return false;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_CORE_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);

    gWindow = glfwCreateWindow(640, 480, "GA_GPU_FULL", nullptr, nullptr);
    if (!gWindow) {
        std::cerr << "Failed to create window\n";
        glfwTerminate();
        return false;
    }
    glfwMakeContextCurrent(gWindow);

    if (!gladLoadGL(glfwGetProcAddress)) {
        std::cerr << "Failed to init GLAD\n";
        glfwDestroyWindow(gWindow);
        glfwTerminate();
        gWindow = nullptr;
        return false;
    }

    std::cout << "GL version: " << glGetString(GL_VERSION) << "\n";

    glGenVertexArrays(1, &gVAO);
    glBindVertexArray(gVAO);

    return true;
}

// ---------- Shader/program initialization ----------

bool init_programs() {
    // Single-individual rendering program
    GLuint vsTriSingle = compile_shader(GL_VERTEX_SHADER, VS_TRIANGLES_SINGLE);
    GLuint fsTri       = compile_shader(GL_FRAGMENT_SHADER, FS_TRIANGLES);
    if (!vsTriSingle || !fsTri) return false;
    gProgTriangles = link_program(vsTriSingle, fsTri);
    glDeleteShader(vsTriSingle);
    glDeleteShader(fsTri);
    if (!gProgTriangles) return false;

    // Batched layered rendering for the whole population
    GLuint vsTriL = compile_shader(GL_VERTEX_SHADER, VS_TRIANGLES_LAYERED);
    GLuint gsTriL = compile_shader(GL_GEOMETRY_SHADER, GS_TRIANGLES_LAYERED);
    GLuint fsTriL = compile_shader(GL_FRAGMENT_SHADER, FS_TRIANGLES);
    if (!vsTriL || !gsTriL || !fsTriL) return false;
    gProgTrianglesLayered = link_program3(vsTriL, gsTriL, fsTriL);
    glDeleteShader(vsTriL);
    glDeleteShader(gsTriL);
    glDeleteShader(fsTriL);
    if (!gProgTrianglesLayered) return false;

    // Error pass program
    GLuint vsErr = compile_shader(GL_VERTEX_SHADER, VS_ERROR);
    GLuint gsErr = compile_shader(GL_GEOMETRY_SHADER, GS_ERROR);
    GLuint fsErr = compile_shader(GL_FRAGMENT_SHADER, FS_ERROR);
    if (!vsErr || !gsErr || !fsErr) return false;
    gProgError = link_program3(vsErr, gsErr, fsErr);
    glDeleteShader(vsErr);
    glDeleteShader(gsErr);
    glDeleteShader(fsErr);
    if (!gProgError) return false;

    // Compute shaders: fitness and GA step
    gCsFitness = link_compute(CS_FITNESS);
    if (!gCsFitness) return false;

    gCsGaStep = link_compute(CS_GA_STEP);
    if (!gCsGaStep) return false;

    return true;
}

// ---------- Texture / FBO initialization for a given target image ----------

void init_textures_and_fbos(int w, int h, const Image& targetSmall) {
    gTexW = w;
    gTexH = h;

    // Color render target: layered texture, one layer per individual
    if (!gTexRender) glGenTextures(1, &gTexRender);
    glBindTexture(GL_TEXTURE_2D_ARRAY, gTexRender);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8,
                 w, h, POP_SIZE,
                 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    // FBO for population rendering
    if (!gFboRender) glGenFramebuffers(1, &gFboRender);
    glBindFramebuffer(GL_FRAMEBUFFER, gFboRender);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         gTexRender, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::cerr << "Render FBO incomplete\n";
    }

    // Error texture: layered R32F with mipmaps
    if (!gTexError) glGenTextures(1, &gTexError);
    glBindTexture(GL_TEXTURE_2D_ARRAY, gTexError);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_R32F,
                 w, h, POP_SIZE,
                 0, GL_RED, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    if (!gFboError) glGenFramebuffers(1, &gFboError);
    glBindFramebuffer(GL_FRAMEBUFFER, gFboError);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         gTexError, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::cerr << "Error FBO incomplete\n";
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // Downscaled target image
    if (!gTexTarget) glGenTextures(1, &gTexTarget);
    glBindTexture(GL_TEXTURE_2D, gTexTarget);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8,
                 targetSmall.width, targetSmall.height,
                 0, GL_RGB, GL_UNSIGNED_BYTE,
                 static_cast<const void*>(targetSmall.pixels.data()));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    // Importance map (single-channel) derived from target image
    Image importance = compute_importance_map(targetSmall);
    if (!gTexImportance) glGenTextures(1, &gTexImportance);
    glBindTexture(GL_TEXTURE_2D, gTexImportance);

    if (importance.width > 0 && importance.height > 0) {
        std::vector<unsigned char> impData(importance.width * importance.height);
        for (int i = 0; i < importance.width * importance.height; ++i) {
            impData[i] = importance.pixels[i].r;
        }

        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8,
                     importance.width, importance.height,
                     0, GL_RED, GL_UNSIGNED_BYTE, impData.data());
    } else {
        // Fallback: uniform importance
        std::vector<unsigned char> one(w * h, 255);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8,
                     w, h, 0, GL_RED, GL_UNSIGNED_BYTE, one.data());
    }

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    // Precompute maximum mip level for error texture
    int level = 0;
    int tw = w, th = h;
    while (tw > 1 || th > 1) {
        tw = std::max(1, tw / 2);
        th = std::max(1, th / 2);
        ++level;
    }
    gErrorMipLevel = level;
}

// ---------- SSBO allocation and initialization ----------

void init_ssbos() {
    size_t popFloats = POP_SIZE * TRI_FLOATS_PER_INDIV;
    size_t popBytes  = popFloats * sizeof(float);
    size_t fitBytes  = POP_SIZE * sizeof(float);
    size_t triBytes  = POP_SIZE * sizeof(int);

    if (!gSsboPopA) glGenBuffers(1, &gSsboPopA);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboPopA);
    glBufferData(GL_SHADER_STORAGE_BUFFER, popBytes, nullptr, GL_DYNAMIC_COPY);

    if (!gSsboPopB) glGenBuffers(1, &gSsboPopB);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboPopB);
    glBufferData(GL_SHADER_STORAGE_BUFFER, popBytes, nullptr, GL_DYNAMIC_COPY);

    if (!gSsboFitness) glGenBuffers(1, &gSsboFitness);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboFitness);
    glBufferData(GL_SHADER_STORAGE_BUFFER, fitBytes, nullptr, GL_DYNAMIC_COPY);

    if (!gSsboTriMeta) glGenBuffers(1, &gSsboTriMeta);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboTriMeta);
    glBufferData(GL_SHADER_STORAGE_BUFFER, triBytes, nullptr, GL_DYNAMIC_COPY);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    // Bind SSBOs to fixed binding points used by shaders
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, gSsboPopA);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, gSsboPopB);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, gSsboFitness);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, gSsboTriMeta);

    // Initialize triangle counts with TRIANGLES_INIT for all individuals
    std::vector<int> triInit(POP_SIZE, TRIANGLES_INIT);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboTriMeta);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                    triBytes, triInit.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

// Upload randomly initialized population into gSsboPopA
void upload_random_population() {
    std::vector<float> data(POP_SIZE * TRI_FLOATS_PER_INDIV, 0.0f);

    std::random_device rd;
    std::mt19937 rng(rd());
    std::uniform_real_distribution<float> pos(0.0f, 1.0f);
    std::uniform_real_distribution<float> col(0.0f, 1.0f);
    std::uniform_real_distribution<float> alpha(120.0f/255.0f, 240.0f/255.0f);

    for (int ind = 0; ind < POP_SIZE; ++ind) {
        int baseInd = ind * TRI_FLOATS_PER_INDIV;
        for (int t = 0; t < TRIANGLES_INIT; ++t) {
            int base = baseInd + t * TRI_STRIDE_FLOATS;

            for (int v = 0; v < 3; ++v) {
                data[base + v * 2 + 0] = pos(rng);
                data[base + v * 2 + 1] = pos(rng);
            }

            data[base + 6] = col(rng);
            data[base + 7] = col(rng);
            data[base + 8] = col(rng);
            data[base + 9] = alpha(rng);
        }
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboPopA);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                    data.size() * sizeof(float), data.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    std::vector<int> triInit(POP_SIZE, TRIANGLES_INIT);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboTriMeta);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                    triInit.size() * sizeof(int), triInit.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

// ---------- Batched GPU evaluation: render + error texture ----------

void evaluate_population_gpu() {
    int W = gTexW;
    int H = gTexH;

    // 1) Render all individuals into layered color texture
    glBindFramebuffer(GL_FRAMEBUFFER, gFboRender);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         gTexRender, 0);

    glViewport(0, 0, W, H);

    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(gProgTrianglesLayered);
    glBindVertexArray(gVAO);
    int verts = TRIANGLES_MAX * 3;
    glDrawArraysInstanced(GL_TRIANGLES, 0, verts, POP_SIZE);
    glBindVertexArray(0);
    glUseProgram(0);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // 2) Error pass: compare layered render with target + importance map
    glBindFramebuffer(GL_FRAMEBUFFER, gFboError);
    glViewport(0, 0, W, H);

    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);

    glUseProgram(gProgError);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D_ARRAY, gTexRender);
    glUniform1i(glGetUniformLocation(gProgError, "uRender"), 0);

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, gTexTarget);
    glUniform1i(glGetUniformLocation(gProgError, "uTarget"), 1);

    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, gTexImportance);
    glUniform1i(glGetUniformLocation(gProgError, "uImportance"), 2);

    glBindVertexArray(gVAO);
    glDrawArraysInstanced(GL_POINTS, 0, 1, POP_SIZE);
    glBindVertexArray(0);

    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // 3) Build mipmap pyramid for error texture
    glBindTexture(GL_TEXTURE_2D_ARRAY, gTexError);
    glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
}

// ---------- Compute dispatch: fitness + GA step ----------

void run_fitness_compute(float penaltyFactor) {
    glUseProgram(gCsFitness);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D_ARRAY, gTexError);
    glUniform1i(glGetUniformLocation(gCsFitness, "uErrorTex"), 0);

    glUniform1i(glGetUniformLocation(gCsFitness, "uMipLevel"), gErrorMipLevel);
    glUniform1f(glGetUniformLocation(gCsFitness, "uPenaltyFactor"), penaltyFactor);

    const int WORKGROUP_SIZE = 64;
    int numGroups = (POP_SIZE + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;

    glDispatchCompute(numGroups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glUseProgram(0);
}

void run_ga_step_compute(float progress, uint32_t seed, bool useDynamic) {
    glUseProgram(gCsGaStep);

    glUniform1f(glGetUniformLocation(gCsGaStep, "uProgress"), progress);
    glUniform1ui(glGetUniformLocation(gCsGaStep, "uSeed"), seed);
    glUniform1i(glGetUniformLocation(gCsGaStep, "uUseDynamic"), useDynamic ? 1 : 0);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D_ARRAY, gTexError);
    glUniform1i(glGetUniformLocation(gCsGaStep, "uErrorTex"), 0);

    const int WORKGROUP_SIZE = 64;
    int numGroups = (POP_SIZE + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;

    glDispatchCompute(numGroups, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glUseProgram(0);

    // Swap populations A and B for the next generation
    std::swap(gSsboPopA, gSsboPopB);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, gSsboPopA);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, gSsboPopB);
}

// ---------- Fitness / triangle statistics download helpers ----------

int download_best_index_and_stats(const std::vector<float>& fit,
                                  const std::vector<int>& tris,
                                  float& bestFitOut,
                                  float& avgFitOut,
                                  int& trisBestOut,
                                  float& trisAvgOut) {
    int   bestIdx  = 0;
    float bestFit  = fit[0];
    double sumFit  = 0.0;
    long long sumTris = 0;
    int   trisBest = tris[0];

    for (int i = 0; i < POP_SIZE; ++i) {
        if (fit[i] > bestFit) {
            bestFit  = fit[i];
            bestIdx  = i;
            trisBest = tris[i];
        }
        sumFit  += fit[i];
        sumTris += tris[i];
    }

    bestFitOut  = bestFit;
    avgFitOut   = static_cast<float>(sumFit / POP_SIZE);
    trisBestOut = trisBest;
    trisAvgOut  = static_cast<float>(static_cast<double>(sumTris) / POP_SIZE);
    return bestIdx;
}

void download_fitness_and_tris(std::vector<float>& fit, std::vector<int>& tris) {
    fit.resize(POP_SIZE);
    tris.resize(POP_SIZE);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboFitness);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                       fit.size() * sizeof(float), fit.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboTriMeta);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                       tris.size() * sizeof(int), tris.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

std::vector<int> compute_top_k_indices(const std::vector<float>& fit, int k) {
    std::vector<int> idx(POP_SIZE);
    for (int i = 0; i < POP_SIZE; ++i) idx[i] = i;

    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return fit[a] > fit[b];
    });

    if (k > POP_SIZE) k = POP_SIZE;
    idx.resize(k);
    return idx;
}

// ---------- CPU-side copy of a GPU individual ----------

struct GpuIndividualCpuCopy {
    std::vector<float> data;  // full TRI_FLOATS_PER_INDIV buffer
    int   triCount = TRIANGLES_INIT;
    float fitness  = -1e30f;
};

GpuIndividualCpuCopy download_individual(int index, float fitnessVal) {
    GpuIndividualCpuCopy out;
    out.data.resize(TRI_FLOATS_PER_INDIV);
    out.fitness = fitnessVal;

    std::vector<float> all(POP_SIZE * TRI_FLOATS_PER_INDIV);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboPopA);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                       all.size() * sizeof(float), all.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    int base = index * TRI_FLOATS_PER_INDIV;
    for (int i = 0; i < TRI_FLOATS_PER_INDIV; ++i) {
        out.data[i] = all[base + i];
    }

    std::vector<int> tris(POP_SIZE);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboTriMeta);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                       tris.size() * sizeof(int), tris.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    out.triCount = tris[index];

    return out;
}

// Upload one CPU-side individual into population A (slot 0..POP_SIZE-1)
void upload_single_individual_to_popA(const GpuIndividualCpuCopy& indiv) {
    std::vector<float> data(POP_SIZE * TRI_FLOATS_PER_INDIV, 0.0f);
    for (int i = 0; i < TRI_FLOATS_PER_INDIV; ++i) {
        data[i] = indiv.data[i];
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboPopA);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                    data.size() * sizeof(float), data.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    std::vector<int> tri(POP_SIZE, indiv.triCount);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboTriMeta);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                    tri.size() * sizeof(int), tri.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

// ---------- Fine-stage initialization from best coarse individual ----------

void init_fine_population_from_coarse_best_cpu(const GpuIndividualCpuCopy& coarseBest) {
    int baseTriCount = std::min(coarseBest.triCount, TRIANGLES_MAX);
    if (baseTriCount <= 0) baseTriCount = TRIANGLES_INIT;
    baseTriCount = std::min(baseTriCount, TRIANGLES_MAX);

    std::vector<float> popData(POP_SIZE * TRI_FLOATS_PER_INDIV, 0.0f);
    std::vector<int>   triMeta(POP_SIZE, baseTriCount);

    std::random_device rd;
    std::mt19937 rng(rd());
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);

    double basePos    = 0.06;
    double baseColor  = 14.0;
    double minFactor  = 0.2;
    double factor     = 1.0;

    if (factor < minFactor) factor = minFactor;

    double sigmaPos   = basePos   * factor;
    double sigmaColor = baseColor * factor;

    auto clamp01 = [](float v) {
        return std::max(0.0f, std::min(1.0f, v));
    };
    auto clampAlpha = [](float a) {
        const float lo = 120.0f / 255.0f;
        const float hi = 240.0f / 255.0f;
        if (a < lo) a = lo;
        if (a > hi) a = hi;
        return a;
    };

    // Replicate best coarse individual into the fine-stage population
    // with small perturbations for diversity.
    for (int ind = 0; ind < POP_SIZE; ++ind) {
        int dstBaseInd = ind * TRI_FLOATS_PER_INDIV;

        // Base copy of triangles
        for (int t = 0; t < baseTriCount; ++t) {
            int srcBase = t * TRI_STRIDE_FLOATS;
            int dstBase = dstBaseInd + t * TRI_STRIDE_FLOATS;

            for (int k = 0; k < TRI_STRIDE_FLOATS; ++k) {
                float v = coarseBest.data[srcBase + k];
                popData[dstBase + k] = v;
            }
        }

        if (ind > 0) {
            // Slight position jitter for most individuals
            if (prob(rng) < 0.7f) {
                for (int t = 0; t < baseTriCount; ++t) {
                    int dstBase = dstBaseInd + t * TRI_STRIDE_FLOATS;
                    for (int v = 0; v < 3; ++v) {
                        int off = dstBase + v * 2;
                        float x = popData[off + 0];
                        float y = popData[off + 1];

                        double dx = (prob(rng) - 0.5) * sigmaPos * 2.0;
                        double dy = (prob(rng) - 0.5) * sigmaPos * 2.0;

                        x = clamp01(x + static_cast<float>(dx));
                        y = clamp01(y + static_cast<float>(dy));

                        popData[off + 0] = x;
                        popData[off + 1] = y;
                    }
                }
            }

            // Color jitter for some individuals
            if (prob(rng) < 0.5f) {
                for (int t = 0; t < baseTriCount; ++t) {
                    int dstBase = dstBaseInd + t * TRI_STRIDE_FLOATS;
                    float* col = &popData[dstBase + 6];

                    for (int c = 0; c < 3; ++c) {
                        double dv = (prob(rng) - 0.5) * (sigmaColor / 255.0) * 2.0;
                        float v = col[c] + static_cast<float>(dv);
                        v = clamp01(v);
                        col[c] = v;
                    }

                    double dvA = (prob(rng) - 0.5) * (sigmaColor / 255.0) * 2.0;
                    float a = col[3] + static_cast<float>(dvA);
                    col[3] = clampAlpha(a);
                }
            }

            // Occasional triangle reordering
            if (prob(rng) < 0.3f && baseTriCount > 1) {
                std::uniform_int_distribution<int> triIdx(0, baseTriCount - 1);
                int i1 = triIdx(rng);
                int i2 = triIdx(rng);
                if (i1 != i2) {
                    int base1 = dstBaseInd + i1 * TRI_STRIDE_FLOATS;
                    int base2 = dstBaseInd + i2 * TRI_STRIDE_FLOATS;
                    for (int k = 0; k < TRI_STRIDE_FLOATS; ++k) {
                        std::swap(popData[base1 + k], popData[base2 + k]);
                    }
                }
            }
        }

        // Zero out the remaining triangle slots
        for (int t = baseTriCount; t < TRIANGLES_MAX; ++t) {
            int dstBase = dstBaseInd + t * TRI_STRIDE_FLOATS;
            for (int k = 0; k < TRI_STRIDE_FLOATS; ++k) {
                popData[dstBase + k] = 0.0f;
            }
        }
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboPopA);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                    popData.size() * sizeof(float), popData.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gSsboTriMeta);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                    triMeta.size() * sizeof(int), triMeta.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

// ---------- Rendering one individual into CPU-side Image ----------

Image render_individual_index_to_image(int indivIdx, int width, int height) {
    static GLuint sTexSingle = 0;
    if (!sTexSingle) {
        glGenTextures(1, &sTexSingle);
    }

    glBindTexture(GL_TEXTURE_2D, sTexSingle);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8,
                 width, height, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glBindFramebuffer(GL_FRAMEBUFFER, gFboRender);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, sTexSingle, 0);
    glViewport(0, 0, width, height);

    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(gProgTriangles);
    glUniform1i(glGetUniformLocation(gProgTriangles, "uIndividualIndex"), indivIdx);

    glBindVertexArray(gVAO);
    glDrawArrays(GL_TRIANGLES, 0, TRIANGLES_MAX * 3);
    glBindVertexArray(0);

    glUseProgram(0);

    std::vector<unsigned char> buf(width * height * 4);
    glReadPixels(0, 0, width, height,
                 GL_RGBA, GL_UNSIGNED_BYTE, buf.data());

    // Restore default layered render target
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         gTexRender, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    Image img;
    img.width  = width;
    img.height = height;
    img.pixels.resize(width * height);
    for (int i = 0; i < width * height; ++i) {
        img.pixels[i].r = buf[4 * i + 0];
        img.pixels[i].g = buf[4 * i + 1];
        img.pixels[i].b = buf[4 * i + 2];
    }
    return img;
}

Image render_individual_from_cpu_copy(const GpuIndividualCpuCopy& indiv,
                                      int width,
                                      int height) {
    upload_single_individual_to_popA(indiv);
    return render_individual_index_to_image(0, width, height);
}

// ---------- Periodic small progress snapshots ----------

void save_progress_image_small_gpu(int indivIdx,
                                   const Image& targetSmall,
                                   int imageIndex,
                                   int runIndex,
                                   int gen,
                                   const char* stageTag) {
    if (targetSmall.width <= 0 || targetSmall.height <= 0) return;
    if (gProgressDir.empty()) return;

    Image img = render_individual_index_to_image(
            indivIdx, targetSmall.width, targetSmall.height);

    std::string fileName = gNameSurname +
                           std::string("Progress") +
                           std::to_string(imageIndex) +
                           "_" + stageTag +
                           "_run" + std::to_string(runIndex) +
                           "_gen" + std::to_string(gen) +
                           ".jpg";

    std::string fullPath = gProgressDir + fileName;
    save_image_as_jpg(img, fullPath, 90);
}

// ---------- One GA run wrapper (GPU stage) ----------

struct GARunConfig {
    int    maxGenerations      = 0;
    double timeLimitSec        = 0.0;
    float  trianglePenaltyFactor = 0.0f;
    bool   useDynamicMutation  = false;
    std::string logPrefix;
};

struct GARunResult {
    int bestIndex = 0;
    float bestFitness = -1e30f;
    std::vector<int>   topKIndices;
    std::vector<float> fitFinal;
};

GARunResult run_ga_gpu_stage(const Image& targetSmall,
                             int imageIndex,
                             int runIndex,
                             const GARunConfig& cfg,
                             int topK) {
    GARunResult res;

    std::cout << "\n=== GA (GPU) for image " << imageIndex
              << ", run " << runIndex << " ===\n";

    std::ofstream logFile;
    if (!cfg.logPrefix.empty()) {
        std::string logName = cfg.logPrefix +
                              "log_image" + std::to_string(imageIndex) +
                              "_run" + std::to_string(runIndex) + ".txt";
        logFile.open(logName);
        if (!logFile) {
            std::cerr << "Failed to open log file: " << logName << "\n";
        } else {
            logFile << "# generation best_fitness avg_fitness tris_best tris_avg\n";
        }
    }

    auto start = std::chrono::high_resolution_clock::now();

    float bestEver    = -1e30f;
    int   bestEverIdx = 0;
    int   lastGen     = 0;

    std::vector<float> fit, fitFinal;
    std::vector<int>   tris;

    const int LOG_INTERVAL           = 100;
    const int PROGRESS_INTERVAL      = 1000;

    const char* stageTag = cfg.useDynamicMutation ? "fine" : "coarse";

    int gen = 0;
    while (true) {
        double elapsed = std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - start).count();

        if (elapsed > cfg.timeLimitSec) {
            std::cout << "Time limit reached at generation " << gen << "\n";
            break;
        }

        lastGen = gen;

        float progress = 0.0f;
        if (cfg.timeLimitSec > 0.0) {
            progress = static_cast<float>(elapsed / cfg.timeLimitSec);
            if (progress > 1.0f) progress = 1.0f;
        }

        // 1) Evaluate population on GPU
        evaluate_population_gpu();
        run_fitness_compute(cfg.trianglePenaltyFactor);

        bool needDownload =
                (gen == 0) ||
                (gen % LOG_INTERVAL == 0) ||
                (gen % PROGRESS_INTERVAL == 0);

        int   bestIdxThisGen = -1;
        float bestFit        = 0.0f;
        float avgFit         = 0.0f;
        float trisAvg        = 0.0f;
        int   trisBest       = 0;

        // 2) Optional readback for logging / progress snapshots / local tweaks
        if (needDownload) {
            download_fitness_and_tris(fit, tris);

            bestIdxThisGen = download_best_index_and_stats(
                    fit, tris,
                    bestFit, avgFit,
                    trisBest, trisAvg
            );

            if (logFile) {
                logFile << gen << " " << bestFit << " " << avgFit << " "
                        << trisBest << " " << trisAvg << "\n";
            }

            if (gen % LOG_INTERVAL == 0) {
                std::cout << "Gen " << gen
                          << " | best: "      << bestFit
                          << " | avg: "       << avgFit
                          << " | tris_best: " << trisBest
                          << " | tris_avg: "  << trisAvg
                          << " | elapsed: "   << elapsed << " s\n";
            }

            if (bestFit > bestEver) {
                bestEver    = bestFit;
                bestEverIdx = bestIdxThisGen;
            }

            if (gen > 0 && gen % PROGRESS_INTERVAL == 0 && bestIdxThisGen >= 0) {
                save_progress_image_small_gpu(bestIdxThisGen, targetSmall,
                                              imageIndex, runIndex, gen,
                                              stageTag);
            }
        }

        // 4) Run GA step on GPU
        uint32_t seed = static_cast<uint32_t>(imageIndex * 73856093 ^
                                              runIndex   * 19349663 ^
                                              gen        * 83492791);

        run_ga_step_compute(progress, seed, cfg.useDynamicMutation);

        glfwPollEvents();
        ++gen;
    }

    // Final evaluation and readback
    evaluate_population_gpu();
    run_fitness_compute(cfg.trianglePenaltyFactor);
    download_fitness_and_tris(fitFinal, tris);

    auto idxTop = compute_top_k_indices(fitFinal, topK);
    res.bestIndex   = idxTop.empty() ? 0 : idxTop[0];
    res.bestFitness = idxTop.empty() ? fitFinal[0] : fitFinal[idxTop[0]];
    res.topKIndices = idxTop;
    res.fitFinal    = fitFinal;

    double totalElapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - start).count();
    double gensPerSec = (totalElapsed > 0.0)
                        ? static_cast<double>(lastGen) / totalElapsed
                        : 0.0;

    std::cout << "[RUN_SUMMARY_GPU] "
              << "img=" << imageIndex
              << " | run=" << runIndex
              << " | pop=" << POP_SIZE
              << " | tris_init=" << TRIANGLES_INIT
              << " | tris_max="  << TRIANGLES_MAX
              << " | timeLimit=" << cfg.timeLimitSec
              << " | elapsed="   << totalElapsed
              << " | iters="     << lastGen
              << " | gens_per_sec=" << gensPerSec
              << " | bestFit="   << res.bestFitness
              << "\n";

    return res;
}

// ---------- Per-image pipeline: coarse + fine runs ----------

struct BestAcrossRuns {
    std::vector<GpuIndividualCpuCopy> indivs;
};

void process_one_image(int imageIndex,
                       const std::string& testsDir,
                       const std::string& outputDir) {
    std::string path = testsDir + "input" + std::to_string(imageIndex) + ".jpg";
    Image targetFull = load_image(path, false);
    if (targetFull.width <= 0 || targetFull.height <= 0) {
        std::cerr << "Target image not valid. Check file path.\n";
        return;
    }

    std::string imageBaseDir = outputDir + "image" + std::to_string(imageIndex) + "/";
    std::string progressDir  = imageBaseDir + "progress/";
    std::string best3Dir     = imageBaseDir + "best3/";

    fs::create_directories(progressDir);
    fs::create_directories(best3Dir);

    gProgressDir = progressDir;

    Image targetCoarse = downscale_box(targetFull, DOWNSCALE_COARSE);
    Image targetFine   = downscale_box(targetFull, DOWNSCALE_FINE);

    std::cout << "Coarse downscaled: "
              << targetCoarse.width << "x" << targetCoarse.height << "\n";
    std::cout << "Fine   downscaled: "
              << targetFine.width << "x" << targetFine.height << "\n";

    BestAcrossRuns bestAcross;

    // For each run: 1) coarse stage, 2) fine stage, 3) save per-run top-5
    const int RUNS_PER_IMAGE = 1;
    for (int run = 1; run <= RUNS_PER_IMAGE; ++run) {
        std::cout << "\n[Stage 1] Coarse run for fine run " << run
                  << " for image " << imageIndex << "\n";

        // Coarse stage on downscaled target, static triangle count
        init_textures_and_fbos(targetCoarse.width, targetCoarse.height, targetCoarse);
        init_ssbos();
        upload_random_population();

        GARunConfig cfgCoarse;
        cfgCoarse.maxGenerations        = MAX_GEN_COARSE;
        cfgCoarse.timeLimitSec          = TIME_COARSE_SEC;
        cfgCoarse.trianglePenaltyFactor = 0.00002f;
        cfgCoarse.useDynamicMutation    = false;
        cfgCoarse.logPrefix             = "coarse_run" + std::to_string(run) + "_";

        GARunResult coarseRes = run_ga_gpu_stage(
                targetCoarse,
                imageIndex,
                run,
                cfgCoarse,
                5
        );

        int bestCoarseIdx = coarseRes.bestIndex;
        std::cout << "[Stage 1] (run " << run << ") best coarse index: "
                  << bestCoarseIdx
                  << " fitness = " << coarseRes.bestFitness << "\n";

        GpuIndividualCpuCopy coarseBestInd =
                download_individual(bestCoarseIdx, coarseRes.bestFitness);

        std::cout << "\n[Stage 2] Fine run " << run
                  << " for image " << imageIndex << "\n";

        // Fine stage on less downscaled target, dynamic triangle count
        init_textures_and_fbos(targetFine.width, targetFine.height, targetFine);
        init_fine_population_from_coarse_best_cpu(coarseBestInd);

        GARunConfig cfgFine;
        cfgFine.maxGenerations        = MAX_GEN_FINE;
        cfgFine.timeLimitSec          = TIME_FINE_SEC;
        cfgFine.trianglePenaltyFactor = 0.0f;
        cfgFine.useDynamicMutation    = true;
        cfgFine.logPrefix             = "fine_run" + std::to_string(run) + "_";

        GARunResult fineRes = run_ga_gpu_stage(
                targetFine,
                imageIndex,
                run,
                cfgFine,
                5
        );

        // Save top-5 individuals of this run at full resolution
        std::string runDir = imageBaseDir + "run" + std::to_string(run) + "_top5/";
        fs::create_directories(runDir);

        for (size_t k = 0; k < fineRes.topKIndices.size() && k < 5; ++k) {
            int idx = fineRes.topKIndices[k];
            Image out = render_individual_index_to_image(
                    idx, targetFull.width, targetFull.height);

            std::string fileName = gNameSurname +
                                   std::string("_input") +
                                   std::to_string(imageIndex) +
                                   "_run" + std::to_string(run) +
                                   "_top" + std::to_string(k + 1) +
                                   ".jpg";

            std::string fullPath = runDir + fileName;
            save_image_as_jpg(out, fullPath, 95);
        }

        // Store the best individual of this run for cross-run comparison
        int   bestIdx  = fineRes.bestIndex;
        float bestFit  = fineRes.fitFinal[bestIdx];
        GpuIndividualCpuCopy bestInd = download_individual(bestIdx, bestFit);
        bestAcross.indivs.push_back(bestInd);
    }

    if (bestAcross.indivs.empty()) {
        std::cerr << "No fine-run individuals collected for image "
                  << imageIndex << "\n";
        return;
    }

    // Sort all run-best individuals by fitness and save global top-3
    std::sort(bestAcross.indivs.begin(), bestAcross.indivs.end(),
              [](const GpuIndividualCpuCopy& a, const GpuIndividualCpuCopy& b) {
                  return a.fitness > b.fitness;
              });

    int toSave = std::min(3, static_cast<int>(bestAcross.indivs.size()));

    for (int i = 0; i < toSave; ++i) {
        Image out = render_individual_from_cpu_copy(
                bestAcross.indivs[i],
                targetFull.width,
                targetFull.height);

        std::string fileName = gNameSurname +
                               std::string("_input") +
                               std::to_string(imageIndex) +
                               "_best" +
                               std::to_string(i + 1) +
                               ".jpg";

        std::string fullPath = best3Dir + fileName;
        save_image_as_jpg(out, fullPath, 95);
    }

    std::cout << "Saved "
              << (RUNS_PER_IMAGE * 5) << " top-per-run images and "
              << toSave << " best-overall images for image "
              << imageIndex << ".\n";
}

// ---------- main ----------

int main() {
    const std::string nameSurname = "RuslanNasibullin";
    const std::string testsDir    = "../tests/";
    const std::string outputDir   = "../output/";

    gNameSurname = nameSurname;

    std::cout << "Evolutionary Art FULL GPU (triangles, variable count, 2-stage)\n";
    std::cout << "Name used in output files: " << nameSurname << "\n";

    if (!init_glfw_gl()) return 1;
    if (!init_programs()) {
        std::cerr << "Failed to init shaders/programs\n";
        glfwDestroyWindow(gWindow);
        glfwTerminate();
        return 1;
    }

    std::cout << "TRIANGLES_INIT = " << TRIANGLES_INIT
              << ", TRIANGLES_MAX = " << TRIANGLES_MAX
              << ", POP_SIZE = "      << POP_SIZE << "\n\n";

    std::cout << "Choose mode:\n";
    std::cout << " 1 - Single image (inputX.jpg)\n";
    std::cout << " 2 - All images: input1.jpg, input2.jpg, ... until missing\n";
    std::cout << "Enter mode (1 or 2): ";

    int mode = 0;
    std::cin >> mode;

    if (!std::cin) {
        std::cerr << "Invalid input.\n";
        glfwDestroyWindow(gWindow);
        glfwTerminate();
        return 1;
    }

    if (mode == 1) {
        int imageIndex;
        std::cout << "Enter image index X (for tests/inputX.jpg): ";
        std::cin >> imageIndex;

        if (!std::cin || imageIndex <= 0) {
            std::cerr << "Invalid index.\n";
            glfwDestroyWindow(gWindow);
            glfwTerminate();
            return 1;
        }

        process_one_image(imageIndex, testsDir, outputDir);

    } else if (mode == 2) {
        std::cout << "Running for all images: tests/input1.jpg, input2.jpg, ...\n";
        int  imageIndex = 1;
        bool anyLoaded  = false;

        while (true) {
            std::string probePath = testsDir + "input" + std::to_string(imageIndex) + ".jpg";
            Image probe = load_image(probePath, true);

            if (probe.width <= 0 || probe.height <= 0) {
                if (!anyLoaded) {
                    std::cerr << "No valid input images found in folder '"
                              << testsDir << "'\n";
                }
                break;
            }

            anyLoaded = true;
            std::cout << "\nProcessing image index " << imageIndex
                      << " (" << probePath << ")\n";

            process_one_image(imageIndex, testsDir, outputDir);

            ++imageIndex;
        }

        std::cout << "\nAll available images processed.\n";

    } else {
        std::cerr << "Unknown mode.\n";
        glfwDestroyWindow(gWindow);
        glfwTerminate();
        return 1;
    }

    glfwDestroyWindow(gWindow);
    glfwTerminate();
    std::cout << "Done.\n";
    return 0;
}