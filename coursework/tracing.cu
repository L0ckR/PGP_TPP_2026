// Reverse ray tracing, variant 9. Compile with nvcc; --cpu executes no CUDA calls.
#include <algorithm>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#define HD __host__ __device__
constexpr float pi = 3.14159265359f;
constexpr float eps = 1e-4f;
struct Vec {
    float x, y, z;
};
HD Vec operator+(Vec a, Vec b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
HD Vec operator-(Vec a, Vec b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
HD Vec operator*(Vec a, float k) {
    return {a.x * k, a.y * k, a.z * k};
}
HD Vec operator*(Vec a, Vec b) {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
HD float dot(Vec a, Vec b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
HD Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
HD float norm(Vec v) {
    return sqrtf(dot(v, v));
}
HD Vec unit(Vec v) {
    return v * (1.0f / norm(v));
}
HD float sat(float x) {
    return fminf(1.0f, fmaxf(0.0f, x));
}
void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
void cuda_check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
std::istream &operator>>(std::istream &in, Vec &v) {
    return in >> v.x >> v.y >> v.z;
}

struct Face {
    Vec normal;
    float offset;
    int n, ids[5];
};
struct Solid {
    Vec center, color;
    float radius, mirror, through;
    int per_edge, nfaces, nverts;
    Vec vertex[20];
    Face faces[20];
};
struct Emitter {
    Vec position, color;
    float range2;
};
struct Floor {
    Vec corner[4], tint;
    float mirror;
    int width, height;
};
struct Scene {
    Solid solids[3];
    Floor floor;
    Emitter lamps[4];
    int nlamps;
    const Emitter *edge_lights;
    const uchar4 *texture;
};
struct Orbit {
    float r, z, phi, ar, az, wr, wz, wphi, pr, pz;
    Vec at(float t) const {
        float radial = r + ar * sinf(wr * t + pr), a = phi + wphi * t;
        return {radial * cosf(a), radial * sinf(a), z + az * sinf(wz * t + pz)};
    }
};
struct Config {
    int frames, width, height, depth, ssaa;
    float fov;
    std::string path, texture_path;
    Orbit eye, target;
};
// Checker format. Paths are relative to the working directory.
const char defaults[] = R"SCENE(72
frame_%d.data
544 352 54
7.25 3.35 -1.72 0.45 0.55 2 2 1 0.4 0
0.30 -0.10 0 0.15 0.12 2 1 1 0 0
-1.82 -0.85 0 0.045 0.55 0.98 1.28 0.34 0.44 5
1.75 -0.65 0 1.0 0.26 0.055 1.32 0.37 0.40 4
0.05 1.88 0 0.44 0.12 0.98 1.39 0.36 0.42 3
-7 -7 -1.30 -7 7 -1.30 7 7 -1.30 7 -7 -1.30 floor.data 0.78 0.87 1 0.23
3
-4 -5 7 1.0 0.89 0.74
5 -1 4 0.55 0.73 1.0
0 4 6 1.0 0.66 0.56
5 2
)SCENE";

// Enumerate supporting planes of the convex hull; coplanar triples give one face.
void build_solid(Solid &s, int kind, std::vector<Emitter> &emitters) {
    std::vector<Vec> vertices;
    if (kind != 2)
        for (int x : {-1, 1})
            for (int y : {-1, 1})
                for (int z : {-1, 1})
                    vertices.push_back({float(x), float(y), float(z)});
    const float phi = (1 + sqrtf(5.0f)) / 2;
    if (kind != 0)
        for (int a : {-1, 1})
            for (int b : {-1, 1}) {
                float u = a * (kind == 1 ? 1 / phi : 1), v = b * phi;
                vertices.push_back({0, u, v});
                vertices.push_back({v, 0, u});
                vertices.push_back({u, v, 0});
            }
    float ax = kind == 0 ? 0.21f : 0.31f * (kind + 1), az = 0.28f * (kind + 1);
    std::vector<Vec> local;
    for (Vec p : vertices) {
        Vec q = {p.x, p.y * cosf(ax) - p.z * sinf(ax), p.y * sinf(ax) + p.z * cosf(ax)};
        Vec rotated = {q.x * cosf(az) - q.y * sinf(az), q.x * sinf(az) + q.y * cosf(az), q.z};
        local.push_back(unit(rotated));
        s.vertex[s.nverts++] = s.center + local.back() * s.radius;
    }
    bool edge[20][20] = {};
    for (int i = 0; i < s.nverts; ++i)
        for (int j = i + 1; j < s.nverts; ++j)
            for (int k = j + 1; k < s.nverts; ++k) {
                Vec n = cross(local[j] - local[i], local[k] - local[i]);
                if (norm(n) < 1e-5f)
                    continue;
                n = unit(n);
                if (dot(n, local[i]) < 0)
                    n = n * (-1);
                float d = dot(n, local[i]);
                std::vector<int> polygon;
                bool boundary = true;
                for (int p = 0; p < s.nverts; ++p) {
                    float delta = dot(n, local[p]) - d;
                    if (delta > 1e-4f) {
                        boundary = false;
                        break;
                    }
                    if (fabsf(delta) < 1e-4f)
                        polygon.push_back(p);
                }
                if (!boundary || polygon[0] != i || polygon[1] != j || polygon[2] != k)
                    continue;
                Vec center = n * d, u = unit(local[i] - center), v = cross(n, u);
                std::sort(polygon.begin(), polygon.end(), [&](int a, int b) {
                    Vec pa = local[a] - center, pb = local[b] - center;
                    return atan2f(dot(pa, v), dot(pa, u)) < atan2f(dot(pb, v), dot(pb, u));
                });
                Face &f = s.faces[s.nfaces++];
                f.normal = n;
                f.offset = d * s.radius;
                f.n = static_cast<int>(polygon.size());
                for (int p = 0; p < f.n; ++p) {
                    int a = polygon[p], b = polygon[(p + 1) % f.n];
                    f.ids[p] = a;
                    if (a > b)
                        std::swap(a, b);
                    if (edge[a][b])
                        continue;
                    edge[a][b] = true;
                    for (int m = 0; m < s.per_edge; ++m) {
                        float t = float(m + 1) / (s.per_edge + 1.0f);
                        emitters.push_back({s.vertex[a] * (1 - t) + s.vertex[b] * t,
                                            s.color * 0.55f + Vec{0.45f, 0.45f, 0.45f},
                                            s.radius * s.radius * 0.16f});
                    }
                }
            }
    require(s.nfaces == (kind == 0 ? 6 : kind == 1 ? 12 : 20), "invalid solid mesh");
}

std::string expand_home(std::string path) {
    const char *home = std::getenv("HOME");
    if (home && path.compare(0, 2, "~/") == 0)
        path = std::string(home) + path.substr(1);
    return path;
}
size_t product(size_t a, size_t b) {
    require(!a || b <= std::numeric_limits<size_t>::max() / a, "size overflow");
    return a * b;
}
void read_config(Config &c, Scene &scene, std::vector<Emitter> &edges, std::vector<uchar4> &image) {
    std::cin >> c.frames >> c.path >> c.width >> c.height >> c.fov;
    require(c.frames > 0 && c.width > 0 && c.height > 0 && c.fov > 0 && c.fov < 180,
            "invalid camera options");
    c.path = expand_home(c.path);
    require(c.path.find("%d") != std::string::npos, "missing %d in output path");
    for (Orbit *p : {&c.eye, &c.target})
        std::cin >> p->r >> p->z >> p->phi >> p->ar >> p->az >> p->wr >> p->wz >> p->wphi >>
            p->pr >> p->pz;
    for (int i = 0; i < 3; ++i) {
        Solid &s = scene.solids[i];
        std::cin >> s.center >> s.color >> s.radius >> s.mirror >> s.through >> s.per_edge;
        require(std::cin && s.radius > 0 && s.per_edge >= 0 && s.mirror >= 0 && s.through >= 0 &&
                    s.mirror + s.through <= 1.00001f,
                "invalid solid");
        build_solid(s, i, edges);
    }
    require(edges.size() <= size_t(INT_MAX), "too many lights");
    scene.edge_lights = edges.data();
    for (Vec &p : scene.floor.corner)
        std::cin >> p;
    std::cin >> c.texture_path >> scene.floor.tint >> scene.floor.mirror >> scene.nlamps;
    require(std::cin && scene.nlamps >= 0 && scene.nlamps <= 4 && scene.floor.mirror >= 0 &&
                scene.floor.mirror <= 1,
            "invalid floor or lamps");
    for (int i = 0; i < scene.nlamps; ++i)
        std::cin >> scene.lamps[i].position >> scene.lamps[i].color;
    std::cin >> c.depth >> c.ssaa;
    require(std::cin && c.depth >= 0 && c.ssaa >= 1, "invalid depth or SSAA");
    std::ifstream input(expand_home(c.texture_path), std::ios::binary);
    int32_t w = 0, h = 0;
    input.read(reinterpret_cast<char *>(&w), 4);
    input.read(reinterpret_cast<char *>(&h), 4);
    require(input && w > 0 && h > 0, "cannot read RGBA texture header");
    image.resize(product(w, h));
    input.read(reinterpret_cast<char *>(image.data()), product(image.size(), sizeof(uchar4)));
    require(bool(input), "incomplete floor texture");
    scene.texture = image.data();
    scene.floor.width = w;
    scene.floor.height = h;
}

struct Ray {
    Vec origin, dir;
};
struct Hit {
    float t, u, v;
    int object, face;
    Vec normal;
};
// Clip a ray to the half-spaces of a convex solid, choosing the exit when inside.
HD bool interval(const Solid &s, Ray ray, float &enter, float &leave, int &first, int &last) {
    Vec o = ray.origin - s.center;
    float b = dot(o, ray.dir), c = dot(o, o) - s.radius * s.radius;
    if ((b > 0 && c > 0) || b * b < c)
        return false;
    enter = -1e30f;
    leave = 1e30f;
    first = -1;
    last = -1;
    for (int i = 0; i < s.nfaces; ++i) {
        const Face &f = s.faces[i];
        float den = dot(ray.dir, f.normal), num = f.offset - dot(o, f.normal);
        if (fabsf(den) < 1e-8f) {
            if (num < 0)
                return false;
            continue;
        }
        float t = num / den;
        if (den < 0 && t > enter) {
            enter = t;
            first = i;
        } else if (den > 0 && t < leave) {
            leave = t;
            last = i;
        }
        if (enter > leave)
            return false;
    }
    return leave > eps;
}
HD bool triangle(Ray r, Vec a, Vec b, Vec c, float &t, float &u, float &v) {
    Vec e = b - a, f = c - a, p = cross(r.dir, f);
    float det = dot(e, p);
    if (fabsf(det) < 1e-8f)
        return false;
    Vec d = r.origin - a;
    float inv = 1 / det;
    u = dot(d, p) * inv;
    if (u < 0 || u > 1)
        return false;
    Vec q = cross(d, e);
    v = dot(r.dir, q) * inv;
    if (v < 0 || u + v > 1)
        return false;
    t = dot(f, q) * inv;
    return t > eps;
}
HD Hit intersect(const Scene &scene, Ray ray) {
    Hit hit = {};
    hit.t = 1e30f;
    hit.object = -1;
    for (int i = 0; i < 3; ++i) {
        const Solid &s = scene.solids[i];
        float a, b;
        int first, last;
        if (!interval(s, ray, a, b, first, last))
            continue;
        int face = a > eps ? first : last;
        float t = a > eps ? a : b;
        if (face >= 0 && t < hit.t) {
            hit.t = t;
            hit.object = i;
            hit.face = face;
            hit.normal = s.faces[face].normal;
        }
    }
    const Vec *p = scene.floor.corner;
    for (int k = 1; k <= 2; ++k) {
        float t, u, v;
        if (triangle(ray, p[0], p[k], p[k + 1], t, u, v) && t < hit.t) {
            hit.t = t;
            hit.object = 3;
            hit.normal = unit(cross(p[k] - p[0], p[k + 1] - p[0]));
            hit.u = k == 1 ? v : u + v;
            hit.v = k == 1 ? u + v : u;
        }
    }
    return hit;
}
HD Vec sky(Vec direction) {
    float altitude = sat((direction.z + 0.14f) * 1.5f);
    Vec horizon = {0.023f, 0.050f, 0.091f}, zenith = {0.002f, 0.007f, 0.023f};
    return horizon * (1 - altitude) + zenith * altitude;
}
HD Vec visibility(const Scene &scene, Ray r, float distance) {
    Vec trans = {1, 1, 1};
    for (int i = 0; i < 3; ++i) {
        const Solid &s = scene.solids[i];
        float a, b;
        int first, last;
        if (interval(s, r, a, b, first, last) && a < distance && b > eps)
            trans = trans * ((s.color * 0.4f + Vec{0.6f, 0.6f, 0.6f}) * s.through);
    }
    float t, u, v;
    const Vec *p = scene.floor.corner;
    for (int k = 1; k <= 2; ++k)
        if (triangle(r, p[0], p[k], p[k + 1], t, u, v) && t < distance)
            return {};
    return trans;
}
// LEDs lie on physical edges; adjacent faces share identical patches. A finite
// emission radius bounds their local lighting, including light cast on the floor.
HD Vec lighting(const Scene &scene, const Hit &hit, Vec p, Vec n, Vec view, Vec base,
                unsigned long long &rays) {
    Vec diffuse = {0.19f, 0.20f, 0.24f}, spec = {};
    for (int i = 0; i < scene.nlamps; ++i) {
        const Emitter &l = scene.lamps[i];
        Vec delta = l.position - p;
        float dist = norm(delta);
        if (dist <= eps)
            continue;
        Vec dir = delta * (1 / dist);
        float cos_a = dot(n, dir);
        if (cos_a <= 0)
            continue;
        ++rays;
        Vec incident = l.color * visibility(scene, {p + n * (3 * eps), dir}, dist - eps);
        float atten = 1 / (1 + dist * dist * 0.018f);
        diffuse = diffuse + incident * (1.9f * atten * cos_a);
        Vec h = dir + view;
        float h2 = dot(h, h);
        if (h2 > eps * eps)
            spec = spec + incident * (atten * 0.58f * powf(sat(dot(n, h) / sqrtf(h2)), 52.0f));
    }
    int start = 0;
    for (int i = 0; i < 3; ++i) {
        const Solid &s = scene.solids[i];
        int count = s.per_edge * (i == 0 ? 12 : 30);
        Vec offset = p - s.center;
        float reach = 1.4f * s.radius;
        if (dot(offset, offset) < reach * reach)
            for (int j = start; j < start + count; ++j) {
                const Emitter &l = scene.edge_lights[j];
                Vec d = l.position - p;
                float d2 = dot(d, d);
                if (d2 >= l.range2 || d2 < eps * eps)
                    continue;
                float w = 1 - d2 / l.range2;
                diffuse = diffuse + l.color * (0.6f * w * w * fmaxf(0, dot(n, d) / sqrtf(d2)));
            }
        start += count;
    }
    return base * diffuse + spec;
}
struct Material {
    Vec base, emission;
    float reflect, transmit;
};
HD Material material(const Scene &scene, const Hit &h, Vec p) {
    if (h.object == 3) {
        const Floor &f = scene.floor;
        int x = int(sat(h.u) * (f.width - 1) + 0.5f), y = int(sat(h.v) * (f.height - 1) + 0.5f);
        uchar4 c = scene.texture[size_t(y) * f.width + x];
        Vec tex = {c.x / 255.0f, c.y / 255.0f, c.z / 255.0f};
        return {tex * f.tint, {}, f.mirror, 0};
    }
    const Solid &s = scene.solids[h.object];
    const Face &f = s.faces[h.face];
    Material m = {s.color, {}, s.mirror, s.through};
    for (int j = 0; j < f.n; ++j) {
        Vec a = s.vertex[f.ids[j]], delta = s.vertex[f.ids[(j + 1) % f.n]] - a;
        float t = sat(dot(p - a, delta) / dot(delta, delta));
        Vec off = p - (a + delta * t);
        float width = s.radius * 0.024f;
        if (dot(off, off) > width * width)
            continue;
        m.base = s.color * 0.10f;
        m.reflect = 0.36f;
        m.transmit = 0;
        if (s.per_edge) {
            float nearest = fminf(s.per_edge, fmaxf(1, roundf(t * (s.per_edge + 1.0f))));
            Vec lamp_delta = p - (a + delta * (nearest / (s.per_edge + 1.0f)));
            if (dot(lamp_delta, lamp_delta) < width * width)
                return {s.color, s.color * 1.6f + Vec{1.1f, 1.1f, 1.1f}, 0, 0};
        }
    }
    return m;
}
struct Pending {
    Ray ray;
    Vec energy;
    int depth;
};
HD Vec trace(const Scene &scene, Ray primary, int limit, Pending *stack, size_t stride,
             unsigned long long &count) {
    Vec result = {};
    int top = 0;
    Pending job = {primary, {1, 1, 1}, 0};
    for (;;) {
        ++count;
        Ray r = job.ray;
        Hit hit = intersect(scene, r);
        if (hit.object < 0)
            result = result + job.energy * sky(r.dir);
        else {
            Vec p = r.origin + r.dir * hit.t;
            bool entering = dot(r.dir, hit.normal) < 0;
            Vec n = entering ? hit.normal : hit.normal * (-1);
            Material m = material(scene, hit, p);
            Vec local = lighting(scene, hit, p, n, r.dir * (-1), m.base, count);
            result =
                result + job.energy * (m.emission + local * fmaxf(0, 1 - m.reflect - m.transmit));
            if (job.depth < limit) {
                Pending reflected = {}, transmitted = {};
                float eta = entering ? 1 / 1.17f : 1.17f, cos_i = sat(-dot(n, r.dir));
                float discriminant = 1 - eta * eta * (1 - cos_i * cos_i);
                if (discriminant < 0) {
                    m.reflect += m.transmit;
                    m.transmit = 0;
                }
                if (m.transmit > 0) {
                    Vec dir = unit(r.dir * eta + n * (eta * cos_i - sqrtf(discriminant)));
                    Vec tint = m.base * 0.18f + Vec{0.82f, 0.82f, 0.82f};
                    transmitted = {
                        {p - n * (3 * eps), dir}, job.energy * tint * m.transmit, job.depth + 1};
                }
                if (m.reflect > 0) {
                    reflected = {{p + n * (3 * eps), unit(r.dir + n * (2 * cos_i))},
                                 job.energy * m.reflect,
                                 job.depth + 1};
                    if (m.transmit > 0)
                        stack[size_t(top++) * stride] = transmitted;
                    job = reflected;
                    continue;
                }
                if (m.transmit > 0) {
                    job = transmitted;
                    continue;
                }
            }
        }
        if (!top)
            break;
        job = stack[size_t(--top) * stride];
    }
    return result;
}
struct Camera {
    Vec eye, forward, right, up;
    float scale;
    int w, h, ssaa, depth;
};
Camera camera(const Config &c, int frame) {
    float time = 2 * pi * float(frame) / c.frames;
    Camera cam = {};
    cam.eye = c.eye.at(time);
    Vec d = c.target.at(time) - cam.eye;
    require(norm(d) > eps, "camera coincides with target");
    cam.forward = unit(d);
    Vec up = fabsf(cam.forward.z) > 0.999f ? Vec{0, 1, 0} : Vec{0, 0, 1};
    cam.right = unit(cross(cam.forward, up));
    cam.up = cross(cam.right, cam.forward);
    cam.scale = 2 * tanf(c.fov * pi / 360.0f) / c.width;
    cam.w = c.width;
    cam.h = c.height;
    cam.ssaa = c.ssaa;
    cam.depth = c.depth;
    return cam;
}
HD unsigned char display(float x) {
    return (unsigned char)(255 * sqrtf(sat(x / (x + 0.7f))) + 0.5f);
}
HD uchar4 pixel(const Scene &scene, const Camera &cam, int x, int y, Pending *stack, size_t stride,
                unsigned long long &rays) {
    Vec sum = {};
    for (int j = 0; j < cam.ssaa; ++j)
        for (int i = 0; i < cam.ssaa; ++i) {
            float px = (x + (i + 0.5f) / cam.ssaa - 0.5f * cam.w) * cam.scale;
            float py = (0.5f * cam.h - y - (j + 0.5f) / cam.ssaa) * cam.scale;
            Vec dir = unit(cam.forward + cam.right * px + cam.up * py);
            sum = sum + trace(scene, {cam.eye, dir}, cam.depth, stack, stride, rays);
        }
    Vec c = sum * (1.0f / (float(cam.ssaa) * cam.ssaa));
    return make_uchar4(display(c.x), display(c.y), display(c.z), 255);
}
__global__ void render_kernel(const Scene *scene, Camera cam, uchar4 *image, Pending *stack,
                              unsigned long long *counts) {
    size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x,
           stride = size_t(gridDim.x) * blockDim.x;
    unsigned long long rays = 0;
    for (size_t p = tid; p < size_t(cam.w) * cam.h; p += stride)
        image[p] = pixel(*scene, cam, int(p % cam.w), int(p / cam.w), stack + tid, stride, rays);
    counts[tid] = rays;
}
template <class T> struct DeviceBuffer {
    T *data = nullptr;
    void allocate(size_t n) {
        if (n)
            cuda_check(cudaMalloc(reinterpret_cast<void **>(&data), product(n, sizeof(T))));
    }
    void upload(const T *src, size_t n) {
        allocate(n);
        if (n)
            cuda_check(cudaMemcpy(data, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void read(T *dst, size_t n) {
        cuda_check(cudaMemcpy(dst, data, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    ~DeviceBuffer() {
        if (data)
            cudaFree(data);
    }
};
void write_frame(const Config &c, int number, const std::vector<uchar4> &image) {
    std::string path = c.path;
    path.replace(path.find("%d"), 2, std::to_string(number));
    std::ofstream out(path, std::ios::binary);
    int32_t w = c.width, h = c.height;
    out.write(reinterpret_cast<const char *>(&w), 4);
    out.write(reinterpret_cast<const char *>(&h), 4);
    out.write(reinterpret_cast<const char *>(image.data()), image.size() * sizeof(uchar4));
    out.close();
    require(bool(out), "cannot write frame");
}
#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 128
#endif
#ifndef BLOCK_COUNT
#define BLOCK_COUNT 128
#endif
void run(bool gpu) {
    Config c = {};
    Scene scene = {};
    std::vector<Emitter> emitters;
    std::vector<uchar4> texture;
    read_config(c, scene, emitters, texture);
    size_t n = product(c.width, c.height);
    std::vector<uchar4> image(n);
    size_t lanes = BLOCK_COUNT * THREADS_PER_BLOCK;
    DeviceBuffer<Emitter> de;
    DeviceBuffer<uchar4> dt, di;
    DeviceBuffer<Scene> ds;
    DeviceBuffer<Pending> dp;
    DeviceBuffer<unsigned long long> dc;
    std::vector<Pending> stack;
    std::vector<unsigned long long> counts;
    if (gpu) {
        de.upload(emitters.data(), emitters.size());
        dt.upload(texture.data(), texture.size());
        Scene device_scene = scene;
        device_scene.edge_lights = de.data;
        device_scene.texture = dt.data;
        ds.upload(&device_scene, 1);
        di.allocate(n);
        dp.allocate(product(lanes, std::max(1, c.depth)));
        dc.allocate(lanes);
        counts.resize(lanes);
    } else
        stack.resize(std::max(1, c.depth));
    for (int f = 0; f < c.frames; ++f) {
        Camera cam = camera(c, f);
        unsigned long long rays = 0;
        auto start = std::chrono::steady_clock::now();
        if (gpu) {
            render_kernel<<<BLOCK_COUNT, THREADS_PER_BLOCK>>>(ds.data, cam, di.data, dp.data,
                                                              dc.data);
            cuda_check(cudaGetLastError());
            di.read(image.data(), n);
            dc.read(counts.data(), lanes);
            for (auto tally : counts)
                rays += tally;
        } else
            for (size_t p = 0; p < n; ++p)
                image[p] =
                    pixel(scene, cam, int(p % c.width), int(p / c.width), stack.data(), 1, rays);
        auto end = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        write_frame(c, f, image);
        std::cout << f << '\t' << std::fixed << std::setprecision(3) << ms << '\t' << rays << '\n';
    }
}
int main(int argc, char **argv) {
    try {
        std::string mode = argc == 1 ? "--gpu" : argv[1];
        require(argc <= 2, "expected --cpu, --gpu or --default");
        if (mode == "--default")
            std::cout << defaults;
        else {
            require(mode == "--cpu" || mode == "--gpu", "unknown option");
            run(mode == "--gpu");
        }
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << '\n';
    }
    return 0;
}
