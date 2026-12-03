#define GL_GLEXT_PROTOTYPES
#include <GL/freeglut.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr float halfSide = 15.f, dt = .01f, eps = .001f, pi = 3.14159265f;
constexpr int texSize = 192, slices = 12, rings = 8, stripSize = 2 * (slices + 1);
constexpr int sphereVertices = rings * stripSize;
struct Particle {
    float3 pos, vel;
};
struct Shot {
    float3 pos, vel;
    bool active;
};
struct Vertex {
    float3 pos, normal;
    float2 uv;
};
struct Launch {
    int blocks, threads;
};
const Launch normalLaunch{64, 128};

__host__ __device__ float3 add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ float3 mul(float3 a, float t) {
    return make_float3(a.x * t, a.y * t, a.z * t);
}
__host__ __device__ float3 sub(float3 a, float3 b) {
    return add(a, mul(b, -1));
}
__host__ __device__ float norm2(float3 a) {
    return a.x * a.x + a.y * a.y + a.z * a.z;
}
__host__ __device__ float3 repel(float3 pos, float3 source, float charge) {
    float3 d = sub(pos, source);
    float r2 = norm2(d);
    return mul(d, charge / (r2 * sqrtf(r2) + eps));
}
__host__ __device__ float wall(float d) {
    return d / (fabsf(d) * d * d + eps);
}

// The finite time step can overshoot a wall. Keep the sphere inside the box.
__host__ __device__ void contain(float &position, float &velocity, float low, float high) {
    if (position < low) {
        position = low;
        velocity = .4f * fabsf(velocity);
    }
    if (position > high) {
        position = high;
        velocity = -.4f * fabsf(velocity);
    }
}
__host__ __device__ Particle integrate(const Particle *old, int n, int i, float3 camera,
                                       Shot shot) {
    Particle p = old[i];
    float3 f = make_float3(wall(p.pos.x + halfSide) + wall(p.pos.x - halfSide),
                           wall(p.pos.y + halfSide) + wall(p.pos.y - halfSide),
                           wall(p.pos.z) + wall(p.pos.z - 2 * halfSide));
    for (int j = 0; j < n; ++j)
        f = add(f, repel(p.pos, old[j].pos, 1));
    f = add(f, repel(p.pos, camera, 30));
    if (shot.active)
        f = add(f, repel(p.pos, shot.pos, 50));
    p.vel = add(mul(p.vel, .99f), mul(f, 50 * dt));
    p.vel.z -= 20 * dt;
    p.pos = add(p.pos, mul(p.vel, dt));
    contain(p.pos.x, p.vel.x, -14.65f, 14.65f);
    contain(p.pos.y, p.vel.y, -14.65f, 14.65f);
    contain(p.pos.z, p.vel.z, .35f, 29.65f);
    return p;
}
__host__ __device__ uchar4 fieldPixel(const Particle *particles, int n, int side, int index,
                                      Shot shot) {
    float3 point = make_float3(halfSide * (2.f * (index % side) / (side - 1) - 1),
                               halfSide * (2.f * (index / side) / (side - 1) - 1), .75f);
    float energy = 0;
    for (int i = 0; i < n; ++i)
        energy += 1.f / (norm2(sub(point, particles[i].pos)) + eps);
    if (shot.active)
        energy += 50.f / (norm2(sub(point, shot.pos)) + eps);
    float t = fminf(1, energy * .24f);
    return make_uchar4(15 + 225 * t * t, 30 + 180 * t, 68 + 140 * (1 - t) * t, 255);
}
__global__ void motion(const Particle *old, Particle *next, int n, float3 camera, Shot shot) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        next[i] = integrate(old, n, i, camera, shot);
}
__global__ void heatmap(const Particle *p, int n, int side, uchar4 *out, Shot shot) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < side * side;
         i += gridDim.x * blockDim.x)
        out[i] = fieldPixel(p, n, side, i, shot);
}
__global__ void mesh(const Particle *p, int n, Vertex *out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * sphereVertices;
         i += gridDim.x * blockDim.x) {
        int local = i % sphereVertices, strip = local / stripSize, k = local % stripSize;
        float u = float(k / 2) / slices, v = float(strip + k % 2) / rings;
        float a = 2 * pi * u, b = pi * (v - .5f);
        float3 normal = make_float3(cosf(a) * cosf(b), sinf(a) * cosf(b), sinf(b));
        out[i] = {add(p[i / sphereVertices].pos, mul(normal, .35f)), normal, make_float2(u, v)};
    }
}
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
template <class T> void allocate(T *&p, size_t n) {
    check(cudaMalloc(&p, n * sizeof(T)));
}
std::vector<Particle> initial(int n) {
    std::mt19937 rng(408);
    std::uniform_real_distribution<float> uniform(-13.f, 13.f);
    std::vector<Particle> p(n);
    for (auto &b : p) {
        b.pos.x = uniform(rng);
        b.pos.y = uniform(rng);
        b.pos.z = halfSide + uniform(rng);
        b.vel = make_float3(0, 0, 0);
    }
    return p;
}

struct Simulation {
    int n;
    Particle *p = nullptr, *next = nullptr;
    explicit Simulation(const std::vector<Particle> &initial) : n(initial.size()) {
        allocate(p, n);
        allocate(next, n);
        check(cudaMemcpy(p, initial.data(), n * sizeof(Particle), cudaMemcpyHostToDevice));
    }
    ~Simulation() {
        cudaFree(p);
        cudaFree(next);
    }
    void step(float3 camera, Shot shot, Launch l = normalLaunch) {
        motion<<<l.blocks, l.threads>>>(p, next, n, camera, shot);
        check(cudaGetLastError());
        std::swap(p, next);
    }
};

float3 eye = make_float3(30, -48, 32);
float yaw = 2.13f, pitch = -.31f;
Shot shot{};
Simulation *sim = nullptr;
GLuint vbo = 0, floorTexture = 0, sphereTexture = 0;
cudaGraphicsResource *glBuffer = nullptr, *glImage = nullptr;
Vertex *stagedVertices = nullptr;
uchar4 *devicePixels = nullptr;
std::vector<Vertex> hostVertices;
std::vector<uchar4> hostPixels;
std::vector<GLint> starts;
std::vector<GLsizei> counts;
bool keys[256]{}, specialKeys[256]{}, captured = false;
int width = 900, height = 650;
float3 direction() {
    return make_float3(cosf(yaw) * cosf(pitch), sinf(yaw) * cosf(pitch), sinf(pitch));
}
void fire() {
    auto d = direction();
    shot = {add(eye, mul(d, 1.2f)), mul(d, 10), true};
}
void tick() {
    float3 forward = direction(), right = make_float3(sinf(yaw), -cosf(yaw), 0);
    eye = add(eye, mul(forward, .14f * (int(keys['w'] || specialKeys[GLUT_KEY_UP]) -
                                        (keys['s'] || specialKeys[GLUT_KEY_DOWN]))));
    eye = add(eye, mul(right, .14f * (int(keys['d'] || specialKeys[GLUT_KEY_RIGHT]) -
                                      (keys['a'] || specialKeys[GLUT_KEY_LEFT]))));
    eye.z += .14f * (int(keys['e'] || specialKeys[GLUT_KEY_PAGE_UP]) -
                     (keys['q'] || specialKeys[GLUT_KEY_PAGE_DOWN]));
    sim->step(eye, shot);
    if (shot.active)
        shot.pos = add(shot.pos, mul(shot.vel, dt));
}
void texture(GLuint &id, int side, const void *pixels) {
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, side, side, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
}
void graphics(bool forceStaging) {
    std::vector<uchar4> skin(32 * 32);
    for (int y = 0; y < 32; ++y)
        for (int x = 0; x < 32; ++x) {
            bool band = (x / 4 + y / 8) % 2;
            skin[y * 32 + x] =
                band ? make_uchar4(255, 215, 156, 255) : make_uchar4(143, 77, 48, 255);
        }
    texture(sphereTexture, 32, skin.data());
    texture(floorTexture, texSize, nullptr);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, size_t(sim->n) * sphereVertices * sizeof(Vertex), nullptr,
                 GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    allocate(devicePixels, texSize * texSize);
    if (!forceStaging) {
        cudaError_t status =
            cudaGraphicsGLRegisterBuffer(&glBuffer, vbo, cudaGraphicsRegisterFlagsWriteDiscard);
        if (status == cudaSuccess) {
            status = cudaGraphicsGLRegisterImage(&glImage, floorTexture, GL_TEXTURE_2D,
                                                 cudaGraphicsRegisterFlagsWriteDiscard);
            if (status != cudaSuccess) {
                check(cudaGraphicsUnregisterResource(glBuffer));
                glBuffer = nullptr;
            }
        }
        if (status != cudaSuccess) {
            fprintf(stderr, "CUDA/OpenGL: %s. Using host staging.\n", cudaGetErrorString(status));
            cudaGetLastError();
        }
    }
    if (!glBuffer) {
        hostVertices.resize(sim->n * sphereVertices);
        hostPixels.resize(texSize * texSize);
        allocate(stagedVertices, hostVertices.size());
    }
    for (int i = 0; i < sim->n * rings; ++i) {
        starts.push_back(i * stripSize);
        counts.push_back(stripSize);
    }
    glEnable(GL_DEPTH_TEST);
    glClearColor(.055f, .075f, .115f, 1);
}
void updateGraphics() {
    Vertex *vertices = stagedVertices;
    cudaGraphicsResource *resources[] = {glBuffer, glImage};
    if (glBuffer) {
        check(cudaGraphicsMapResources(2, resources));
        size_t bytes = 0;
        check(cudaGraphicsResourceGetMappedPointer((void **)&vertices, &bytes, glBuffer));
    }
    mesh<<<normalLaunch.blocks, normalLaunch.threads>>>(sim->p, sim->n, vertices);
    check(cudaGetLastError());
    heatmap<<<normalLaunch.blocks, normalLaunch.threads>>>(sim->p, sim->n, texSize, devicePixels,
                                                           shot);
    check(cudaGetLastError());
    if (glBuffer) {
        cudaArray *array = nullptr;
        check(cudaGraphicsSubResourceGetMappedArray(&array, glImage, 0, 0));
        check(cudaMemcpy2DToArray(array, 0, 0, devicePixels, texSize * sizeof(uchar4),
                                  texSize * sizeof(uchar4), texSize, cudaMemcpyDeviceToDevice));
        check(cudaGraphicsUnmapResources(2, resources));
    } else {
        check(cudaMemcpy(hostVertices.data(), vertices, hostVertices.size() * sizeof(Vertex),
                         cudaMemcpyDeviceToHost));
        check(cudaMemcpy(hostPixels.data(), devicePixels, hostPixels.size() * sizeof(uchar4),
                         cudaMemcpyDeviceToHost));
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferSubData(GL_ARRAY_BUFFER, 0, hostVertices.size() * sizeof(Vertex),
                        hostVertices.data());
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindTexture(GL_TEXTURE_2D, floorTexture);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, texSize, texSize, GL_RGBA, GL_UNSIGNED_BYTE,
                        hostPixels.data());
    }
}
void draw() {
    updateGraphics();
    glViewport(0, 0, width, height);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(54., double(width) / height, .1, 220);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    auto look = add(eye, direction());
    gluLookAt(eye.x, eye.y, eye.z, look.x, look.y, look.z, 0, 0, 1);
    glColor3f(1, 1, 1);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, floorTexture);
    glBegin(GL_QUADS);
    glTexCoord2f(0, 0);
    glVertex3f(-15, -15, 0);
    glTexCoord2f(1, 0);
    glVertex3f(15, -15, 0);
    glTexCoord2f(1, 1);
    glVertex3f(15, 15, 0);
    glTexCoord2f(0, 1);
    glVertex3f(-15, 15, 0);
    glEnd();
    glDisable(GL_TEXTURE_2D);
    glColor3f(.42, .57, .72);
    glPushMatrix();
    glTranslatef(0, 0, 15);
    glLineWidth(1.5f);
    glutWireCube(30);
    glPopMatrix();
    GLfloat ambient[] = {.48f, .48f, .5f, 1};
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient);
    GLfloat light[] = {-14, -12, 30, 1};
    glLightfv(GL_LIGHT0, GL_POSITION, light);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, sphereTexture);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_NORMAL_ARRAY);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glVertexPointer(3, GL_FLOAT, sizeof(Vertex), (void *)offsetof(Vertex, pos));
    glNormalPointer(GL_FLOAT, sizeof(Vertex), (void *)offsetof(Vertex, normal));
    glTexCoordPointer(2, GL_FLOAT, sizeof(Vertex), (void *)offsetof(Vertex, uv));
    glMultiDrawArrays(GL_TRIANGLE_STRIP, starts.data(), counts.data(), starts.size());
    glDisableClientState(GL_TEXTURE_COORD_ARRAY);
    glDisableClientState(GL_NORMAL_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glDisable(GL_LIGHTING);
    glDisable(GL_TEXTURE_2D);
    if (shot.active) {
        glColor3f(1, .42, .15);
        glPushMatrix();
        glTranslatef(shot.pos.x, shot.pos.y, shot.pos.z);
        glutSolidSphere(.55, 16, 12);
        glPopMatrix();
    }
}
void save(const std::string &path) {
    std::vector<unsigned char> data(3 * width * height);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, data.data());
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << width << " " << height << "\n255\n";
    for (int y = height - 1; y >= 0; --y)
        out.write((const char *)&data[3 * y * width], 3 * width);
    if (!out)
        throw std::runtime_error("cannot save screenshot");
}
void display() {
    try {
        draw();
        glutSwapBuffers();
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        glutLeaveMainLoop();
    }
}
void timer(int) {
    try {
        tick();
        glutPostRedisplay();
        glutTimerFunc(10, timer, 0);
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        glutLeaveMainLoop();
    }
}
void keyDown(unsigned char k, int, int) {
    if (k == 27)
        glutLeaveMainLoop();
    keys[k] = true;
}
void keyUp(unsigned char k, int, int) {
    keys[k] = false;
}
void specialDown(int key, int, int) {
    if (key >= 0 && key < 256)
        specialKeys[key] = true;
}
void specialUp(int key, int, int) {
    if (key >= 0 && key < 256)
        specialKeys[key] = false;
}
void mouse(int button, int state, int, int) {
    if (button == GLUT_LEFT_BUTTON && state == GLUT_DOWN)
        fire();
    if (button == GLUT_RIGHT_BUTTON && state == GLUT_DOWN) {
        captured = !captured;
        glutSetCursor(captured ? GLUT_CURSOR_NONE : GLUT_CURSOR_INHERIT);
        if (captured)
            glutWarpPointer(width / 2, height / 2);
    }
}
void turn(int x, int y) {
    if (!captured || (x == width / 2 && y == height / 2))
        return;
    yaw -= (x - width / 2) * .003f;
    pitch = std::max(-1.5f, std::min(1.5f, pitch - (y - height / 2) * .003f));
    glutWarpPointer(width / 2, height / 2);
}
void reshape(int w, int h) {
    width = std::max(1, w);
    height = std::max(1, h);
}

void window(int argc, char **argv, const std::string &snap, bool staging) {
    if (!getenv("DISPLAY"))
        throw std::runtime_error("DISPLAY is unset");
    int glargc = 1;
    glutInit(&glargc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH);
    glutInitWindowSize(width, height);
    glutCreateWindow("CUDA | N-body");
    glutSetOption(GLUT_ACTION_ON_WINDOW_CLOSE, GLUT_ACTION_GLUTMAINLOOP_RETURNS);
    Simulation particles(initial(150));
    sim = &particles;
    graphics(staging);
    if (!snap.empty()) {
        draw();
        save(snap + "-start.ppm");
        for (int i = 0; i < 640; ++i)
            tick();
        draw();
        save(snap + "-settled.ppm");
        eye = make_float3(5, -16, 5.5f);
        yaw = 1.75f;
        pitch = -.17f;
        fire();
        for (int i = 0; i < 100; ++i)
            tick();
        draw();
        save(snap + "-shot.ppm");
    } else {
        glutDisplayFunc(display);
        glutKeyboardFunc(keyDown);
        glutKeyboardUpFunc(keyUp);
        glutSpecialFunc(specialDown);
        glutSpecialUpFunc(specialUp);
        glutPassiveMotionFunc(turn);
        glutMotionFunc(turn);
        glutMouseFunc(mouse);
        glutReshapeFunc(reshape);
        glutTimerFunc(10, timer, 0);
        glutMainLoop();
    }
    if (glBuffer) {
        cudaGraphicsUnregisterResource(glBuffer);
        cudaGraphicsUnregisterResource(glImage);
    }
    cudaFree(stagedVertices);
    cudaFree(devicePixels);
}

void measure(int n, int side, Launch l) {
    const auto host = initial(n);
    std::vector<Particle> ref(n), out(n);
    std::vector<uchar4> colors(side * side), gpuColors(side * side);
    Simulation s(host);
    uchar4 *pixels = nullptr;
    allocate(pixels, colors.size());
    Shot test = {make_float3(1, -2, 3), make_float3(0, 1, 0), true};
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i)
        ref[i] = integrate(host.data(), n, i, eye, test);
    for (size_t i = 0; i < colors.size(); ++i)
        colors[i] = fieldPixel(ref.data(), n, side, i, test);
    double cpu =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    std::vector<float> times;
    for (int run = 0; run < 6; ++run) {
        check(cudaEventRecord(a));
        motion<<<l.blocks, l.threads>>>(s.p, s.next, n, eye, test);
        check(cudaGetLastError());
        heatmap<<<l.blocks, l.threads>>>(s.next, n, side, pixels, test);
        check(cudaGetLastError());
        check(cudaEventRecord(b));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms, a, b));
        if (run)
            times.push_back(ms);
    }
    check(cudaMemcpy(out.data(), s.next, n * sizeof(Particle), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(gpuColors.data(), pixels, colors.size() * sizeof(uchar4),
                     cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        if (!(norm2(sub(ref[i].pos, out[i].pos)) < 1e-8f &&
              norm2(sub(ref[i].vel, out[i].vel)) < 1e-7f))
            throw std::runtime_error("CPU/GPU particle mismatch");
    }
    for (size_t i = 0; i < colors.size(); ++i) {
        uchar4 c = colors[i], g = gpuColors[i];
        if (std::max({abs(int(c.x) - g.x), abs(int(c.y) - g.y), abs(int(c.z) - g.z)}) > 1)
            throw std::runtime_error("CPU/GPU floor mismatch");
    }
    std::sort(times.begin(), times.end());
    printf("%d,%d,%d,%d,%.5f,%.5f\n", n, side, l.blocks, l.threads, cpu, times[2]);
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaFree(pixels));
}
int main(int argc, char **argv) {
    try {
        std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "--bench") {
            puts("particles,texture_side,blocks,threads,cpu_ms,gpu_ms");
            for (int n : {32, 150, 512})
                for (Launch l :
                     std::initializer_list<Launch>{{1, 32}, {64, 128}, {256, 256}, {1024, 1024}})
                    measure(n, n == 32 ? 32 : n == 150 ? 128 : 256, l);
        } else if (mode == "--check")
            measure(17, 19, normalLaunch);
        else if (mode == "--capture" && argc == 3)
            window(argc, argv, argv[2], false);
        else if (mode.empty() || mode == "--staging")
            window(argc, argv, "", mode == "--staging");
        else
            throw std::runtime_error("use --check, --bench, --capture PREFIX or --staging");
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
    }
    return 0;
}
