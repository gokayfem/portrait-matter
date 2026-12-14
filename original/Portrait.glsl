#version 460
// OUR OCEAN    /    17 June 2014
// Front portrait. Single-source GLSL compute. Four portrait passes plus the optional build sequence.
// No external textures, models or include files. The portrait is static.
//
// Compile with -V --target-env vulkan1.2 -S comp -DPASS=N for N = 0..4.
// Requires Vulkan rayQuery, accelerationStructure and bufferDeviceAddress.
// Set 0. All buffers are std430. Host supplies grid or camera at binding 0.
// 1: 32 bytes/vertex, position.xyz begins at 0. 2: 3 uints/triangle.
// 3: one identity TLAS instance. 4: 32 bytes/pixel accumulation.
// 5: one zeroed uint, invalid sample count. 6: uint/pixel, R in low byte.
// Dispatch ceil(count/128) workgroups per grid or image. To cover large
// counts, dispatch X by Y with X*Y >= ceil(count/128), Z=1. Bounds checked.
//
// PASS 0 emits vertices. PASS 1 computes normals and triangle indices.
// For both, dispatch once for each Grid with count = (w+1)*(h+1).
// v and i are running offsets in vertices and triangles starting at zero.
// Non-ribbon grids consume 2*w*h triangles. List in ascending id order:
//   0:1600x1600, 1..2:208x88, 3..4:304x176, 5..8:256x100, 20..36:216x150.
// Ribbon grids with h=2*count-1 consume 2*w*count triangles. id:w:count
//   10:26:73500, 11:10:58000, 12:9:39600, 13:9:3660,
//   14:9:1580, 15:7:2800, 16:7:610.
// Between passes make writes visible. After PASS 1 build one opaque triangle
// BLAS with R32G32B32_SFLOAT positions, stride 32, UINT32 indices. Bind the
// TLAS using instance mask 255. Synchronize AS builds and compute reads.
//
// PASS 2 accumulates one invocation per pixel, w*h, top left first. For
// progressive batches, set first=0 then advance by samples, barrier per batch.
// PASS 3 dispatches w*h once, with samples set to the total. Read binding 6
// as sRGB RGBA8 after a host read barrier. Hero Settings in declaration order:
//   3200,4096,256,0,0,1, -14.91,4.78,-2.596,11.021644,1506.574667,
//   1528.991111,23111.111111,422.222222,4773.333333,1,11,1.023
// For smaller stills multiply w,h,scale,dx,dy,fx,cx,cy by the same factor.
// Nominal millimetres. +X right, +Y down, +Z towards the frontal camera.
#ifndef PASS
#define PASS 2
#endif
#if PASS == 2
#extension GL_EXT_ray_query : require
#endif
layout(local_size_x = 128) in;
int index1D() {
    return int(gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 128u);
}
#if PASS != 4
const float pi = 3.141592653589793;
struct Grid {
    int id, w, h, v, i;
};
struct Settings {
    int w, h, samples, first, mode, light;
    float yaw, pitch, roll, scale, dx, dy, fx, cx, cy, focus, lens, exposure;
};
struct Vertex {
    vec3 p;
    vec4 n;
    vec4 data;
};
struct Pixel {
    vec4 diff, spec;
};

struct Packed {
    vec4 p;
    uvec2 n;
    uvec2 data;
};
uvec2 halves(vec4 a) {
    return uvec2(packHalf2x16(a.xy), packHalf2x16(a.zw));
}
vec4 expand4(uvec2 a) {
    return vec4(unpackHalf2x16(a.x), unpackHalf2x16(a.y));
}
#if PASS <= 1
layout(std430, binding = 0) readonly buffer Task {
    Grid grid;
};
layout(std430, binding = 1) buffer Vertices {
    Packed V[];
};
layout(std430, binding = 2) writeonly buffer Elements {
    uint I[];
};
void emitVertex(int j, Vertex a) {
    V[j] = Packed(vec4(a.p, 0), halves(a.n), halves(a.data));
}
#else
layout(std430, binding = 0) readonly buffer Camera {
    Settings camera;
};
layout(std430, binding = 4) buffer ImageSums {
    Pixel accum[];
};
#if PASS == 2
layout(std430, binding = 1) readonly buffer Vertices {
    Packed V[];
};
layout(std430, binding = 2) readonly buffer Elements {
    uint I[];
};
layout(binding = 3) uniform accelerationStructureEXT scene;
layout(std430, binding = 5) buffer Report {
    uint issues;
};
Vertex fetchVertex(uint j) {
    Packed a = V[j];
    return Vertex(a.p.xyz, expand4(a.n), expand4(a.data));
}
#else
layout(std430, binding = 6) writeonly buffer Frame {
    uint rgba[];
};
#endif
#endif
float sq(float x) {
    return x * x;
}
float g(float x) {
    return exp(-x * x);
}
float bell(float x, float y) {
    return exp(-x * x - y * y);
}
float S(float a, float b, float x) {
    return smoothstep(a, b, x);
}
float sat(float a) {
    return clamp(a, 0., 1.);
}
vec3 unit(vec3 x) {
    return x * inversesqrt(max(1e-18f, dot(x, x)));
}
vec2 turn(vec2 p, float a) {
    return vec2(cos(a) * p.x - sin(a) * p.y, sin(a) * p.x + cos(a) * p.y);
}
uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
float random(uint x) {
    return float(hash(x) >> 8) * 5.960464478e-8f;
}
float random(int x) {
    return random(uint(x));
}
uint hash(int x) {
    return hash(uint(x));
}
float rand(inout uint state) {
    return random(state += 0x9e3779b9u);
}
float noise(vec3 p) {
    ivec3 a = ivec3(floor(p));
    vec3 t = fract(p);
    t = t * t * (3 - 2 * t);
    uint k = uint(a.x) + 1777u * uint(a.y) + 199999u * uint(a.z);
    vec4 f;
    for (uint i = 0; i < 4; i++) {
        uint u = k + 1777u * (i & 1u) + 199999u * (i >> 1);
        f[i] = mix(random(u), random(u + 1), t.x);
    }
    return mix(mix(f.x, f.y, t.y), mix(f.z, f.w, t.y), t.z);
}
float N(vec3 p) {
    return noise(p) - .5f;
}
vec3 saturate(vec3 a) {
    return clamp(a, 0., 1.);
}
#if PASS == 0 || PASS == 2
vec2 cubic(vec2 a, vec2 b, vec2 c, vec2 d, float t) {
    return b + .5f * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
}
vec3 cubic(vec3 a, vec3 b, vec3 c, vec3 d, float t) {
    return b + .5f * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
}
vec4 cubic(vec4 a, vec4 b, vec4 c, vec4 d, float t) {
    return b + .5f * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
}
// Transverse sections. y increases down the face. Distances in mm.
// height, temple radius, rear limit, central anterior limit before relief
const vec4 calvarium[] =
    vec4[](vec4(-103, .02, -90.02, -90), vec4(-102, 18, -108, -68), vec4(-98.4, 35, -124, -45),
           vec4(-92, 48, -137, -27), vec4(-82, 59, -148, -15.4), vec4(-72, 66.4, -156, -7.5),
           vec4(-62, 71.7, -161, -.71), vec4(-52, 75, -164, 4.8), vec4(-42, 77.16, -165.9, 9.32),
           vec4(-32, 77.9, -167.1, 12.57), vec4(-22, 77.95, -167.3, 14.49), vec4(-12, 77.2, -167.4, 11.98),
           vec4(-2, 75.32, -168, 6.24), vec4(8, 75.5, -166.1, 7.56), vec4(18, 76.3, -162, 9.4),
           vec4(28, 75.6, -155, 10.29), vec4(38, 73.18, -148, 10.37), vec4(48, 70.55, -138, 10.85),
           vec4(58, 67.61, -124, 10.02), vec4(68, 62.8, -108, 10.55), vec4(78, 55.1, -95, 11.53),
           vec4(88, 44.83, -78, 13.69), vec4(98, 34.6, -57, 13.12), vec4(104, 24.48, -42, 6.67),
           vec4(110, 17.34, -43, -.35), vec4(115, 16.6, -38, -9.26), vec4(123, 16, -39, -14),
           vec4(139, 13, -44, -16), vec4(163, 12, -47, -17), vec4(205, 12, -47, -17));
vec4 eval_calvarium(float t) {
    t = clamp(t, 0., 29. - .0001);
    int i = int(t);
    return cubic(calvarium[max(0, i - 1)], calvarium[i], calvarium[i + 1], calvarium[min(29, i + 2)], t - i);
}
// Root, bony bridge, cartilage, tip break and columella at 2.5 mm intervals
const vec2 dorsum[] =
    vec2[](vec2(14.79, 15.7), vec2(14.51, 15.1), vec2(14.1, 14.1), vec2(13.48, 13.7), vec2(12.91, 13.15),
           vec2(13.19, 12.6), vec2(14.45, 12.15), vec2(16.81, 11.71), vec2(18.93, 11.73), vec2(21.22, 11.89),
           vec2(23.54, 12.91), vec2(26.07, 13.3), vec2(28.43, 13.64), vec2(30.87, 13.8), vec2(32.14, 13.91),
           vec2(32.85, 14.2), vec2(32.54, 14.75), vec2(30.91, 14.6), vec2(27.31, 11.43), vec2(22.56, 8.4),
           vec2(17.18, 7.32), vec2(14.02, 7.9), vec2(13.75, 8.7), vec2(12.5, 9.47));
vec2 eval_dorsum(float t) {
    t = clamp(t, 0., 23. - .0001);
    int i = int(t);
    return cubic(dorsum[max(0, i - 1)], dorsum[i], dorsum[i + 1], dorsum[min(23, i + 2)], t - i);
}
// Contact between the two lips. Each knot is 2 mm farther along
// the dental arch. Components give the closure height, upper and lower
// vermilion widths and local fullness, in the head's own coordinates.
// Positive Y runs down. The left and right commissures curl independently.
const vec4 labialArch[] =
    vec4[](vec4(59.93, .14, .11, .02), vec4(59.96, .31, .25, .11), vec4(60.06, 1.36, .45, .33),
           vec4(60.56, 2.53, 1.05, .54), vec4(60.68, 3.58, 1.63, .68), vec4(60.06, 4.08, 2.47, .77),
           vec4(59.20, 4.14, 3.27, .87), vec4(58.69, 4.57, 4.11, .91), vec4(58.31, 4.69, 4.93, .97),
           vec4(58.08, 4.72, 5.44, 1.01), vec4(57.94, 4.85, 5.81, 1.02), vec4(58.05, 5.02, 6.04, 1.04),
           vec4(58.46, 4.89, 6.31, 1.03), vec4(58.49, 4.57, 6.55, 1.01), vec4(58.50, 4.77, 6.81, 1.05),
           vec4(58.34, 5.08, 7.16, 1.09), vec4(58.19, 4.97, 7.06, 1.06), vec4(58.12, 4.81, 6.43, 1.02),
           vec4(58.22, 4.61, 5.76, .99), vec4(58.53, 4.55, 5.03, .96), vec4(58.99, 4.61, 4.19, .91),
           vec4(59.62, 4.51, 3.38, .82), vec4(60.19, 3.98, 2.41, .72), vec4(60.64, 2.93, 1.49, .61),
           vec4(60.47, 1.56, .71, .34), vec4(59.86, .63, .23, .14), vec4(59.63, .13, .08, .03));
vec4 eval_labialArch(float t) {
    t = clamp(t, 0., 26. - .0001);
    int i = int(t);
    return cubic(labialArch[max(0, i - 1)], labialArch[i], labialArch[i + 1], labialArch[min(26, i + 2)],
                 t - i);
}
vec4 lips(float x) {
    vec4 L = eval_labialArch((x + 26.) * .5);
    L.x += .041 * sin(.78 * x + .73) + .031 * sin(1.32 * x + .3);
    return L;
}
float joint(float a, float b, float k) {
    float t = sat(.5 + .5 * (b - a) / k);
    return mix(a, b, t) + k * t * (1. - t);
}
float nare(float a, float s) {
    return 33.48 + .059 * sq(a - 9.44) + (-.11 + .147 * s) * (a - 9.44) - .28 * s;
}
// Lid margins from medial to lateral. Paired values are independently
// shaped heights on the surface. Each curve spans twelve equal intervals.
const vec2 leftLid[] =
    vec2[](vec2(3.14, 3.14), vec2(1.67, 3.59), vec2(.28, 3.39), vec2(-1.03, 3.29), vec2(-1.69, 3.63),
           vec2(-1.69, 4.09), vec2(-1.34, 4.46), vec2(-1.06, 4.55), vec2(-.76, 4.54), vec2(-.02, 4.44),
           vec2(1.24, 4.34), vec2(2.55, 4.16), vec2(3.74, 3.74));
vec2 eval_leftLid(float t) {
    t = clamp(t, 0., 12. - .0001);
    int i = int(t);
    return cubic(leftLid[max(0, i - 1)], leftLid[i], leftLid[i + 1], leftLid[min(12, i + 2)], t - i);
}
const vec2 rightLid[] =
    vec2[](vec2(3.04, 3.04), vec2(1.97, 3.09), vec2(1.25, 2.88), vec2(-.09, 2.95), vec2(-1.37, 3.29),
           vec2(-2.02, 3.75), vec2(-2.27, 4.11), vec2(-2.29, 4.32), vec2(-2.09, 4.48), vec2(-1.74, 4.16),
           vec2(-.96, 3.84), vec2(.23, 3.37), vec2(2.31, 2.31));
vec2 eval_rightLid(float t) {
    t = clamp(t, 0., 12. - .0001);
    int i = int(t);
    return cubic(rightLid[max(0, i - 1)], rightLid[i], rightLid[i + 1], rightLid[min(12, i + 2)], t - i);
}
vec2 spanEye(float s) {
    return s > 0 ? vec2(15.42, 40.74) : vec2(16.94, 42.66);
}
vec2 lids(float x) {
    vec2 r = spanEye(x);
    float t = clamp((abs(x) - r.x) * 12. / (r.y - r.x), 0.f, 12.f);
    vec2 l = x > 0 ? eval_rightLid(t) : eval_leftLid(t);
    // Both apertures close exactly at their canthi. The square-root
    // excursion gives each free edge a rounded turn as it meets the other.
    float h = max(0.f, min(t, 12. - t));
    float k = (1. - S(.18, 1.27, h)) * (sqrt(h) - h);
    if (h < .0001)
        return vec2(.5 * (l.x + l.y));
    return l + vec2(-k, k) * 1.31;
}
// Rest-space sight lines converge at meeting-room portrait distance.
// The corneal pole is defined once and remains fixed under all lights.
vec3 pole(float s) {
    return s > 0 ? vec3(31.67, .31, 2.62) : vec3(-27.77, 1.23, 2.65);
}
vec3 vision(float s) {
    return unit(vec3(.212 - .015 * s, .054 - .005 * s, .971));
}
vec2 junctions(float x, float y) {
    float a = abs(x);
    vec2 margins = lids(x);
    vec2 ends = spanEye(x);
    float dist = a - ends.x;
    float d = ends.y - a;
    float h = y - mix(margins.x, margins.y, .56);
    return vec2(1. - S(1.09, 3.69, dist + .36 * h + .4 * h * h + .24 * sign(x)),
                1. - S(.63, 3.46, d - .16 * h + .49 * h * h));
}
float eyeZ(float x, float y) {
    float side = sign(x), a = abs(x);
    vec3 h = pole(side), A = vision(side);
    vec3 ctr = h - 13.08 * A, c = h - 7.86 * A;
    vec2 off = vec2(x, y) - ctr.xy;
    float r = length(off), m = min(7.6f, r);
    float d = r - m;
    float z = ctr.z + sqrt(12.18 * 12.18 - m * m) - d * (.89 - .008 * d);
    vec2 f = vec2(x, y) - c.xy;
    float cornea = c.z + sqrt(max(.02f, 7.86 * 7.86 - dot(f, f)));
    float e = sat(.5 + .5 * (cornea - z) / .67);
    float z0 = mix(z, cornea, e) + .67 * e * (1. - e);
    // Scleral return at the medial canthus. Keep the recess behind the fold.
    float inner = a - spanEye(x).x;
    float hgt = y - lids(x).y;
    float medial = 1. - S(-2.41, 6.44, inner);
    float pocket = .386 * bell((inner - 1.92) / 1.07, (hgt + .75) / 1.16)
                   - .145 * bell((inner - 2.82 + .11 * hgt) / .5, (hgt + .6) / 1.27);
    return mix(z0, 1.72 - .046 * y + .11 * side, medial) + pocket;
}
// Orbital surface. The lower roll is continuous with the malar fat pad.
// The preseptal fold grazes the upper lid as it approaches the outer canthus.
// The tear trough joins the outer fat pad at a different height in each
// orbit. Both the radial membranes and the underlying cheek carry this field.
float orbitalPads(float x, float y) {
    if (y < 1. || y > 26. || abs(x) < 10. || abs(x) > 60.)
        return 0.;
    float a = abs(x), s = sign(x), t = a - 33.;
    float local = N(vec3(.22 * x, .11 * y, 1.31));
    float line =
        x < 0 ? 12.51 + .053 * t - .0091 * t * t - .21 * g((a - 37.) / 6.71) - 1.14 * g((a - 21.43) / 3.28)
              : 11.26 + .156 * t - .0058 * t * t + .34 * g((a - 29.1) / 4.76) - .28 * g((a - 35.8) / 5.37);
    float f = y - line + .046 * local;
    float amp = x < 0 ? g((a - 32.7) / 17.96) : g((a - 32.74) / 17.38);
    float central = g((a - 32.27) / 12.96);
    // The orbicularis rolls over the rim into a shallow, wider trough.
    float height = x < 0 ? 3.21 + 1.26 * central : 3.42 + 1.67 * central;
    float depth = x < 0 ? 1.41 : 1.69;
    float medial = x < 0 ? g((a - 27.) / 5.76) : .56 * g((a - 31.2) / 9.24);
    float z = amp * (height * g((f + 3.04 + .46 * medial) / 4.42) - depth * g((f - 1.91) / 2.63));
    z += .27 * bell((a - 39.13) / 8.41, (f + 2.41) / 3.36);
    z += .57 * bell((a - 24.11) / 9.76, (f + 2.91) / 3.18);
    z -= .13 * bell((a - 47.76) / 5.41, (f - 1.11 - .25 * (a - 48.1)) / 1.21);
    z -= .22 * bell((a - 26.23) / 8.41, (f - 1.13) / 1.83);
    z += .39 * amp * g((f + 1.01) / 2.36);
    z += .19 * amp * g((f + 1.06) / 1.52);
    z -= .12 * amp * g((f - 1.59) / 1.66);
    float tail = a - 43.27;
    float v = y - 3.18 + .38 * local;
    z -= .69 * bell((tail - 2.88) / 6.72, (v - .115 * tail) / .61);
    z -= .56 * bell((tail - 3.17) / 6.71, (v - 1.68 - .32 * tail - .6 * s) / .58);
    z -= .35 * bell((tail - .96) / 6.41, (v - 3.51 - .517 * tail - .56 * s) / .49);
    z += .52 * bell((tail - 4.) / 8.19, (v - 3.18 - .28 * tail) / 1.53);
    return z * S(1.3, 5.11, y) * S(10., 15.7, a) * (1. - S(51., 60., a));
}
// Frontal bone. The frontal eminences and temporal lines have different
// curvatures on either side of the sagittal plane. The crest turns down
// into the outer orbit, overhanging the pad above the lid.
const vec2 arch[] =
    vec2[](vec2(-11.62, -13.11), vec2(-13.21, -14.78), vec2(-14.64, -16.74), vec2(-14.61, -16.91),
           vec2(-14.43, -17.34), vec2(-14.19, -16.91), vec2(-13.51, -15.69), vec2(-12.41, -13.61),
           vec2(-9.47, -10.18), vec2(-.93, -5.74), vec2(1.31, -3.41));
vec2 eval_arch(float t) {
    t = clamp(t, 0., 10. - .0001);
    int i = int(t);
    return cubic(arch[max(0, i - 1)], arch[i], arch[i + 1], arch[min(10, i + 2)], t - i);
}
float browLine(float x) {
    vec2 r = eval_arch((abs(x) - 12.) / 5.);
    return x > 0 ? r.y : r.x;
}
// Lateral turnovers of the frontal squama. Each section defines
// the distance to the left and right change of plane from the midline.
const vec2 frontal[] =
    vec2[](vec2(54.2, 42.3), vec2(58.61, 46.74), vec2(59.03, 49.83), vec2(57.64, 50.61), vec2(54.04, 49.3),
           vec2(49.82, 46.34), vec2(44.11, 41.28), vec2(41.11, 37.1), vec2(40., 36.));
vec2 eval_frontal(float t) {
    t = clamp(t, 0., 8. - .0001);
    int i = int(t);
    return cubic(frontal[max(0, i - 1)], frontal[i], frontal[i + 1], frontal[min(8, i + 2)], t - i);
}
float forehead(float x, float y) {
    if (y < -91. || y > -9.)
        return 0.;
    float u = abs(x);
    vec2 t = eval_frontal((y + 80.) * .1);
    float d = u - (x < 0. ? t.x : t.y);
    float crown = bell((x - 4.11) / 27.11, (y + 51.3) / 23.73);
    float field = S(-91., -68., y) * (1. - S(-32., -12., y));
    float z = 3.56 * crown;
    z += (x < 0. ? 2.68 : 2.63) * bell((d + 10.82) / 15.11, (y + 44.) / 31.9);
    z += 1.28 * bell((x - 15.) / 20.41, (y + 58.) / 15.91);
    z += .86 * bell((x + 21.1) / 24.51, (y + 46.) / 24.7);
    z -= (x < 0. ? 2.28 : 2.91) * bell((d - 9.11) / 11.54, (y + 42.8) / 26.11);
    z -= .49 * g((d - 3.2) / 6.92);
    float arc = d - (x < 0. ? 1.13 : 1.32);
    z += (x < 0. ? 1.23 : .97) * bell((arc + 3.98) / 8.32, (y + 51.) / 25.42);
    z -= (x < 0. ? 1.36 : .93) * bell((arc - 4.64) / 6.97, (y + 52.) / 28.34);
    z += .92 * bell((x - 8.87) / 15.72, (y + 51.) / 23.86);
    return z * field;
}
float browRelief(float x, float y) {
    if (abs(x) < 5. || abs(x) > 68. || y > 15. || y < -41.)
        return 0.;
    float a = abs(x);
    float h = y - browLine(x);
    float edge = S(5., 14., a) * (1. - S(56., 68., a)) * S(-41., -30., y) * (1. - S(8., 15., y));
    float z = 0.;
    if (x < 0.) {
        // Left frontal process and the hollow facing the outer corner.
        z += 2.62 * bell((a - 40.1) / 19.21, (h + .87) / 6.17);
        z += 3.96 * bell((a - 52.52) / 6.62, (h - 1.77) / 8.71);
        z += 1.83 * bell((a - 21.84) / 9.61, (h - 1.18) / 6.88);
        z -= 1.33 * bell((a - 48.48) / 6.77, (h - 8.31) / 6.14);
        z -= 4.21 * bell((a - 51.68) / 6.22, (y - 3.87) / 7.14);
        z += 1.52 * bell((a - 37.4) / 9.7, (y + 7.11) / 5.91);
        z -= 2.27 * bell((a - 17.39) / 7.52, (y - .51) / 5.67);
        z += 1.33 * bell((a - 17.17) / 7.73, (y + 7.26) / 6.12);
        z += 1.59 * bell((a - 46.27) / 6.21, (y + 4.43) / 6.76);
        z += 2.81 * bell((a - 54.48) / 6.67, (y + 5.87) / 7.21);
        z -= 1.97 * bell((a - 55.16) / 6.84, (y - 6.13) / 7.88);
        z += 1.29 * bell((a - 30.78) / 11.66, (y + 3.37) / 5.91);
    } else {
        z += 1.92 * bell((a - 27.31) / 12.11, (h + .72) / 6.26);
        z += 1.81 * bell((a - 17.2) / 7.6, (h - 1.32) / 6.52);
        z -= 2.81 * bell((a - 15.81) / 7.12, (y - 1.11 + .27 * (a - 18.)) / 5.41);
        z += 1.42 * bell((a - 34.76) / 9.91, (y + 1.31) / 6.8);
        z += 2.71 * bell((a - 50.33) / 7.68, (h - 1.71) / 8.18);
        float hollow = y + 1.19 + .61 * (a - 49.74);
        z -= 2.46 * bell((a - 52.17) / 7.63, (hollow - 3.31) / 5.46);
        z += 1.49 * bell((a - 51.66) / 7.16, (hollow + 4.2) / 4.81);
        z += 1.32 * bell((a - 43.21) / 7.41, (y + 11.16) / 7.61);
        z -= 1.11 * bell((a - 44.73) / 5.34, (y + 3.01) / 5.33);
    }
    return z * edge;
}
// The skull bed and lower fat compartments are independent of the eye.
float orbit(float x, float y, float base, bool excavate) {
    float a = abs(x), s = sign(x), u = a - 31.;

    float outer = bell((u - 15.41) / 9.8, (y - 2.42 - .17 * (u - 13)) / 3.4);
    float z = base - .81 * outer;
    z += 3.58 * bell((u - 1.71) / 17.62, (y + 7.51 - .009 * u * u) / 7.21);
    z += 1.63 * bell((u - 7.42) / 9.81, (y + 6.69 - .013 * u * u) / 5.46);
    z -= .75 * bell((u + 3.14) / 9.61, (y + 10.81 - .11 * u) / 2.51);
    z += 2.31 * bell((u - .13) / 14.81, (y - 7.06 + .013 * u * u) / 6.28);
    z -= .28 * bell((u + 10.72) / 6.74, (y - 7.21 - .52 * (u + 8.8)) / 1.75);
    z -= .29 * bell((u - 14.1) / 7.46, (y - 6.91 - .36 * (u - 13)) / 1.17);
    if (excavate) {
        vec2 r = spanEye(x);
        float p = (a - .5 * (r.x + r.y));
        float rho = length(vec2(p / 22.81, (y - .87) / 14.12));
        z -= 15.7 * (1. - S(.75, 1., rho));
    }
    return z;
}
float face(float x, float y, float z, float radius, float front, bool excavate) {
    float s = tanh(x * .24), a = sqrt(x * x + .49), h = a / radius;
    // flatter facial mask over underlying elliptical skull
    z += sq(h) * (1 - sq(h)) * (21.32 + 9.6 * g((y + 8) / 45) - 11.5 * g((y - 53) / 28));
    z += .99 * bell((a - 31) / 19, (y + 46) / 23) + forehead(x, y);
    z -= 1.95 * bell((a - 62) / 12, (y + 12) / 17);
    z -= 2.94 * bell((a - 33) / 21, (y + 3.22) / 11.87);
    float browY = -13.63 - 2.34 * g((a - 33.8) / 15.98) - s * 1.48;
    z += 2.91 * bell((a - 32.26) / 23.44, (y - browY) / 8.52);
    z += 1.73 * bell((a - 14.71) / 10.12, (y + 8.68) / 8.16);
    z += .98 * bell((a - 24.86) / 10.63, (y - browY - .64) / 5.97);
    z += .84 * bell((a - 37.58) / 9.84, (y - browY - 2.31) / 6.29);
    // Major cheek compartments — the right cheek rides slightly higher.
    float rt = .5 + .5 * s;
    z += (4.96 + .68 * s) * bell((a - 42.71) / 20.44, (y - 18.74 + 2.16 * s) / 17.53);
    z += (4.76 + .36 * s) * bell((a - 29.81) / 16.91, (y - 23.71 + 1.64 * s) / 16.96);
    z += 2.36 * bell((a - 48.37) / 16., (y - 43.73 + 1.67 * s) / 17.8);
    z += 1.47 * bell((a - 43.5 - .29 * (y - 17.)) / 16.81, (y - 19.8) / 14.4);
    z -= 1.87 * bell((a - 57.2 + .42 * (y - 38.)) / 10.81, (y - 44.7) / 13.7);
    z += 1.17 * bell((a - 49.61) / 12.68, (y - 62.11) / 12.1);
    z += 1.84 * bell((a - 51.) / 15., (y - 57.) / 18.);
    // A lifted medial cheek passing above and outside the ala.
    // Sidewall rising to the lower malar pad, with separate, unequal
    // courses for the left and right banks of the nasolabial sulcus.
    float d = clamp(y - 29.f, -20.f, 34.f);
    float bend = clamp(y - 31.f, -17.f, 31.f);
    float roll = 22.35 + .614 * bend - .0293 * bend * bend + .00067 * bend * bend * bend;
    float turn = mix(20.64 + .834 * d - .0158 * d * d, roll, rt);
    float path = a - turn;
    float valley = mix(.34f, .55f, rt);
    float width = mix(max(1.74f, 2.26 + .027 * d), 3.11 - .032 * bend, rt);
    float lift = mix(1.04f, 1.81f, rt);
    z += lift * bell((path - 5.4) / 5.82, (y - 36.31) / 14.54);
    z -= valley * bell((path - .23) / width, (y - 36.11) / 11.08);
    z += 1.87 * rt * bell((path - 5.16) / 5.18, (y - 41.54) / 10.37);
    z -= .57 * rt * bell((path - .52) / 2.39, (y - 41.42) / 9.87);
    z += 1.67 * rt * bell((a - 27.58) / 9.21, (y - 36.71) / 10.57);
    z += .68 * rt * bell((a - 16.71 - .38 * (y - 21.3)) / 5.11, (y - 20.3) / 5.47);
    z -= .31 * rt * bell((a - 16.41 - .68 * (y - 24.91)) / 4.26, (y - 25.31) / 5.46);
    z += .94 * rt * bell((path - 5.79) / 5.71, (y - 23.12) / 7.47);
    z += .33 * rt * bell((path + 3.69) / 3.11, (y - 42.54) / 8.96);
    z += 1.62 * bell((a - 35.93) / 10.87, (y - 30.3) / 17.16);
    z += 1.31 * bell((a - 22.36) / 8.33, (y - 44.67) / 11.53);
    z += 1.64 * bell((a - 25.41) / 9.21, (y - 53.1) / 10.36);
    z += 3.01 * bell(x / 17.7, (y - 44.6) / 10.45);
    z += 1.55 * bell((a - 15) / 10, (y - 44) / 9.8);
    z += 1.34 * bell((a - 6) / 4.32, (y - 44) / 8.2);
    z -= .76 * bell(x / 3.2, (y - 43) / 7.3);
    if (y > -20 && y < 45 && a < 38) {
        vec2 r = eval_dorsum((y + 12.5) / 2.5);
        float q = x + .32 * g((y - 3) / 17) - .58 * g((y - 24) / 6);
        float width = r.y + .41 * g((y - 18) / 12.2);
        float core = exp(-pow(abs(q / width), 2.14f));
        float w0 = S(-19., -4., y) * (1 - S(37., 44., y));
        float mid = 1 - S(5.42, 21.6, abs(q));
        float base = z;
        z = mix(z + (r.x - front) * core * w0, front + (r.x - front) * core, w0 * mid);
        z += 1.01 * bell((a - 7.2) / 5.13, (y - 12) / 11.31);
        z += 1.89 * bell((a - 4.82) / 5.31, (y - 26.45 - .15 * s) / 5.75);
        z += .89 * bell(q / 7.1, (y - 27.12) / 5.11);
        // Two separate domes merge into the lateral cartilages and the wings.
        float al = a - 14.5 - .32 * s - 1.17 * rt;
        float bulb =
            22.34 + 1.28 * rt
            - 7.83 * (sq(al / (7.47 + .37 * rt)) + sq((y - 30.13 - .064 * al + .17 * s - .39 * rt) / 8.61));
        z = joint(z, bulb, 4.41 + rt * .69);
        float border = a - 19.62 - .22 * s - 1.89 * rt + .098 * sq(y - 30.81 - .56 * rt);
        z -= (1.18 + .41 * rt) * bell((border - .7) / 1.34, (y - 34.41) / 4.04);
        z -= 1.21 * bell((a - 15.7) / 4.33, (y - 36.74) / 1.58);
        z -= .47 * bell((a - 10.33 + .27 * (y - 26)) / 2.91, (y - 26.2) / 5.98);
        z += .57 * bell((a - 10.96) / 5.18, (y - 23.86 - .63 * (a - 11.61)) / 6.74);
        float ny = y - nare(a, s) + .49;
        float vault = bell((a - 8.63) / 3.49, ny / .96);
        z -= 3.84 * vault;
        z += .83 * bell((a - 9.15) / 5.4, (ny + 1.31) / 1.37);
        z += .88 * bell((q - .41) / 3.69, (y - 35.5) / 2.61);
    }
    if (y < -.8 && y > -74.) {
        float noise = N(vec3(.19 * x, .15 * y, .7));
        float h = y + 17.3;
        float wake = .21 * noise + .054 * sin(.61 * y + .43 * x);
        float furrow = x + 3.43 + .062 * h + .0031 * h * h + wake;
        float medial = x - 2.72 - .052 * h + .004 * h * h + wake;
        z += .54 * bell((x + .31) / 3.81, (h - .13) / 11.74);
        z -= .41 * bell(furrow / 1.14, (h - .21) / 7.41);
        z -= .16 * bell(medial / 1.21, (h + 1.17) / 6.31);
        z += .452 * bell((x + 6.64 - .1 * h) / 3.89, (h - .7) / 7.32);
        z += .413 * bell((x - 6.87 - .21 * h) / 3.69, (h - .56) / 7.38);
        z -= .137 * bell((x - 6.86 - .31 * h + wake) / .96, (h - 2.74) / 3.81);
        float ruffle = .74 * noise + .24 * sin(.4 * x + .11 * y);
        float f1 = y + 43.82 + .048 * x - .53 * g((x + .71) / 7.1) + ruffle;
        float f2 = y + 54.63 + .031 * x + 1.48 * sin(x * .128 - 1.84) + .91 * ruffle;
        float f3 = y + 34.19 + .026 * x - .18 * sin(x * .27) + .61 * ruffle;
        z -= (.42 * g((x + 7.) / 21.7) + .31 * g((x - 17.1) / 14.8)) * g(f1 / .83);
        z += .18 * bell((x - 4.) / 33.24, (f1 - .96) / 1.61);
        z -= (.24 * g((x - 16.) / 12.41) + .15 * g((x + 11.16) / 18.31)) * g(f2 / .77);
        z -= .146 * bell((x - 13.) / 10.36, f3 / .59);
        z -= .119 * bell((x + 22.17) / 12.61, (f3 - 1.18) / .69);
    }
    if (a > 7 && a < 59 && y > -25 && y < 29)
        z = mix(z, orbit(x, y, z, excavate),
                S(7., 10., a) * (1. - S(52., 59., a)) * S(-25., -19., y) * (1. - S(21., 29., y)));
    z += browRelief(x, y);
    vec4 L = lips(x);
    float q = x - 1.41, aq = abs(q), lm = y - L.x;
    float ax = abs(x), side = S(-4., 4., x);
    float amp = L.w * (1. - S(24., 29., ax));
    // Separate nonuniform upper lobes and a shallow central tubercle.
    float cleft = bell((x + .67) / 2.77, (lm + 5.51) / 1.93);
    float central = bell((x + .63) / 2.59, (lm + 1.64) / 1.72);
    float columns = g((x + 5.81) / 3.91) + .88 * g((x - 4.09) / 3.28);
    float upper = 3.86 * g((lm + .68 * L.y) / (L.y * .67 + 2.11));
    upper += .58 * g((lm + L.y) / 1.81) + .87 * central - .21 * cleft;
    upper += .24 * columns * g((lm + L.y + .97) / 2.71);
    // Ball of the lower lip, split just left of center. Roll it into the
    // resting line and let the vermilion narrow under the corners.
    float lobes = .88 * g((x + 5.03) / 4.87) + 1.54 * g((x - 4.13) / 4.67);
    float lower = (3.16 + .76 * lobes) * g((lm - .63 * L.z) / (3.58 + .37 * L.z));
    lower += .44 * lobes * g((lm - L.z + 1.41) / 2.91);
    lower -= .16 * bell((x + .42 + .11 * lm) / .56, (lm - 3.14) / 2.44);
    lower -= .145 * bell((x - 7.43 - .18 * lm) / .4, (lm - 3.33) / 2.7);
    lower -= .091 * bell((x + 7.14 + .1 * lm) / .42, (lm - 3.67) / 2.04);
    float pressure = S(10.53, 20.41, ax);
    float contact = (1.13 + .71 * pressure + .36 * g((x - 6.07) / 1.43) + .16 * g((x + 11.2) / 3.4))
                    * g(lm / (.51 + .19 * pressure));
    z += amp * (upper + lower - contact);
    // Short creases follow the curvature of both lobes.
    float flute = x - .056 * x * lm * .29 + .19 * sin(.67 * x + .27 * lm);
    float reed = N(vec3(flute * 1.67, lm * .27, 1.23));
    z -= .26 * amp * g((lm - 3.7) / 2.94) * pow(sat(.47 + 1.4 * reed), 3.f);
    z -= .13 * amp * g((lm - 3.61) / 2.57) * N(vec3(flute * 3.72, lm * .61, 3.19));
    z -= .16 * amp * g((lm + 2.77) / 2.46) * N(vec3(x * 1.32, lm * .24, 4.));
    float corner = ax - mix(23.7f, 24.36f, side);
    z -= 2.12 * bell(corner / 3.28, lm / 1.31);
    z -= .51 * bell((ax - 21.54) / 3.52, (lm + .07) / .84);
    z += .34 * bell((x + 3.) / 11.72, (lm - 6.11) / 3.87);
    z += .93 * bell((ax - 21.46) / 4.4, (lm - 2.67) / 2.36);
    z += .63 * bell((ax - 20.13) / 4.21, (lm + 2.83) / 2.07);
    z += 2.31 * bell((aq - 28.67) / 6.24, (lm - 2.54) / 6.42);
    z += 1.01 * bell((aq - 35.61) / 7.21, (y - 54.74) / 10.93);
    z -= .51 * bell((aq - 29.83 - .169 * (y - 53.)) / 3.56, (y - 53.26) / 7.96);
    z -= .74 * bell((aq - 37.94) / 2.31, (y - 61.34) / 5.71);
    z -= .39 * bell((aq - 42.3) / 1.72, (y - 64.11 + .24 * (aq - 42.3)) / 5.61);
    z -= .48 * bell(q / 13, (y - 71.83) / 3.92);
    z += 2.43 * bell(q / 17.1, (y - 78.91) / 10.6);
    z += 2.36 * bell((sqrt(10. + q * q) - 8.7) / 11.8, (y - 84) / 10.6);
    z -= .74 * bell(q / 4.06, (y - 83) / 5.9);
    return z;
}
// The ramus fades into the sternomastoid. Interpolate along radial lines
// so that the back of the skull and throat share a single continuous surfacePatch.
vec3 lowerHead(float th, float t, vec4 r, vec3 old) {
    float y = r.x;
    float sn = sin(th), cs = cos(th);
    float a = r.y, b = (r.w - r.z) * .5;
    float off = (r.w + r.z) * .5 + 81.;
    float sd = sq(sn / a) + sq(cs / b);
    float k = off * cs / (b * b);
    float discriminant = k * k - sd * (sq(off / b) - 1.);
    float lambda = (k + sqrt(max(0.f, discriminant))) / sd;
    float wn = 56.74 + 8.78 * g((y - 58) / 27) + 6.3 * S(104., 163., y);
    float zn = -87.14 + 10.76 * S(79., 162., y);
    float rn = 61.19
               + max(0.f, cs)
                     * (6.17 * g((y - 107) / 22) + 2.7 * g((abs(sn) * wn - 44 + .31 * (y - 68)) / 9)
                        + 2.4 * g(sn * wn / 13) * g((y - 126) / 9));
    float nc = zn + 81.;
    float ss = sq(sn / wn) + sq(cs / rn), kk = nc * cs / (rn * rn);
    float neckR = (kk + sqrt(max(0.f, kk * kk - ss * (sq(nc / rn) - 1)))) / ss;
    float jaw = mix(neckR - 29., lambda, S(0., .000077, discriminant));
    float jawCast = 1 - S(22.1, 24.42, t);
    float span = 12.74;
    float blend = sat(.5 + .5 * (jaw - neckR) / span);
    float radius = neckR + jawCast * (mix(neckR, jaw, blend) + blend * (1 - blend) * span - neckR);
    vec3 p = vec3(sn * radius, y, -81 + cs * radius);
    p.y -= 4.39 * S(62., 101., y) * g((y - 103.) / 23.) * sq(sn);
    p.y += 1.15 * bell(p.x / 17., (y - 103.) / 13.) * S(-44., -18., p.z);
    p.y -= 3.66 * g((y - 102.) / 11.1) * S(-4., 14., p.z);
    p.z += 1.43 * g((y - 95.8) / 8.6) * S(-8., 14., p.z);
    if (cs > .1 && t < 24.4) {
        float x = sn * lambda;
        float relief = face(x, y, -81. + cs * lambda, r.y, r.w, true) + 81. - cs * lambda;
        p.z += relief * S(.18, .8, cs) * jawCast * blend;
    }
    p.x += tanh(p.x * .14)
           * (1.6 * bell((p.z + 52.) / 19., (p.y - 45.3) / 17.9)
              - 1.73 * bell((p.z + 58.) / 19., (p.y - 75.3) / 13.1));
    return mix(old, p, S(14.9, 18.8, t));
}

float posture(float y) {
    return 18.5 * S(90., 145., y) + 3.7 * S(134., 174., y);
}
// Cubic transverse sections of the temple, zygomatic arch, masseter,
// jaw angle and the stem of the neck. Signed changes of float-width in
// mm in the head frame. One interpolant spans the entire facial contour.
const vec2 breadth[] = vec2[](
    vec2(0, 0), vec2(.16, .08), vec2(.68, .16), vec2(1.22, .24), vec2(2.26, .33), vec2(3.68, .49),
    vec2(5.31, .46), vec2(5.94, .53), vec2(6.42, .66), vec2(6.34, .82), vec2(5.38, .74), vec2(4.37, .48),
    vec2(3.26, .31), vec2(2.38, .14), vec2(2.37, -.31), vec2(3.74, .36), vec2(6.38, 1.78), vec2(5.97, 6.33),
    vec2(.54, 8.04), vec2(-1.85, 5.73), vec2(-.9, 2.46), vec2(-.19, 1.17), vec2(0, 0), vec2(0, 0));
vec2 eval_breadth(float t) {
    t = clamp(t, 0., 23. - .0001);
    int i = int(t);
    return cubic(breadth[max(0, i - 1)], breadth[i], breadth[i + 1], breadth[min(23, i + 2)], t - i);
}
vec3 transverse(vec3 p) {
    vec2 r = eval_breadth((p.y + 80.) * .1);
    float span = p.x < 0. ? r.x : r.y;
    float cut = 37.2 - 12.2 * S(41., 91., p.y);
    float zone = S(cut, cut + 28., abs(p.x)) * (1. - S(59., 131., -p.z));
    float crest = S(-2., 29., -p.z);
    float weight = mix(.58f, 1.f, crest);
    p.x += sign(p.x) * span * weight * zone;
    return p;
}
vec3 head(float th, float t) {
    vec4 r = eval_calvarium(t);
    float y = r.x, x = r.y * sin(th), c = cos(th);
    float mid = mix((r.z + r.w) * .5f, -83.f, S(2., 7., t) * (1 - S(15., 20., t)));
    float z = mid + c * ((c > 0 ? r.w : mid) - (c > 0 ? mid : r.z));
    if (c > 0) {
        float alt = face(x, y, z, r.y, r.w, true) + orbitalPads(x, y);
        z = mix(z, alt, S(.025, .49, c) * S(3., 5., t) * (1 - S(22., 24.7, t)));
        // Turn the soft alar rim under the wing and round the columella.
        float m = abs(x), nose = S(0., 9., z);
        float d = y - nare(m, sign(x));
        float ala = bell((m - 13.37) / 5.1, (y - 32.17) / 6.);
        float lower = bell((m - 9.64) / 4.24, d / .91);
        y += nose
             * (1.81 * ala + 1.17 * bell(x / 6.06, (y - 33.) / 5.1) - .21 * bell(x / 10.6, (y - 24.5) / 7.3)
                - .62 * lower);
        x += sign(x) * nose * (.83 * ala - .96 * lower);
        z -= .21 * bell((m - 19.78) / 3.52, (y - 30.86) / 5.48);
        z -= .69 * bell((m - 16.44) / 3.88, (y - 35.67) / 1.83);
        z += .71 * bell((m - 11.61) / 4.77, (y - 36.42) / 2.19);
        // The superior end of the cheek fold wraps over the alar attachment.
        // Shape the sidewall after uniting the cartilages with the nose.
        float side = S(-3., 3., x);
        float slope = m - 17.71 - .866 * (y - 23.8);
        z += side
             * (.26 * bell((m - 16.86) / 6.31, (y - 20.36) / 5.21)
                - .13 * bell((slope + .51) / 3.08, (y - 25.2) / 5.39)
                + .17 * bell((slope - 3.37) / 3.31, (y - 24.8) / 6.76));
        z -= .32 * bell((m - 16.6) / 4.41, (y - 26.71) / 4.78);
        z += .67 * bell((m - 17.2) / 4.84, (y - 33.23) / 4.17);
        z += (.79 - .57 * side) * bell((m - 20.71) / 4.46, (y - 31.1) / 3.73);
        z += .25 * bell((m - 15.1) / 7.61, (y - 38.6) / 2.73);
        y += .71 * bell((m - 8.14) / 5.71, (y - 32.4) / 3.78);
        y += .18 * bell(x / 14., (y - 57) / 9);
    }
    vec3 p = lowerHead(th, t, r, vec3(x, y, z));
    p = transverse(p);
    p.z -= posture(p.y) * S(-139., -31., p.z);
    // Mastoid recess. Leave room for the folded cartilage, particularly
    // beneath the left antihelix, without widening the frontal silhouette.
    float hollow = length(vec2((p.z + 87.12 + .39 * (p.y - 17.)) / 20.54, (p.y - 17.) / 31.46));
    p.x -= sign(p.x) * (p.x < 0 ? 6.79 : 2.56) * (1. - S(.46, 1.24, hollow)) * S(53., 61., abs(p.x));
    return p;
}
// The external ear is a closed pair of surfaces in the local sagittal plane.
// A radial fan follows the asymmetric edge of the pinna. The projections of
// the helix, antihelix and lobule are fitted independently of its perimeter.
const vec2 earOutline[] = vec2[](
    vec2(-15.66, -6.4), vec2(-12.37, -13.04), vec2(-6.99, -20.58), vec2(-2.63, -25.04), vec2(4.21, -28.41),
    vec2(10.94, -28.57), vec2(17.25, -25.01), vec2(21.12, -18.31), vec2(21.86, -8.77), vec2(20.43, -1.65),
    vec2(17.64, 7.42), vec2(14.58, 13.62), vec2(9.33, 18.84), vec2(1.21, 23.66), vec2(-4.28, 27.64),
    vec2(-9.28, 29.92), vec2(-14.65, 28.24), vec2(-17.81, 23.42), vec2(-18.45, 16.54), vec2(-18.4, 9.36),
    vec2(-17.4, 1.37), vec2(-15.66, -6.4), vec2(-12.37, -13.04), vec2(-6.99, -20.58));
vec2 eval_earOutline(float t) {
    t = clamp(t, 0., 23. - .0001);
    int i = int(t);
    return cubic(earOutline[max(0, i - 1)], earOutline[i], earOutline[i + 1], earOutline[min(23, i + 2)],
                 t - i);
}
vec3 ear(float side, float u, float v) {
    float r = sin(pi * v), front = cos(pi * v);
    vec2 pt = r * eval_earOutline(1. + 21. * u);
    float b = pt.x, h = pt.y;
    float y = 19.26 + 1.008 * h + .012 * side + .41 * sin(.14 * b);
    float z = -88.76 - b + 2.11 * side + .054 * h;
    float base = 72.34 + .237 * b - .029 * h - 1.22 * sq(h / 29.2) + 1.32 * side;
    float edge = 1. - S(10., 21., h - .62 * b);
    float distance = (1. - r) * length(pt);

    float helix = 7.1 * g((distance - 2.13) / 2.18) * edge * S(-11.6, -3.4, b - .23 * h) * S(.34, .71, r);
    float crus = 2.83 * bell((b + 2.13) / 6.64, (h + 9.02 - .997 * b - .028 * b * b) / 2.81);
    float bowl = bell((b + 4.38) / 6.18, (h - 1.95 - .45 * b) / 8.17);
    float shaft = 4.97 - .013 * sq(h + 3.11) - .086 * h;
    float anti = 6.67 * bell((b - shaft) / 4.81, (h + 4.46) / 13.66)
                 + 2.02 * bell((b - 6.31 - .31 * (h + 13.82)) / 3.72, (h + 14.52) / 5.92)
                 + 2.76 * bell((h + 15.19 - .52 * (b + 2.96)) / 2.36, (b - 1.22) / 5.22);
    float under = 3.13 * bell((h - 10.97 + .68 * b + .049 * b * b) / 3.03, (b + 1.26) / 6.91);
    float branch = bell((b + 1.65) / 4.64, (h + 18.58 - .22 * b) / 3.61);
    float trag = 5.8 * bell((b + 12.37 - .13 * h) / 2.93, (h - 2.24) / 5.39);
    float antitragus = 5.95 * bell((h - 12.66 + .39 * (b + 7.69)) / 3.18, (b + 7.84) / 5.42);
    float lobule = 7.64 * bell((b + 7.91 - .27 * (h - 21.)) / 9.54, (h - 20.79) / 8.27);
    float aperture = 3.47 * bell((b + 9.92 + .13 * h) / 3.14, (h - 5.64) / 4.12);
    float depth = 3.04 + helix * .92 + anti + .96 * crus + .78 * under + 1.05 * trag + .66 * antitragus
                  + lobule - 2.11 * bowl - 1.1 * aperture - 1.02 * branch;
    depth += 1.38 * bell((b + 16.1) / 5.12, (h - 12.8) / 9.2);
    depth += 1.29 * bell((b + 8.2) / 6.12, (h - 15.8) / 6.32);
    depth -= 3.34 * bell((b - 13.49 + .236 * h) / 3.59, (h + 5.) / 12.49);
    depth -= 1.42 * bell((h + 5.64 - .94 * b) / 1.04, (b + 2.44) / 4.01);
    depth -= 1.06 * bell((h - 7.69 + .67 * b) / 1.52, (b + 10.36) / 3.74);
    depth += 4.87 * bell((b + 9.63) / 9.73, (h - 2.1) / 16.3);
    float x = base + (v < .5 ? depth * S(.0, .368, front) : front * (10.48 + 3.65 * g(b / 7.2)));
    x += 2.51 * g((b + 12.04) / 6.19) * g(h / 17.36) + .53 * g((h - 23) / 6.66);
    x -= (3.19 - 2.39 * side) * S(1., 24., h);
    x -= 2.04 * g((b - 18) / 6.76);
    x += 1.18 * bell((b - 8.2) / 5.02, (h + 7.41) / 11.7);
    if (side < 0.) {
        x += 2.78 - 2.74 * S(-6., 9., h);
        z += 1.27;
        y -= 1.35;
        x += 2.16 * bell((b - 13) / 6.8, (h + 11) / 13.7);
        // Roll the outer folds into the cartilage at the back of the rim.
        float crest = 83.63 + .238 * b - .039 * h - 1.94 * sq(h / 29.);
        x -= .76 * log(1. + exp((x - crest) / 1.07));
        x += 7.78 * bell((h + 16.78) / 8.92, (b + .21) / 14.41) * S(.35, .94, r);
        z += 3.91 * bell((h + 8.) / 16.51, (b + .81) / 17.67);
    } else {
        x -= 2.61 * g((h - 1.7) / 16.2) * (1. - S(.0, 12., b));
        x -= 1.06 * g((h - 24.) / 6.);
        x -= 1.38 * bell((b + 12.1) / 6.54, (h + 2.5) / 10.48);
        x += 1.82 * g((h + 14.) / 16.5) * S(-5., 14., b);
        x += 1.44 * S(.53, .97, r) * S(-12., 3., b - .42 * h);
        x -= 2.4 * S(-9., 8., b - .09 * h);
        x -= .16 * S(6., 23., h);
        z += .81 * g((h - 9.16) / 11.3);
        y += 1.56 * S(1., 22., h);
        x += 1.09 * bell((b - 3.1) / 5.53, (h + 22.) / 5.91);
        x -= 1.39 * bell((b + 11.14) / 6.51, (h - 7.29) / 19.3);
        x -= .91 * g((h + 5.66) / 9.21);
        x += 1.14 * g((h + 18.5) / 7.42);
        x += .76 * bell((b + 7.51) / 6.83, (h - 17.74) / 9.24);
        x -= 2.26 * S(4., 16., h) * S(-4., 11., b);
        y += .87 - .085 * min(1.f, b);
        z += 2.83 * S(-1., 16., h);
        x -= .78 * S(14., 23., h);
        x -= 2.38 * bell((b + 6.9) / 9.4, (h - 14.) / 7.2);
        x -= 1.76 * bell((b + 3.7) / 10.1, (h + 10.) / 8.1);
        y += 1.27 - .38 * S(4., 19., h);
        x -= 1.78 * g((h + 1.4) / 20.22) * S(1.4, 11.1, b);
        x -= 1.68 * bell((h - 13.51) / 8.42, (b - 7.6) / 7.1);
        z += 1.83 * bell((b + 8.5) / 10., (h - 16.4) / 14.1);
    }
    if (front > 0) {
        z += .134 * (anti + crus + under) + .074 * helix;
        x += S(.0, .49, front)
             * (1.87 * bell((h + 2.73) / 9.26, (b - 4.31) / 5.22)
                - 2.16 * bell((h - 12.71 + .84 * b) / 2.17, (b - 6.88) / 6.13));
        x +=
            1.46 * S(.0, .51, front) * g((distance - 1.58) / 1.21) * S(.53, .92, r) * S(-7., 5., b - .21 * h);
        float border = 16.7 - .089 * h - .0121 * sq(h + 8.);
        x += S(.0, .49, front)
             * (1.97 * bell((b - border) / 2.46, (h + 7.) / 13.64)
                - 2.7 * bell((b - border + 4.87) / 2.75, (h + 10.31) / 14.91)
                + 1.64 * bell((b + .8) / 4.21, (h + 10.9) / 4.41)
                - 1.68 * bell((h + 14.91 + .94 * b) / 2.16, (b - 2.77) / 6.17)
                + 1.97 * bell((b + 4.2) / 7.63, (h - 9.8 + .4 * b) / 4.54));
        z += S(.0, .49, front)
             * (1.67 * bell((b - 1.1) / 8.11, (h + 8.) / 8.31)
                + 2.14 * bell((b - 8.17) / 4.4, (h - 7.) / 6.1));
        y += S(.0, .49, front) * 1.87 * bell((b - 6.73) / 9.11, (h + 10.1) / 7.9);
        x += 1.41 * bell((distance - 1.17) / 1.61, (b - 7.32) / 11.31) * S(.46, .74, r) * S(.01, .24, front);
    }
    return vec3(side * x, y, z);
}

// The collar follows a measured V at the placket. Both leaves share their
// upper edge with the stand. The coat, body of the shirt and tie run on
// independent surfaces. The shoulders are turned slightly under the head.
// Tailoring. Each chart is lofted between measured rest-space seams.
// The folded points and facing returns have separate thickness and overlap.
const vec3 leftNeck[] =
    vec3[](vec3(-16.502, 156.607, -19.000), vec3(-26.002, 150.757, -29.000), vec3(-35.862, 141.520, -39.000),
           vec3(-45.976, 129.765, -54.000), vec3(-52.560, 118.424, -70.000), vec3(-58.123, 110.003, -96.000),
           vec3(-58.253, 102.162, -143.000));
vec3 eval_leftNeck(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(leftNeck[max(0, i - 1)], leftNeck[i], leftNeck[i + 1], leftNeck[min(6, i + 2)], t - i);
}
const vec3 leftPoint[] =
    vec3[](vec3(-46.741, 189.802, 13.000), vec3(-46.750, 175.157, 3.000), vec3(-47.195, 159.272, -11.000),
           vec3(-48.862, 141.958, -27.000), vec3(-50.365, 131.052, -43.000), vec3(-56.875, 120.056, -81.000),
           vec3(-65.116, 108.229, -127.000));
vec3 eval_leftPoint(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(leftPoint[max(0, i - 1)], leftPoint[i], leftPoint[i + 1], leftPoint[min(6, i + 2)], t - i);
}
const vec3 rightNeck[] =
    vec3[](vec3(-8.323, 156.489, -18.000), vec3(13.219, 146.030, -23.000), vec3(34.079, 133.624, -34.000),
           vec3(53.629, 118.709, -51.000), vec3(63.666, 106.901, -63.000), vec3(64.509, 91.669, -76.000),
           vec3(54.018, 81.819, -114.000));
vec3 eval_rightNeck(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(rightNeck[max(0, i - 1)], rightNeck[i], rightNeck[i + 1], rightNeck[min(6, i + 2)], t - i);
}
const vec3 rightPoint[] =
    vec3[](vec3(43.790, 198.160, 22.000), vec3(54.930, 176.398, 5.000), vec3(65.853, 153.562, -12.000),
           vec3(73.005, 135.264, -34.000), vec3(79.223, 121.974, -59.000), vec3(68.667, 105.559, -83.000),
           vec3(54.136, 89.396, -119.000));
vec3 eval_rightPoint(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(rightPoint[max(0, i - 1)], rightPoint[i], rightPoint[i + 1], rightPoint[min(6, i + 2)],
                 t - i);
}
const vec3 chestFront[] =
    vec3[](vec3(-18.033, 150.407, -51.000), vec3(-16.550, 161.453, -30.000), vec3(-16.226, 172.099, -5.000),
           vec3(-17.557, 186.944, 9.000), vec3(-20.863, 203.824, 18.000), vec3(-24.791, 226.231, 27.000),
           vec3(-27.894, 264.829, 39.000), vec3(-28.042, 312.651, 53.000));
vec3 eval_chestFront(float t) {
    t = clamp(t, 0., 7. - .0001);
    int i = int(t);
    return cubic(chestFront[max(0, i - 1)], chestFront[i], chestFront[i + 1], chestFront[min(7, i + 2)],
                 t - i);
}
const vec3 frontL[] =
    vec3[](vec3(-59.768, 125.481, -85.000), vec3(-58.408, 145.455, -51.000), vec3(-65.931, 166.285, -21.000),
           vec3(-69.315, 187.375, 4.000), vec3(-76.201, 214.387, 22.000), vec3(-84.240, 237.983, 31.000),
           vec3(-97.904, 284.502, 40.000));
vec3 eval_frontL(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(frontL[max(0, i - 1)], frontL[i], frontL[i + 1], frontL[min(6, i + 2)], t - i);
}
const vec3 shoulderL[] = vec3[](vec3(-64.742, 117.544, -112.000), vec3(-77.878, 132.710, -105.000),
                                vec3(-141.188, 156.583, -112.000), vec3(-177.759, 175.499, -109.000),
                                vec3(-198.115, 193.435, -98.000), vec3(-218.160, 239.781, -71.000),
                                vec3(-228.656, 305.131, -46.000));
vec3 eval_shoulderL(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(shoulderL[max(0, i - 1)], shoulderL[i], shoulderL[i + 1], shoulderL[min(6, i + 2)], t - i);
}
const vec3 frontR[] =
    vec3[](vec3(62.078, 104.075, -102.000), vec3(73.966, 124.225, -60.000), vec3(65.983, 148.598, -24.000),
           vec3(58.136, 169.817, 1.000), vec3(45.168, 202.314, 28.000), vec3(27.795, 238.204, 40.000),
           vec3(3.454, 287.795, 56.000));
vec3 eval_frontR(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(frontR[max(0, i - 1)], frontR[i], frontR[i + 1], frontR[min(6, i + 2)], t - i);
}
const vec3 shoulderR[] =
    vec3[](vec3(59.392, 104.453, -125.000), vec3(82.246, 111.759, -112.000), vec3(105.436, 140.819, -106.000),
           vec3(144.844, 159.897, -102.000), vec3(178.570, 181.560, -89.000), vec3(204.470, 241.748, -71.000),
           vec3(209.739, 319.841, -55.000));
vec3 eval_shoulderR(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(shoulderR[max(0, i - 1)], shoulderR[i], shoulderR[i + 1], shoulderR[min(6, i + 2)], t - i);
}
const vec3 notchL[] =
    vec3[](vec3(-56.023, 118.901, -87.000), vec3(-60.471, 124.064, -77.000), vec3(-68.924, 132.801, -67.000),
           vec3(-76.033, 140.958, -50.000), vec3(-89.164, 152.505, -33.000), vec3(-97.085, 160.836, -17.000),
           vec3(-92.433, 170.753, -12.000));
vec3 eval_notchL(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(notchL[max(0, i - 1)], notchL[i], notchL[i + 1], notchL[min(6, i + 2)], t - i);
}
const vec3 rollL[] =
    vec3[](vec3(-52.006, 123.991, -76.000), vec3(-50.464, 129.176, -55.000), vec3(-51.681, 140.348, -34.000),
           vec3(-57.656, 154.116, -17.000), vec3(-68.113, 161.654, -8.000), vec3(-81.749, 168.320, -2.000),
           vec3(-89.676, 171.457, -6.000));
vec3 eval_rollL(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(rollL[max(0, i - 1)], rollL[i], rollL[i + 1], rollL[min(6, i + 2)], t - i);
}
const vec3 notchR[] =
    vec3[](vec3(62.455, 102.857, -110.000), vec3(79.526, 106.941, -96.000), vec3(92.319, 121.495, -76.000),
           vec3(112.920, 140.158, -54.000), vec3(115.202, 158.992, -21.000), vec3(117.593, 177.444, 7.000),
           vec3(96.847, 188.400, 23.000));
vec3 eval_notchR(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(notchR[max(0, i - 1)], notchR[i], notchR[i + 1], notchR[min(6, i + 2)], t - i);
}
const vec3 rollR[] =
    vec3[](vec3(70.063, 104.763, -75.000), vec3(79.731, 122.260, -46.000), vec3(76.323, 136.445, -24.000),
           vec3(69.429, 151.936, -6.000), vec3(80.829, 164.740, 11.000), vec3(90.503, 177.518, 21.000),
           vec3(96.847, 188.400, 23.000));
vec3 eval_rollR(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(rollR[max(0, i - 1)], rollR[i], rollR[i + 1], rollR[min(6, i + 2)], t - i);
}
const vec3 lapL[] =
    vec3[](vec3(-52.219, 128.751, -59.000), vec3(-57.860, 154.490, -16.000), vec3(-63.884, 172.152, 1.000),
           vec3(-68.255, 191.358, 16.000), vec3(-72.527, 208.430, 29.000), vec3(-80.494, 233.027, 40.000),
           vec3(-95.413, 279.837, 52.000));
vec3 eval_lapL(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(lapL[max(0, i - 1)], lapL[i], lapL[i + 1], lapL[min(6, i + 2)], t - i);
}
const vec3 tipL[] =
    vec3[](vec3(-52.219, 128.751, -59.000), vec3(-74.917, 155.322, -25.000), vec3(-85.745, 170.707, -4.000),
           vec3(-85.571, 177.221, 8.000), vec3(-88.792, 197.843, 19.000), vec3(-91.940, 227.340, 35.000),
           vec3(-108.387, 279.162, 47.000));
vec3 eval_tipL(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(tipL[max(0, i - 1)], tipL[i], tipL[i + 1], tipL[min(6, i + 2)], t - i);
}
const vec3 lapR[] =
    vec3[](vec3(79.261, 121.099, -54.000), vec3(72.025, 151.160, -3.000), vec3(65.224, 167.611, 15.000),
           vec3(56.451, 187.902, 29.000), vec3(45.003, 212.331, 42.000), vec3(30.165, 243.352, 53.000),
           vec3(6.566, 287.012, 61.000));
vec3 eval_lapR(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(lapR[max(0, i - 1)], lapR[i], lapR[i + 1], lapR[min(6, i + 2)], t - i);
}
const vec3 tipR[] =
    vec3[](vec3(79.261, 121.099, -54.000), vec3(81.340, 167.579, -2.000), vec3(110.715, 207.754, 19.000),
           vec3(117.893, 215.291, 31.000), vec3(100.126, 236.550, 37.000), vec3(77.102, 260.864, 48.000),
           vec3(45.034, 297.687, 58.000));
vec3 eval_tipR(float t) {
    t = clamp(t, 0., 6. - .0001);
    int i = int(t);
    return cubic(tipR[max(0, i - 1)], tipR[i], tipR[i + 1], tipR[min(6, i + 2)], t - i);
}
const vec3 knotSpine[] =
    vec3[](vec3(-13.042, 159.169, -18.000), vec3(-12.269, 161.123, -14.000), vec3(-11.998, 165.089, -10.000),
           vec3(-11.398, 171.763, -2.000), vec3(-13.891, 177.910, 5.000), vec3(-17.064, 186.703, 15.000),
           vec3(-19.664, 197.104, 24.000), vec3(-19.922, 198.659, 25.000));
vec3 eval_knotSpine(float t) {
    t = clamp(t, 0., 7. - .0001);
    int i = int(t);
    return cubic(knotSpine[max(0, i - 1)], knotSpine[i], knotSpine[i + 1], knotSpine[min(7, i + 2)], t - i);
}
const vec3 tieSpine[] =
    vec3[](vec3(-19.320, 194.246, 25.000), vec3(-19.785, 200.629, 26.000), vec3(-20.370, 211.220, 31.000),
           vec3(-22.334, 230.511, 37.000), vec3(-24.992, 256.543, 43.000), vec3(-24.435, 296.468, 55.000));
vec3 eval_tieSpine(float t) {
    t = clamp(t, 0., 5. - .0001);
    int i = int(t);
    return cubic(tieSpine[max(0, i - 1)], tieSpine[i], tieSpine[i + 1], tieSpine[min(5, i + 2)], t - i);
}

const vec2 knotSection[] = vec2[](vec2(14., 1.), vec2(20., 4.), vec2(21.1, 6.1), vec2(20.4, 7.7),
                                  vec2(18.6, 7.5), vec2(15.2, 7.4), vec2(11.9, 7.2), vec2(10.6, 5.7));
vec2 eval_knotSection(float t) {
    t = clamp(t, 0., 7. - .0001);
    int i = int(t);
    return cubic(knotSection[max(0, i - 1)], knotSection[i], knotSection[i + 1], knotSection[min(7, i + 2)],
                 t - i);
}
const vec2 bladeSection[] = vec2[](vec2(10.2, 2.8), vec2(11.3, 3.6), vec2(15.6, 4.4), vec2(22.3, 4.7),
                                   vec2(26., 5.3), vec2(27., 5.7));
vec2 eval_bladeSection(float t) {
    t = clamp(t, 0., 5. - .0001);
    int i = int(t);
    return cubic(bladeSection[max(0, i - 1)], bladeSection[i], bladeSection[i + 1],
                 bladeSection[min(5, i + 2)], t - i);
}
vec3 collarWing(float side, float u, float v) {
    float t = u * 6.;
    vec3 a = side < 0. ? eval_leftNeck(t) : eval_rightNeck(t);
    vec3 b = side < 0. ? eval_leftPoint(t) : eval_rightPoint(t);
    vec3 p = mix(a, b, v);
    float c = sin(v * pi);
    float turnup = (side < 0. ? 11. : 10.) * g(u / .16) * g((v - .24) / .28);
    p.z += turnup + (2. + 2.1 * g((u - .37) / .26)) * c;
    p.x += side * (.254 * turnup + 1.15 * c);
    p.z -= .43 * g(u / .008) + .35 * g((v - 1.) / .022);
    p.z -= .155 * g((u - .027) / .006) * S(0., .29, v);
    p.z += .46 * c * sin(6. * u + 1.8 * v);
    // The far wing bends into the shirt yoke and returns under the lapel.
    if (side < 0.) {
        float fold = g((t - 3.5) / 1.04) * v;
        p.x -= .66 * fold;
        p.z += fold * 6.3;
        // A diagonal tension fold fans out from the button at the neck.
        float crease = v - .18 - .062 * t;
        p.z += g((t - 1.88) / 1.67) * (.96 * g((crease + .105) / .122) - 1.31 * g((crease - .127) / .169));
        p.z += .89 * g((t - 2.81 + .61 * v) / .36) * v;
    } else {
        p.z += .56 * c * sin(9. * v + 7.4 * u + .36 * sin(6. * u))
               + .92 * g((v - .087 - .157 * u) / .11) * g((u - .54) / .35);
    }

    return p;
}
vec3 shirtFront(float x, float v) {
    vec3 p = eval_chestFront(7. * v);
    p.x += x;
    // High yoke behind the foreshortened collar, relieving tension into the front.
    float yoke = S(19., 44., -x) * (1. - S(.0, .29, v));
    p.y -= (16.5 - 10.8 * S(37., 53., -x)) * yoke;
    p.z -= 19.2 * yoke;
    p.x -= 7.7 * yoke;
    p.z -= .86 * g((x + 41. + .17 * (p.y - 163.)) / 3.8) * g((p.y - 160.) / 17.);
    float deflect = x - 24.4 - .87 * sin(.23 * p.y) - 2.1 * sin(.041 * p.y) + .26 * sin(.57 * p.y);
    float strain = p.y - 209. - .145 * x - .00085 * x * x - 1.19 * sin(.11 * x + .1);
    float t = S(150., 186., p.y);
    p.z -= .0057 * x * x;
    float buckle = p.y - 181. - .102 * (x - 32.) - .007 * sq(x - 32.);
    p.z += g((x - 28.) / 14.) * (3.48 * g((buckle - 3.) / 4.4) - 1.82 * g((buckle + 2.) / 6.7));
    p.z += 1.42 * g((p.y - 183. + .13 * (x + 36.)) / 5.9) * g((x + 37.) / 14.2);
    p.z -= 4.5 * g(x / 28.) * g((p.y - 172.) / 17.);
    p.z += 3.5 * g((x + 45.) / 10.) * g((p.y - 167.) / 19.);
    p.z += t * (1.51 * g((deflect + 2.) / 3.4) - 1.26 * g((deflect - 2.2) / 3.2));
    p.z += t * (1.3 * g((strain + 6.) / 8.) - 1.47 * g((strain - 1.5) / 6.6)) * g((x + 24.) / 53.);
    p.z += t * (2.76 * g((strain + 6.6) / 5.8) - 1.67 * g(strain / 9.1)) * g((x + 22.) / 65.);
    p.z +=
        t * (3.04 * g((x - 42. + .46 * (p.y - 192.)) / 9.) - 1.83 * g((x - 52. + .57 * (p.y - 193.)) / 7.));
    p.z +=
        t * (1.31 * g((x - 41. + .35 * (p.y - 200.)) / 6.5) - 1.47 * g((x - 52. + .32 * (p.y - 200.)) / 6.4));
    p.z += t * (2.13 * g((x + 49. + .05 * (p.y - 200.)) / 6.5) + .57 * sin(x * .19 + .031 * p.y));
    p.z +=
        t * (.51 * g((deflect + 1.) / 1.69) - .31 * g((deflect - 1.) / .72) + .48 * g((deflect + 7.5) / 2.9));
    return p;
}
vec3 lapel(float side, float u, float v) {
    float t = 6. * v;
    vec3 a = side < 0. ? eval_lapL(t) : eval_lapR(t);
    vec3 b = side < 0. ? eval_tipL(t) : eval_tipR(t);
    if (side > 0.) {
        if (t > 2. && t <= 3.)
            b = mix(b, mix(tipR[2], tipR[3], t - 2.), S(2., 2.87, t));
        if (t > 3. && t <= 4.)
            b = mix(b, mix(tipR[3], tipR[4], t - 3.), 1. - S(3., 4., t));
    }
    vec3 p = mix(a, b, u);
    float span = length(b - a);
    float edge = (1. - u) * span;
    p.z += S(0., 24., span)
           * (3.3 * sin(u * pi) + 2.79 * g((u - .16) / .18) - 1.63 * g(u / .041) - 1.12 * g(edge / 1.04)
              - .107 * g((edge - 3.1) / .43));
    return p;
}
vec2 keyhole(vec3 p) {
    return turn(p.xy - vec2(88.64, 215.42), -.73);
}

// A pair of tapered fluid surfaces laid over the two rims of each eye.
// A cross-section curls from the globe to the flesh. Material is most visible
// in grazing light where the surface tangent faces the flash or room light.
// Each upper and lower lid is swept out in an annulus, independently
// overlapping the anterior eye, then returning flush into the orbital bed.
float socketSurface(float x, float y) {
    vec4 r = eval_calvarium((y + 122.) * .1);
    float c = sqrt(max(0.f, 1. - sq(x / r.y)));
    float z = -83. + c * (r.w + 83.);
    return face(x, y, z, r.y, r.w, false);
}
vec3 lidShell(float side, float u, bool lower, float v) {
    float a0 = pi * (1. - u);
    float cs = cos(a0), ss = (u <= 0. || u >= 1.) ? 0. : sin(a0);
    vec2 b = spanEye(side);
    float x0 = side * mix(b.x, b.y, .5 + .5 * cs);
    vec2 line = lids(x0);
    float y0 = lower ? line.y : line.x;
    float E = eyeZ(x0, y0);
    // Roll from the concealed conjunctival side around the free edge.
    float front = S(.0, .146, v);
    float d = max(0.f, (v - .097) * 15.17);
    // A wider overlap at the upper hood carries the surfacePatch beyond
    // the edge of the recess before it merges with the brow pad.
    float overlap = lower ? 0.f : 3.11 * S(.0, .75, ss);
    d += overlap * S(9.1, 13.71, d);
    float width = d - .125 * g((v - .103) / .05) + .15 * (1. - front);
    float xx = x0 + side * cs * width * .955;
    float yy = y0 + (lower ? 1. : -1.) * ss * width;
    float outer = socketSurface(xx, yy);
    float h = ss * ss;
    float w = 1. - S(.62, .998, abs(cs));
    float rise = lower ? .98 + .17 * g((cs - .21) / .43) : 1.19 + .17 * g((cs + .21) / .44);
    float lipNoise = N(vec3(.41 * x0, .21 * y0, side));
    rise += .14 * lipNoise;
    float z = E + front * (mix(1.07f, rise, h) * (.43 + .57 * h) + .44) - .36;
    float lidRise = .79 * g((d - 1.56) / 1.21) + 2.43 * S(.28, 4.46, d);
    float hood = 1.11 * S(.0, 1.53, d) + 3.96 * S(1.26, 9.81, d);
    hood += 1.06 * S(.83, 4.91, d) * g((cs - .17) / .81);
    float mound = mix(1.11 * S(.26, 3.7, d), lower ? lidRise : hood, S(.0, .64, ss));
    z += mound * (.31 + .69 * h) * S(.0, .81, d);
    float lift = (.41 + .27 * g((cs + .41) / .41)) * g((d - 4.7) / 2.4) * w;
    z += lift;
    float inner = 1. - S(-.93, -.39, cs);
    float lateral = S(.54, .94, cs);
    float slope = lower ? S(.12, 8.86, d) : S(.12, 12.56, d);
    // A shallower slope under the nasal end avoids a hard break against
    // the side of the bridge in cross light.
    float alpha = mix(slope, S(-.36, 10.15, d), inner);
    alpha = mix(alpha, S(0., 10.2, d), lateral);
    alpha = mix(alpha, 1.f, S(7.19, 10.48, d));
    z = mix(z, outer, alpha);
    // Let the soft compartments of the lid follow the skull where the
    // hood is mobile. Leave the wet margin on its corneal support.
    z += (1. - alpha) * S(.46, 5.77, d) * browRelief(xx, yy);
    z += .44 * inner * g((d - 3.97) / 2.71) * S(.0, 1., d);
    z += .47 * lateral * g((d - 3.17) / 2.71) * S(.0, 1., d);
    float tail = abs(xx) - b.y;
    float flank = yy - (side < 0. ? 3.74 + .56 * tail : 2.31 + .26 * tail);
    float atCorner = g((tail - 2.76) / 4.47) * S(.15, 2.61, d);
    z += atCorner * (1.17 * g((flank + 1.01) / 1.92) - .48 * g((flank - .38) / 1.05));
    float turnIn = 1. - S(.03, .56, ss);
    // The orbicularis carries the outer corner down as it rounds the orbit.
    yy += turnIn * lateral * S(.1, 2.97, d) * (1. - S(3.17, 7.71, d)) * (side < 0. ? .83 : .94);
    z += .27 * ss * ss * g((d - 4.8) / 2.37) * (lower ? .91 : .66);
    if (lower) {
        float roll = side < 0. ? 1.47 + .38 * cs : 1.61 - .28 * cs;
        float edgeFall = ss * S(.0, .16, d) * g((d - .62) / .41);
        z += edgeFall * (.17 + .22 * g((cs - .37) / .42) + .09 * lipNoise);
        z += .53 * g((cs + .31) / .53) * g((d - 2.67) / 1.08) * S(.0, .34, ss);
        yy -= .17 * ss * g((d - .52) / .61) * S(.0, .16, d);
        z += S(.0, .63, ss) * S(.0, .39, d)
             * (.69 * g((d - roll) / 1.15) - .42 * g((d - roll - 1.41) / 1.27) + .19 * g((d - 4.32) / 2.83));
        z += .32 * S(.0, .56, ss) * g((cs - .39) / .59) * g((d - 4.58) / 3.61);
    } else {
        // A small fold-back over the mobile lid. All offsets vanish at
        // the conjunctival rim and at the join with the orbital bed.
        float a = abs(xx);
        float nasal = g((a - 22.6) / 6.61), outside = g((a - 41.33) / 5.91);
        float envelope = S(.0, .49, ss) * S(.09, .97, d) * (1. - S(6.73, 10.47, d));
        // The hood follows its own arch. Its peak lies medial to the
        // highest point of the open eye, most distinctly on the near side.
        float hinge = side < 0. ? -2.46 + .018 * sq(a - 27.) + .32 * g((a - 30.4) / 4.11)
                                : -4.07 + .028 * sq(a - 26.47) + 1.14 * g((a - 31.4) / 4.3);
        hinge += .081 * lipNoise;
        float c = hinge - yy;
        float tuck = side < 0. ? .051 + .33 * nasal + .59 * outside : .09 + 1.08 * nasal + .37 * outside;
        float ledge = side < 0. ? .07 + .58 * outside : .18 + .46 * nasal + .41 * outside;
        z += envelope
             * (.07 * g((c + 1.01) / 1.24) - tuck * g(c / .71) + ledge * g((c - 1.34) / 2.19)
                + .24 * g((c - 3.6) / 2.91));
        yy += envelope * (.184 + .16 * outside) * g((c - .86) / 1.12);
    }
    // Near-tangent contact with the skull bed. The common area is
    // wider than a grid interval on both independently sampled patches.
    float touch = d - overlap;
    z += .019 - .037 * S(10.72, 13.57, touch);
    z += orbitalPads(xx, yy);
    return transverse(vec3(xx, yy, z));
}
vec3 wardrobe(int id, float u, float v) {
    float side = ((id & 1) != 0) ? -1. : 1.;
    if (id == 20)
        return shirtFront((u * 2. - 1.) * mix(53., 98., S(.051, .46, v)), v);
    if (id == 21 || id == 22) {
        vec3 a = side < 0. ? eval_frontL(6. * v) : eval_frontR(6. * v);
        vec3 b = side < 0. ? eval_shoulderL(6. * v) : eval_shoulderR(6. * v);
        vec3 p = mix(a, b, u);
        float w = p.x - side * (146. + .097 * (p.y - 191.));
        p.z += sin(pi * u) * (16. * S(.0, .45, v) + 1.33 * sin(5. * v + 2.3));
        p.z += S(.17, .47, v)
               * (.96 * sin(.18 * w + .037 * p.y) + 3.42 * g((w - 4.) / 4.7) - 1.43 * g(w / 1.21));
        return p;
    }
    if (id == 23 || id == 24)
        return collarWing(side, u, v);
    if (id == 31 || id == 32) {
        vec3 p = collarWing(side, 0., v);
        p.z -= 1.51 * u;
        p.x += side * .33 * u;
        return p;
    }
    if (id == 33) {
        vec3 p = mix(collarWing(-1., .057, 0.), collarWing(1., .059, 0.), u);
        p.y += v * 13. + .29 + 3.33 * (1. - sqrt(.009 + sq(2. * u - 1.)));
        p.z += v * 6.5 - 2.28;
        return p;
    }
    if (id == 25 || id == 26) {
        vec3 a = side < 0. ? eval_notchL(6. * u) : eval_notchR(6. * u);
        vec3 b = side < 0. ? eval_rollL(6. * u) : eval_rollR(6. * u);
        vec3 p = mix(a, b, v);
        if (side > 0.) {
            float f = 6. * u;
            if (f > 4. && f < 5.)
                a = mix(notchR[4], notchR[5], f - 4.);
            if (f >= 5.) {
                a = mix(notchR[5], notchR[6], f - 5.);
                a.y -= 1.57 * sin(pi * (f - 5.));
            }
            p = mix(a, b, v);
            p.z += 1.81 * g((f - 5.3) / .82) * sin(pi * v) - 8.02 * g((f - 4.4) / 1.02) * v;
        }
        p.z += S(.0, 18., length(b - a)) * (2.5 * sin(v * pi) - .59 * g(v / .067) - .83 * g((v - 1.) / .053));
        return p;
    }
    if (id == 27 || id == 28)
        return lapel(side, u, v);
    if (id == 34 || id == 35) {
        vec3 p = lapel(-side, 1., v);
        p.z -= 2.71 * u;
        p.x += side * .33 * u;
        return p;
    }
    if (id == 36) {
        vec3 p = collarWing(1., u, 1.);
        p.z -= v * 1.17;
        return p;
    }
    // Broad end folded through a compact knot, then pinched at the dimple.
    bool knot = id == 29;
    vec3 p = knot ? eval_knotSpine(7. * v) : eval_tieSpine(5. * v);
    vec2 radii = knot ? eval_knotSection(7. * v) : eval_bladeSection(5. * v);
    float x = sin(u * 2. * pi), z = cos(u * 2. * pi);
    p.x += x * radii.x;
    p.z += z * radii.y;
    if (knot) {
        p.y += x * mix(-.31, 1.86, v) + .415 * z;
        p.z +=
            max(z, 0.f)
            * (1.42 * g((x + .34 + .26 * v) / .31) - 1.56 * g((x - .49) / .24) + 1.47 * g((x + .43) / .31));
        p.z -= 1.23 * g((1. - v) / .028);
        p.x += 1.9 * g((v - .519) / .24) + .8 * g((v - .66) / .18);
        p.z += max(z, 0.f) * (.68 * g((x + .11) / .446) - .67 * g((x - .74 + .24 * v) / .36));
    } else {
        // Bury the head of the blade inside the wrap. Its front emerges below the knot.
        p.z -= 3.35 * (1. - S(.014, .161, v));
        p.x -= .46 * (1. - S(.014, .22, v));
        p.z += max(z, 0.f) * g((v - .211) / .32)
               * (-2.17 * g((x + .06 - .18 * v) / .22) + .83 * g((x + .46) / .19) + .64 * g((x - .42) / .22));
    }
    return p;
}

Vertex surfacePatch(int id, float u, float v) {
    vec3 p = vec3(0);
    if (id == 0) {
        float f = 2 * u - 1;
        p = head(f * (1.33 + 1.81159265 * pow(abs(f), 5.f)), 29 * v);
    } else if (id <= 2) {
        float side = id == 1 ? -1. : 1.;
        vec2 endpoints = spanEye(side);
        float x = side * mix(endpoints.x - 1.34, endpoints.y + 1.34, u);
        vec2 l = lids(x);
        float y = mix(l.x - 1.62, l.y + 1.62, v);
        p = vec3(x, y, eyeZ(x, y));
    } else if (id <= 4)
        p = ear(id == 3 ? -1. : 1., u, v);
    else if (id <= 8)
        p = lidShell(((id & 1) != 0) ? -1. : 1., u, id < 7, v);
    else
        p = wardrobe(id, u, v);
    return Vertex(p, vec4(0), vec4(id, u, v, 0));
}
// Groom charts are in the same rest space as the skin. Each row is one ribbon.
vec3 alongHead(float th, float t, inout vec3 n) {
    vec3 p = head(th, t);
    vec3 a = head(th + .002, t) - p, b = head(th, t + .014) - p;
    n = unit(cross(a, b));
    return p;
}
// Each family has its own guide in scalp coordinates. The initial azimuth
// is measured around the cranium from the midline. Each section is sampled
// on the same loft as the skin. Local clumps have correlated bend and height.
const vec2 templeLine[] =
    vec2[](vec2(.913, .743), vec2(.781, .816), vec2(.631, .857), vec2(.656, .862), vec2(.721, .902),
           vec2(.766, .944), vec2(.798, .971), vec2(.816, 1.018), vec2(.882, 1.039), vec2(.946, 1.163));
vec2 eval_templeLine(float t) {
    t = clamp(t, 0., 9. - .0001);
    int i = int(t);
    return cubic(templeLine[max(0, i - 1)], templeLine[i], templeLine[i + 1], templeLine[min(9, i + 2)],
                 t - i);
}
const vec2 temporalSlope[] =
    vec2[](vec2(-14., 6.6), vec2(-6., 12.3), vec2(2.1, 17.9), vec2(6.1, 28.6), vec2(8.7, 32.4),
           vec2(8.7, 42.8), vec2(9.64, 49.7), vec2(10.61, 31.7), vec2(10.3, 6.2), vec2(6.1, 3.46));
vec2 eval_temporalSlope(float t) {
    t = clamp(t, 0., 9. - .0001);
    int i = int(t);
    return cubic(temporalSlope[max(0, i - 1)], temporalSlope[i], temporalSlope[i + 1],
                 temporalSlope[min(9, i + 2)], t - i);
}
const vec2 temporalVolume[] =
    vec2[](vec2(1.2, 2.9), vec2(1.1, 3.6), vec2(1.6, 5.6), vec2(2.43, 6.9), vec2(2.82, 7.48),
           vec2(3.03, 9.12), vec2(3.22, 9.87), vec2(3.05, 7.12), vec2(2.79, 5.51), vec2(1.7, 3.12));
vec2 eval_temporalVolume(float t) {
    t = clamp(t, 0., 9. - .0001);
    int i = int(t);
    return cubic(temporalVolume[max(0, i - 1)], temporalVolume[i], temporalVolume[i + 1],
                 temporalVolume[min(9, i + 2)], t - i);
}
// Front hairline to the vertex. Two transverse coordinates at the root,
// the forward roll, and the crown. A cubic in the guide direction.
const vec4 combGuide[] =
    vec4[](vec4(-1.00, -61.71, -5.63, -6.41), vec4(-.9, -66.71, -5.13, -5.73),
           vec4(-.8, -68.41, -4.66, -5.61), vec4(-.7, -70.63, -4.4, -5.11), vec4(-.6, -72.71, -4.01, -4.87),
           vec4(-.5, -73.22, -3.47, -4.63), vec4(-.4, -73.04, -3.14, -4.41), vec4(-.3, -72.47, -2.91, -4.23),
           vec4(-.2, -72.13, -2.38, -3.87), vec4(-.1, -67.31, -1.63, -3.16), vec4(0., -69.83, -1.01, -2.63),
           vec4(.1, -72.61, -.51, -1.84), vec4(.2, -72.44, .21, -.97), vec4(.3, -73.17, 1.16, .19),
           vec4(.4, -74.14, 2.13, 1.66), vec4(.5, -74.68, 3.01, 2.94), vec4(.6, -72.63, 3.86, 4.18),
           vec4(.7, -69.93, 4.47, 5.16), vec4(.8, -63.71, 5.41, 6.26), vec4(.9, -58.91, 6.31, 7.13));
vec4 eval_combGuide(float t) {
    t = clamp(t, 0., 19. - .0001);
    int i = int(t);
    return cubic(combGuide[max(0, i - 1)], combGuide[i], combGuide[i + 1], combGuide[min(19, i + 2)], t - i);
}
// Loose surface locks. Each group has six control points in head space
// (millimetres). They thread over and back below the brushed undercoat.
const vec3 surfaceLocks[] = vec3[](
    vec3(38, -79, -25), vec3(45, -81, -26), vec3(52, -82, -34), vec3(59, -85, -49), vec3(62, -83, -68),
    vec3(56, -80, -92), vec3(44, -76, -28), vec3(51, -78, -27), vec3(59, -80, -39), vec3(66, -79, -55),
    vec3(70, -77, -75), vec3(67, -74, -97), vec3(49, -74, -31), vec3(56, -75, -30), vec3(64, -74, -41),
    vec3(71, -72, -56), vec3(75, -71, -76), vec3(68, -69, -99), vec3(52, -71, -31), vec3(59, -70, -30),
    vec3(65, -69, -40), vec3(72, -66, -51), vec3(78, -65, -69), vec3(75, -65, -95), vec3(57, -64, -31),
    vec3(63, -63, -30), vec3(68, -62, -39), vec3(76, -59, -50), vec3(81, -57, -69), vec3(76, -57, -99),
    vec3(60, -58, -33), vec3(65, -57, -30), vec3(70, -54, -39), vec3(78, -50, -53), vec3(84, -48, -72),
    vec3(80, -47, -94), vec3(61, -53, -29), vec3(68, -51, -31), vec3(74, -47, -42), vec3(81, -43, -55),
    vec3(86, -43, -76), vec3(82, -44, -98), vec3(64, -46, -29), vec3(68, -43, -32), vec3(75, -38, -40),
    vec3(82, -34, -55), vec3(87, -31, -74), vec3(83, -32, -96), vec3(65, -41, -31), vec3(71, -37, -32),
    vec3(77, -31, -40), vec3(83, -26, -53), vec3(88, -26, -72), vec3(81, -30, -96), vec3(66, -37, -35),
    vec3(72, -31, -34), vec3(77, -23, -38), vec3(82, -17, -52), vec3(87, -16, -69), vec3(82, -20, -91),
    vec3(68, -32, -36), vec3(73, -25, -34), vec3(76, -17, -38), vec3(81, -12, -51), vec3(86, -13, -69),
    vec3(81, -19, -90), vec3(69, -25, -36), vec3(73, -18, -36), vec3(76, -11, -41), vec3(81, -9, -53),
    vec3(85, -13, -69), vec3(79, -19, -90), vec3(70, -19, -39), vec3(74, -12, -39), vec3(76, -7, -47),
    vec3(80, -6, -55), vec3(85, -12, -68), vec3(80, -17, -91), vec3(-27, -74, -15), vec3(-30, -81, -12),
    vec3(-36, -89, -19), vec3(-41, -95, -34), vec3(-42, -95, -53), vec3(-43, -93, -81), vec3(-17, -74, -12),
    vec3(-20, -81, -9), vec3(-25, -90, -14), vec3(-32, -98, -23), vec3(-36, -101, -42), vec3(-41, -98, -74),
    vec3(-9, -71, -8), vec3(-11, -79, -7), vec3(-16, -88, -10), vec3(-22, -97, -17), vec3(-29, -104, -33),
    vec3(-33, -104, -67), vec3(-3, -72, -8), vec3(-4, -78, -6), vec3(-7, -89, -8), vec3(-13, -98, -17),
    vec3(-19, -106, -31), vec3(-24, -105, -65), vec3(7, -74, -12), vec3(6, -81, -7), vec3(4, -92, -11),
    vec3(-2, -101, -23), vec3(-9, -109, -38), vec3(-16, -106, -73), vec3(14, -76, -13), vec3(13, -83, -9),
    vec3(9, -94, -15), vec3(2, -103, -26), vec3(1, -109, -43), vec3(-8, -106, -79), vec3(21, -75, -16),
    vec3(22, -83, -12), vec3(20, -94, -18), vec3(15, -102, -31), vec3(9, -107, -48), vec3(-1, -105, -78),
    vec3(27, -76, -17), vec3(30, -84, -15), vec3(32, -93, -25), vec3(29, -101, -40), vec3(25, -104, -55),
    vec3(19, -102, -88), vec3(33, -77, -21), vec3(38, -84, -20), vec3(43, -90, -30), vec3(44, -95, -46),
    vec3(43, -98, -62), vec3(38, -97, -88));

float bez(float a, float b, float c, float d, float t) {
    float s = 1. - t;
    return s * s * (s * a + 3. * t * b) + t * t * (3. * s * c + t * d);
}
vec3 facePoint(float x, float y, inout vec3 n) {
    float t = (y + 122.) * .1;
    vec4 r = eval_calvarium(t);
    float theta = asin(clamp(x / r.y, -.999f, .999f));
    if (t > 15.) {
        float lo = 0., hi = 1.23;
        for (int i = 0; i < 10; i++) {
            float mid = (lo + hi) * .5;
            vec3 q = head(sign(x) * mid, t);
            if (abs(q.x) > abs(x))
                hi = mid;
            else
                lo = mid;
        }
        theta = sign(x) * (lo + hi) * .5;
    }
    return alongHead(theta, t, n);
}
struct Lock {
    vec3 p, n;
    float r, pigment;
};
Lock strand(int kind, uint row, float t) {
    uint k = hash(uint(kind) * 7291u + row);
    float a = rand(k), b = rand(k), c = rand(k), e = rand(k), f = rand(k), j = rand(k), h = rand(k),
          l = rand(k);
    float side = ((row & 1) != 0) ? 1. : -1.;
    vec3 n = vec3(0), p = vec3(0);
    float width = .063, shade = b;
    if (kind == 10) {
        if (l >= .152) {
            // Temple locks take the long route above the ear and turn behind it.
            if (l < .489) {
                bool right = l < .708 * .337 + .152;
                float sd = right ? 1. : -1.;
                float lane = -84.51 + 88.11 * a;
                float wave = N(vec3(.143 * lane, sd, 2.66));
                float bundle = N(vec3(.372 * lane, 7.88, sd));
                float sub = N(vec3(1.71 * lane, sd, 2.11));
                float part = N(vec3(.079 * lane, sd, 1.17));
                float y = lane + 1.18 * wave + .61 * bundle + 1.63 * (f - .5);
                float layer = (y + 85.) * .1;
                float channel = .179 * lane + 1.27 * wave + .31 * bundle;
                float centre = round(channel);
                float randLock = N(vec3(centre, 4.1, sd));
                float randLift = N(vec3(centre, .63, sd));
                float ridge = g((channel - centre) * 3.71);
                vec2 roots = eval_templeLine(layer);
                float th = right ? roots.y : roots.x;
                th += .064 * wave + .032 * bundle + .019 * sub + .042 * (j - .5);
                vec2 slope = eval_temporalSlope(layer);
                float fall =
                    (right ? slope.y : slope.x) + 6.71 * wave + 4.74 * bundle + 2.11 * sub + 5.38 * (c - .57);
                float start = pow(b, 1.3f) * (right ? 1.09 : .721);
                float end = .84 + .82 * h + .21 * part;
                float u = start + t * end;
                float progress = sat(u / 1.28);
                float bend = sin(progress * pi);
                float run = th + u;
                run += right ? .041 * g((y + 26.51) / 6.6) - .049 * g((y + 54.11) / 6.21)
                             : -.029 * g((y + 27.) / 16.6);
                run += right ? -.083 * g((y + 39.) / 7.11) + .046 * g((y + 66.71) / 7.61)
                                   - .017 * g((y + 19.1) / 5.61)
                             : -.021 * g((y + 29.) / 21.);
                run += .021 * randLock + .013 * sub;
                if (right)
                    run += .034 * g((y + 53.61) / 7.31) + .032 * g((y + 41.11) / 8.16)
                           - .028 * g((y + 64.97) / 5.16) + .033 * g((y + 17.91) / 6.3);
                float drop = fall * u / (1. + u * 1.08) + bend * (2.3 * part + 1.38 * bundle)
                             + .58 * sin(5.7 * t + f * 6.1) + .93 * (e - .53);
                drop += (right ? 1. : .41)
                        * ((.83 * randLock + 1.2 * part + 1.43 * bundle + .81 * sub) * sin(3.97 * u)
                           + .43 * sin(6.19 * t + 12.71 * randLock + 6.7 * b)
                           + 1.45 * (centre - channel) * S(.0, .31, u));
                if (right) {
                    drop +=
                        (5.36 * g((lane + 34.74) / 11.14) - 1.71 * g((lane + 62.11) / 8.73)) * sin(3.11 * u);
                    drop -= 3.31 * g((lane + 13.) / 9.77) * S(.11, .7, u);
                }
                float height = y + drop + 4.2 * S(.84, 1.61, u);
                if (right) {
                    height += 2.63 * sin(4.1 * u) * S(61., 74., -lane);
                    height += g((y + 40.3) / 19.9) * (4.81 + 2.04 * randLock) * sin(u * 4.61) * g(u / .49);
                    height +=
                        g((y + 32.6) / 17.3) * (1.42 * wave + 1.63 * randLock + 1.29 * sub) * sin(3.62 * u);
                }
                if (right)
                    height += 1.89 * g((y + 49.) / 8.34) * sin(u * 5.41);
                height += right ? 2.12 * g((y + 44.) / 17.91) * sin(3.77 * u + part) : 0.;
                if (right)
                    height += 1.92 * g((y + 33.7) / 8.11) * sin(4.21 * u) * g(u / .44);
                float nearEar = S(-34., -2., y);
                height -= nearEar * ((right ? 2.1 : 6.6) * S(1.16, 1.64, run));
                p = alongHead(sd * run, (height + 122.) * .1, n);
                vec2 lift = eval_temporalVolume((height + 85.) * .1);
                float m = (right ? lift.y : lift.x) + .93 * wave + .75 * bundle + .81 * part + .48 * sub
                          + .36 * sin(4.2 * u + 11. * wave);
                m += (right ? 1. : .44)
                     * (.87 * randLift + .96 * ridge * (.52 + randLock) + .46 * sin(7.6 * u + lane * .62));
                m *= 1. - .117 * g((height + 29.41) / 13.38);
                float push =
                    (.31 + m * (.68 + .42 * e)) * S(.0, .719, u) * S(.0, .26, t) + .95 * sin(t * 3.16);
                float fly = S(.989, 1., j);
                push += fly * (4.27 + 2.56 * sub) * sin(t * pi) + .21 * sin(8.7 * t + 3.8 * h);
                p += n * (push - .36);
                p.x -= sd * (right ? .33 : .21) * S(.37, .88, run) * S(-82., -53., height);
                if (right) {
                    p +=
                        n
                        * (g((height + 20.1) / 12.7) * S(.0, .31, u) * (1.52 + 1.49 * randLift + 1.06 * sub));
                    p += n * (.62 * g((height + 55.) / 11.31) * S(.0, .24, u) * ridge);
                }
                if (!right) {
                    p.x += S(.68, 1.19, run)
                           * (-2.91 * g((height + 71.8) / 10.47) + 1.91 * g((height + 15.) / 19.91));
                } else {
                    p.x += S(1.28, 1.59, run)
                           * (1.64 * g((height + 33.11) / 8.71) - 1.43 * g((height + 21.31) / 6.41)
                              + .6 * g((height + 41.) / 10.3));
                }
                float ear = length((p.yz - vec2(17.51, -88.6)) / vec2(28., 20.91));
                p.x = mix(p.x, clamp(p.x, -65.f, 68.f), 1. - S(.76, 1.036, ear + .034 * sub));
                width = (.029 + .032 * c) * S(.0, .147, t) * (1. - .47 * fly);
                width *= .056 + .944 * S(.0, .254, u - .068 * wave + .079 * sub - .053 * j);
                width *= S(-87., -73., y) * (1. - S(-5.71, 5.83, y + .13 * (p.z + 34.)));
                shade = sat(.286 + .38 * f + .21 * bundle + .11 * wave + .09 * part + .22 * sub
                            + .29 * randLock + .16 * ridge + .18 * randLift);
                width *= .78 + .23 * ridge + .34 * e;
                if (!right)
                    width *= .54 + .46 * S(.0, .39, u);
                // One soft return at the far temple. These strands tuck under
                // the brushed crown, rolling diagonally upward over the temple.
                if (!right && f > .668) {
                    float r = -69.17 + 23.73 * a + 1.74 * bundle + .83 * wave;
                    float th0 = .694 + .14 * a + .044 * part + .091 * (e - .52) + .25 * b;
                    float u0 = t * (.85 + .5 * j);
                    float alpha = th0 + u0;
                    float hy = r - (28.2 + 4.34 * part + 3.36 * c) * u0 + .47 * sin(6.4 * t + 3.1 * j);
                    p = alongHead(-alpha, max(3.02f, (hy + 122.) * .1), n);
                    float swell = (5.1 + 1.12 * e + 1.28 * bundle + 1.13 * wave) * g((hy + 72.16) / 11.31);
                    p += n * (swell * S(.0, .24, t) - .28 + .71 * sin(t * 3.4));
                    p.x += .61 * S(1.24, 1.53, alpha);
                    width = (.033 + .031 * h) * S(.0, .163, t) * S(-92., -81., hy);
                    shade = .18 + .37 * e + .16 * part + .23 * wave;
                }
            } else {
                // Crown, part and widow's peak. The distance over the scalp is
                // independent of where a strand starts within a lock.
                float q = 1.86 * a - .986;
                float group = N(vec3(11.4 * q, 5.93, 2.84));
                float tuft = N(vec3(33.8 * q, 2.66, 1.34));
                float small = N(vec3(107.12 * q, 3.17, 5.2));
                float ridge = N(vec3(6.41 * q, 2.67, .53));
                float fly = S(.988, .999, f);
                float lane = q * 13.27 + 1.07 * group + .62 * ridge + .21 * tuft;
                float core = round(lane);
                float lean = N(vec3(core, 1.86, 8.17));
                float lift = N(vec3(core, 5.64, 2.11));
                float sheen = N(vec3(core, 6.32, 9.71));
                float lock = g((lane - core) * 3.97);
                float root = q + .018 * tuft + .014 * small + .038 * (c - .5) + .018 * lean;
                vec4 ctrl = eval_combGuide(10. + 10. * root);
                float ht = ctrl.y + 1.62 * group + 1.43 * tuft + 1.73 * small + (j - .51) * 5.84;
                ht += 3.14 * g((q + .024) / .124) + 3.33 * g((q - .315) / .146) - 1.41;
                ht += 1.1 * lean + .64 * sin(63. * q + 3.14 * group) + (h - .49) * 4.84
                      + 3.11 * g((q - .395) / .119) + .51 * g((q + .124) / .13) - 2.33 * g((q + .148) / .044);
                ht += 1.73 * g((q + .084) / .164) + 1.29 * g((q - .256) / .217);
                ht -= 1.57 * g((q - .183) / .23) + .38 * g((q + .071) / .133) + .73 * g((q - .412) / .11);
                ht += .76 * g((q + .33) / .14);
                float r0 = .1 * (122. + ht);
                float start = pow(b, 1.18f) * 1.78;
                float u = start + t * (.789 + .82 * h + .17 * tuft);
                float along = min(1.f, u);
                float arc = sin(pi * along);
                float deflect = .26 * group + .089 * tuft + .042 * small + .051 * (e - .5);
                float bank = .87 * g((root + .087) / .256) - .94 * g((root - .301) / .166)
                             + .74 * g((root - .586) / .111);
                bank += .42 * lean + .21 * tuft + .12 * small;
                float x = bez(r0 * sin(root), ctrl.z + deflect + bank,
                              ctrl.w + deflect - .73 * g((root - .134) / .31), ctrl.w + .27 * ridge, along);
                x += .22 * g((root + .137) / .124) * sin(6. * along);
                x += .183 * g((root + .36) / .241) * sin(5.41 * along)
                     + .096 * g((root + .03) / .09) * sin(7.41 * along)
                     - .137 * g((root - .29) / .18) * sin(6.16 * along)
                     + .241 * g((root - .527) / .12) * sin(5.81 * along);
                x += .24 * sin(4.41 * along) * g((root + .48) / .24);
                x += .119 * sin(7.71 * along) * g((root + .031) / .211);
                x += .246 * sin(pi * along * 2.51) * g((root + .11) / .48);
                x += .167 * lean * sin(pi * along * 2.64) + .109 * (core - lane) * sin(pi * along * 1.37)
                     + .073 * (f - .49) * sin(t * 4.18) + .041 * sin(7.61 * t + 8.41 * b);
                float z = r0 * cos(root) * (1. - along);
                z += arc * (.48 * lift + .19 * tuft + .083 * small + .17 * (f - .41));
                x += arc * (.067 * tuft + .044 * small + .108 * ridge + .057 * sin(2.91 * u + group * 4.3));
                if (u > 1.) {
                    float tail = u - 1.;
                    x += tail * (.36 * ridge + .67 * root) + .23 * group * sin(2.3 * tail);
                    z = -tail * (5.19 + 2.42 * tail);
                }
                x += .019 * sin(7.53 * t + f * 6.18) + .061 * (j - .46) * sin(pi * t)
                     + .22 * fly * sin(pi * t);
                float r = length(vec2(x, z));
                float az = atan(x, z);
                p = alongHead(az, clamp(r, .039f, 14.13f), n);
                float corr = N(vec3(39.3 * q, 1.72 * u, 7.11));
                float m = 7.63 + 3.36 * group + 1.94 * tuft + 1.07 * small + 1.81 * ridge + 1.16 * corr;
                m += 1.16 * lock + 1.21 * lift + 1.15 * sin(q * 41. + 5.16 * u + 1.71 * ridge)
                     + .44 * sin(u * 11.1 + 4.13 * lean);
                m *= 1. - .54 * S(.41, .79, abs(q));
                m += .64 * sin(u * 5.2 + q * 5.11);
                float depth = S(.0, .416, u) * S(.0, .258, t);
                m *= 1. - .45 * S(.67, .919, q);
                float push = (m * (.69 + .47 * e) + .73) * depth;
                push += .67 * sin(t * pi) + .36 * sin(6.1 * t + 5.66 * f)
                        + fly * (4.97 + 3.11 * tuft) * sin(t * pi);
                p += n * (push - .41);
                p.y -= 1.41 * g((p.x + 17.) / 16.) * g((p.y + 102.) / 12.);
                p.y += 6.18 * S(-1., 26., p.x) * g((p.y + 102.) / 15.21);
                p.x += 9.61 * S(34., 57., -p.x) * g((p.y + 86.9) / 10.46);
                p.x -= 3.49 * S(41., 64., p.x) * g((p.y + 84.) / 11.6);
                p.y += 1.31 * g((p.x + 47.) / 11.4) * g((p.y + 100.) / 10.3);
                p.x += 2.16 * g((p.x + 46.7) / 7.21) * g((p.y + 98.) / 6.);
                p.x += 1.32 * g((p.x + 58.) / 8.21) * g((p.y + 92.) / 6.);
                p.y -= 2.48 * g((p.x - 52.) / 11.7) * g((p.y + 94.1) / 10.41);
                p.x += 1.68 * g((p.x + 51.83) / 5.61) * g((p.y + 98.) / 5.7);
                p.y -= 1.67 * g((p.x + 29.41) / 6.93) * g((p.y + 103.1) / 8.4);
                p.y += .99 * g((p.x - 18.) / 13.) * g((p.y + 109.) / 11.2);
                p.y += 1.63 * g((p.x + 5.) / 13.9) * g((p.y + 113.) / 9.4);
                p.y += g((p.y + 109.) / 9.37)
                       * (.78 * tuft + 1.41 * lift + .91 * ridge + 1.25 * g((p.x + 1.77) / 3.3)
                          - 1.19 * g((p.x - 11.2) / 5.39));
                p.x -= 1.06 * g((p.x + 52.) / 7.41) * g((p.y + 95.11) / 7.38);
                p.x -= 1.01 * g((p.x + 56.) / 7.11) * g((p.y + 91.41) / 6.31);
                p.y -= .66 * g((p.x + 39.) / 9.22) * g((p.y + 104.) / 8.6);
                width = (.031 + .029 * c) * (1. - .57 * fly) * S(.0, .173, t);
                width *= .022 + .978 * S(.022, .349, u + .076 * small + .052 * tuft - .063 * j);
                width *= 1. - .83 * g((q - .77) / .174) * g((u - .15) / .39);
                width *= 1. - .99 * S(.604, .784, q);
                width *= 1. - .32 * S(.57, .88, abs(q));
                width *= (1. - S(.787, .96, abs(q))) * (1. - S(1.94, 2.49, u));
                shade = sat(.239 + .41 * j + .22 * tuft + .36 * group + .24 * small + .13 * corr + .23 * ridge
                            + .31 * sheen + .143 * lock);
                width *= .84 + .14 * lock + .29 * h;
            }
        } else {
            float u = a * 2. - 1.;
            float a1 = N(vec3(33. * a, 2.39, 1.31)), a2 = N(vec3(49. * a, 4.42, 3.22)),
                  a3 = N(vec3(23. * a, 1.11, 5.34));
            {
                // The occipital hair takes a different path from the sweep above the ear.
                float start = 1.62 + 1.34 * pow(a, 1.48f);
                float h0 = 9.71 + 6.38 * b;
                float gamma = h0 + (6.8 + 2.4 * j) * t;
                float phase = S(10., 19., gamma);
                float th = side * mix(start, 2.85 + .26 * (a - .5), phase * .67);
                th += .126 * side * sin(4. * a + 1.71 * t) + .045 * sin(1.3 * u + 12.7 * a + 4.06 * t)
                      + .028 * (c - .5);
                vec3 norm = vec3(0);
                p = alongHead(th, min(gamma, 18.2f), norm);
                n = norm;
                float excess = max(0.f, gamma - 18.2);

                float wave = sin(31. * a + 2.64 * t);
                p += n * ((6.8 + 3.75 * e + .76 * wave + 1.6 * sin(83. * a)) * S(.0, .23, t) - .81);
                p.x += side * (3.2 + 1.3 * wave) * S(11., 17., gamma);
                p.z -= S(13., 18.6, gamma) * (4.81 + 4.44 * f);
                p += excess * vec3(side * (-1.87 + 2.41 * c), 3.87 + 3.51 * j, -.33 - 1.08 * f);
                float recess = 1. - S(.73, 1.07, length((p.yz - vec2(18., -93.)) / vec2(32.1, 23.4)));
                p.x *= 1. - .125 * recess;
                p.x += side * 6.21 * g((p.z + 117.) / 11.4) * g((p.y - 24.) / 17.2);
                p.x *= 1. - .117 * (1. - S(.82, 1.09, length((p.yz - vec2(15., -91.)) / vec2(32.9, 23.71))));
                p +=
                    vec3(side * (.82 + 2.96 * j), 1.61, 1.71) * g((p.y - 39.) / 18.) * g((p.z + 113.) / 12.2);
                shade = sat(.31 * e + .16 * b + .39 * h + .13 * wave);
                width = (.044 + .049 * f) * (1. - S(18.4, 21.5, gamma));
            }

            float fringe = S(23., 59., p.y) * (1. - S(-154., -98., p.z));
            p.x += sign(p.x) * (.73 + 4.73 * h) * fringe;
            p.z -= fringe * (1.61 + 5.61 * e);
            float clearance = length((p.yz - vec2(17.5, -87.9)) / vec2(28.76, 21.2));
            p.x = mix(p.x, clamp(p.x, -65.f, 68.f), 1. - S(.78, 1.029, clearance + .047 * N(p * .36)));
            if (p.y > 7. && p.z < -105.) {
                float slope = S(9., 63., p.y) * S(103., 146., -p.z);
                p.x += sign(p.x) * slope * (4.46 + 1.71 * h);
                p.y -= slope * (2.87 + 5.43 * f);
                width *= 1. - .86 * S(48., 81., p.y) * sat(.71 + .44 * sin(u * 25.) + .34 * e);
                p.y += slope * (1.8 * a1 + 1.53 * e + 2.14 * sin(18.4 * u) + .78 * sin(56. * u));
                p.z -= slope * (2.8 * sin(37. * u) + .84 * cos(76.5 * u) + 2.24 * c);
                p.x *= 1. - .083 * g((p.y - 36.) / 18.9) * S(106., 129., -p.z);
                float pinch = S(33., 76., p.y) * S(96., 141., -p.z);
                float open = S(.69, .97, h);
                p.z += pinch * (17.3 - 13.3 * open + 1.41 * sin(a * 59.) + 1.43 * a3);
                p.x += pinch * sign(p.x) * (2.36 + 4.63 * open);
                p.y += pinch * (2.71 * open + 1.89 * a2 + 3.6 * sin(a * 33.));
                width *= 1. - .88 * pinch * (1. - open);
                float tuft = sin(57. * u) + .67 * sin(93. * u + 1.45 * sin(17. * u));
                width *= 1. - S(39., 67., p.y) * (.38 + .58 * S(-.57, 1., tuft));
                p.z += S(44., 68., p.y) * (4.62 * tuft + 5.41);
                p.y += pinch * 2.41 * tuft;
            }

            if (p.x > 0.) {
                p.x -= S(87., 119., -p.z) * (10.11 * S(-4., 34., p.y) + 2.84 * g((p.y - 24.) / 18.1));
            }
        }
        p.x -= S(82., 121., -p.z) * S(-6., 22., p.y) * S(45., 72., p.x) * 6.11;
        // Transitional hairs cross the part, corner and temple guides.
        // The first hairs lift from receding corners, the second sweep
        // around the ear. Vary root depth, grouping and curl separately.
        if (l > .949) {
            float curl = N(vec3(29.7 * a, side, 1.7));
            float tuft = N(vec3(14.1 * a, side, 2.17));
            float fly = S(.973, .999, c);
            if (l > .981) {
                // Roll at the hairline. Follow the upper scalp toward the crown
                // with a sideways bow, then enter the dense body of the comb.
                float q = a * 1.02 - .481;
                float r = q + .013 * tuft + .011 * (b - .48);
                vec4 root = eval_combGuide((r + 1.) * 10.);
                float high = root.y + 2.61 * g((r + .036) / .168) - 1.97 * g((r + .11) / .073)
                             + .63 * g((r - .353) / .141);
                high += 1.66 * curl + 1.51 * tuft + 5.41 * (b - .5) + 4.11 * (j - .48);
                float flow = .34 + .48 * f + .14 * tuft;
                float v = t * flow;
                float height = high - 43.91 * v + 11.31 * v * v;
                float dir = r + (.51 * tanh((r - .309) * 8.2) - .21 + .29 * curl + .11 * tuft) * v;
                dir += .062 * g((r + .023) / .154) * sin(7.73 * v) + .027 * sin(6.2 * v + 1.6 * e);
                dir += .06 * v * sin(9.13 * v + 6.21 * tuft);
                p = alongHead(dir, (122. + height) * .1, n);
                p += n * (-.39 + (2.31 + 2.99 * h + 1.14 * curl + 1.29 * tuft + fly * 4.1) * sin(3.02 * t));
                width = (.011 + .019 * e) * S(.0, .32, t) * (.21 + .69 * h + .22 * c);
                shade = sat(.234 + .496 * j + .237 * curl + .24 * tuft);
            } else if (l > .966) {
                // Right temple. An almost level sweep near the high corner
                // drops as it reaches the edge of the sideburn.
                float high = -76.31 + 69.42 * a + 1.17 * curl;
                float root = eval_templeLine((high + 85.) * .1).y - .033 * g((high + 71.) / 9.66)
                             - .071 * g((high + 41.) / 5.74) + .017;
                float ph = root + .13 * (b - .49) + .049 * tuft;
                float v = (.84 + .33 * f) * t;
                float bend =
                    11.7 + 13.81 * S(-71., -59., high) + 31.7 * g((high + 37.61) / 14.31) + 9.72 * tuft;
                float height =
                    high + bend * v / (1. + v * 1.08) + 1.04 * sin(3.81 * v + 2.23 * e) + 3.21 * curl * v;
                height += 5.61 * g((high + 37.) / 7.3) * sin(v * 4.54);
                p = alongHead(ph + v, (height + 122.) * .1, n);
                float k = 2.63 + 5.23 * h + 1.44 * curl + 1.72 * g((high + 33.) / 9.43);
                p += n * (-.38 + (k + fly * 2.76) * sin(2.87 * t));
                width = (.014 + .026 * e) * S(.0, .26, t) * (.59 + .51 * curl + .28 * f) * S(-79., -68., high)
                        * (1. - S(-22., -6., high));
                shade = sat(.21 + .48 * j + .27 * curl + .27 * tuft);
            } else {
                // Far temple, swept in the opposite direction under the crown.
                float high = -73.98 + 63.13 * a + 1.63 * curl;
                float ph = .741 + .183 * a + .031 * tuft + .23 * (b - .66);
                float v = t * (.59 + .67 * j);
                float yy = high - (15.41 + 17.22 * f + 2.73 * tuft) * v + 1.8 * sin(5.2 * v + 1.46 * e);
                p = alongHead(-ph - v, max(2.61f, (yy + 122.) * .1), n);
                float k = 2.4 + 2.61 * h + .78 * curl + 3.91 * g((yy + 83.) / 10.73);
                p += n * (-.31 + (k + fly * 2.86) * sin(2.86 * t));
                width = (.031 + .033 * e) * S(.0, .24, t) * S(-98., -85., yy);
                shade = sat(.169 + .53 * j + .24 * curl + .17 * tuft);
            }
        }
        if (l > .897 && l < .949) {
            float bundle = a * 22.;
            int i = min(21, int(bundle));
            bool top = i >= 13;
            float q = fract(bundle) - .5;
            float curl = N(vec3(bundle * 4.1, 3.1, 4.2));
            float recess = N(vec3(bundle * 9.7, 2.1, 3.2));
            float v = .39 * b + t * (3.85 + .64 * c + .13 * curl);
            int k = clamp(int(v), 0, 4);
            p = cubic(surfaceLocks[6 * i + max(0, k - 1)], surfaceLocks[6 * i + k],
                      surfaceLocks[6 * i + k + 1], surfaceLocks[6 * i + min(k + 2, 5)], v - k);
            n = unit((p + vec3(0, 8., 78.)) * vec3(1.13, .84, 1.));
            vec3 axis = top ? vec3(1, 0, 0) : vec3(0, 1, 0);
            axis = unit(axis - dot(n, axis) * n);
            float flight = sin(3.14159 * t);
            float sprig = S(.975, 1., c);
            float offset = q * (top ? 9.1 : 7.3) + 1.23 * curl + .66 * recess + 1.34 * (f - .5);
            offset += .39 * sin(2.39 * v + 3.74 * curl) + .14 * sin(5.43 * v + 5.82 * e);
            offset += flight * (1.32 * curl + 2.28 * (b - .49) + sprig * 3.21);
            float depth = 1.09 * recess + .58 * curl + .24 * sin(v * 3.1 + 1.81 * curl) + 1.63 * (j - .51);
            if (top) {
                p.x -= 1.74 * sin(1.26 * v) * S(1., 2.6, v) * S(20.4, 26., 37. - float(i));
                p.x -= 3.39 * S(1., 3.13, v) * (1. - S(18., 21., float(i)));
                depth -= .73 * S(1.9, 3., v);
            } else {
                float lower = S(6., 10., float(i));
                p.y += 2.94 * sin(1.31 * v) * g((float(i) - 4.3) / 2.43);
                p.y += 1.49 * sin(1.54 * v) * g((float(i) - 7.61) / 1.29);
                p.z -= lower * .52;
                p.x += lower * (.48 + .37 * recess) * g((v - 1.21) / .87);
                depth += .31 * g((float(i) - 4.3) / 3.43);
            }
            p += axis * offset + n * (depth + sprig * 3.71 * flight - 1.71 * (1. - S(.0, .61, v)));
            width = (.019 + .021 * h) * S(.0, .21, t) * (.71 + .5 * curl + .35 * recess);
            width *= top ? .64 : .91;
            shade = sat(.21 + .23 * recess + .25 * curl + .49 * e + .15 * sin(17.71 * bundle) + .09 * sprig);
            if (!top)
                shade *= 1. - .19 * g((float(i) - 8.9) / 1.49);
            if ((i == 15 || i == 17 || i == 20 || i == 6 || i == 4) && abs(q - .095) < .109)
                shade = sat(.19 + 1.04 * shade);
        }
    } else if (kind == 11) {
        // Separate the central tuft, cheek stubble and the dark band over the ramus.
        // Density follows the attachment point on the jaw, independent of the
        // length or waviness of the individual whisker.
        float th = side * a * 1.67;
        float z = abs(th);
        float start = 77.8 + 3.94 * g((z - .216) / .096) - 1.31 * g((z - .082) / .059)
                      - 46.87 * S(.32, 1.38, z) - 4.86 * h + 2.67 * sin(24 * th) + 1.42 * side;
        float y = mix(start, 108.1f, b);
        float param = y < 98 ? (y + 122) * .1 : 22. + (y - 98) * .172;
        p = alongHead(th, param, n);
        vec3 root = p;
        float kx = abs(p.x);
        float irregular = N(p * .125) + .52 * N(p * .35) + .17 * N(p * .75);
        float center = 1. - S(19., 45., kx);
        float st = g((kx - 3.64) / 8.39) * g((y - 79.3) / 8.61);
        float channel = bell((kx - 18.4) / 7.06, (y - 76.38) / 10.39);
        float boundary = 82.1 + 13.61 * g((p.z + 14.3) / 16.83) + .67 * min(0.f, p.z + 22.78)
                         - .11 * max(0.f, kx - 39.4) - 2.81 * sin(th * 9.);
        float along = sat((-p.z - 9.1) / 66.);
        float signedY = y - boundary + 9.71 * irregular;
        float band = S(-7.6, 7.87, signedY);
        float clump = N(p * vec3(.23, .11, .194) + vec3(0, 0, 3.6));
        float noise = N(p * .081);
        float tuft = bell((kx - 28.6) / 7.61, (y - 83.) / 14.1);
        float cover = .124 + .344 * band + .61 * g((y - 88.3) / 12.1) * center + .78 * st + .52 * irregular
                      - .51 * channel;
        cover += .26 * bell((kx - 11.62) / 8.51, (y - 80.) / 8.1);
        cover += .63 * bell((kx - 24.23) / 7.91, (y - 83.41) / 10.87);
        cover += .38 * bell((kx - 30.1) / 8.11, (y - 83.41) / 12.87);
        if (side < 0.)
            cover += .64 * bell((kx - 43.) / 9.71, (y - 81.4) / 6.61);
        cover *= 1. - .88 * S(21., 43., -p.z) * S(82., 103., y);
        cover *= S(-87., -56., p.z - .51 * max(0.f, y - 61.) + 9.4 * irregular);
        cover *= .81 + .71 * clump + .46 * noise;
        cover += .144 * bell((p.z + 59.) / 8.82, (y - 62.) / 15.81);
        cover += .31 * bell((p.z + 46.1) / 12.17, (y - 81.) / 14.81);
        cover += .57 * tuft + .24 * bell((kx - 18.53) / 6.8, (y - 85.91) / 8.4);
        cover *= 1. - .74 * S(1.08, 1.49, z) * (1. - S(25., 53., y));
        cover *= 1. - .72 * S(94., 112., y - 4.7 * noise) * (1. - S(-17., 13., p.z));
        float dense = sat(band + .91 * st + .15 * center + tuft);
        float len = mix(1.51 + 4.76 * c, 3.63 + 7.51 * c + 2.21 * e, dense) * (1. - .32 * S(37., 62., kx));
        len *= 1. - .52 * S(91., 108., p.y) * (1. - center);
        len *= 1.03 + .44 * clump + .26 * noise;
        len *= 1. - .59 * S(56., 69., kx) * (1. - S(27., 53., y));
        float beard = side * (-.14 + .036 * z + .17 * sin(th * 39.1) + .63 * (e - .5) + .64 * clump);
        vec3 flow = unit(
            vec3(beard, .87 - .13 * band - .27 * along, -.13 + 1.1 * along + .63 * (j - .5) + .49 * noise));
        vec3 across = unit(cross(flow, n) + vec3(.01, 0, -.01));
        float wave = sin(6. * h + t * (3.79 + 5.71 * f)) - sin(6. * h);
        p += len * t * (flow * (.91 - .17 * band) + n * (.164 + .36 * j + .081 * band))
             + len
                   * (across * (.14 * wave + .321 * (h - .5) * t)
                      + n * .084 * sin(t * 7.73) * sin(t * 5.03 + 16. * h))
             - .18 * n;
        float curl = bell(kx / 20., (y - 96.) / 10.8);
        if (side < 0.)
            p.x += 2.43 * t * g((y - 66.1) / 16.17) * S(44., 66., kx);
        p.z += curl * t * (.48 - 3.71 * S(90., 103., root.y));
        p.y += curl * t * (2.72 + 5.63 * j);
        width = (.028 + .048 * l) * (.84 + .37 * dense);
        width *= 1. - .53 * bell((kx - 18.21) / 7.36, (y - 84.41) / 7.22);
        width *= 1. - .48 * S(51., 66., kx) * g((y - 68.) / 12.8);
        width *= 1. - .57 * S(49., 67., kx) * (1. - S(31., 54., y));
        width *= 1. - (side < 0. ? .19 : .46) * bell((kx - 47.1) / 9.62, (y - 78.43) / 12.99);
        width *= 1. - (side < 0. ? .42 : .63) * bell((kx - 35.1) / 10.68, (y - 80.24) / 13.31);
        width *= 1. - .83 * bell((kx - 47.3) / 11.6, (y - 62.9) / 18.18);
        width *= 1. - .36 * bell((kx - 55.) / 10.3, (y - 91.41) / 14.8);
        if (root.y > 69. && root.z < 3.) {
            float back = S(2., 23., -root.z) * S(73., 90., root.y);
            p.z += back * t * (1.03 + .71 * a);
            p.y += back * t * (1.86 + 2.21 * c);
        }
        if (f > cover || length((root.yz - vec2(16, -91)) / vec2(33, 22)) < 1)
            width = 0;
        shade = sat(.87 * l + .11 * j + .34 * clump + .069 * center);
    } else if (kind == 12) {
        // Lower beard. Some hairs point up onto the projecting chin and some
        // follow the underside of the jaw toward the throat.
        float th = side * pow(a, 1.11f) * 1.32;
        float y = 74. + 68 * b;
        float z = abs(th);
        float param = y < 98 ? (y + 122.) * .1 : 22. + (y - 98) * .17;
        p = alongHead(th, param, n);
        vec3 root = p;

        float grain = N(root * .2) + .59 * N(root * .086);
        float depth = p.z;
        // The beard turns sharply back under the menton, with a second, sparser
        // population on the neck. Long curls are local to the front of the chin.
        float under = S(-6., 13., depth);
        float rise = S(79., 95., p.y + 5. * z);
        float line = 126.31 - 10.42 * under - 26.67 * z * z + 9.42 * grain - 10.42 * g((depth + 2.81) / 7.1);
        float vol = rise * (1. - S(line - 6.61, line + 7.21, p.y));
        float band = S(-78., -32., depth - .26 * (p.y - 104.) + 8.2 * grain);
        float chin = bell((depth - 11.21) / 13.46, (root.y - 96.82) / 12.89);
        float len =
            (3.67 + 7.11 * f + 1.81 * grain + 1.94 * chin) * (1. - .58 * S(112., 133., p.y + 35 * z * z));
        vec3 flow = unit(vec3(.78 * (e - .5) - .15 * side + .33 * grain, 1.1 + .57 * (c - .56) + .11 * chin,
                              .33 + .62 * j + .18 * chin - .64 * S(92., 103., root.y) * chin));
        p += t * (flow + n * .32) * len + sin(t * 6.47 + 13 * h) * vec3(e - .5, b - .5, h - .5) * 2.87 * t;
        p.y += t * (6.62 + 5.97 * c) * chin;
        p.z += t * (.94 + .64 * grain - 2.07 * S(99., 113., p.y)) * chin;
        vec2 arco = p.yz - vec2(97.34, 5.34);
        float rr = length(arco);
        p.yz -= S(-1.6, 9., depth) * t * .91 * max(0.f, rr - 18.29 - 1.11 * grain) * arco / max(rr, .05f);
        width = (.033 + .049 * j) * vol;
        if (l > band * (.57 + .71 * grain + .54 * chin) * vol)
            width = 0;
        float underJaw = S(105., 122., p.y);
        p.y -= 2.87 * g((depth + 3.11) / 7.6) * underJaw;
        p.z -= 3.68 * g((depth + 4.63) / 8.87) * underJaw;
        width *= 1. - .12 * underJaw;
        float tuck = bell((root.z - 1.) / 14., (root.y - 106.) / 11.);
        p.y -= tuck * t * (3.41 + 2.77 * c);
        p.z -= tuck * t * (3.51 + 3.48 * c);
        p.y += 3.12 * t * chin;
        float bound = 110.3 - 5.4 * S(13., 25., p.z) - .75 * min(0.f, p.z + 1.3);
        p.y -= t * .74 * max(0.f, p.y - bound - .84 * grain) * S(-19., -8., p.z);
        p += vec3(1.42 * sin(t * 4.17 + 12. * h), .86 * sin(13. * a + t * 5.1), .66 * cos(a * 16.1 + t * 6.1))
             * underJaw * t;
        shade = sat(.92 * c + .39 * grain);
        // Whiskers under the chin curl towards the throat and then back up.
        // Gradually shorten the growth as it passes the mandibular angle.
        float edge = 131.7 - 12.52 * sq((root.x + 9.1) / 38.) + 2.31 * grain;
        float bed = S(93., 109., root.y) * (1. - S(edge - 5.6, edge + 3.41, root.y));
        if (bed > .0 && l < .84 * bed + .26 * grain) {
            float baseLen = .97 + 6.11 * bed + 5.34 * c + 1.41 * grain;
            vec3 lay = unit(vec3(.69 * (e - .5) - .004 * root.x, .31 + .51 * b + .19 * grain, .98));
            p = root + t * baseLen * (lay + .33 * n) - .31 * n;
            p.y -= t * t * t * baseLen * (.63 + .26 * h);
            p += vec3(1.74 * sin(4.87 * t + 19. * j), .81 * sin(5.45 * t + 13. * h),
                      .92 * cos(4.23 * t + 6.1 * f))
                 * t;
            shade = sat(.91 * j + .08 + grain * .42);
            width = (.068 + .061 * f) * (.71 + .29 * bed);
            if (row % 3 != 0) {
                p.z += t * (5.91 + 3.91 * c);
                p.y += t * t * (2.81 + 3.31 * h);
            }
        }
        width *= 1. - .88 * S(edge - .63, edge + 9.12, root.y);
        float pad = S(86., 112., root.y);
        p.x += pad * t * (4.61 * S(13., 32., -root.x) - 3.11 * S(31., 56., root.x))
               + .64 * pad * t * sin(1.77 * root.x + 3.71 * t + 13. * e);
        p.z += 4.43 * pad * t * S(-57., -19., root.z) * g((root.y - 118.4) / 8.16);
        p.y += pad * t * .46 * sin(4.1 * t + 11.4 * b);
        if (row >= 29700) {
            float az = -.114 + side * (1.039 * pow(a, 1.06f));
            float u = (az + .12) / .91;
            float w = sin(az);
            float bed = 121.04 - 14.43 * u * u + 3.97 * N(vec3(az * 13., 1., 6.42));
            float ht = bed + 13.11 * (b - .61) + 4.16 * (e - .51);
            float chart = ht <= 104.  ? 22. + (ht - 98.) / 6.
                          : ht < 115. ? 23. + (ht - 104.) / 5.5
                          : ht < 123. ? 25. + (ht - 115.) / 8.
                                      : 26. + (ht - 123.) / 16.;
            p = alongHead(az, chart, n);
            vec3 anchor = p;
            float group = N(p * vec3(.141, .27, .16));
            vec3 aim = unit(
                vec3(.77 * (e - .5) - .53 * w + .45 * group, .47 + .51 * h + .53 * group, 1.01 + .33 * j));
            float len = (5.76 + 6.74 * f + 3.36 * group) * (1. - .26 * S(.54, 1.08, abs(u)));
            p += t * len * (aim + .42 * n) - n * .29;
            p.y -= t * t * t * len * (.43 + .54 * j);
            p.z -= t * t * t * len * (.29 + .36 * c);
            p += t
                 * vec3(.91 * sin(5.12 * t + 6.4 * c), 1.11 * sin(8.13 * t + 12. * h),
                        .98 * sin(7.61 * t + 9.1 * c));
            width = (.031 + .046 * l) * (1. - .53 * S(.76, 1., b));
            p.y += t * t * pow(h, 6.f) * (6.79 + 9.1 * e);
            p.x += t * 1.38 * sin(19.82 * az + 6.71 * t + 8.77 * e);
            p.x += t * 3.7 * S(21., 39., -anchor.x);
            shade = sat(.19 + .69 * j + .63 * group);
        } else if (row % 12 == 0) {
            // Finer growth immediately below the lower lip is not continuous
            // with the long whiskers on the chin.
            float mid = 4.61 + side * (.14 + 14.89 * pow(a, 1.18f));
            float sy = 69.76 + 13.46 * b + .21 * sq(mid * .181) + 5.8 * (f - .5) + .71 * sin(mid * .53)
                       + 1.27 * g((mid - 9.1) / 4.46);
            p = facePoint(mid, sy, n);
            vec3 u0 = p;
            float pack = N(p * .29) + .41 * N(p * .52);
            float length0 = (3.16 + 5.38 * e) * (1. + .35 * pack);
            vec3 axis = unit(vec3(.52 * (h - .52) + .14 * side + .37 * pack, 1., .09 + .52 * (c - .49)));
            p += (axis * t + n * (.37 * sin(t * 2.46) + .21 * t)) * length0;
            p += vec3(.68 * sin(t * 4.56 + 16.4 * c), .44 * cos(t * 5.32 + 6.3 * f),
                      .37 * sin(t * 5.62 + 16.6 * l))
                 * t;
            width = (.024 + .037 * h) * (.63 + .43 * c);
            if (j > .369 + pack * .78 + .26 * b + .127 * g((mid - 8.) / 4.61))
                width = 0;
            shade = sat(.71 * l + .18 + c * .044 + .31 * pack);
        }
    } else if (kind == 13) {
        // Paired moustache fans. Offset the two roots and preserve the central cleft.
        float x = side * (.47 + 29.54 * pow(a, 1.16f));
        float ax = abs(x);
        float y = 36.64 + .461 * ax + b * (10.93 - 2.1 * S(6., 24., ax)) + 1.41 * g(x / 6.1) + 3.16 * (c - .5)
                  + 1.62 * N(vec3(x * .24, 0, 3.)) + .31 * side;
        p = facePoint(x + 1.36, y, n);
        p.z -= .13;
        p.y -= 1.31 * g((ax - 6.41) / 4.21);
        vec3 root = p;
        float len = (3.61 + 5.56 * j) * (1. + .031 * side + .19 * N(root * .26));
        vec3 flow = unit(vec3(side
                                  * (-.56 + 1.11 * e + .47 * g((ax - 14.1) / 5.11)
                                     - .236 * g((ax - 8.7) / 3.81) + .21 * N(root * .16)),
                              1., .73 - .77 * a));
        p += len * t * flow + n * (len * (.32 + f * .44) * sin(2.48 * t) - .16)
             + t * vec3(.67 * sin(t * 6.51 + 23 * h), .38 * cos(16 * c + t * 5.7), .58 * sin(t * 6 + 27 * h));
        p.y += t * (1.4 - .69 * side) * g((ax - 7.5) / 5.19) + .41 * (b - .5);
        p.z += .86 * sin(t * pi) * g((ax - 5.) / 4.61);
        float edge = S(12., 19., ax);
        p.y -= edge * (1.11 + .29 * side) * S(53., 60., p.y);
        p.x += 1.61 * side * S(14., 24., ax) * S(51., 58., p.y);
        p.y += t * (.87 * g((ax - 10.61) / 4.71) + 1.36 * g((x - 16.31) / 3.81) - .42 * g((x - 7.86) / 2.48));
        width = (.034 + .041 * l) * (.52 + .17 * sin(a * pi)) * (1. - .43 * g((ax - 19.) / 6.16));
        float cover = .719 - .23 * g((ax - 14.77) / 3.37) - .06 * g((x - 7.81) / 2.81) + .85 * N(root * .29)
                      + .36 * N(root * .1);
        if (h > cover || ax < 3.11 + b * 3.21 + 3.54 * (j - .5) - .18 * side)
            width *= .13;
        width *= 1. - .69 * S(17., 22., ax) * S(57., 61., p.y);
        shade = sat(.94 * e + .08 * f);
    } else if (kind == 14) {
        float x = side * (30.94 + 3.43 * e + 6.01 * (a - .5) + 3.73 * (j - .5))
                  - .36 * g((50.11 + 33.17 * b - 69.) / 7.21);
        float y = 50.11 + 33.17 * b;
        x += side * ((y - 52) * .016 + 1.19 * g((y - 58.41) / 5.67) - 1.14 * g((y - 68.) / 4.21));
        bool stray = l < .14;
        if (stray)
            x = side * (40.41 + 1.78 * a + .87 * (j - .54) + .196 * (y - 69.));
        p = facePoint(x + .81, y, n);
        vec3 root = p;
        vec3 flow = vec3(side * (.77 * (f - .55) - .286 * g((y - 62) / 7.)), 1., -.21 + .61 * e);
        p += t * (flow + n * (.26 + h * .34)) * (3.1 + 6.83 * c) + t * .88 * sin(t * 6 + e * 21);
        width = (.028 + .043 * l) * (.92 - .27 * g((y - 68.) / 4.14)) * (stray ? 1.42 : 1.);
        if (stray) {
            if (y < 65.7 || y > 76.3 || side < 0.)
                width = 0.;
            else
                width *= 1.22;
        } else if (j
                   > .68 - .045 * b + .57 * N(root * .27) - .52 * g((y - 65.) / 3.77) - .17 * S(68., 83., y))
            width = 0.;
        shade = h;

    } else if (kind == 15) {
        float x = side * ((side < 0. ? 13.41 : 10.11) + (side < 0. ? 43.36 : 47.11) * a);
        float vol = sin(a * pi);
        float y =
            browLine(x)
            + (side < 0.
                   ? 1.88 * g((a - .154) / .271) - .73 * g((a - .499) / .182) - 1.79 * g((a - .859) / .127)
                   : 2.33 * g((a - .168) / .181) - 1.92 * g((a - .638) / .181) - 2.11 * g((a - .859) / .119))
            + .36 * S(.75, 1., a) + (b - .5) * (5.64 + .47 * vol) + .24 * sin(x * .49)
            + (side < 0. ? 3.91 : 3.52) * (e - .5);
        float fz = socketSurface(x, y);
        float du = socketSurface(x + .08, y) - socketSurface(x - .08, y);
        float dv = socketSurface(x, y + .08) - socketSurface(x, y - .08);
        n = unit(vec3(-du, -dv, .16));
        p = transverse(vec3(x, y, fz));
        float db = side * (browLine(x + 1.) - browLine(x - 1.)) * .5;
        vec3 flow = unit(
            vec3(side * (.55 + .71 * a + .36 * e),
                 .25 - .33 * b + .87 * db + 1.1 * (j - .5) - .41 * g((a - .12) / .14) + .23 * S(.72, .93, a),
                 -.03 - 1.22 * a));
        // Comb hairs along the local tangent, including at the hooked tail.
        vec3 tangent = unit(flow - n * dot(n, flow));
        float limit = side < 0. ? .69 * S(.78, .948, a) : .41 * S(.83, .98, a);
        float fine = 1. - S(.0, .19, a);
        float len = (2.81 + 3.29 * c) * (1. - .47 * limit - .19 * fine);
        float arc = (.38 + .91 * h) * sin(2.83 * t) + .24 * t - .15;
        p += t * len * mix(flow, tangent, .67f) + n * arc * (1. - .38 * limit);
        p += .27 * sin(t * 5.1 + e * 13) * t;
        float dense = side < 0. ? .89 + .83 * g((a - .281) / .218) + 1.23 * g((a - .834) / .123)
                                : .58 + 1.19 * g((a - .353) / .124) + .44 * g((a - .848) / .147);
        width = (.014 + .026 * l) * (1. - .108 * side) * dense * (1. - .11 * side * S(.53, .82, a));
        float keep = .146 + .29 * vol + .39 * g((a - .27) / .169) + .29 * g((a - .813) / .113);
        if (side < 0.)
            keep += .184 * g((a - .122) / .138) + .26 * g((a - .856) / .108);
        else
            keep += .094 * g((a - .903) / .092) - .12 * g((a - .22) / .11);
        keep *= 1. - (side < 0. ? .66 : .36) * S(.872, .969, a);
        if (f > keep * (1. - .48 * g((a - .041) / .096)))
            width = 0;
        shade = h;
    } else if (kind == 16) {
        float low = step(.67, b);
        float u = .167 + .79 * a;
        float v = .119 + .032 * c + .008 * (j - .49);
        p = lidShell(side, u, low > .5, v);
        vec3 az = lidShell(side, u + .001, low > .5, v) - p;
        vec3 alt = lidShell(side, u, low > .5, v + .001) - p;
        n = unit(cross(az, alt));
        n *= sign(n.z);
        p -= .09 * n;
        float tuft = N(vec3(23.4 * a, .82, side));
        float size = (1.06 + 3.23 * c + .73 * tuft) * (.31 + .54 * sin(a * pi) + .31 * g((a - .76) / .19))
                     * (1 - .49 * low);
        p.x += side * (a - .31) * t * 1.06;
        p += size
             * vec3(side * (a - .28 + .68 * (j - .5)) * t,
                    mix((.44 + .27 * j + .24 * tuft) * t - (.55 + .26 * h) * t * t, (.35 + .47 * h) * t, low),
                    1.11 * sin(t * 1.43));
        width = (.026 + .021 * l) * (1 - .58 * low);
        shade = c;
    }
    if (kind == 11 || kind == 12) {
        float sweep = S(27., 49., -p.x) * S(85., 96., p.y) * (1. - S(106., 129., p.y));
        p.x += sweep * (1.52 + 2.81 * t);
        width *= 1. - sweep * .47;
        float angle = bell((p.x + 48.8) / 10.31, (p.y - 85.9) / 6.1);
        width *= 1. + .17 * angle;
        p.x -= t * angle * .78;
    }
    width *= 1 - S(.61, 1.05, t);
    return Lock(p, n, width, shade);
}

#endif
#if PASS == 0
void main() {
    int k = index1D();
    Grid g = grid;
    if (k >= (g.w + 1) * (g.h + 1))
        return;
    int x = k % (g.w + 1), y = k / (g.w + 1);
    if (g.id >= 10 && g.id <= 16) {
        float t = float(x) / g.w;
        Lock a = strand(g.id, y / 2, t);
        float dt = t < .999 ? .012 : -.012;
        Lock b = strand(g.id, y / 2, t + dt);
        vec3 tangent = unit((b.p - a.p) * sign(dt));
        vec3 width = unit(cross(tangent, a.n) + .001);
        vec3 p = a.p + width * (((y & 1) != 0) ? a.r : -a.r);
        emitVertex(g.v + k,
                   Vertex(p, vec4(vec3(tangent), 0), vec4(float(g.id), float(t), float(a.pigment), 0)));
        return;
    }
    emitVertex(g.v + k, surfacePatch(g.id, float(x) / g.w, float(y) / g.h));
}

#elif PASS == 1
void main() {
    int k = index1D();
    Grid g = grid;
    if (k >= (g.w + 1) * (g.h + 1))
        return;
    int x = k % (g.w + 1), y = k / (g.w + 1), j = g.v + k, r = g.w + 1;
    bool ribbon = g.id >= 10 && g.id <= 16;
    if (ribbon && (y & 1) != 0)
        return;
    if (!ribbon) {
        vec3 a = V[j + int(x < g.w)].p.xyz - V[j - int(x > 0)].p.xyz;
        vec3 b = V[j + r * int(y < g.h)].p.xyz - V[j - r * int(y > 0)].p.xyz;
        V[j].n = halves(vec4(unit(cross(a, b)), 0));
    }
    if (x < g.w && y < g.h) {
        int i = 3 * (g.i + 2 * ((ribbon ? y / 2 : y) * g.w + x));
        I[i] = uint(j);
        I[i + 1] = uint(j + 1);
        I[i + 2] = uint(j + r);
        I[i + 3] = uint(j + r);
        I[i + 4] = uint(j + 1);
        I[i + 5] = uint(j + r + 1);
    }
}
#elif PASS == 2
// Perspective camera with independently specified principal point
vec3 localize(vec3 p, Settings s) {
    p.xy = turn(p.xy, -s.roll * pi / 180);
    p.yz = turn(p.yz, s.pitch * pi / 180);
    p.xz = turn(p.xz, s.yaw * pi / 180);
    return p;
}
vec3 hemi(vec3 n, inout uint seed) {
    vec3 a = unit(cross(n, abs(n.x) < .8 ? vec3(1, 0, 0) : vec3(0, 0, 1)));
    vec3 b = cross(n, a);
    float phi = rand(seed) * 2 * pi, u = rand(seed);
    return n * sqrt(1 - u) + (cos(phi) * a + sin(phi) * b) * sqrt(u);
}

float block(vec3 p, vec3 l, float len) {
    rayQueryEXT query;
    rayQueryInitializeEXT(query, scene, gl_RayFlagsOpaqueEXT, 255u, p, .006, l, len);
    while (rayQueryProceedEXT(query)) {
    }
    return rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT
               ? len
               : rayQueryGetIntersectionTEXT(query, true);
}
// Film lighting. A large key, bounce from the room and a narrower edge source.
// All shading and diffusion are accumulated in linear light.
vec3 sampleDisk(vec3 l, float radius, inout uint seed) {
    vec3 b = unit(cross(l, vec3(0, 1, 0)));
    vec2 p = turn(vec2(radius * sqrt(rand(seed)), 0), 2 * pi * rand(seed));
    return unit(l + p.x * b + p.y * cross(l, b));
}
float micro(vec3 n, vec3 l, vec3 v, float rough) {
    vec3 h = unit(v + l);
    float mu = sat(dot(n, h)), nv = sat(dot(n, v)), nl = sat(dot(n, l));
    float r2 = sq(sq(rough)), q = 1 + (r2 - 1) * mu * mu;
    float d = r2 / max(.000001f, q * q);
    float k = sq(rough) * .5;
    float fres = .027 + .73 * pow(1. - sat(dot(v, h)), 5.f);
    return d * fres * nl / (4 * mix(k, 1.f, nl) * mix(k, 1.f, nv));
}
// Iris in its own recessed plane. Crypt, collarette, limbal pigment and the
// small pupil share this basis even in a lateral view.
vec3 iris(vec2 q, vec3 transmitted, vec3 l, vec3 axis) {
    float r = max(.00001f, length(q));
    vec2 a = q / r;
    float angle = atan(q.y, q.x);
    float fold = N(vec3(a * 8, r * .72));
    a = turn(a, fold * .079 + .021 * sin(13. * angle + 1.8 * r));
    float bundles = N(vec3(a * 19, r * .68));
    float shaft = N(vec3(a * 51, r * 1.36));
    float threadlike = N(vec3(a * 135, r * 2.57));
    float radius = 3.12 + .56 * fold + .38 * bundles;
    float crypt = S(.11, .44, bundles + .47 * shaft - .16 * fold) * g((r - radius) * 1.3);
    float rings = sin(24. * r + 5. * fold + 1.8 * bundles) * S(3.7, 4.7, r);
    float relief =
        1. + bundles * .86 + shaft * 1.19 + threadlike * .72 + .62 * fold + .16 * rings - .78 * crypt;
    vec3 body = mix(vec3(.066, .067, .058), vec3(.093, .097, .10), S(radius - .71, radius + .55, r));
    body += vec3(.037, .028, .009) * g((r - radius) / .22) * sat(.58 + shaft + threadlike);
    body *=
        mix(1.f, relief, .59f) * (.78 + .31 * S(2.3, 3.65, r)) * (1. - .51 * S(4.04, 5.16, r + .17 * shaft));
    body *= 1. + .22 * dot(a, l.xy) - .24 * dot(transmitted.xy, axis.xy);
    float pup = 1.53 + .026 * shaft + .05 * a.y;
    return mix(vec3(.0044, .0051, .0057), max(vec3(0), body), S(pup - .11, pup + .09, r));
}
vec3 ocular(vec3 p, vec3 v, vec3 n, vec3 L, vec3 R, vec3 energy, float ao, float key, float rim, vec3 bulb) {
    float s = sign(p.x);
    vec3 poleP = pole(s), axis = vision(s), sphere = poleP - axis * 7.86;
    vec3 hit = p - poleP;
    vec3 U = unit(cross(vec3(0, 1, 0), axis)), V = cross(axis, U);
    float rr = length(vec2(dot(hit, U), dot(hit, V)));
    n = unit(mix(unit(p - sphere), n, S(4.42, 6.17, rr)));
    float cosine = sat(dot(v, n)), F = .024 + .976 * pow(1. - cosine, 5.f);
    vec3 d = refract(-v, n, 1. / 1.376);
    vec3 inside = hit + d * max(0.f, (3.18 + dot(hit, axis)) / max(.12f, -dot(d, axis)));
    vec2 st = vec2(dot(inside, U), dot(inside, V));
    st.x += s < 0 ? .44 : .007;
    float rad = length(st);
    float a = abs(p.x);
    vec2 lid = lids(p.x);
    float upper = p.y - lid.x, lower = lid.y - p.y;
    float w = 1. - S(4.89, 5.74, rad + .073 * N(p * 2.1));
    vec3 sclera = vec3(.594, .491, .452);
    float vn = N(vec3(p.xy * 1.3, p.z * .49));
    float vein = pow(sat(.5 + .5 * cos(6.37 * p.y + 1.36 * a + 8. * vn + 6.1 * N(p * .57))), 12.f);
    float red = sat(.79 * g((a - 16.3) / 4.27) + .97 * g((a - 43) / 5.88) + .17 * vn + .14 * vein);
    sclera = mix(sclera, vec3(.311, .159, .132), red);
    float corner = max(S(33.4, 41.38, a), 1. - S(17.5, 23.1, a));
    float irisShade = .28 + .72 * S(.04, 2.63, upper);
    vec3 white = sclera * mix(1.f, .88f, S(.51, .97, v.z))
                 * (.4 * ao + .64 * energy * key * sat(dot(L, n) + .19) + .11 * rim);
    vec3 blue =
        iris(st, d, L, axis) * (.48 * ao + (.26 + .59 * key) * energy * sat(dot(L, axis) + .14) + .12 * rim);
    // Diffuse return inside the sclera, including the occluded nasal wedge.
    white += sclera * vec3(.259, .194, .161)
             * (.13 + .76 * g((a - spanEye(p.x).x - 6.83) / 3.96) + .37 * g((a - 38.11) / 3.96));
    vec3 col = mix(white, blue * vec3(1.09, 1.13, 1.18), w);
    col *= mix(vec3(.96, .91, .88), vec3(1.), S(1., 3.6, upper));
    vec3 wetTissue = vec3(.206, .103, .078) * (.34 + .42 * ao + .17 * key);
    col *= irisShade * (.73 + .27 * S(.04, 1.09, lower)) * (1. - .146 * corner);
    vec2 tips = junctions(p.x, p.y);
    float medial = a - spanEye(p.x).x;
    float cleft = bell((medial - 2.57 - .39 * lower) / .4, (lower - .66) / 1.32);
    float rosy = sat(tips.x + .23 * cleft);
    vec3 duct = vec3(.337, .148, .109) * (.42 + .41 * ao + .23 * key) * (.91 + .39 * vn - .57 * cleft);
    col = mix(col, wetTissue, (1. - S(.4, 4.2, medial)) * .74 + S(35.7, 42.1, a) * .69);
    col = mix(col, duct * vec3(1.09, .77, .72) * (s < 0 ? .78 : 1.32), rosy);
    col = mix(col, vec3(.171, .059, .034) * (.68 + .46 * key), .8 * S(38.35, 42.11, a));
    col = mix(col, wetTissue * .64, tips.y);
    // Pale reflected room light from the grazing side of the wet dome.
    col += F * vec3(.372, .348, .334) * S(.65, .93, abs(v.x)) * (.34 + .66 * ao);
    col += vec3(.062, .047, .034) * S(.63, .97, abs(v.x)) * g((upper - 3.7) / 4.18) * (.28 + .72 * ao);
    vec3 refl = reflect(-v, n);

    vec3 up = unit(cross(bulb, vec3(1, 0, 0)));
    vec3 span = cross(bulb, up);
    vec2 spot = vec2(dot(refl - bulb, span), dot(refl - bulb, up));
    vec3 sky = mix(vec3(.192, .17, .16), vec3(.437, .418, .396), S(.0, .84, -refl.y));
    float disk = length(spot / vec2(.125, .179));
    sky += energy * (1.19 * g(length(refl - L) / .349) + .78 * g(length(refl - R) / .153));
    sky += energy * ((61.8 - 12.41 * s) * g(disk) + 4.2 * g(disk / .61)) * S(.6, .95, dot(refl, bulb));
    sky += vec3(.88, 1., 1.12) * g(length(refl - unit(L + vec3(-.64, .07, .08))) / .187);
    col += (1. - .79 * tips.y - .67 * tips.x) * S(3.13, 6.11, medial) * min(.104f, F) * sky
           * (.28 + .72 * S(.0, .95, upper)) * (.36 + .64 * ao) * (.43 + .57 * S(.38, .93, v.z));
    col += .089 * g((lower - .214) / .23) * (.51 + .88 * N(p * 3.46)) * S(20., 25., a) * (1 - S(35., 41., a));
    col += .051 * bell((medial - 2.12) / .228, (lower - .65) / .197) * (.51 + .41 * key);
    col += .012 * g((upper - .094) / .139) * (.56 + .46 * N(p * 3.19));
    col = mix(col, vec3(.099, .037, .026) * (.61 + .44 * ao), .54 * (1. - S(.02, .63, upper)));
    col = mix(col, vec3(.235, .113, .098) * (.69 + .31 * ao), .69 * (1. - S(.12, 1.05, lower)));
    return col;
}
// Skin microrelief in object space, including a jittered follicle field and anisotropic lip grooves.
float relief(vec3 p, float lip) {
    vec3 q = p * 2.02 + vec3(.17 * N(p * 1.4), .16 * N(2.1 * p), .17 * N(p * 1.7));
    vec3 k = floor(q);
    uint id = uint(int(k.x)) + 1979u * uint(int(k.y)) + 83497u * uint(int(k.z));
    vec3 delta = fract(q) - (.27 + .46 * vec3(random(id), random(id + 1), random(id + 2)));
    float pore = exp(-dot(delta, delta) * 23.);
    float grooves = N(p * vec3(4., .52, .21) + .21 * N(p * 1.04));
    return mix(.61 * N(p * 4.6) + .44 * N(p * 9.1) + .41 * N(p * 1.97) - .82 * pore,
               1.21 * grooves + .28 * N(7 * p), lip);
}
// Epicutaneous detail. Distances and follicle sizes are in object millimetres.
// Unroll the superficial tissue around the sides. The change of angle across
// the forehead, nose and zygoma changes the projected shape of each opening.
struct Follicles {
    vec2 gradient;
    float pit, rim;
};
Follicles follicles(vec3 p, float cheek, float oil, float vault) {
    float a = abs(p.x);
    float f = sign(p.x) * S(18., 69., a);
    vec2 q = vec2(p.x - f * .63 * (p.z - 3.), p.y + .094 * p.z);
    vec2 shear = vec2(N(p * .61), N(p * .73 + 21.11));
    q += .46 * shear + .121 * vec2(N(p * 1.47 + 4.7), N(p * 1.72));
    q *= vec2(1.67, 1.59);
    vec2 ij = floor(q - .5);
    vec2 d = fract(q - .5) + .5;
    vec2 sum = vec2(0);
    float pit = 0., rim = 0.;
    for (int i = 0; i < 4; i++) {
        ivec2 j = ivec2(i & 1, i >> 1);
        ivec2 t = ivec2(ij) + j;
        uint id = hash(uint(t.x) * 17239u ^ uint(t.y) * 87907u);
        vec2 at = vec2(j) + vec2(.076) + .848 * vec2(random(id), random(id + 1));
        vec2 r = d - at;
        float strand = .09 + .61 * random(id + 2) + .193 * cheek;
        float width = .117 + .17 * random(id + 3) + .048 * oil + .021 * cheek;
        vec2 span = width * vec2(1. + .19 * vault, 1. + strand * (.43 + .63 * cheek) - .17 * vault);
        r = turn(r, .29 * shear.x + .46 * (random(id + 6) - .5) + .34 * sign(p.x) * cheek);
        vec2 dir = r / span;
        float r2 = dot(dir, dir);
        float pore = exp(-1.67 * r2);
        float shell = exp(-.71 * r2);
        float depth = (.08 + .92 * S(.24, .81, random(id + 4))) * (.69 + .53 * random(id + 5));
        sum += turn(dir, -(.29 * shear.x + .46 * (random(id + 6) - .5) + .34 * sign(p.x) * cheek))
               * (3.34 * pore - .55 * shell) * depth;
        pit += depth * pore;
        rim += depth * max(0.f, shell - 1.42 * pore);
    }
    return Follicles(sum, pit, rim);
}
vec3 skin(vec3 p, inout vec3 n, int mat, inout float rough, inout float spec, inout vec2 film) {
    vec3 natural = n;
    float x = p.x, y = p.y, a = abs(x), front = S(-46., -15., p.z);
    vec4 L = lips(x);
    float q = x - 1.21, u = abs(q), m = y - L.x;
    float border = m + .73 * N(p * vec3(.77, .68, .41)) + .41 * N(p * .41);
    float verm = S(-L.y - 1.33, -L.y + 1.31, border) * (1. - S(L.z - 2.53, L.z + 2.03, border))
                 * (1. - S(18.21, 25.14, a)) * front;
    vec2 edges = lids(x);
    vec2 gap = spanEye(x);
    float margin = S(gap.x - .51, gap.x + 2.13, a) * (1. - S(gap.y - .92, gap.y + 1.36, a));
    float w = margin;
    float eye = bell((a - 31) / 22, (y + .4) / 15.7);
    float lowerLid = bell((a - 31.) / 17.2, (y - 7.62 + .007 * sq(a - 31.)) / 6.22);
    float lidCtr = x < 0. ? 33.31 : 33.13;
    float upperLid = bell((a - lidCtr) / (x < 0. ? 12.71 : 10.43),
                          (y + 5.76 - .007 * sq(a - 33.)) / (x < 0. ? 5.71 : 6.14));
    float inner = bell((a - 14.37) / 5.97, (y + .35) / 5.13);
    float outer = bell((a - 43.14) / 8.03, (y - 3.1) / 4.61);
    float rim = w * (g((y - edges.x + .18) / .91) + .81 * g((y - edges.y + .12) / 1.37));
    float tzone = bell(x / 15, (y - 14) / 19) + .44 * bell(x / 39, (y + 32) / 20);
    float warm = .33 * bell((a - 39) / 17, (y - 21) / 17) + .81 * bell(x / 18, (y - 27) / 12);
    float blotch = N(p * .12) * .63 + N(p * .31) * .37 + .21 * N(p * .9);
    vec3 c = vec3(.532, .234, .151);
    c *= 1. + .077 * N(p * .049) + .097 * blotch + .094 * N(p * 1.41) + .051 * N(p * 4.7);
    float mottling = N(p * vec3(.21, .159, .11) + .36 * blotch);
    float cheekzone = bell((a - 47.3) / 17.31, (y - 31.49) / 18.21);
    float lentigo = S(.345, .454, mottling + .29 * N(p * 1.14));
    c *= 1. - vec3(.123, .19, .222) * lentigo;
    c *= 1. + vec3(.026, -.053, -.031) * cheekzone * (.53 + 1.19 * mottling + .74 * N(p * .26));
    c *= 1. - .16 * S(.236, .49, N(p * .56) + .51 * mottling) * S(42., 62., a) * S(-64., -26., p.z);
    c *= 1. + vec3(.072, -.117, -.033) * (warm + 1.41 * blotch);
    float fleck = S(.224, .441, N(p * 1.04) + .18 * N(p * .38));
    c *= 1. - vec3(.19, .28, .24) * fleck;
    c *= 1.
         - .16 * front
               * (bell((x - 49.2) / .91, (y + 23.7) / 1.05) + bell((x + 15) / .67, (y + 41) / .77)
                  + bell((x - 34) / .96, (y - 65) / 1.5));
    c *= 1. + .123 * N(p * .53) + .091 * N(p * 2.6);
    float poreMask = S(.14, .41, N(p * 2.55 + .31 * N(.94 * p)));
    c *= 1. - poreMask * (.14 + .101 * front * warm);
    c *= 1. + .087 * N(3.9 * p) + .22 * N(.73 * p) * front * warm;
    c *= 1. - .13 * S(.25, .46, N(p * 3.8));
    rough = .5 - .156 * tzone * front + .091 * N(p * .56) + .102 * N(p * 3.05);
    spec = .8 + .74 * N(.16 * p) + .24 * blotch;
    if (mat == 0) {
        c *= 1. - .57 * S(81., 113., y) * (1. - S(121., 141., y));
        c *= 1. - front * (eye * vec3(.289, .367, .357) + rim * vec3(.19, .36, .41));
        c *= 1. - (.58 - .056 * sign(x)) * front * bell((a - 31.7) / 22.81, (y - browLine(x) + .02) / 5.17);
        c *= 1.
             + front
                   * (upperLid * vec3(.91, 1.49, 1.78) + lowerLid * vec3(.048, .267, .369)
                      - inner * vec3(.198, .28, .261) - outer * vec3(.441, .466, .458));
        float rimRoot = g((y - edges.x + .32) / .72) * (1. - S(11., 14.9, abs(a - 31.)));
        c *= 1. - front * vec3(.26, .32, .27) * rimRoot * margin;
        c *= 1. - front * .144 * bell((a - 19.) / 3.46, (y - 2.41) / 1.06);
        float lobe = g((x - 4.16) / 6.41);
        vec3 top = vec3(.29, .073, .071), bottom = vec3(.531, .183, .157);
        vec3 tissue = mix(top, bottom, S(-1.24, 1.19, m));
        tissue *=
            1. + .22 * N(p * vec3(1.93, .43, .23)) + .16 * N(p * .53) + .19 * N(p * vec3(.47, .17, .31));
        c = mix(c, tissue, verm);
        float junction = (1. - S(21.1, 26.71, a)) * front;
        float closure = g((m + .14 * N(p * 1.85)) / (.406 + .126 * N(p * 1.23)));
        float cupid = g((x - 6.15) / 1.39) + .61 * g((x + .31) / 1.44);
        c *= 1. - junction * vec3(.22, .61, .53) * closure;
        c *= 1. - junction * vec3(.061, .46, .32) * cupid * g((m + .54) / .91);
        c *= 1. + front * vec3(.24, .072, .079) * g(x / 10.81) * g((m - .38) / 1.33);
        c *= 1. - front * vec3(.16, .21, .23) * bell((x + 17.87) / 4.97, (m + 1.2) / 3.43);
        c *= 1. - front * vec3(.14, .11, .13) * bell((x - 17.1) / 6.73, (m + 2.6) / 4.71);
        c *= 1. - front * vec3(.24, .34, .35) * bell((a - 18.91) / 6.43, (m + .44) / 3.21);
        c *= 1. - .67 * front * bell((a - 23.21) / 3.01, m / 1.39);
        float crack = bell((x - 7.43 - .18 * m) / .46, (m - 3.33) / 2.61)
                      + .81 * bell((x + .42 + .11 * m) / .51, (m - 3.14) / 2.38);
        c *= 1. - verm * vec3(.11, .19, .15) * crack;
        c *= 1. + front * vec3(.341, .362, .317) * bell((x - 6.76) / 20.74, (m - 7.53) / 4.19);
        c *= 1. - front * vec3(.091, .192, .26) * bell((x + 9.71) / 7.93, (m - 4.11) / 3.71);
        rough += (.04 - .012 * lobe + .043 * N(p * 2.21)) * verm + .049 * rim * front;
        spec *= 1. - .33 * verm + .36 * lobe * verm;
        float lining = w * front * g((y - edges.y - .57) / .34);
        spec += 1.17 * lining;
        c += front * w * vec3(.051, .038, .041) * g((y - edges.y - 1.01) / .73);
        spec *= 1. - .71 * front * eye;
        // Vascularity of the mobile upper lid and warmer, thin skin
        // where the lower fat pad meets the tear trough.
        float hooding = bell((a - 30.36) / 15.7, (y - edges.x + 1.46) / 1.97);
        float tailPad = bell((a - 42.7) / 5.13, (y - (x < 0. ? 3.4 : 1.58) - .106 * (a - 41.)) / 3.51);
        float trough =
            x < 0. ? bell((a - 28.2) / 16.41, (y - 12.71 - .144 * (a - 31.) + .013 * sq(a - 31.)) / 3.46)
                   : bell((a - 32.1) / 17.9, (y - 11.44 - .193 * (a - 31.) + .008 * sq(a - 31.)) / 3.92);
        c *= 1. - front * vec3(.19, .21, .221) * hooding;
        c *= 1. - front * vec3(.17, .26, .31) * tailPad;
        c *= 1. - front * vec3(.183, .257, .253) * trough;
        c *= 1. - front * vec3(.25, .25, .168) * bell((x + 24.1) / 5.73, (y - 9.29) / 3.85);
        c *= 1. - front * vec3(.173, .17, .13) * bell((x - 25.) / 8.5, (y + 7.) / 4.12);
        c *= 1. + front * vec3(.129, .201, .194) * bell((x + 32.21) / 9.21, (y + 6.54) / 4.67);
        c *= 1. + front * vec3(.054, .114, .129) * bell((x - 31.44) / 9.61, (y + 6.11) / 4.41);
        c *= 1. - front * vec3(.127, .164, .22) * bell((x + 43.77) / 4.91, (y - 4.38) / 2.31);
        c *= 1. - .17 * front * bell((a - 42.63) / 5.08, (y - 2.31) / 2.44);
        c *= 1. - .14 * front * bell((x + 41.91) / 5.46, (y - 2.11) / 2.74);
        c *= 1. - .26 * front * bell((a - 18.32) / 4.62, (y - 2.14) / 1.99);
        c *= 1. + .25 * front * bell((a - 17.64) / 6.41, (y - 4.83) / 3.98);

        c *= 1. - .179 * front * bell((a - 43.81) / 11.33, (y + 7.48) / 10.46);
        c *= 1. - .127 * margin * front * bell((a - 31.11) / 13.56, (y - edges.x + .32) / 1.);

        float shade = S(83., 105., y + 3 * S(28., 67., a) + .26 * max(0.f, -p.z - 8.))
                      + .62 * bell((a - 15) / 12, (y - 48) / 7) + .39 * bell((a - 29) / 4, (y - 64) / 14);
        c *= 1. - .516 * sat(shade) * S(-109., -32., p.z) * (1. - S(104., 136., y));
        c *= 1. - .61 * S(0., 28., -y - 69. + 12 * S(46., 66., a) + 30 * S(64., 78., a));
        c *= 1. - .37 * S(61., 78., a) * bell((p.z + 49.) / 29.6, (y + 8.14) / 24.91);
        c *= 1. - .35 * S(53., 76., a) * bell((p.z + 64.) / 25.61, (y - 30.14) / 25.7);
    } else if (mat == 3 || mat == 4) {
        c *= vec3(1.02, .81, .771) * (x < 0. ? .31 : 1.);
        c *= 1. - .29 * bell((p.z + 82.) / 4.9, (y - 21.5) / 6.2);
        rough += .018;
        spec *= 1.09;
    }
    if (mat == 0) {
        float malar = bell((a - 36.41) / 21.63, (y - 24.66 - .071 * (a - 33)) / 15.97);
        float dome = bell((x - 6.62) / 18.72, (y + 51.4) / 24.6);
        float nose = bell((x - .48) / 5.1, (y - 18.41) / 18.3);
        float wing = bell((a - 15.17) / 6.48, (y - 31.2) / 6.28);
        float cartilage = bell((x - 16.94) / 7.56, (y - 27.38) / 6.41);
        c *= 1. - front * vec3(.189, .429, .436) * cartilage;
        spec -= front * .41 * cartilage;
        c *= 1. + front * vec3(.13, .142, .137) * bell((x - 18.81) / 6.67, (y - 42.46) / 7.23);
        spec += front * 2.61 * bell((x - 23.44) / .61, (y - 24.77) / 1.51);
        float tubercle = bell((x - 3.97) / 5.41, (m - 3.93) / 2.72);
        c *= 1.
             + front
                   * (vec3(.247, .371, .436) * malar + .221 * dome + vec3(.084, .133, .14) * nose
                      + vec3(.098, .135, .141) * tubercle);
        c *= 1. - front * (vec3(.077, .136, .153) * wing);
        c *= 1. - front * vec3(.089, .136, .169) * bell((a - 11.2) / 9.86, (y - 34.4) / 3.34);
        float nostril = exp(-pow(abs((a - 9.27) / 3.92), 3.f)) * g((y - nare(a, sign(x)) - 1.09) / 1.06);
        c *= 1. - .894 * front * nostril;
        c *= 1. + .23 * front * bell((a - 9.24) / 5.11, (y - 36.54) / 2.14);
        c *= 1. - front * vec3(.132, .178, .161) * bell((a - 15.81) / 5.22, (y - 33.84) / 3.27);
        c *= 1. + front * vec3(.028, .049, .021) * bell((a - 14.67) / 4.26, (y - 29.99) / 3.69);
        spec -= front * .19 * bell((a - 14.18) / 3.41, (y - 30.17) / 3.85);
        c *= 1. - front * vec3(.087, .137, .116) * bell((a - 15.13) / 5.22, (y - 35.23) / 3.51);
        c *= 1. + front * vec3(.631, .54, .51) * bell((a - 10.05) / 5.18, (y - 36.49) / 1.97);
        c *= 1. - front * vec3(.099, .128, .113) * bell((a - 10.4) / 4.47, (y - 13.02) / 13.21);
        c *= 1. - front * vec3(.012, .009, .014) * bell(x / 14., (y - 29.2) / 8.6);
        c *= 1. + front * vec3(.192, .208, .18) * bell((x - .49) / 5.98, (y - 6.5) / 20.2);
        c *= 1. - .086 * front * bell(x / 9.48, (y - 35.3) / 2.12);
        spec += front * (.16 * malar + .34 * dome + .21 * nose + .32 * tubercle);
        spec += front
                * (13.31 * bell((x - .53) / .93, (y - 26.11) / .84)
                   + .51 * bell((a - 22.4) / 2.13, (y - 23.7) / 3.74));
        c *= 1. - front * vec3(.168, .224, .254) * S(11., 48., a) * g((y + 40.) / 25.);
        c *= 1. - front * vec3(.029, .067, .116) * bell((a - 46.) / 17.1, (y + 16.) / 21.);
        c *= 1. + front * vec3(.174, .114, .042) * bell((x - 56.2) / 13.61, (y + 23.) / 24.1);
        c *= 1. - front * vec3(.078, .144, .218) * bell((x + 42.5) / 19.11, (y + 38.) / 25.);
        c *= 1. + front * vec3(.083, .274, .331) * bell((x + 2.81) / 11.61, (y + 13.84) / 11.5);
        c *= 1. - front * vec3(.073, .128, .113) * bell((x + 1.61) / 8.79, (y - 4.31) / 8.3);
        c *= 1.
             - front * vec3(.29, .39, .42)
                   * (bell((x - 9.1) / .51, (y + 34.) / .66) + .53 * bell((x - 11.74) / .64, (y + 40.2) / .49)
                      + bell((x - 57.2) / .56, (y + 25.1) / .68));
        c *= 1. + front * vec3(.137, .122, .047) * bell((a - 14.) / 14.1, (y + 13.7) / 17.);
        c *= 1. - vec3(.096, .166, .231) * S(-82., -31., p.z) * bell((a - 63.) / 11.4, (y - 42.) / 31.66);
        c *= 1. - vec3(.114, .196, .251) * S(-86., -26., p.z) * bell((x - 58.) / 13.6, (y - 56.) / 21.1);
        c *= 1. + front * vec3(.061, .034, -.04) * bell((x - 39.) / 19.3, (y - 26.) / 31.67);
        c *= 1. - front * vec3(.041, .012, .01) * bell((x + 32.7) / 18.1, (y - 21.71) / 14.4);
        c *= 1. + front * vec3(.085, .121, .106) * bell((x - 44.7) / 16.1, (y - 27.71) / 17.6);
        c *= 1. - front * vec3(.068, .104, .116) * bell((x + 40.3) / 14.1, (y - 25.71) / 19.4);
        c *= 1. + front * vec3(.104, .104, .068) * bell((x - 47.3) / 16.1, (y - 50.71) / 19.4);
        c *= 1. - front * vec3(.086, .147, .124) * bell((a - 9.51) / 7.92, (y - 12.11) / 14.5);
        c *= 1. + front * vec3(.124, .127, .151) * bell((a - 5.11) / 7.11, (y - 23.) / 10.71);
        c *= 1. - .112 * bell((a - 62.3) / 9.7, (y + 19.) / 35.) * S(-80., -37., p.z);
        c *= 1. + front * .102 * bell((a - 48.4) / 17.72, (y - 49.7) / 13.46);
        rough -= front * (.011 * malar + .021 * dome + .018 * nose + .038 * tubercle);
        rough += .047 * front * bell(x / 12., (y + 1.1) / 9.);
        rough += .053 * front * bell((a - 13.) / 6.2, (y - 27.9) / 7.41);
        rough += .057 * N(p * 1.17);
        rough = clamp(rough, .213f, .72f);
        c *= 1. + .25 * S(88., 126., y);
        c *= 1. - .51 * front * bell((x - 3.33) / 14.21, (y - 76.11) / 7.74);
        c *= 1. - .21 * bell((x + 44.) / 14.1, (y - 81.31) / 8.71) * S(-60., -16., p.z);
        c *= 1. - .24 * front * bell((x + 15.64) / 7.87, (y - 76.11) / 8.74);
        c *= 1. - .48 * front * bell((x - 30.71) / 6.11, (y - 79.48) / 9.51);
        c *= 1. - .15 * front * bell((u - 16.) / 10.11, (y - 68.61) / 8.17);
        c *= 1. - .33 * front * bell((u - 29.) / 6.11, (y - 74.21) / 8.67);
        c *= 1. - .29 * front * bell((x + .42) / 11.41, (y - 74.41) / 4.7);
        c *= 1. + .16 * front * bell((u - 18.2) / 7.57, (y - 75.1) / 9.41);
        c *= 1. - .41 * front * bell((a - 29.1) / 6., (y - 80.03) / 11.);
        c *= 1. - .58 * front * bell((a - 7.89) / 4.11, (y - 44.31) / 6.28);
        c *= 1. - .35 * front * bell((a - 25.2) / 5.34, (y - 54.8) / 5.11);
        c *= 1. + front * vec3(.31, .37, .26) * bell((a - 24.) / 5.96, (m - 3.3) / 3.21);
        c *= 1. - .39 * front * bell((a - 16.1) / 7.74, (y - 46.79) / 6.46);
        c *= 1. - .37 * front * bell((a - 8.4) / 6.81, (y - 40.) / 3.21);
        c *= 1. + front * vec3(.318, .144, .119) * bell((a - 15.32) / 10.56, (y - 39.47) / 8.51);
        c *= 1. + front * vec3(.076, .081, .078) * bell((a - 30.63) / 9.67, (y - 29.1) / 8.97);
        c *= 1. - .31 * front * bell((a - 23.91) / 5.61, (y - 56.41) / 5.1);
        c *= 1. - .23 * front * bell((a - 38.72) / 2.01, (y - 72.3) / 5.39);
        c *= 1. + front * vec3(.71, .74, 1.01) * bell((x - 1.03) / 3.97, (y - 47.57) / 4.18);
        c *= 1. - .23 * front * bell((a - 39.61) / 1.76, (y - 73.) / 4.21);
        c *= 1. - .19 * front * bell((a - 28.) / 4.87, (y - 63.9) / 9.73);
    }
    if (mat == 3 || mat == 4) {
        spec *= 2.24;
        rough -= .103;
        c *= vec3(.774, .841, 1.03);
        float h = y - 19.6, b = -p.z - 88.76 + 2.11 * sign(x) + .054 * h;
        c *= 1. - .38 * bell((h + 6.97 - .96 * b - .028 * b * b) / 2.67, (b + 1.9) / 6.92);
        c *= 1. - .38 * bell((b - 11.39 + .26 * h) / 4.1, (h + 7.2) / 13.9);
        c *= 1. + .36 * bell((b + 4.93) / 6.9, (h - 1.76 - .37 * b) / 7.6);
        c *= 1. - .56 * bell((b + 9.49 + .196 * h) / 3.71, (h - 3.86) / 6.36);
        c *= 1. - .33 * bell((b + 1.91 - .37 * h) / 4.13, (h - 1.61) / 12.82);
        c *= 1. + .22 * bell((b - 7.31 + .019 * h * h) / 3.47, (h + 5.17) / 13.91);
        c *= 1. + .23 * bell((b + 11.89) / 6.74, (h - 16.) / 6.19);
        c *= 1. + .37 * bell((h + 24.31 - .018 * sq(b - 6.94)) / 2.19, (b - 5.) / 15.);
        float warm = bell((h - 11.71 + .84 * b) / 2.76, (b - 5.84) / 7.18);
        c *= 1. - vec3(.24, .63, .49) * warm;
        c *= 1. + .46 * bell((b - .46) / 4.8, (h - 3.91) / 8.1);
        c *= 1. - .32 * bell((h + 14.71 + .91 * b) / 2.1, (b - 3.41) / 6.31);
    }
    vec3 h = vec3(.053, 0, 0);
    vec3 grad = vec3(relief(p + h.xyz, verm) - relief(p - h.xyz, verm),
                     relief(p + h.zxy, verm) - relief(p - h.zxy, verm),
                     relief(p + h.yzx, verm) - relief(p - h.yzx, verm));
    n = unit(n - grad * (.237 + .074 * warm));
    // Keep the vermilion, wet lid edges, brows and nostril openings on their
    // existing materials. The epidermis fades out before each boundary.
    if (mat == 0) {
        float skinZone = (1. - S(64., 81., y)) * S(-89., -64., y) * S(-54., -11., p.z);
        float mouth = (1. - S(25.7, 32., a)) * (1. - S(9.93, 15.4, abs(m)));
        float socket = (1. - S(12.3, 20.88, abs(a - 29.71))) * (1. - S(6.4, 11.81, abs(y)));
        float brow = (1. - S(16., 26., abs(a - 32.))) * (1. - S(2.11, 6.38, abs(y - browLine(x))));
        float nostril = bell((a - 9.12) / 4.51, (y - 34.27) / 2.38);
        float response = skinZone * (1. - mouth) * (1. - socket) * (1. - brow) * (1. - S(.12, .57, nostril));
        if (response > .00001) {
            float cheek = bell((a - 35.74) / 22.54, (y - 28.47) / 17.19);
            float bridge = bell(x / 13.4, (y - 18.7) / 16.43);
            float nose = bell(x / 21.2, (y - 26.75) / 11.52);
            float vault = bell(x / 44.37, (y + 45.36) / 22.97);
            float oil = sat(.73 * bridge + .53 * nose + .57 * vault + .17 * cheek);
            float thin = bell((a - 31.2) / 19.43, (y - 10.3) / 6.11);
            float open = response * (1. - .73 * thin);
            Follicles cell = follicles(p, cheek, oil, vault);
            vec3 tangent = vec3(cell.gradient,
                                -.63 * sign(x) * S(18., 69., a) * cell.gradient.x + .094 * cell.gradient.y);
            float tension = N(vec3(p.x * .53, p.y * .26, p.z * .41));
            float clusters = clamp(1. + .49 * tension + .42 * mottling, .59f, 1.4f);
            vec3 delta = grad * .183 + tangent * clusters * (.345 + .161 * cheek + .134 * oil);
            delta -= natural * dot(delta, natural);
            n = unit(mix(n, unit(natural - delta), open));
            // Broadband epidermal pigment, local vascularity and clusters of darker
            // follicle mouths. The outer lip catches more light than the inner wall.
            float blood = N(.096 * p + .31 * mottling) + .47 * N(.42 * p) + .29 * N(p * 1.6);
            float pigment = .52 * N(.246 * p + .37 * blotch) + .78 * N(.74 * p);
            float sun = S(.347, .57, .59 * pigment + .48 * N(.98 * p + .87) + .74 * N(p * 1.75));
            // Sparse localized variations in epidermal pigment. Most detail lives
            // below the resolving power of the reference and is synthesized here.
            vec3 grain = .4 * vec3(N(.94 * p), N(1.04 * p), N(p * 1.92));
            vec2 loc = p.xy + grain.xy;
            float lentigines = .55 * bell((loc.x - 8.91) / .56, (loc.y + 34.82) / .73)
                               + .31 * bell((loc.x - 12.56) / .54, (loc.y + 39.71) / .48)
                               + .21 * bell((loc.x + 2.44) / .47, (loc.y + 41.16) / .47)
                               + .17 * bell((loc.x - 4.01) / .5, (loc.y + 33.91) / .49)
                               + .48 * bell((loc.x - 56.26) / .43, (loc.y + 25.21) / .64)
                               + .171 * bell((loc.x - 49.78) / .46, (loc.y - 31.7) / .68)
                               + .172 * bell((loc.x + 33.6) / .54, (loc.y - 22.46) / .58);
            lentigines *= 1. + .158 * N(p * 3.46);
            vec3 epidermis = vec3(1.);
            epidermis *= 1. + vec3(.133, .195, .171) * fleck + .104 * lentigo + .129 * poreMask;
            epidermis *= 1. - .064 * N(p * .53) - .042 * N(p * 1.41);
            epidermis *= 1. - .079 * blotch - vec3(.058, -.095, -.022) * blotch;
            epidermis *= 1. - vec3(.077, .133, .167) * pigment - vec3(.162, .263, .317) * sun;
            epidermis *= 1. - vec3(.81, 1., .92) * lentigines;
            epidermis *= 1. + vec3(.072, -.093, -.068) * blood;
            epidermis *= 1. - vec3(.51, .67, .64) * cell.pit * clusters + .23 * cell.rim;
            epidermis *= vec3(.997, 1.014, 1.035) + vec3(.014, .076, .141) * cheek;
            epidermis *= 1. - vec3(.027, .04, .036) * nose;
            epidermis *= 1. + vec3(.03, .01, -.029) * bell((x - 48.) / 21., (y + 32.31) / 20.36);
            epidermis *= 1. - vec3(.084, .078, .052) * bell((a - 49.) / 15.11, (y - 59.) / 13.21);
            epidermis *= 1. + vec3(.026, .039, -.022) * bell((a - 59.) / 10.11, (y + 9.) / 31.1);
            c *= mix(vec3(1.), epidermis, open);
            // A rough cutaneous lobe beneath the patchier reflection from sebum.
            float moisture = sat(.24 + .54 * oil + .36 * N(.57 * p) + .46 * N(.16 * p) + .3 * N(p * 1.34));
            float roughOuter =
                clamp(.411 - .108 * moisture + .16 * cell.pit + .078 * N(p * 2.7), .265f, .65f);
            float coating = open * moisture * (.36 + .35 * oil + .31 * cheek)
                            * (1. - .63 * bell((a - 12.13) / 6.72, (y - 28.41) / 6.1));
            film = vec2(coating * (1. - .85 * sat(cell.pit)), roughOuter);
            rough = mix(
                rough,
                clamp(.506 - .078 * oil + .039 * N(.5 * p) + .066 * N(p * 2.1) + .12 * cell.pit, .32f, .68f),
                open * .48);
            spec *= 1. - .21 * open + .12 * open * N(p * 2.12);
        }
    }

    return max(vec3(.001), c);
}
vec3 fibre(vec3 p, vec3 tanV, vec3 v, vec4 data, vec3 l, vec3 keyColor, vec3 rimColor, vec3 r, float vis,
           float evis, float ao) {
    int id = int(data.x + .5);
    float t = data.y, mel = data.z;
    vec3 base = mix(vec3(.003, .00148, .0011), vec3(.088, .035, .014), pow(mel, 3.f));
    if (id >= 11 && id <= 14) {
        base *= vec3(1.02, 1.02, .97);
        base = mix(base, vec3(.213, .15, .081), S(.86, 1., mel) * .54);
    }
    if (id == 10) {
        float silver = S(37., 63., abs(p.x)) * g((p.y + 19.) / 43.) * S(-127., -47., p.z);
        base = base * 1.04 + vec3(.041, .022, .008) * silver * S(.41, .96, mel + .46 * N(p * .057));
    }
    if (id == 13 || id == 14) {
        base *= .79 + .47 * noise(p * .41);
        base = base * vec3(2.16, 1.64, 1.27) + vec3(.015, .006, .002);
        base += vec3(.157, .076, .041) * sq(mel) * S(.12, .72, t);
    }
    if (id == 15)
        base *= 1.49 + .93 * S(36., 54., abs(p.x));
    if (id == 16)
        base *= .67;
    float gl = dot(tanV, unit(v + l)), gr = dot(tanV, unit(v + r));
    float cuticle = .064 + .09 * (mel - .5);
    float sheen = g((gl + cuticle) / .118) + .24 * g((gl - .17) / .26);
    float edge = g((gr + cuticle) / .21) + .46 * g((gr - .13) / .39);
    vec3 color = base * (.134 + .41 * ao + keyColor * vis * .71 + rimColor * evis * .52);
    float strength = id == 10 ? .086 : id == 15 ? .019 : .042;
    color += strength * (keyColor * sheen * vis + rimColor * edge * evis) * (.55 + .64 * mel);
    if (id == 10) {
        // The cuticle highlight follows the derivative of each 3D guide.
        float nearRoot = g((p.y + 72.3) / 11.74) * S(-42., -9., p.z);
        float frontBank = S(-54., -16., p.z) * g((p.x - 6.) / 34.71);
        float sideburn = S(39., 63., p.x) * g((p.y + 45.) / 24.) * S(-67., -29., p.z);
        float honey = pow(mel, 2.11f);
        float fleck = N(p * .23);
        float lobe = g((gl + .081 + .086 * (mel - .54) + .047 * fleck) / (.128 + .063 * mel));
        float secondary = g((gl - .112) / .213);
        float gloss = vis * (.58 + .44 * ao) * (.17 + .86 * honey) * (.7 + .57 * fleck);
        color =
            base * vec3(1.15, 1.03, .88) * (.081 + .36 * ao + .81 * keyColor * vis + .41 * rimColor * evis);
        color += keyColor * gloss * vec3(.116, .079, .047) * (lobe + .28 * secondary);
        color += rimColor * evis * edge * (.037 + .091 * honey);
        color += keyColor * vis * vec3(.241, .177, .123) * honey * (1.12 * nearRoot + 1.19 * sideburn);
        color +=
            keyColor * vis * vec3(.115, .084, .059) * (.101 + 1.53 * honey) * (nearRoot + .71 * sideburn);
        color += gloss * vec3(.103, .062, .033) * g((p.y + 90.) / 12.74) * frontBank;
        color *= 1. - .49 * S(7., 45., -p.x) * S(12., 39., -p.y);
        color *= 1. - .47 * S(42., 75., p.x) * S(-17., -3., -p.y);
        color *= 1. - .33 * S(31., 60., -p.x);
        float streak = S(.79, .996, mel) * vis * sat(.46 + 1.44 * fleck);
        color += vec3(.37, .28, .21) * streak * (.25 + 1.21 * lobe) * (.31 + nearRoot + .63 * sideburn);
        color += vec3(.053, .021, .011) * vis * sq(mel) * S(48., 75., p.x) * S(-105., -66., p.z);
        color *= 1. - .37 * S(29., 63., p.x) * S(36., 81., -p.z);
        color *= 1. + .64 * sat(.53 + 1.45 * fleck) * S(36., 62., -p.x);
        float warm = S(39., 68., p.x) * S(-101., -41., p.z);
        color += vec3(.054, .017, .006) * vis * (.24 + .72 * honey) * warm;
        color *= 1. - .41 * S(51., 76., p.x) * S(41., 67., -p.z);
        color *= 1. - .54 * g((p.y + 28.3) / 11.71) * S(52., 75., p.x);
        color *= 1. - .21 * g((p.x + 19.) / 18.41) * g((p.y + 89.) / 11.19);
        color += vec3(.058, .031, .018) * (.41 + lobe) * S(45., 67., -p.x) * (.33 + honey);
        color += vec3(.214, .185, .146) * vis * nearRoot * honey * g((p.x - 9.) / 28.);
        color += vec3(.094, .049, .022) * (honey + .17) * vis * g((p.y + 59.) / 14.6) * g((p.x - 64.) / 12.7)
                 * S(-62., -30., p.z);
        float silver = sat((mel - .64) * 3.11) * vis * (.25 + .73 * lobe + .32 * secondary);
        color += vec3(.165, .139, .117) * silver * (nearRoot + .82 * sideburn);
        color += vec3(.039, .018, .01) * S(42., 71., p.x) * S(-84., -39., p.z) * g((p.y + 16.) / 15.21)
                 * (.21 + .64 * vis);
        color += vec3(.051, .025, .012) * S(39., 67., -p.x) * S(-81., -25., p.z) * (.29 + .83 * vis);
        color += vec3(.144, .106, .08) * warm * vis * honey * g((p.y + 13.7) / 10.41) * (.37 + .62 * lobe);
        color +=
            keyColor * vis * vec3(.053, .024, .012) * (.17 + .58 * honey) * sideburn * S(-57., -31., p.z);
        color +=
            keyColor * vis * vec3(.084, .061, .042) * (.16 + .81 * honey) * frontBank * S(-106., -86., p.y);
        color += keyColor * gloss * S(.766, .98, mel) * g((gl + .059) / .079) * .32;
    }
    if (id == 11 || id == 12) {
        color += vec3(.02, .009, .003) * vis * g((p.y - 88.1) / 10.4);
        float band = 1. - S(85., 108., p.y + .32 * abs(p.x) - 8.7 * N(p * .14));
        color *= vec3(.522, .498, .481) + vec3(.851, .824, .836) * band;
        color += vec3(.103, .038, .016) * S(.27, .94, mel) * g((p.y - 85.4) / 11.62) * vis;
        float clumps = N(p * vec3(.269, .103, .23) + .49 * N(p * .13));
        color *= max(.13f, 1. + .71 * N(p * .107) + 1.13 * clumps);
        color += vec3(.024, .016, .009) * sat(.7 + clumps) * ao * g((p.y - 106.7) / 13.33);
        color += vec3(.044, .036, .031) * S(.89, .97, mel) * vis;
        color += vec3(.079, .039, .018) * g((p.y - 92.) / 11.91) * S(-18., 6., p.z) * sat(.55 + 1.86 * clumps)
                 * ao;
        color += vec3(.079, .034, .011) * g((p.y - 77.41) / 11.12) * S(1., 14., p.z) * vis;
        color += keyColor * vis * (1. - S(84., 99., p.y)) * S(.19, .43, clumps) * (.014 + .11 * mel * mel)
                 * vec3(1., .64, .39);
        color += .34 * keyColor * vis * g((gl + .06) / .104) * band * S(.58, .94, mel);
    }
    return color * (.61 + .39 * S(0., .35, t));
}
vec3 backdrop(vec2 uv, int light) {
    vec2 u = uv - vec2(.32, .44);
    float m = exp(-3.8 * dot(u, u));
    vec3 bg = mix(vec3(.018, .024, .029), vec3(.132, .153, .153), m);
    if (light == 6)
        bg = mix(vec3(.021, .031, .043), vec3(.231, .247, .27),
                 g((uv.x - .06) / .68) * g((uv.y - .384) / .81));
    if (light == 3)
        bg = mix(vec3(.002, .003, .008), vec3(.016, .076, .284), g((uv.x - .97) / .176) * .91);
    if (light == 4)
        bg = mix(vec3(.006, .009, .022), vec3(.069, .18, .44), g((uv.x - .18) / .43));

    if (light == 2)
        bg = mix(vec3(.009, .009, .015), vec3(.061, .042, .036), m);
    if (light == 1 || light == 5) {
        float x = uv.x, y = uv.y;
        float u = x - .004 * y;
        float bay = u * 20.72 + .07 * sin(45. * u) + .029 * y;
        float ft = .5 + .5 * cos(bay * 2. * pi);
        float bands = .113 * sin(49. * u + .28 * y) + .063 * sin(87. * u + .09 * y) + .074 * sin(34. * u)
                      + .137 * (ft * ft - .51) - .092 * sin(6.28 * bay);
        bands += .071 * g((fract(bay) - .86) / .11) - .083 * g((fract(bay) - .6) / .14);
        bands *= 1. - S(.32, .48, x);
        bg = mix(vec3(.542, .379, .208), vec3(.819, .579, .33), .6 + .37 * sin(4.7 * x + .42 * y - .68));
        bg *= 1. - .209 * y + .132 * cos(5.84 * x + 1.88 * y) + bands * (1. - S(.27, .69, x));
        bg *= vec3(.972, .914, .916);
        bg += vec3(.364, .108, .047) * g((x - .80) / .271) * g((y - .064) / .212);
        bg += vec3(.38, .256, .162) * g((u - .903) / .023) * g((y - .081) / .093);
        bg -= vec3(.12, .081, .065) * g((u - .817) / .018) * g((y - .291) / .17);
    }
    return bg;
}

vec3 cloth(vec3 p, vec4 data, vec3 n, vec3 v, vec3 l, vec3 r, vec3 key, vec3 rim, float ao, float sh,
           float rh) {
    int id = int(data.x + .5);
    bool shirt = id == 20 || id == 23 || id == 24 || (id >= 31 && id <= 33) || id == 36;
    bool tie = id == 29 || id == 30;
    vec2 uv = vec2(p.x + .183 * p.z, p.y - .121 * p.z);
    vec2 tex = turn(uv, tie ? (id == 29 ? .97 : .712) : .136);
    float twill = sin(tex.x * 16.7 + 1.53 * sin(tex.y * 13.)) + sin(tex.y * 15. + .91 * sin(tex.x * 16.));
    float grain = .137 * twill + .58 * N(p * 4.8) + .371 * N(p * 2.17) + .132 * N(p * 1.14);
    vec3 base = shirt ? vec3(.572, .562, .538) : (tie ? vec3(.0071, .0069, .0072) : vec3(.048, .0475, .049));
    base *= 1. + (shirt ? .061 : .52) * grain;
    base *= 1. + (shirt ? .028 : .08) * N(p * .491);
    float f = data.y, t = data.z;
    if (id == 30)
        base *= .91 + .091 * cos(10. * f * pi + .95 * sin(t * 8.));
    if (id == 29)
        base *= .9 + .128 * cos(8. * f * pi + 2.04 * t);
    if (id == 22 || id == 21) {
        float trace = p.x + 136. - .014 * (p.y - 213.);
        base *= 1. - .24 * g(trace / 1.17) * S(184., 214., p.y)
                + .114 * g((trace - 2.) / 2.91) * S(190., 224., p.y);
    }

    if (tie) {
        vec2 c = tex * 4.82 + vec2(.13, .11) * sin(p.y * .42 + .041 * p.x);
        float weave = sin(c.x) * sin(c.y);
        float crossweave = sin(c.x * .5) * cos(c.y * .5);
        base *= 1. + .31 * weave + .38 * crossweave + .26 * N(p * .63);
        float warp = sin(c.x + 1.2 * sin(c.y)) * cos(c.y * .5);
        float weft = sin(c.y + 1.2 * sin(c.x)) * cos(c.x * .5);
        base *= 1. + .33 * (warp + weft) + .139 * cos(.67 * c.x + .46 * c.y);
        if (id == 29)
            base *= 1. - .23 * S(.79, 1., t);
    }
    if (id == 23 || id == 24) {
        float stitch = sin(2.88 * (p.x + p.y * .4) + 1.86 * p.z);
        base *= 1. - (.111 + .041 * stitch) * (g((f - .022) / .005) + g((t - .961) / .006));
        base *= .81 + .19 * S(.0, .31, t);
        base *= 1. - .07 * g((t - .164) / .14) * g((f - .45) / .48);
        if (id == 23)
            base *= .94;
    }
    if (id == 31 || id == 32 || id == 36)
        base *= .74;
    if (id == 20) {
        float pleat = 24.4 + .87 * sin(.23 * p.y) + 2.1 * sin(.041 * p.y) - .26 * sin(.57 * p.y);
        float d = p.x - pleat - eval_chestFront(7. * t).x;
        base *= 1. + .126 * g((d + 1.) / .516) - .075 * g(d / .67);
    }
    if (id == 27 || id == 28) {
        base *= 1. - .161 * g((f - .956) / .008) * (.7 + .3 * sin(p.y * 3.3));
        if (id == 28) {
            vec2 q = keyhole(p);
            float ends = max(abs(q.x) - 6.2, 0.f);
            float d = length(vec2(ends, q.y));
            float hole = length(q - vec2(6.93, 0.));
            base *= 1. - .94 * max(g(d / .42), g(hole / 1.8));
            base *= 1.
                    + (.39 + .34 * sin(13. * q.x)) * (.82 - .33 * tanh(clamp(q.y, -4.f, 4.f)))
                          * g((d - 1.22) / .51) * S(.67, 2.43, hole);
        }
    }
    if (id == 25 || id == 26)
        base *= 1. - .28 * g((t - .97) / .014);
    if (id == 21 || id == 22) {
        float dart = p.x - (id == 21 ? -127. : 126.) - .059 * (p.y - 176.);
        base *= 1. - .169 * g(dart / .744) + .072 * g((dart + 1.03) / .971);
    }
    if (id == 34 || id == 35)
        base *= .48;
    float edge = sat(1. - dot(n, v));
    vec3 light =
        ao * (vec3(.219, .233, .241) + .135 * edge) + sh * key * sat(dot(n, l)) + rh * rim * sat(dot(n, r));
    float sheen = (shirt ? .26 : tie ? .482 : .21) * micro(n, l, v, tie ? .56 : .78) * sh;
    return base * light + sheen * (1. + .57 * grain) + ao * .013 * pow(edge, 5.f);
}

Pixel trace(Settings s, vec2 xy, inout uint seed) {
    vec3 ro = localize(vec3(s.cx - s.dx, s.cy - s.dy, s.fx) / s.scale, s);
    vec3 d = localize(unit(vec3(xy - vec2(s.cx, s.cy), -s.fx)), s);
    if (s.lens > 0) {
        vec3 focus = ro + d * ((s.fx / s.scale - s.focus) / (-dot(d, localize(vec3(0, 0, 1), s))));
        ro += localize(vec3(turn(vec2(s.lens * sqrt(rand(seed)), 0), 2 * pi * rand(seed)), 0), s);
        d = unit(focus - ro);
    }

    rayQueryEXT query;
    rayQueryInitializeEXT(query, scene, gl_RayFlagsOpaqueEXT, 255u, ro, .01, d, 30000.);
    while (rayQueryProceedEXT(query)) {
    }
    if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT)
        return s.mode == 6
                   ? Pixel(vec4(0, 0, 0, -1), vec4(0))
                   : Pixel(vec4(0),
                           vec4(s.mode == 0 ? backdrop(xy / vec2(s.w, s.h), s.light) : vec3(.085), 0));
    uint j = 3u * uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, true));
    vec2 uv = rayQueryGetIntersectionBarycentricsEXT(query, true);
    float hitDistance = rayQueryGetIntersectionTEXT(query, true);
    float a = 1. - uv.x - uv.y;
    Vertex A = fetchVertex(I[j]), B = fetchVertex(I[j + 1]), C = fetchVertex(I[j + 2]);
    vec3 p = ro + hitDistance * d;
    vec3 n = unit(a * vec3(A.n.xyz) + uv.x * vec3(B.n.xyz) + uv.y * vec3(C.n.xyz));
    if (dot(n, d) > 0 && !(A.data.x >= 10 && A.data.x <= 16))
        n = -n;
    vec4 data = a * vec4(A.data) + uv.x * vec4(B.data) + uv.y * vec4(C.data);
    int mat = int(A.data.x);
    // A single pinhole sample yields the rest position, chart and normal for PASS 4.
    if (s.mode == 6)
        return Pixel(vec4(p, float(mat)), vec4(data.y, data.z, n.x, n.y));
    vec3 v = -d;
    bool fiber = mat >= 10 && mat <= 16;
    vec3 L = unit(localize(vec3(.59, -.52, 1.03), s));
    vec3 R = unit(localize(vec3(-.96, -.42, -.54), s));
    vec3 keyColor = vec3(1.04, 1., .976) * 1.12;
    vec3 rimColor = vec3(.35, .371, .424);
    if (s.light == 2) {
        L = unit(localize(vec3(.92, -.31, .165), s));
        R = unit(localize(vec3(-.82, -.48, -.72), s));
        keyColor = vec3(1.41, 1.19, 1.);
        rimColor = vec3(.54, .76, 1.17);
    }
    if (s.light == 4) {
        L = unit(localize(vec3(.495, -.6, .94), s));
        R = unit(localize(vec3(-.92, -.47, -.63), s));
        keyColor = vec3(1.06, 1.04, .98);
        rimColor = vec3(.36, .44, .56);
    }
    if (s.light == 3) {
        L = unit(localize(vec3(-.91, -.45, .54), s));
        R = unit(localize(vec3(.56, -.58, -.82), s));
        keyColor = vec3(2.02, 1.21, .68);
        rimColor = vec3(.56, .33, .74);
    }
    if (s.light == 4) {
        L = unit(localize(vec3(.87, -.32, .67), s));
        R = unit(localize(vec3(-.92, -.46, -.62), s));
        keyColor = vec3(1.86, 1.47, 1.12);
        rimColor = vec3(.43, .63, 1.05);
    }
    if (s.light == 6) {
        L = unit(localize(vec3(-.97, -.44, .39), s));
        R = unit(localize(vec3(.73, -.34, -.47), s));
        keyColor = vec3(1.38, 1.47, 1.62);
        rimColor = vec3(.91, .69, .48);
    }
    vec3 flash = unit(v + localize(vec3(-.009, -.124, .0), s));
    if (s.light == 1 || s.light == 5) {
        L = unit(localize(vec3(.127, -.662, .951), s));
        R = unit(localize(vec3(-.86, -.36, -.79), s));
        keyColor = vec3(1.125, 1.082, 1.066) * (s.light == 5 ? 1.287 : 1.);
        rimColor = vec3(.069, .076, .085);
    }
    vec3 geo = n;
    if (fiber)
        geo = unit(v - dot(n, v) * n);
    vec3 O = p + geo * (fiber ? .021 : .044);
    vec3 h = hemi(geo, seed);
    float occ = block(O, h, 88.);
    float ao = 1. - .94 * exp(-occ * .066);
    bool closeKey = s.light == 1 || s.light == 5;
    vec3 l = sampleDisk(L, s.light == 2 ? .31 : closeKey ? .651 : .536, seed), r = sampleDisk(R, .367, seed);
    vec3 bulb = closeKey ? flash : L;
    if (closeKey && rand(seed) < .442)
        l = sampleDisk(flash, .086, seed);
    float sh = block(O, l, 380) > 379. ? 1. : 0.;
    float rh = block(O, r, 380) > 379. ? 1. : 0.;
    if (s.mode == 1) {
        float f =
            .375
            * (ao * (.46 - .16 * n.y) + 1.06 * max(0.f, dot(n, l)) * sh + .39 * max(0.f, dot(n, r)) * rh);
        if (fiber)
            f = .021 * (.58 + 2.4 * data.z * data.z) * (.54 + 1.6 * sh);
        return Pixel(vec4(vec3(f), 0), vec4(0));
    }
    if (s.mode == 3)
        return Pixel(vec4(n * .5 + .5, 0), vec4(0));
    if (s.mode == 4)
        return Pixel(vec4(vec3(mat == 1 || mat == 2 ? .08 : .7), 0), vec4(0));
    if (fiber)
        return Pixel(vec4(0), vec4(fibre(p, n, v, data, l, keyColor, rimColor, r, sh, rh, ao), 0));
    if (mat == 1 || mat == 2)
        return Pixel(vec4(0), vec4(ocular(p, v, n, L, R, keyColor, ao, sh, rh, bulb), 0));
    if (mat >= 5 && mat <= 8 && data.z < .143) {
        vec3 ft = reflect(-v, n);
        float t = sat(dot(ft, bulb));
        float wet = 1.21 * pow(t, 133.f) + .033 * pow(t, 16.f) + .13 * pow(sat(dot(ft, R)), 12.f);
        vec3 c = mat <= 6 ? vec3(.541, .249, .193) : vec3(.087, .026, .017);
        c *= (.415 + .585 * ao) * (.49 + .45 * sh);
        c *= .88 + .21 * sin(data.y * pi) + .24 * N(p * .73);
        c *= .69 + .35 * S(.0, .21, min(data.y, 1. - data.y));
        c += wet * (.29 + .41 * N(p * 4.31));
        if (mat <= 6) {
            float innerLip = S(.088, .144, data.z);
            float pos = data.y;
            float stipple = N(p * 1.42);
            vec3 dermis = vec3(.332, .128, .092) * (.38 + .38 * ao + .33 * sh + .16 * stipple);
            float corners = 1. - S(.0, .24, min(pos, 1. - pos));
            dermis *= 1. - .48 * corners;
            c = mix(dermis, c, .41 + .28 * innerLip + .12 * stipple);
            c *= 1. - .26 * g((data.z - .131) / .013);
            c += vec3(.026, .018, .024) * g((data.z - .126) / .007) * sat(.25 + 2.3 * stipple);
        } else {
            float corner = S(.31, .48, abs(data.y - .5));
            c = mix(c, vec3(.187, .061, .043) * (.58 + .54 * sh), corner * .71);
            c *= 1. + .22 * N(p * 1.69);
        }
        return Pixel(vec4(0), vec4(c, 0));
    }
    if (mat >= 20)
        return Pixel(vec4(0), vec4(cloth(p, data, n, v, l, r, keyColor, rimColor, ao, sh, rh), 0));
    float rough = .5, spec = .62;
    bool isLid = mat >= 5 && mat <= 8;
    vec2 film = vec2(0., .35);
    vec3 albedo = skin(p, n, isLid ? 0 : mat, rough, spec, film);
    if (isLid) {
        float rim = g((data.z - .138) / .028);
        spec += .36 * rim;
        rough -= .079 * rim;
    }
    vec3 fill = mix(vec3(.178, .129, .105), vec3(.243, .272, .301), sat(.56 - .67 * geo.y));
    if (closeKey)
        fill = mix(vec3(.181, .132, .115), vec3(.242, .257, .289), sat(.51 - .61 * geo.y));
    if (s.light == 2)
        fill *= .53;
    if (s.light == 3)
        fill *= vec3(1.21, .72, .53);
    if (s.light == 4)
        fill *= vec3(1.37, 1.26, 1.34);
    if (s.light == 5)
        fill *= 1.32;
    if (s.light == 6)
        fill *= vec3(.72, .73, .81);
    vec3 irradiance = fill * (.085 + .915 * ao);
    vec3 wrap = vec3(.196, .113, .063);
    vec3 key = saturate((dot(l, n) + wrap) / (1. + wrap));
    vec3 edge = saturate((dot(r, n) + wrap) / (1. + wrap));
    irradiance += key * keyColor * sh + edge * rimColor * rh;
    if (s.light == 4) {
        vec3 frontLamp = sampleDisk(unit(localize(vec3(-.29, -.18, 1.), s)), .24, seed);
        float vis = block(O, frontLamp, 321) > 320. ? 1. : 0.;
        irradiance += vec3(.292, .238, .187) * vis * sat(dot(n, frontLamp));
    }
    vec3 glint = spec * (micro(n, l, v, rough) * sh * keyColor + micro(n, r, v, rough) * rh * rimColor);
    glint += spec * ao * (.0053 + .021 * pow(1. - sat(dot(n, v)), 3.f));
    if (film.x > 0.) {
        glint += film.x * (micro(n, l, v, film.y) * sh * keyColor + micro(n, r, v, film.y) * rh * rimColor);
    }
    if (s.light == 4)
        glint += spec * .245 * micro(n, unit(localize(vec3(-.127, -.139, 1.), s)), v, rough * .95) * ao;
    vec3 scatter = vec3(.094, .034, .014) * (.39 + .61 * ao) * (1. - sh) * sat(dot(geo, L) + .25);
    scatter += vec3(.043, .015, .006) * sat(1. - ao) * (.24 + .76 * sh);
    if (mat == 3 || mat == 4)
        scatter += (p.x < 0. ? .31 : 1.) * vec3(.138, .044, .027) * sat(-dot(geo, R)) * (.3 + .7 * ao);
    if (mat == 0 || isLid) {
        float lining =
            S(-4., 12., p.z) * g((abs(p.x) - 9.38) / 3.71) * g((p.y - nare(abs(p.x), sign(p.x)) - 1.) / .86);
        float pit = S(.14, .89, lining);
        glint *= 1. - .74 * pit;
        scatter *= 1. - .83 * pit;
        irradiance *= 1. - .67 * pit;
    }
    return Pixel(vec4(albedo * irradiance + scatter, 1.), vec4(glint, hitDistance - s.fx / s.scale));
}
void main() {
    int k = index1D();
    Settings s = camera;
    if (k >= s.w * s.h)
        return;
    vec2 xy = vec2(k % s.w, k / s.w);
    Pixel value = Pixel(vec4(0), vec4(0));
    if (s.first > 0)
        value = accum[k];
    vec2 shift = vec2(random(2 * k), random(2 * k + 1));
    for (int i = s.first; i < s.first + s.samples; i++) {
        uint seed = hash(k + hash(i));
        vec2 offset = fract(shift + float(i) * vec2(.754877666, .56984029));
        if (s.mode == 0) {
            float blur =
                s.scale * (rand(seed) < .802 ? .086 : .449) * sqrt(-2. * log(max(rand(seed), .0001f)));
            offset += turn(vec2(blur, 0), rand(seed) * 2 * pi);
        }
        Pixel t = trace(s, xy + offset, seed);
        if (any(isnan(t.diff)) || any(isnan(t.spec)) || any(isinf(t.diff)) || any(isinf(t.spec)))
            atomicAdd(issues, 1u);
        else {
            value.diff += t.diff;
            value.spec += t.spec;
        }
    }
    accum[k] = value;
}
#elif PASS == 3
void main() {
    int k = index1D();
    Settings s = camera;
    if (k >= s.w * s.h)
        return;
    Pixel src = accum[k];
    float skin = src.diff.w;
    vec3 color = src.diff.xyz;
    if (skin > 0) {
        float depth = src.spec.w / skin;
        ivec2 coord = ivec2(k % s.w, k / s.w);
        vec3 total = color * 1.5, weight = vec3(skin * 1.5);
        // Bilateral, depth-limited diffusion of dermal light only
        for (int i = 0; i < 56; i++) {
            float f = (i + .5) / 56., d = 5.41 * f * f;
            vec2 dir = turn(vec2(d * s.scale, 0), 2.399963 * i);
            ivec2 xy = clamp(coord + ivec2(round(dir)), ivec2(0), ivec2(s.w - 1, s.h - 1));
            Pixel nb = accum[xy.x + xy.y * s.w];
            if (nb.diff.w <= 0)
                continue;
            float dz = nb.spec.w / nb.diff.w - depth;
            float r2 = d * d + .41 * dz * dz;
            vec3 w = (exp(-r2 / vec3(3.06, 1.19, .54)) + .216 * exp(-r2 / vec3(11.87, 4.19, 2.76))) * f * 14.;
            total += w * nb.diff.xyz;
            weight += w * nb.diff.w;
        }
        color = mix(color, total * skin / weight, vec3(.661, .49, .384));
    }
    vec3 rgb = (color + src.spec.xyz) * (s.exposure / s.samples);
    if (s.mode == 0) {
        rgb += vec3(.00132, .00097, .00088);
        float lum = dot(rgb, vec3(.2126, .7152, .0722));
        rgb = mix(vec3(lum), rgb, .978);
        rgb = pow(max(vec3(0), rgb), vec3(1.054)) * 1.078;
    }
    vec3 overflow = max(rgb - .636, vec3(0));
    rgb = min(rgb, .636f) + overflow / (1. + overflow / .364);

    rgb = mix(1.055 * pow(max(vec3(0), rgb), vec3(1. / 2.4)) - .055, 12.92 * rgb,
              lessThan(rgb, vec3(.0031308)));
    if (s.mode == 0) {
        vec3 grain = vec3(random(9431 * k), random(313 * k), random(k * 17 + 1));
        vec3 coord = vec3(vec2(k % s.w, k / s.w) / 1.31, 67);
        float grainLo = .00851 * N(coord);
        rgb += .0142 * (grain - .5) + grainLo;
    }

    uvec3 q = uvec3(clamp(rgb * 255. + .5 + random(23 * k) - random(31 * k), 0., 255.));
    rgba[k] = q.x | (q.y << 8) | (q.z << 16) | 0xff000000u;
}
#else
#error Undefined portrait pass
#endif
#else

// PASS 4. Offline build sequence of the same fixed portrait.
// Bind 0 = width, height (int), presentation time (float in seconds).
// 1, 2 = PASS 2 mode 6 records from bare and full geometry respectively.
// 3 = twelve sequential PASS 3 RGBA8 images, each width*height pixels.
// Order: clay, raking light, bare skin, eyebrows, 10%, 41%, full beard,
// then add 2.1%, 10.5%, 32%, 63% and 100% of the scalp strands in order.
// The host builds each subset by shortening the corresponding ribbon grids.
// 4 = RGBA8 output, same byte order as PASS 3. Dispatch once per frame.
struct Hit {
    vec4 p, uv;
};
struct Cue {
    int w, h;
    float seconds;
};
layout(std430, binding = 0) readonly buffer Timing {
    Cue c;
};
layout(std430, binding = 1) readonly buffer Surface {
    Hit base[];
};
layout(std430, binding = 2) readonly buffer Groom {
    Hit strands[];
};
layout(std430, binding = 3) readonly buffer Plates {
    uint images[];
};
layout(std430, binding = 4) writeonly buffer Movie {
    uint result[];
};
float sat(float x) {
    return clamp(x, 0., 1.);
}
float S(float a, float b, float x) {
    return smoothstep(a, b, x);
}
float G(float x) {
    return exp(-x * x);
}
float randomFilm(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return float(x ^ (x >> 16)) * 2.3283064365387e-10;
}
float crossLine(float x, float w) {
    return 1. - S(w * .27, w, abs(fract(x + .5) - .5));
}
vec3 plate(int n, int j, int i) {
    return unpackUnorm4x8(images[n * j + i]).rgb;
}
vec3 lay(vec3 existing, vec3 next, float amount, float order, float margin) {
    return mix(existing, next, S(-margin, margin, mix(-margin, 1. + margin, amount) - sat(order)));
}
void main() {
    int k = index1D();
    int count = c.w * c.h;
    if (int(k) >= count)
        return;
    float t = c.seconds * .94;
    vec2 uv = (vec2(k % c.w, k / c.w) + .5) / vec2(c.w, c.h);
    Hit hit = base[k], full = strands[k];
    vec3 p = hit.p.xyz;
    int mat = int(hit.p.w);
    vec2 q = hit.uv.xy;
    vec3 n = normalize(vec3(hit.uv.zw, sqrt(max(.0001f, 1. - dot(hit.uv.zw, hit.uv.zw)))));
    float broad = G(length((uv - vec2(.52, .385)) * vec2(1.14, 1.04)) / .59);
    float grain = randomFilm(uint(k) + 3941u) - .5;
    vec3 bg = vec3(.027, .039, .046) + vec3(.075, .08, .081) * broad + .009 * grain;
    vec3 color = bg;
    vec3 ka = plate(count, 0, k);
    vec3 edge = plate(count, 1, k);
    vec3 clay = mix(edge, ka, .14 + .86 * S(4.51, 6.34, t));
    vec3 bare = plate(count, 2, k);
    vec3 finished = plate(count, 11, k);
    vec3 ink = vec3(.85, .887, .813);
    vec3 copper = vec3(1., .699, .387);
    if (mat >= 0) {
        bool cloth = mat >= 20;
        float order = cloth ? (.69 + .36 * (uv.y - .64) / .48 + .042 * uv.x)
                            : .01 + .65 * (p.y + 105.) / 245. + .078 * (uv.x - .5);
        float form = .44 + .52 * ka.x;
        vec2 chart = cloth      ? q * vec2(37, 26)
                     : mat == 0 ? q * vec2(128, 55)
                     : mat < 3  ? q * vec2(13, 7)
                     : mat < 5  ? q * vec2(22, 11)
                                : q * vec2(26, 5);
        vec2 line = abs(fract(chart + .5) - .5);
        float thick = mat == 0 ? .059 : .048;
        float row = crossLine(chart.y, thick * .84);
        float col = crossLine(chart.x, .092);
        float nodes = 1. - S(.064, .152, length(line));
        float frontier = (t - .024) / 2.58 - order;
        float appear = S(-.038, .002, frontier);
        float join = S(.015, .175, frontier);
        float net = S(.075, .38, frontier);
        float rim = pow(1. - sat(n.z), 2.f);
        float wires = max(nodes * .87, max(.63 * row * join, .69 * col * net));
        float glint = .29 * G((frontier - .019) / .033) + .21 * G((frontier - .11) / .16);
        vec3 graphite = vec3(.13, .145, .154) * (.16 + .76 * ka.x + .61 * edge.x) + .17 * rim;
        color = mix(bg,
                    graphite * net + bg * (1. - net)
                        + mix(ink, copper, .7 * G((frontier - .08) / .083)) * wires * form * (.9 + glint)
                        + glint * .06,
                    appear);
        float relief = length((p - vec3(-14., -17., 3.)) / vec3(121., 189., 141.));
        float depth = cloth ? .75 + .25 * (uv.y - .66) * 2.77 : .57 * relief + .08 * order + .062;
        float field =
            depth + .016 * sin(.23 * p.y + .08 * p.z) + .01 * sin(.31 * p.x - .36 * p.z) + .013 * grain;
        float solid = (t - 2.42) / 2.47 - field;
        color = mix(color, clay * vec3(1.032, 1., .957), S(-.155, .094, solid));
        color += copper * .095 * G((solid + .032) / .067) * wires;
        // Regain the soft light, then bring up the individual materials in rest space.
        float textile = S(.0, 1., (t - 5.65) / 2.19);
        if (cloth) {
            float pattern = .31 * (1. - uv.y) * 5. + .22 * abs(uv.x - .47) + .091 * float(mat % 3)
                            + .021 * sin(p.x * .38) + grain * .011;
            color = lay(color, bare, textile, pattern, .067);
        } else {
            float center = length((p - vec3(-11., -6., 12.)) / vec3(116, 194, 171));
            float k0 = .76 * center + .093 * order + .036 * sin(.076 * p.x + .075 * p.y)
                       + .031 * sin(.116 * p.y - .32 * p.z) + grain * .042;
            bool ocular = mat == 1 || mat == 2;
            float pigment = ocular ? S(7.18, 8.36, t) : S(6.83, 9.51, t);
            if (ocular)
                k0 = .14 + .61 * sat(length(q - .5) * 1.61) + .204 * q.x;
            vec3 pigmentbase = mix(clay * vec3(1.032, 1., .957), bare, .46);
            color = lay(color, pigmentbase, pigment, k0, .153);
            color = lay(color, bare, pigment, k0 + .08, .12);
        }
    }
    if (mat < 0) {
        float room = .68 * (1. - uv.y) + .24 * uv.x + .037 * sin(uv.x * 6.12);
        color = lay(color, bare, S(5.26, 7.69, t), room, .34);
    }
    if (t >= 8.53) {
        // Each population is traced on the same geometry and at the same focal plane.

        vec3 hairs = plate(count, 3, k);
        vec2 st = full.uv.xy;
        float d = randomFilm(uint(k) * 531u);
        float o = abs(uv.x - .462) * 2.24 + .17 * st.x + .08 * d;
        color = lay(color, hairs, S(8.61, 9.94, t), o, .22);
        // Advance through nested sets of the actual strand curves.
        for (int j = 4; j < 12; j++) {
            float begin = j <= 6 ? 9.44 + .634 * (j - 4) : 11.15 + .561 * (j - 7);
            float z = S(begin, begin + 1.19, t);
            if (z <= 0.)
                continue;
            vec3 layer = plate(count, j, k);

            float ord = j <= 6
                            ? clamp(.23 + (uv.y - .458) * 1.38 + .121 * d, .0f, 1.f)
                            : clamp(.13 + .41 * abs(uv.x - .51) + .62 * (.25 - uv.y) + .42 * st.x + .067 * d,
                                    .0f, 1.f);
            float gain = S(-.25, .25, mix(-.25, 1.25, z) - ord);
            color = mix(color, layer, gain);
        }
        color = mix(color, finished, S(14.33, 14.91, t));
    }
    result[k] = packUnorm4x8(vec4(clamp(color, 0., 1.), 1.));
}
#endif
