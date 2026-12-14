#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec3 position;
layout(location = 1) in vec4 surface;
layout(location = 2) in uint cell;
uniform highp sampler2D lattice;
uniform highp sampler2D grains;
uniform vec3 camera;
uniform mat3 basis;
uniform int mode, wall, material;
out vec3 rest, point, normal;
out float occlusion, edge, strain, groom;
flat out int piece;
vec3 spin(vec3 p, vec4 q) { return p + 2. * cross(q.xyz, cross(q.xyz, p) + q.w * p); }
vec3 pull(vec2 xy) {
    vec2 uv = clamp((xy / 8. + 32.5) / 65., vec2(.01), vec2(.99));
#ifdef INTERPOLATE
    vec2 xyTex = uv * 65. - .5;
    ivec2 q = ivec2(floor(xyTex));
    vec2 f = fract(xyTex);
    return mix(mix(texelFetch(lattice, q, 0).xyz, texelFetch(lattice, q + ivec2(1, 0), 0).xyz, f.x),
               mix(texelFetch(lattice, q + ivec2(0, 1), 0).xyz, texelFetch(lattice, q + 1, 0).xyz, f.x),
               f.y);
#else
    return textureLod(lattice, uv, 0.).xyz;
#endif
}
void main() {
    rest = position / 80.;
    vec3 p = rest, n = surface.xyz;
    occlusion = surface.w;
    piece = int(cell & 1023u);
    groom = float((cell >> 10u) & 15u) / 15.;
    edge = 0.;
    strain = 0.;
    if (mode == 1) {
        vec3 t = texelFetch(grains, ivec2(piece, 0), 0).xyz;
        vec4 q = texelFetch(grains, ivec2(piece, 1), 0);
        vec4 state = texelFetch(grains, ivec2(piece, 2), 0);
        edge = state.w;
        if (wall == 2 || wall == -4) {
            if (edge != 1.) {
                gl_Position = vec4(3, 3, 3, 1);
                return;
            }
            float r = sin(dot(p, vec3(1.58, .291, 1.04))) * sin(dot(p, vec3(-.51, 1.8, .57)));
            p.z -= 19. + 3.4 * r + 3. * sin(p.x * .37 + p.y * .31);
            p.xy = mix(p.xy, state.xy, .056);
            n = vec3(0, 0, 1);
        } else {
            if (wall > 0 && edge <= 0.) {
                gl_Position = vec4(3, 3, 3, 1);
                return;
            }
            if ((cell & 32768u) != 0u) {
                p -= n * (material == 2 ? 3. : material == 12 ? 6. : 8.);
                if (material != 2)
                    p.z -= 11.;
                p.xy = mix(p.xy, state.xy, .103);
            }
            p = state.xyz + t + spin((p - state.xyz) * (1. - .053 * min(edge, 1.)), q);
            n = spin(n, q);
        }
    } else {
        vec2 dx = vec2(4., 0.);
        vec3 offset = pull(p.xy);
        vec3 x = vec3(1, 0, 0) + (pull(p.xy + dx) - pull(p.xy - dx)) * .125;
        vec3 y = vec3(0, 1, 0) + (pull(p.xy + dx.yx) - pull(p.xy - dx.yx)) * .125;
        vec3 z = vec3(0, 0, 1);
        strain = length(offset);
        n = mat3(cross(y, z), cross(z, x), cross(x, y)) * n;
        p += offset;
    }
    normal = n;
    point = p;
    if (wall == -3) {
        vec3 shadow = basis * p;
        gl_Position = vec4(shadow.xy / 292., -shadow.z / 512., 1.);
        return;
    }
    float k = 1. - p.z / 2096.94;
    gl_Position = vec4(p.xy * camera.xy + vec2(0, camera.z * k), -p.z / 680., k);
}
