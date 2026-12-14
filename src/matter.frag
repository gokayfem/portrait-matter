#version 300 es
precision highp float;
precision highp int;
uniform vec3 lamp;
uniform float exposure;
uniform int material;
uniform int wall;
out vec4 color;
#ifdef BALL
uniform vec2 resolution;
#else
in vec3 rest, point, normal;
in float occlusion, edge, strain, groom;
uniform sampler2D shadowMap, backMap;
uniform vec3 camera;
uniform mat3 basis;
flat in int piece;
#endif
float sat(float x) { return clamp(x, 0., 1.); }
float sq(float a) { return a * a; }
float gauss(float d) { return exp(-d * d); }
float hash(vec3 p) {
    uvec3 a = floatBitsToUint(p + 1024.);
    a = (a >> 12u) ^ a;
    uint s = a.x * 1597334677u ^ a.y * 3812015801u ^ a.z * 2798796415u;
    s ^= s >> 16u;
    s *= 2246822519u;
    s ^= s >> 13u;
    s *= 3266489917u;
    s ^= s >> 16u;
    return float(s) * (1. / 4294967296.);
}
float noise(vec3 p) {
    vec3 k = floor(p), f = fract(p);
    f = f * f * (3. - 2. * f);
    vec3 i = vec3(1, 0, 0), j = i.yxz, h = i.yzx;
    return mix(mix(mix(hash(k), hash(k + i), f.x), mix(hash(k + j), hash(k + i + j), f.x), f.y),
               mix(mix(hash(k + h), hash(k + i + h), f.x), mix(hash(k + j + h), hash(k + 1.), f.x), f.y),
               f.z);
}
float stone(vec3 p) {
    float r = .53 * noise(p);
    p = p.yzx * 2.13 + 3.;
    r += .26 * noise(p);
    p = p.yzx * 2.07 + 4.6;
    return r + .14 * noise(p) + .07 * noise(p * 2.08);
}
// Radiance from strip softboxes and a curved studio cyclorama.
vec3 studio(vec3 r, float blur) {
    vec3 z = normalize(lamp), x = normalize(cross(vec3(0, 1, 0), z)), y = cross(z, x);
    vec3 w = vec3(dot(x, r), dot(y, r), dot(z, r));
    float s = blur * blur;
    float card = (1. - smoothstep(.075, .126 + s, abs(w.x + .12 * w.y))) *
                 (1. - smoothstep(.24, .37 + s, abs(w.y))) * step(0., w.z);
    float longbox = gauss((w.x + .24 + .22 * w.y) / (.029 + s)) * smoothstep(.4, .95, w.z);
    float b = gauss((r.y - .17 + .19 * r.x) / (.056 + .32 * s)) * (.12 + .88 * sq(1. - abs(r.z)));
    float side = gauss((r.z + .31 + .36 * r.x) / (.098 + s * .63)) * smoothstep(-.42, .18, r.y);
    float over = gauss((r.y - .68) / (.08 + s)) * smoothstep(.07, .5, -r.z);
    vec3 env = mix(vec3(.016, .018, .027), vec3(.56, .615, .73), smoothstep(-.03, .91, r.y + .17 * r.x));
    env += vec3(1., .92, .84) * (.25 * gauss((r.y + .65) / .18) + .59 * gauss((r.y + .42) / .08));
    env *= .18 + .82 * smoothstep(-.58, -.02, w.x + .56) * smoothstep(-.68, .1, -w.x + .48);
    env += vec3(1., .94, .84) * (16. * card + 5. * longbox + 2. * pow(max(0., w.z), 14.)) / (1. + 7. * s);
    env += vec3(.72, .86, 1.) * (7. * side + 2.9 * b + 3.3 * over) / (1. + 4. * s);
    return env;
}
vec3 spectrum(float phase) { return .5 + .5 * cos(6.283185 * (phase + vec3(0., .324, .667))); }
vec3 display(vec3 c) {
    c = max(vec3(0.), c * exposure);
    vec3 a = c * (2.36 * c + .044) / (c * (2.31 * c + .62) + .234);
    return pow(clamp(a, vec3(0), vec3(1)), vec3(.454545));
}
#ifndef BALL
float visibility(vec3 p, vec3 n, float nl) {
    vec3 q = basis * (p + n * .91);
    vec2 uv = .5 + q.xy / 584.;
    float k = 0.;
    float bias = 1.33 + 2.31 * (1. - abs(nl));
    for (int j = 0; j < 14; j++) {
        float i = float(j) + .5;
        vec2 off = sqrt(i / 14.) * vec2(cos(2.4 * i), sin(2.4 * i));
        vec2 sampleUV = uv + off * .006;
        vec4 tex = texture(shadowMap, clamp(sampleUV, .001, .999));
        float z = dot(tex.xy, vec2(1., 1. / 255.)) * 720. - 360.;
        k += smoothstep(-bias - 4.2, -bias * .32, q.z - z);
    }
    return k / 14.;
}
vec4 back(vec3 p) {
    vec2 uv = p.xy * camera.xy / (1. - p.z / 2096.94) * .5 + vec2(.5, .5 + camera.z * .5);
    vec4 tex = texture(backMap, clamp(uv, .001, .999));
    return vec4(tex.xyz * 2. - 1., tex.w * 376. - 256.);
}
#endif
void main() {
    int m = material;
#ifdef BALL
    vec2 u = 2. * gl_FragCoord.xy / resolution - 1.;
    float rad = length(u);
    if (rad > 1.)
        discard;
    vec3 N = vec3(u, sqrt(1. - dot(u, u)));
    vec3 P = N * 24.;
    vec3 Q = P;
    float ao = 1., strain = 0., edge = 0., groom = 0.;
#else
    if (wall == -3) {
        float z = ((basis * point).z + 360.) / 720.;
        float t = fract(z * 255.);
        color = vec4(z - t / 255., t, 0, 1);
        return;
    }
    if (wall == -2) {
        color = vec4(normalize(normal) * .5 + .5, (point.z + 256.) / 376.);
        return;
    }
    if (wall == -1 || wall == -4) {
        color =
            vec4(float((piece + 1) & 255) / 255., float((piece + 1) >> 8) / 255., .5 + point.z / 512., 1.);
        return;
    }
    vec3 N = normalize(normal + vec3(0, 0, .00001)), P = point, Q = rest;
    float ao = clamp(occlusion, .05, 1.);
    if (wall > 0) {
        vec3 broken = normalize(cross(dFdx(P), dFdy(P)) + vec3(0, 0, 1e-7));
        N = wall == 1 ? broken : normalize(broken * .64 + vec3(0, 0, .62));
    }
#endif
    vec3 V = normalize(vec3(0., 0., 2097.) - P);
    if (dot(N, V) < 0.)
        N = -N;
    vec3 L = normalize(lamp);
    // Gouges follow lock direction over the scalp, temples, brows and beard.
    if (groom > 0. && wall == 0) {
        float top = smoothstep(65., 91., Q.y);
        float beard = 1. - smoothstep(-16., 15., Q.y);
        float side = smoothstep(30., 78., abs(Q.x - 15.));
        float strand =
            mix(Q.y + .004 * sq(Q.x - 10.), Q.x + .13 * Q.y + .005 * (Q.y + 23.) * (Q.x + 5.), beard);
        strand = mix(strand, mix(Q.x + .0043 * (Q.x - 12.) * Q.z, Q.y - .18 * Q.z, side), top);
        strand += 4.5 * noise(Q * .053) + 1.14 * noise(Q * .125) + .28 * noise(Q * .47);
        float density = noise(Q * .13) * .91 + noise(Q * .45) * .35;
        float fade = 1. - smoothstep(.48, 1.51, fwidth(strand));
        vec3 T = normalize(mix(vec3(0, 1, 0), vec3(1, 0, 0), mix(beard, 1. - side, top)));
        float flutes = sin(1.3 * strand) + .87 * sin(2.21 * strand + .8) + .78 * sin(3.7 * strand);
        flutes += fade * (noise(vec3(strand * 4., Q.y * .15, Q.z * .1)) - .5) * 2.5;
        float groove = pow(.5 + .5 * cos(strand * 2.6), 3.);
        N = normalize(N + T * flutes * .069 * groom * density * (.37 + .63 * fade));
        ao *= 1. - groom * (.18 + .064 * groove + .07 * density);
    }
    float grain = hash(floor(Q * 4.2)) - .5;
    float a = noise(Q * .25);
    vec3 base = vec3(.65);
    float rough = .34, metal = 0., ior = 1.47, wrap = .16;
    float transmission = 0., satin = 0., bump = .006, haze = 0.;
    vec3 sigma = vec3(0), scatter = vec3(0), fire = vec3(0);
    if (m == 0) {
        base = vec3(.61, .003, .013);
        ior = 1.35;
        rough = .109;
        wrap = .18;
        transmission = .865;
        sigma = vec3(.78, 6.6, 4.72);
        scatter = vec3(.38, .002, .008);
        bump = .003;
        // Inclusions embedded in the gel, with the low edge catching transmitted light.
        vec3 q = Q * .24;
        float b = hash(floor(q)), sz = .012 + .093 * pow(b, 6.);
        vec3 f = fract(q) - .22 - .55 * vec3(b, fract(64. * b), fract(341. * b));
        fire =
            vec3(.78, .32, .23) * gauss((length(f.xy) - sz) * 96.) * gauss(f.z * 3.) * sat(.4 - f.y * 11.);
    } else if (m == 1) {
        base = vec3(.82, .865, .94);
        metal = 1.;
        rough = .115;
        bump = .002;
    } else if (m == 2) {
        base = vec3(.24, .54, .61);
        rough = .067;
        transmission = .96;
        ior = 1.52;
        sigma = vec3(.58, .14, .105);
        scatter = vec3(.054, .13, .14);
        bump = .001;
    } else if (m == 3) {
        float k = stone(Q * .041);
        float r = .068 * Q.y + .02 * Q.z + .039 * Q.x + 2.84 * k + .09 * noise(Q * .56);
        float d = abs(sin(r));
        float fine = gauss(sin(3.2 * r + k * 6.) / .081);
        float veins = (.41 * gauss(d / .135) + .32 * gauss(d / .024) + .18 * fine) *
                      smoothstep(.21, .75, a * .29 + .72 * noise(Q * .027));
        base = mix(vec3(.45, .48, .5), vec3(.97, .92, .8), smoothstep(.24, .8, k)) *
               (1. - veins + .075 * grain);
        rough = .34;
        wrap = .31;
        bump = .021;
    } else if (m == 4) {
        base = vec3(.99, .546, .114);
        metal = 1.;
        rough = .24;
        bump = .009;
    } else if (m == 5) {
        base = vec3(.29, .038, .57);
        ior = 1.56;
        rough = .17;
        float band = .5 + .5 * sin(dot(Q, vec3(.13, .16, .12)) + 8. * stone(Q * .04));
        transmission = .76;
        sigma = vec3(1.4, 2.95, .3) * (.4 + .85 * band);
        fire = vec3(.31, .14, .43) * pow(band, 9.) * noise(Q * .18);
        scatter = vec3(.34, .029, .66);
        bump = .02;
    } else if (m == 6) {
        base = vec3(.53, .122, .049) * (.73 + .48 * stone(Q * .096) + .14 * grain);
        rough = .77;
        wrap = .15;
        bump = .082;
    } else if (m == 7) {
        base = vec3(.48, .58, .72);
        rough = .193;
        wrap = .4;
        float d = hash(floor(Q * .53 + noise(Q * .67) * .81));
        float f = dot(normalize(V + L), N);
        fire = spectrum(d + .61 * f + .48 * noise(Q * .085)) * sq(noise(Q * .19)) *
               smoothstep(.33, 1., d + .4 * f) * 1.23;
        transmission = .22;
        sigma = vec3(.48, .19, .1);
        scatter = vec3(.54, .74, .99);
    } else if (m == 8) {
        float k = stone(Q * .072);
        base = mix(vec3(.008, .132, .068), vec3(.14, .66, .34), smoothstep(.23, .86, k));
        transmission = .58;
        sigma = vec3(2.64, .48, 1.61) * (1.8 - 1.32 * k);
        scatter = vec3(.06, .55, .2);
        ior = 1.62;
        wrap = .37;
        rough = .23;
        bump = .014;
    } else if (m == 9) {
        base = vec3(.99, .55, .126);
        rough = .39;
        wrap = .54;
        transmission = .43;
        sigma = vec3(.4, 1.44, 2.91);
        scatter = vec3(1., .36, .053);
        rough -= .29 * smoothstep(.1, 9., strain);
    } else if (m == 10) {
        base = vec3(.009, .006, .016) + vec3(.028, .017, .046) * pow(a, 4.);
        rough = .168;
        ior = 1.65;
    } else if (m == 11) {
        metal = 1.;
        base = vec3(.964, .378, .209);
        rough = .29;
        float patina = smoothstep(.59, .74, stone(Q * .083) + .06 * grain);
        base = mix(base, vec3(.026, .268, .235), patina);
        metal -= patina;
        rough += .4 * patina;
        bump = .016 + .07 * patina;
    } else if (m == 12) {
        float f = stone(Q * .082);
        float frost = smoothstep(.51, .8, f + .081 * grain);
        float vein = gauss((sin(.21 * Q.y - .14 * Q.x + f * 7.4)) / .071);
        base = vec3(.32, .67, .96);
        ior = 1.31;
        rough = .22 + .43 * frost;
        transmission = .78 - .34 * frost;
        sigma = vec3(1.22, .44, .21);
        scatter = vec3(.24, .57, .91);
        fire = vec3(.53, .8, 1.) * vein * (frost + .15);
        bump = .042 + .18 * frost;
    } else if (m == 13) {
        base = vec3(.99, .108, .009);
        rough = .57;
        ior = 1.51;
        bump = .034;
    } else if (m == 14) {
        base = vec3(.012, .073, .67) * (.53 + .84 * stone(.08 * Q));
        ior = 1.56;
        rough = .162;
        fire = vec3(.07, .21, .46) * sq(a) * .28;
    } else if (m == 15) {
        base = vec3(.23, .71, .51) * (.94 + .33 * grain);
        rough = .91;
        bump = .22;
        wrap = .29;
        satin = .46;
        base *= 1. - .62 * smoothstep(.71, .86, a);
    } else if (m == 16) {
        vec3 q = Q * vec3(.067, .022, .052);
        float rings = length(q.xz + vec2(.3, .1)) + .62 * stone(q);
        float cut = fract(4. * rings);
        base = mix(vec3(.101, .034, .012), vec3(.47, .191, .061), .5 + .43 * sin(rings * 6.28));
        base *= .86 + .28 * noise(Q * vec3(1., .036, 1.)) - .42 * gauss((cut - .27) * 11.);
        rough = .41;
        bump = .042;
    } else if (m == 17) {
        base = vec3(.152, .048, .023);
        rough = .33;
        wrap = .28;
        bump = .014;
    } else if (m == 18) {
        base = vec3(.94, .137, .38);
        rough = .259;
        wrap = .44;
        transmission = .29;
        sigma = vec3(.49, 2.16, 1.27);
        scatter = vec3(.88, .091, .23);
        bump = .011;
    } else {
        base = .09 + .82 * spectrum(.88 * dot(N, V) + .54 * noise(Q * .025) + .12 * dot(N, L) + .21);
        metal = .94;
        rough = .234;
        bump = .014;
    }
    if (wall > 0) {
        rough = .82;
        transmission *= .14;
        base *= .74 + .23 * grain;
        ao = wall == 2 ? .57 : .69;
        fire *= .08;
        bump = .11;
    }
    N = normalize(N + bump * vec3(a - .5, .63 * grain, noise(Q * .64) - .5));
    float nv = sat(dot(V, N)), nl = dot(L, N);
    vec3 R = reflect(-V, N), H = normalize(L + V);
    float vis = 1.;
#ifndef BALL
    vis = visibility(P, N, nl);
#endif
    float diffuse = sat((nl + wrap) / (1. + wrap)) * (.18 + .82 * vis);
    float fres = pow(1. - nv, 5.);
    float F0 = sq((ior - 1.) / (ior + 1.));
    vec3 F = mix(vec3(F0), base, metal);
    F += (1. - F) * fres;
    float gloss = pow(sat(dot(H, N)), mix(290., 5., sqrt(rough)));
    float rim = pow(sat(dot(N, normalize(vec3(.91, .32, -.63)))), 2.);
    vec3 fill = vec3(.124, .129, .158) + .084 * N.y + vec3(.28, .34, .43) * rim;
    vec3 lit = (fill + vec3(1.07, 1., .94) * diffuse) * base;
    if (transmission > 0.) {
        // Thickness proxy of the head and shell. Refracted paths sample the
        // studio behind the cast, attenuated separately in each spectral band.
        float lengthMM = mix(12., 142., pow(nv, .9));
        vec3 inside = refract(-V, N, 1. / ior);
        vec3 outDir = normalize(inside + N * (.58 - ior * .77));
        float bounce = 0.;
#ifndef BALL
        // Bracket the second interface, intersect with the back depth field
        // along the refracted ray, and refract again or take internal reflection.
        float lo = 0., hi = 245.;
        vec4 exitPoint;
        for (int i = 0; i < 7; i++) {
            float distance = .5 * (lo + hi);
            vec3 q = P + inside * distance;
            exitPoint = back(q);
            if (q.z > exitPoint.w && exitPoint.w > -254.)
                lo = distance;
            else
                hi = distance;
        }
        vec4 exitHit = back(P + lo * inside);
        vec3 farN = normalize(exitHit.xyz + vec3(.00001));
        if (dot(farN, inside) < 0.)
            farN = -farN;
        vec3 T = refract(inside, -farN, ior);
        if (dot(T, T) < .01) {
            T = reflect(inside, farN);
            bounce = 1.;
        }
        if (exitHit.w > -254.) {
            lengthMM = mix(lengthMM, lo, .78);
            outDir = normalize(T * .85 + .15 * outDir);
        }
#endif
        vec3 through = exp(-sigma * (lengthMM * .01));
        vec3 bg = studio(outDir, .45 + rough);
        bg = bg / (1. + bg * .29);
        float focus = pow(sat(dot(outDir, normalize(vec3(.77, -.47, -.55)))), 5.);
        float caustic = pow(sat(dot(inside, normalize(-L + vec3(-.2, .38, 0.)))), 12.);
        vec3 body = scatter * (.21 + .5 * diffuse + .41 * rim + .25 * caustic);
        vec3 glow = through * (bg * .22 + .11 + 1.53 * focus + .27 * caustic);
        if (m == 0) {
            body = scatter * (.098 + .76 * pow(diffuse, 1.57) + .76 * rim + .18 * caustic);
            glow = through * (bg * .31 + .16 + 1.35 * focus + .13 * caustic) * vec3(1.18, .42, .19);
            glow += vec3(.48, .015, .008) * sq(sat(-nl)) * (.5 + .5 * nv);
            glow += vec3(.53, .009, .002) * pow(1. - nv, 2.) * rim;
        }
        if (m == 2) {
            body *= .12;
            glow = through * (bg * .39 + .008 + .34 * focus) * vec3(.73, .93, 1.);
            glow += vec3(.065, .105, .116) * bounce;
        }
        lit = mix(lit, body + glow, transmission);
    }
    vec3 env = studio(R, rough);
    vec3 c = lit * (1. - metal) + fire;
    if (m == 3) {
        c *= vec3(.79, .75, .72);
        c += base * vec3(.09, .081, .066) * smoothstep(-.83, .04, nl) * (1. - diffuse);
    }
    if (m == 5 || m == 7 || m == 8 || m == 9 || m == 12)
        c *= .56 + .49 * diffuse;
    if (m == 15)
        c *= .71 + .48 * diffuse;
    if (metal > .5)
        c += metal * base * (.058 * diffuse + .024);

    c *= pow(ao, 1.66);
    if (m == 0)
        c *= mix(vec3(.69, .17, .37), vec3(1.13, .57, .68), smoothstep(.0, .93, nv * diffuse + .45 * rim));
    if (m == 2)
        c *= .58;
    if (m == 0)
        env *= vec3(1.34, 1.16, 1.04);
    if (m == 2)
        env *= vec3(1.17, 1.4, 1.61);
    if (metal > .5)
        env *= .68;
    env += vec3(.91, .91, 1.) *
           (5. * gauss((R.z + .26 + R.x * .13) / (.066 + rough * .44)) * smoothstep(.25, .94, R.x));

    c += F * (env * (1. - .91 * rough) + gloss * (1.1 - .84 * rough)) * pow(ao, 2.2) * (.31 + .69 * vis);
    if (m == 0) {
        c += vec3(.51, .029, .011) * sq(sat(1. - nv)) * .74 * ao;
        c += vec3(.67, .016, .012) * pow(sat(dot(N, normalize(vec3(.98, .32, -.04)))), 4.) * ao;
    }
    if (m == 0 || m == 2) {
        c += 1.8 * vec3(1., .97, .93) * pow(sat(dot(H, N)), 570.) * vis * ao;
        c += vec3(1., .93, .85) * pow(sat(dot(N, normalize(.84 * V + vec3(.89, .16, .27)))), 360.) * ao;
    }
    c += satin * base * pow(1. - nv, 1.8) * ao;
    c += base * (.031 + .093 * rough) * metal * ao;
#ifndef BALL
    if (wall == 0 && normal.z < -.18 && point.z < -119.)
        c *= .034;
    if (wall == 0 && edge > 0.)
        c *= mix(1., .86, smoothstep(.0, .4, edge) * (1. - step(.99, edge)));
    if (wall == 2)
        c += base * (.078 + .11 * a + .076 * grain);
    if (wall == 1)
        c += base * (.036 + .06 * a);
#endif
    color = vec4(display(c), 1.);
}
