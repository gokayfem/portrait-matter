import { Body, library } from './physics.js'
const code = (path) =>
  fetch(new URL(path, import.meta.url)).then((r) => {
    if (!r.ok) throw Error(path)
    return r.text()
  })
async function cast() {
  const f = await fetch(new URL('../assets/cast.bin', import.meta.url))
  if (!f.ok) throw Error('Missing cast')
  const buffer = await new Response(f.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
  const [nv, nt, ne, n] = new Uint32Array(buffer, 0, 4)
  const centres = new Float32Array(buffer, 16, 3 * n)
  const vertices = new Uint8Array(buffer, 16 + centres.byteLength, nv * 12)
  const index = new Uint32Array(buffer, vertices.byteOffset + vertices.byteLength)
  // Duplicates are only needed for the inward-facing return at cut boundaries.
  const v = new Uint8Array(2 * vertices.byteLength)
  v.set(vertices)
  v.set(vertices, vertices.length)
  for (let i = vertices.length + 11; i < v.length; i += 12) v[i] |= 128
  const tri = new Uint32Array(nt * 3 + ne * 6)
  tri.set(index.subarray(0, nt * 3))
  for (let i = 0; i < ne; i++) {
    let j = nt * 3 + i * 2,
      u = index[j],
      b = index[j + 1]
    let k = nt * 3 + i * 6
    tri[k++] = u
    tri[k++] = b
    tri[k++] = b + nv
    tri[k++] = u
    tri[k++] = b + nv
    tri[k] = u + nv
  }
  return { nv, nt, ne, centres, v, tri }
}
const quad = `#version 300 es
void main(){
 vec2 p=vec2(gl_VertexID<<1&2,gl_VertexID&2);
 gl_Position=vec4(p*2.-1.,0,1);
}`
const environment = `#version 300 es
precision highp float;
uniform vec2 resolution;
uniform vec3 tint;
out vec4 c;
void main(){
 vec2 p=(gl_FragCoord.xy-.5*resolution.xy)/resolution.y;
 float k=exp(-3.3*dot(p-vec2(.07,.018),p-vec2(.07,.018)));
 float g=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.005837))));
 vec3 col=vec3(.059,.058,.066)+vec3(.044,.044,.049)*k+.43*k*tint;
 col+=.033*exp(-7.*dot(p-vec2(-.24,.12),p-vec2(-.24,.12)));
 c=vec4(col+(g-.5)*.013,1.);
}`
// Small secondary chips drawn as instanced irregular tetrahedra.
const chipVert = `#version 300 es
precision highp float;
layout(location=0) in vec4 center;
layout(location=1) in vec2 state;
uniform vec3 camera;
out float tone;
const vec3 shapes[4]=vec3[4](vec3(-.65,-.77,.53),vec3(.12,-.4,-.76),vec3(.86,.2,.22),vec3(-.07,1.42,.28));
const int face[12]=int[12](0,1,2,2,1,3,3,0,2,0,3,1);
void main(){
 int f=gl_VertexID;
 float a=state.x;
 mat2 spin=mat2(cos(a),sin(a),-sin(a),cos(a));
 vec3 v=shapes[face[f]];v.yz*=spin;v.xy*=spin;
 vec3 p=center.xyz+v*center.w;
 float k=1.-p.z/2096.94;
 gl_Position=vec4(p.xy*camera.xy+vec2(0,camera.z*k),-p.z/680.,k);
 tone=(.31+.83*abs(cos(a+.57*float(f/3))))*state.y;
}`
const chipFrag = `#version 300 es
precision highp float;
uniform vec3 tint;
in float tone;
out vec4 c;
void main(){c=vec4(tint*tone,1.);}`
function shaders(gl, vert, frag) {
  let p = gl.createProgram()
  for (let [type, src] of [
    [gl.VERTEX_SHADER, vert],
    [gl.FRAGMENT_SHADER, frag],
  ]) {
    const s = gl.createShader(type)
    gl.shaderSource(s, src)
    gl.compileShader(s)
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s))
    gl.attachShader(p, s)
    gl.deleteShader(s)
  }
  gl.linkProgram(p)
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p))
  const u = {}
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    let n = gl.getActiveUniform(p, i).name
    u[n] = gl.getUniformLocation(p, n)
  }
  return { p, u }
}
function samples(gl, frag) {
  const size = 96,
    c = document.createElement('canvas')
  c.width = c.height = size
  const ctx = c.getContext('2d'),
    o = shaders(gl, quad, frag.replace('#version 300 es', '#version 300 es\n#define BALL'))
  gl.canvas.width = gl.canvas.height = size
  gl.viewport(0, 0, size, size)
  gl.useProgram(o.p)
  gl.uniform2f(o.u.resolution, size, size)
  gl.uniform3f(o.u.lamp, -0.68, 0.9, 0.68)
  gl.uniform1f(o.u.exposure, 1.06)
  const balls = library.map((_, id) => {
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.uniform1i(o.u.material, id)
    gl.drawArrays(gl.TRIANGLES, 0, 3)
    ctx.clearRect(0, 0, size, size)
    ctx.drawImage(gl.canvas, 0, 0)
    return c.toDataURL()
  })
  gl.deleteProgram(o.p)
  return balls
}
export async function studio(canvas) {
  const gl = canvas.getContext('webgl2', {
    alpha: true,
    antialias: true,
    depth: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: true,
  })
  if (!gl) throw Error('Please enable WebGL 2 to use the interactive sculpture.')
  const [vs, fs, mesh] = await Promise.all([code('cast.vert'), code('matter.frag'), cast()])
  const balls = samples(gl, fs)
  let body = new Body(mesh.centres)
  const env = shaders(gl, quad, environment)
  const hasLinear = gl.getExtension('OES_texture_float_linear')
  const { p, u } = shaders(
    gl,
    hasLinear ? vs : vs.replace('#version 300 es', '#version 300 es\n#define INTERPOLATE'),
    fs,
  )
  const chips = shaders(gl, chipVert, chipFrag)
  const chipVAO = gl.createVertexArray()
  gl.bindVertexArray(chipVAO)
  const particles = gl.createBuffer(),
    dStream = new Float32Array(490 * 6)
  gl.bindBuffer(gl.ARRAY_BUFFER, particles)
  gl.bufferData(gl.ARRAY_BUFFER, dStream.byteLength, gl.STREAM_DRAW)
  for (let a of [0, 1]) {
    gl.enableVertexAttribArray(a)
    gl.vertexAttribPointer(a, a ? 2 : 4, gl.FLOAT, false, 24, a * 16)
    gl.vertexAttribDivisor(a, 1)
  }
  function dust() {
    gl.useProgram(chips.p)
    gl.bindVertexArray(chipVAO)
    gl.bindBuffer(gl.ARRAY_BUFFER, particles)
    let j = 0
    for (const d of body.dust) {
      dStream.set([d.x, d.y, d.z, d.size, d.spin, Math.min(1, (1.4 - d.t) * 4)], j)
      j += 6
    }
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, dStream, 0, j)
    const rgb = body.spec.tint
      .slice(1)
      .match(/../g)
      .map((v) => Math.min(1, 0.29 + parseInt(v, 16) / 122))
    gl.uniform3fv(chips.u.tint, rgb)
    gl.uniform3f(chips.u.camera, (2 * scale) / w, (2 * scale) / h, offset)
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 12, body.dust.length)
  }
  const vao = gl.createVertexArray()
  gl.bindVertexArray(vao)
  for (let [target, src] of [
    [gl.ARRAY_BUFFER, mesh.v],
    [gl.ELEMENT_ARRAY_BUFFER, mesh.tri],
  ]) {
    gl.bindBuffer(target, gl.createBuffer())
    gl.bufferData(target, src, gl.STATIC_DRAW)
  }
  for (let i = 0; i < 3; i++) gl.enableVertexAttribArray(i)
  gl.vertexAttribPointer(0, 3, gl.SHORT, false, 12, 0)
  gl.vertexAttribPointer(1, 4, gl.BYTE, true, 12, 6)
  gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_SHORT, 12, 10)
  // occlusion values share the signed normalized normal's 4th channel
  for (let k = 9; k < mesh.v.length; k += 12) mesh.v[k] = Math.round((mesh.v[k] * 127) / 255)
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, mesh.v)
  gl.useProgram(p)
  gl.uniform1i(u.lattice, 0)
  gl.uniform1i(u.grains, 1)

  function create(unit, w, h, filter) {
    gl.activeTexture(gl.TEXTURE0 + unit)
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture())
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, w, h)
    for (let k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
      gl.texParameteri(gl.TEXTURE_2D, k, filter)
    for (let k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T])
      gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE)
  }
  create(0, 65, 65, hasLinear ? gl.LINEAR : gl.NEAREST)
  create(1, body.count, 3, gl.NEAREST)
  // Two live, geometry-derived maps. One from the lamp, the other tracking
  // the far interface of the deformed sculpture in the camera projection.
  function geometryTarget(unit, name, size) {
    const fb = gl.createFramebuffer()
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb)
    gl.activeTexture(gl.TEXTURE0 + unit)
    const tex = gl.createTexture()
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, size, size)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
    const depth = gl.createRenderbuffer()
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth)
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, size, size)
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth)
    gl.uniform1i(u[name], unit)
    return { fb, tex, unit, size }
  }
  const shadow = geometryTarget(2, 'shadowMap', 1536),
    exit = geometryTarget(3, 'backMap', 1024)
  function prepare(target, id) {
    gl.activeTexture(gl.TEXTURE0 + target.unit)
    gl.bindTexture(gl.TEXTURE_2D, null)
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb)
    gl.viewport(0, 0, target.size, target.size)
    if (id === -2) {
      gl.clearDepth(0)
      gl.depthFunc(gl.GREATER)
    }
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.uniform1i(u.wall, id)
    gl.drawElements(gl.TRIANGLES, mesh.nt * 3, gl.UNSIGNED_INT, 0)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.bindTexture(gl.TEXTURE_2D, target.tex)
    gl.clearDepth(1)
    gl.depthFunc(gl.LESS)
    gl.viewport(0, 0, w, h)
  }
  function basis([x, y, z]) {
    let a = Math.hypot(x, z),
      b = Math.hypot(x, y, z)
    return [z / a, (-x * y) / (a * b), x / b, 0, a / b, y / b, -x / a, (-z * y) / (a * b), z / b]
  }
  function upload() {
    let grains = body.spec.size
    gl.activeTexture(gl.TEXTURE0 + (grains ? 1 : 0))
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      grains ? body.count : 65,
      grains ? 3 : 65,
      gl.RGBA,
      gl.FLOAT,
      grains ? body.cells : body.field,
    )
  }
  const hit = gl.createFramebuffer()
  gl.bindFramebuffer(gl.FRAMEBUFFER, hit)
  const rb = [gl.createRenderbuffer(), gl.createRenderbuffer()]
  let w = 0,
    h = 0,
    scale = 1,
    offset = 0,
    px = 1
  let light = [-0.68, 0.83, 0.72],
    goal = light.slice(),
    strength = 1
  let dirty = true,
    previous = 0,
    idle = true
  function resize() {
    let r = canvas.getBoundingClientRect()
    px = Math.min(devicePixelRatio, 2.25, Math.sqrt(2800000 / (r.width * r.height)))
    w = canvas.width = Math.max(1, Math.round(r.width * px))
    h = canvas.height = Math.max(1, Math.round(r.height * px))
    gl.viewport(0, 0, w, h)
    gl.bindFramebuffer(gl.FRAMEBUFFER, hit)
    for (let i = 0; i < 2; i++) {
      gl.bindRenderbuffer(gl.RENDERBUFFER, rb[i])
      gl.renderbufferStorage(gl.RENDERBUFFER, i ? gl.DEPTH_COMPONENT16 : gl.RGBA8, w, h)
      gl.framebufferRenderbuffer(
        gl.FRAMEBUFFER,
        i ? gl.DEPTH_ATTACHMENT : gl.COLOR_ATTACHMENT0,
        gl.RENDERBUFFER,
        rb[i],
      )
    }
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
      throw Error('Picking buffer incomplete')
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    const mobile = r.width <= 760 && r.height > r.width
    scale = mobile ? Math.min(w / 220, h / 418) : h / 380
    offset = mobile ? -0.024 : 0.004
    invalidate()
  }
  function draw(pick = false) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, pick ? hit : null)
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    if (!pick) {
      gl.disable(gl.DEPTH_TEST)
      gl.bindVertexArray(null)
      gl.useProgram(env.p)
      gl.uniform2f(env.u.resolution, w, h)
      gl.uniform3fv(
        env.u.tint,
        body.spec.tint
          .slice(1)
          .match(/../g)
          .map((v) => parseInt(v, 16) / 255),
      )
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }
    gl.enable(gl.DEPTH_TEST)
    gl.bindVertexArray(vao)
    gl.useProgram(p)
    gl.uniform3f(u.camera, (2 * scale) / w, (2 * scale) / h, offset)
    gl.uniform3fv(u.lamp, light)
    gl.uniform1f(u.exposure, strength)
    gl.uniform1i(u.material, body.index)
    gl.uniform1i(u.mode, body.spec.size ? 1 : 0)
    if (!pick) {
      gl.uniformMatrix3fv(u.basis, false, basis(light))
      prepare(shadow, -3)
      if ([0, 2, 5, 7, 8, 9, 12, 18].includes(body.index)) prepare(exit, -2)
    }
    gl.uniform1i(u.wall, pick ? -1 : 0)
    gl.drawElements(gl.TRIANGLES, mesh.nt * 3, gl.UNSIGNED_INT, 0)
    if (body.loose.size && ![2, 10, 14].includes(body.index)) {
      gl.uniform1i(u.wall, pick ? -4 : 2)
      gl.drawElements(gl.TRIANGLES, mesh.nt * 3, gl.UNSIGNED_INT, 0)
    }
    if (!pick && body.loose.size) {
      gl.uniform1i(u.wall, 1)
      gl.drawElements(gl.TRIANGLES, mesh.ne * 6, gl.UNSIGNED_INT, mesh.nt * 12)
      if (body.dust.length) dust()
    }
  }
  function coord(e) {
    const r = canvas.getBoundingClientRect()
    const x = ((e.clientX - r.left) * w) / r.width,
      y = h - ((e.clientY - r.top) * h) / r.height
    return [(x - w * 0.5) / scale, (y - h * (0.5 + 0.5 * offset)) / scale, x, y]
  }
  function pick(pos) {
    let [x, y, a, b] = pos,
      rgba = new Uint8Array(4)
    a = Math.floor(a)
    b = Math.floor(b)
    if (a < 0 || b < 0 || a >= w || b >= h) return null
    gl.enable(gl.SCISSOR_TEST)
    gl.scissor(a, b, 1, 1)
    draw(true)
    gl.readPixels(a, b, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, rgba)
    gl.disable(gl.SCISSOR_TEST)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    if (!rgba[3]) return null
    const z = (rgba[2] / 255 - 0.5) * 512
    return [x * (1 - z / 2096.94), y * (1 - z / 2096.94), z, rgba[0] + 256 * rgba[1] - 1]
  }
  function loop(now) {
    let dt = Math.min(0.06, (now - previous) * 0.001)
    previous = now
    if (body.tick(dt)) {
      dirty = true
      upload()
    }
    let lit = false
    for (let i = 0; i < 3; i++) {
      let diff = goal[i] - light[i]
      if (Math.abs(diff) > 0.0006) {
        lit = true
        light[i] += diff * (1 - Math.exp(-14 * dt))
      }
    }
    if (dirty || lit) {
      draw()
      dirty = false
    }
    if (lit || body.active) requestAnimationFrame(loop)
    else idle = true
  }
  function invalidate() {
    dirty = true
    if (idle) {
      idle = false
      requestAnimationFrame(loop)
    }
  }
  function reset(m = body.index) {
    body.reset(m)
    upload()
    invalidate()
    canvas.classList.toggle('hard', !!body.spec.size)
  }
  let pointer = null,
    lastHit = 0,
    look = false,
    locked = false
  function down(e) {
    if (pointer !== null || e.button !== 0) return
    const pos = coord(e),
      hit = e.shiftKey ? null : pick(pos)
    pointer = e.pointerId
    canvas.setPointerCapture(pointer)
    look = !hit
    if (hit) {
      body.grab(...hit)
      lastHit = e.timeStamp
      upload()
    }
    invalidate()
  }
  function move(e) {
    const [x, y, a, b] = coord(e)
    if (pointer === e.pointerId && body.contact) {
      body.move(x, y)
      let c = body.contact
      if (
        body.spec.size &&
        e.timeStamp - lastHit > 58 &&
        Math.hypot(x - c.lastX, y - c.lastY) > body.spec.size * 0.58
      ) {
        let struck = pick([x, y, a, b])
        if (struck) {
          body.breakAt(...struck)
          c.lastX = x
          c.lastY = y
          lastHit = e.timeStamp
          upload()
        }
      }
    }
    if (!locked || (pointer !== null && look)) {
      const across = a / w - 0.5,
        vertical = b / h - 0.5
      goal = look
        ? [across * 3.8, vertical * 3.5, 0.54]
        : [-0.68 + across * 0.94, 0.83 + vertical * 0.94, 0.72]
    }
    invalidate()
  }
  function up(e) {
    if (e.pointerId !== pointer) return
    pointer = null
    look = false
    body.release()
    invalidate()
  }
  canvas.addEventListener('pointerdown', down)
  canvas.addEventListener('pointermove', move)
  for (let s of ['pointercancel', 'lostpointercapture', 'pointerup']) canvas.addEventListener(s, up)
  canvas.addEventListener('pointerleave', () => {
    if (!locked && pointer === null) {
      goal = [-0.68, 0.83, 0.72]
      invalidate()
    }
  })
  new ResizeObserver(resize).observe(canvas)
  resize()
  reset()
  return {
    body,
    balls,
    reset,
    lit(x, y, brightness) {
      locked = true
      goal = [x, y, 0.72]
      strength = brightness
      invalidate()
    },
    defaults() {
      locked = false
      goal = [-0.68, 0.83, 0.72]
      strength = 1
      invalidate()
    },
    hit() {
      const hit = pick([0, 35, w * 0.5, h * (0.5 + 0.5 * offset) + 35 * scale]) || [0, 35, 15, -1]
      body.grab(...hit)
      const c = body.contact
      body.move(48, 45)
      upload()
      invalidate()
      setTimeout(() => {
        if (c === body.contact) body.release()
      }, 190)
    },
  }
}
