// Lengths in mm. Soft casts share a damped elastic lattice with a fixed base.
// Each material selects its elastic, plastic or brittle response and thresholds.
const spring = (name, hint, tint, stiff, damp, radius, pull, press, yieldRate = 0, creep = 0) => ({
  name,
  hint,
  tint,
  stiff,
  damp,
  radius,
  pull,
  press,
  yieldRate,
  creep,
})
const brittle = (name, hint, tint, size, impulse, bounce) => ({ name, hint, tint, size, impulse, bounce })
export const library = [
  spring('Jelly', 'Grab and stretch, then release', '#73211c', 85, 4.35, 46, 1, 23),
  spring('Chrome', 'Drag to press shallow dents', '#3d485a', 1480, 24, 19, 0.06, 6, 0.72),
  brittle('Glass', 'Tap to shatter the glass', '#275461', 46, 1.74, 0.37),
  brittle('Marble', 'Strike to chip away the stone', '#665d50', 25, 0.75, 0.14),
  spring('Gold', 'Press and drag to emboss', '#76501a', 490, 28, 25, 0.17, 11, 6.4),
  brittle('Amethyst', 'Tap to split off facets', '#482c6f', 32, 1.19, 0.31),
  spring('Clay', 'Push and sculpt the surface', '#6e3422', 172, 24, 30, 0.66, 21, 7.8),
  brittle('Opal', 'Tap to flake the surface', '#425364', 24, 1.04, 0.33),
  brittle('Jade', 'Strike to chip the carving', '#1d5941', 21, 0.82, 0.22),
  spring('Wax', 'Hold to soften and melt', '#744823', 128, 21, 21, 0.23, 9, 4, 12),
  brittle('Obsidian', 'Tap to snap off sharp flakes', '#39304c', 42, 1.37, 0.47),
  spring('Copper', 'Press to hammer in dimples', '#6b392c', 823, 26, 21, 0.1, 9, 4.2),
  brittle('Ice', 'Drag to crack and splinter', '#2d576f', 39, 1.25, 0.19),
  spring('Rubber', 'Pull and let it snap back', '#803312', 287, 7.8, 34, 0.9, 22),
  brittle('Porcelain', 'Tap to break the glaze', '#203379', 36, 1.49, 0.43),
  spring('Foam', 'Press and watch it rise slowly', '#255746', 46, 27, 37, 0.38, 42),
  brittle('Walnut', 'Drag to split along the grain', '#633f2a', 25, 1.01, 0.23),
  brittle('Chocolate', 'Press to snap off a piece', '#51362b', 31, 0.92, 0.09),
  spring('Gum', 'Pull a long, sticky strand', '#7d294c', 43, 6.4, 35, 1.24, 16, 0.58),
  spring('Titanium', 'Tap for a stiff, ringing flex', '#393476', 2040, 7.4, 38, 0.065, 5),
]

const N = 65,
  stride = N * 4,
  steps = 1 / 120
const clamp = (x, a, b) => Math.min(b, Math.max(a, x))
export class Body {
  constructor(centres) {
    this.centres = centres
    this.count = centres.length / 3
    this.cells = new Float32Array(12 * this.count)
    this.field = new Float32Array(N * stride)
    this.velocity = new Float32Array(N * stride)
    this.plastic = new Float32Array(N * stride)
    this.reset(0)
  }
  reset(m) {
    this.index = m
    this.spec = library[m]
    this.field.fill(0)
    this.velocity.fill(0)
    this.plastic.fill(0)
    this.cells.fill(0)
    this.loose = new Map()
    this.dust = []
    this.scars = new Map()
    this.time = 0
    this.remainder = 0
    this.active = false
    this.contact = null
    for (let i = 0; i < this.count; i++) {
      this.cells[4 * (this.count + i) + 3] = 1
      this.cells.set(this.centres.subarray(3 * i, 3 * i + 3), 4 * (2 * this.count + i))
    }
  }
  grab(x, y, z, id) {
    this.contact = { x, y, z, dx: 0, dy: 0, lastX: x, lastY: y }
    this.active = true
    if (this.spec.size) this.breakAt(x, y, z, id)
    else {
      const { radius, press } = this.spec
      for (let j = 1; j < 64; j++)
        for (let i = 1; i < 64; i++) {
          const a = (i - 32) * 8 - x,
            b = (j - 32) * 8 - y,
            f = Math.exp(-(a * a + b * b) / (radius * radius))
          const k = (j * N + i) * 4
          this.velocity[k] += a * f * press * 0.44
          this.velocity[k + 1] += b * f * press * 0.44
          this.velocity[k + 2] -= f * press * (this.index === 19 ? 86 : 17)
        }
    }
  }
  move(x, y) {
    let c = this.contact
    if (!c) return
    this.active = true
    c.dx = x - c.x
    c.dy = y - c.y
  }
  release() {
    this.contact = null
  }
  breakAt(x, y, z, id, amount = 1) {
    // Activation is local to a hit. Near neighbours separate a fraction under
    // stress, and a repeated hit releases them even at the lower threshold.
    this.active = true
    let { size, impulse } = this.spec,
      n = this.count
    let r = size * amount
    for (let i = 0; i < n; i++) {
      if (this.loose.has(i)) {
        // On a second impact the deeper bed can also be dislodged.
        if (
          i === id ||
          Math.hypot(this.centres[3 * i] - x, this.centres[3 * i + 1] - y, this.centres[3 * i + 2] - z) <
            r * 1.04
        )
          this.cells[(2 * n + i) * 4 + 3] = 2
        continue
      }
      let a = this.centres[3 * i] - x,
        b = this.centres[3 * i + 1] - y,
        h = this.centres[3 * i + 2] - z
      let distance = Math.hypot(
        a * (this.index === 16 ? 1.47 : 1),
        b * (this.index === 16 ? 0.59 : 1),
        h * 0.65,
      )
      const prev = this.scars.get(i) || 0
      if (i !== id && distance > r * 1.82) continue
      if (i !== id && distance > r * (0.86 + 0.29 * Math.random() + prev)) {
        const damage = Math.min(0.89, prev + 0.13 + 0.57 * (1 - distance / (1.82 * r)))
        this.scars.set(i, damage)
        this.cells[(2 * n + i) * 4 + 3] = damage
        continue
      }
      const power = (0.72 + 0.68 * Math.random()) * impulse * (1.5 - 0.6 * Math.min(1, distance / r))
      this.cells[(2 * n + i) * 4 + 3] = [2, 10, 14].includes(this.index) ? 2 : 1
      this.scars.delete(i)
      for (let j = 0; j < 9; j++) {
        if (this.dust.length >= 490) break
        const angle = 6.283 * Math.random(),
          speed = power * (91 + Math.random() * 275)
        this.dust.push({
          x: x + a * 0.62,
          y: y + b * 0.62,
          z: z + 17 + Math.random() * 16,
          vx: speed * Math.cos(angle),
          vy: 110 + speed * Math.sin(angle),
          vz: 70 + 180 * Math.random(),
          size: 0.39 + Math.random() ** 2 * 3.18,
          spin: Math.random() * 16,
          omega: 5 + Math.random() * 16,
          t: 0,
        })
      }
      const w = 2 * Math.random() - 1
      this.loose.set(i, {
        vx: ((a / (distance + 2)) * 152 + 95 * w) * power,
        vy: (117 + (b / (distance + 1)) * 125 + Math.random() * 145) * power,
        vz: (148 + 221 * Math.random()) * power,
        spin: (Math.random() - 0.5) * 19 * power,
        a: 0,
        axis: [Math.cos(w * 9) * 0.8, Math.sin(w * 9) * 0.8, 0.6],
        sleep: false,
        bounced: false,
      })
    }
  }
  shards(dt) {
    let pending = false,
      n = this.count
    for (let [i, b] of this.loose) {
      if (b.sleep) continue
      const u = i * 4,
        q = u + 4 * n
      let f = this.cells
      b.vy -= 1090 * dt
      f[u] += dt * b.vx
      f[u + 1] += dt * b.vy
      f[u + 2] += dt * b.vz
      b.a += b.spin * dt
      const s = Math.sin(0.5 * b.a)
      for (let j = 0; j < 3; j++) f[q + j] = s * b.axis[j]
      f[q + 3] = Math.cos(0.5 * b.a)
      const y = f[u + 1] + this.centres[i * 3 + 1]
      if (y < -154 && b.vy < 0 && !b.bounced) {
        b.bounced = true
        b.vy *= -this.spec.bounce
        b.vx *= 0.74
        b.spin *= -0.6
      }
      if (y < -315 || f[u + 2] > 640) {
        f[u + 1] = -1200
        b.sleep = true
      } else pending = true
    }
    for (let particle of this.dust) {
      particle.vy -= 1300 * dt
      particle.x += particle.vx * dt
      particle.y += particle.vy * dt
      particle.z += particle.vz * dt
      particle.spin += dt * particle.omega
      particle.t += dt
    }
    this.dust = this.dust.filter((d) => d.y > -260 && d.t < 1.4)
    return pending || this.dust.length > 0
  }
  step(dt) {
    if (this.spec.size) return this.shards(dt)
    const { stiff, damp, radius, pull, press, yieldRate, creep } = this.spec
    const p = this.field,
      v = this.velocity,
      q = this.plastic,
      c = this.contact
    let max = 0,
      k = 0
    const tension = (this.index === 0 ? 1910 : 1040) + 0.61 * stiff
    let dx = 0,
      dy = 0
    if (c) {
      const d = Math.hypot(c.dx, c.dy)
      let limit = radius * (this.index === 18 ? 3.24 : 1.92)
      const scale = (pull * limit * Math.tanh(d / limit)) / Math.max(0.001, d)
      dx = c.dx * scale
      dy = c.dy * scale
    }
    for (let j = 1; j < 64; j++)
      for (let i = 1; i < 64; i++) {
        k = 4 * (j * N + i)
        const a = (i - 32) * 8,
          b = (j - 32) * 8
        let influence = 0,
          rx = 0,
          ry = 0,
          tip = 0
        if (c) {
          rx = a - c.x
          ry = b - c.y
          // Permanent pressure tools travel along the stroke. Stretchable casts
          // stay attached to the original material point throughout the drag.
          if (yieldRate > 0 && this.index !== 18) {
            rx -= c.dx
            ry -= c.dy
          }
          let r = (rx * rx + ry * ry) / (radius * radius)
          if (r < 7) {
            influence = Math.exp(-r)
            tip = press * (0.31 * r - 1) * influence
          }
        }
        for (let s = 0; s < 3; s++, k++) {
          let strain = p[k] - q[k]
          const lap = p[k - stride] + p[k + stride] + p[k - 4] + p[k + 4] - 4 * p[k]
          const speed = v[k - stride] + v[k + stride] + v[k - 4] + v[k + 4] - 4 * v[k]
          let force = tension * lap + 6 * speed - stiff * strain - damp * v[k]
          if (influence > 0) {
            let target =
              s === 2
                ? tip
                : s === 0
                  ? (dx + (0.62 * rx * press) / radius) * influence
                  : (dy + (0.62 * ry * press) / radius) * influence
            if (creep && s === 1) target -= 17 * influence
            force +=
              (target - (p[k] - q[k] * 0.34) * influence) * (940 + 1.1 * stiff) - v[k] * influence * 26
            if (yieldRate) {
              let d = q[k] + dt * influence * (strain * yieldRate - (s === 1 ? creep : 0))
              q[k] = clamp(d, -49, 49)
            }
          }
          // Semi-implicit velocity integration, followed by a simultaneous position step.
          v[k] += force * dt
          max = Math.max(max, Math.abs(v[k]))
        }
      }
    for (k = stride; k < p.length - stride; k++) p[k] += dt * v[k]
    return !!c || max > 0.052
  }
  tick(dt) {
    if (!this.active) return false
    this.remainder += Math.min(0.058, dt)
    let moved = false
    while (this.remainder >= steps) {
      this.active = this.step(steps)
      this.remainder -= steps
      moved = true
    }
    return moved
  }
}
