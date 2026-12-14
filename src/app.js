import { studio } from './studio.js'
import { library } from './physics.js'
const $ = (q) => document.querySelector(q)
const stage = $('#stage'),
  tray = $('#tray'),
  tip = $('#tip')
const original = $('#original'),
  video = $('video')
$('#view').onclick = () => original.showModal()
$('#about').onclick = () => $('#bio').showModal()
for (const d of document.querySelectorAll('dialog')) {
  d.querySelector('.close').onclick = () => d.close()
  d.onclick = (e) => {
    const b = d.getBoundingClientRect()
    if (
      e.target === d &&
      (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom)
    )
      d.close()
  }
}
function film(show) {
  video.hidden = !show
  $('.media img').hidden = show
  if (show) video.play().catch(() => {})
  else video.pause()
  $('#watch').textContent = show ? 'Still image' : 'Watch the build'
}
$('#watch').onclick = () => film(video.hidden)
$('#build').onclick = () => {
  original.showModal()
  video.currentTime = 0
  film(true)
}
original.onclose = () => film(false)
async function boot() {
  const view = await studio(stage)
  let m = 0
  function choose(idx, link = true) {
    m = (idx + library.length) % library.length
    view.reset(m)
    const { name, hint } = library[m]
    $('h1').textContent = name
    $('#hint').textContent = hint
    $('#number').textContent = String(m + 1).padStart(2, '0')
    for (let i = 0; i < tray.children.length; i++) tray.children[i].setAttribute('aria-pressed', i === m)
    const b = tray.children[m]
    if (
      b.offsetLeft < tray.scrollLeft + tray.offsetLeft ||
      b.offsetLeft + b.offsetWidth > tray.scrollLeft + tray.offsetLeft + tray.clientWidth
    ) {
      tray.scrollTo({
        left: b.offsetLeft - tray.offsetLeft - tray.clientWidth / 2 + b.offsetWidth / 2,
        behavior: 'instant',
      })
    }
    if (link) history.replaceState(null, '', '#' + name.toLowerCase())
    tip.hidden = true
  }
  for (let i = 0; i < library.length; i++) {
    let b = document.createElement('button'),
      img = new Image()
    b.type = 'button'
    b.className = 'sample'
    b.setAttribute('aria-label', library[i].name)
    img.alt = ''
    img.src = view.balls[i]
    b.append(img)
    b.onclick = () => choose(i)
    b.onpointerenter = (e) => {
      if (e.pointerType === 'touch') return
      const r = b.getBoundingClientRect()
      tip.textContent = library[i].name
      tip.hidden = false
      tip.style.left = r.left + r.width / 2 + 'px'
      tip.style.top = r.top - 10 + 'px'
    }
    b.onpointerleave = () => (tip.hidden = true)
    tray.append(b)
  }
  tray.onscroll = () => (tip.hidden = true)
  $('#prev').onclick = () => choose(m - 1)
  $('#next').onclick = () => choose(m + 1)
  function fromURL() {
    choose(
      Math.max(
        0,
        library.findIndex((x) => x.name.toLowerCase() === location.hash.slice(1).toLowerCase()),
      ),
      false,
    )
  }
  document.body.classList.add('ready')
  fromURL()
  window.addEventListener('hashchange', fromURL)
  const lights = $('#lights')
  function panel(show) {
    lights.hidden = !show
    $('#light').setAttribute('aria-expanded', show)
  }
  $('#light').onclick = () => panel(lights.hidden)
  document.addEventListener('pointerdown', (e) => {
    if (!e.target.closest('aside')) panel(false)
  })
  for (let v of lights.querySelectorAll('input'))
    v.oninput = () =>
      view.lit($('#lampX').value / 100, $('#lampY').value / 100, $('#exposure').value / 100)
  $('#clear').onclick = () => {
    for (const input of lights.querySelectorAll('input')) input.value = input.defaultValue
    view.defaults()
  }
  $('#reset').onclick = () => {
    view.reset()
    $('#clear').click()
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches)
      $('#reset svg').animate([{ transform: 'rotate(-360deg)' }, { transform: 'rotate(0deg)' }], {
        duration: 440,
        easing: 'ease-out',
      })
  }
  $('#full').hidden = !document.fullscreenEnabled
  $('#full').onclick = () =>
    document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()
  $('#saveImage').onclick = () =>
    stage.toBlob((blob) => {
      const a = document.createElement('a')
      a.download = library[m].name + ' — Portrait Matter.png'
      a.href = URL.createObjectURL(blob)
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 15000)
    })
  document.addEventListener('keydown', (e) => {
    if ($('dialog[open]') || e.target.tagName === 'INPUT' || e.metaKey || e.ctrlKey || e.altKey) return
    if (e.key === 'ArrowRight') choose(m + 1)
    if (e.key === 'ArrowLeft') choose(m - 1)
    if (e.key.toLowerCase() === 'r') $('#reset').click()
    if (e.key === 'Escape') panel(false)
    if (e.code === 'Space' && e.target.tagName !== 'BUTTON') {
      e.preventDefault()
      if (!e.repeat) view.hit()
    }
  })
  stage.addEventListener('webglcontextrestored', () => location.reload(), { once: true })
}
boot().catch((e) => {
  console.error(e)
  $('#loading span').textContent = e.message.includes('WebGL')
    ? 'Enable WebGL 2 and reload to explore the materials.'
    : 'Could not load the sculpture. Reload to try again.'
})
