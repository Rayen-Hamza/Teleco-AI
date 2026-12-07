/* ===========================================
   DECK CONTROLLER
   - Scales the fixed 1920x1080 stage to the window.
   - Slides: <section class="slide" data-chapter="Name">.
   - Builds: any element with data-step="n" gets the class "on" once build n
     is reached; the slide carries data-at="<current build>".
   - Keys:  → / Space / PageDown / Enter / click : next build (then next slide)
            ←  / PageUp / Backspace             : previous build (then previous slide, fully built)
            ↓                                    : next slide (skips the remaining builds)
            ↑                                    : previous slide, fully built
            Home / End : first / last slide · F : fullscreen · R : replay this slide
   - Chapter bar + slide number are built from data-chapter.
   - Counters: [data-count="0.802"] (data-dec="3") count up when they appear.
   - Events on the slide: "slide:enter", "slide:step" (detail = build).
   - Connectors: <path data-link="#a:r #b:l"> inside an <svg class="links"> is drawn from the
     real layout box of #a (side r/l/t/b) to #b, so lines always meet their cards.
   - ?s=N&end opens slide N (0-based) fully built; ?s=N&at=K at build K; #N keeps the position.
   =========================================== */
(() => {
  const stage = document.getElementById('deckStage');
  const slides = [...stage.querySelectorAll('.slide')];
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let cur = 0, at = 0;

  /* --- Scale the stage, letterboxing as needed --- */
  const scale = () => {
    const f = Math.min(innerWidth / 1920, innerHeight / 1080);
    stage.style.transform = `translate(${(innerWidth - 1920 * f) / 2}px, ${(innerHeight - 1080 * f) / 2}px) scale(${f})`;
  };
  addEventListener('resize', scale);
  scale();

  /* --- Chapter bar --- */
  const chapters = [];
  slides.forEach((s, i) => {
    const name = s.dataset.chapter;
    if (!name) return;
    let c = chapters.find((x) => x.name === name);
    if (!c) chapters.push((c = { name, slides: [] }));
    c.slides.push(i);
  });
  const bar = document.createElement('nav');
  bar.className = 'chapters';
  bar.innerHTML =
    `<ol>${chapters.map((c) => `<li><span>${c.name}</span><i><b></b></i></li>`).join('')}</ol>` +
    `<div class="pageno"><b></b><span> / ${String(slides.length).padStart(2, '0')}</span></div>`;
  stage.appendChild(bar);
  const items = [...bar.querySelectorAll('li')];
  const pageno = bar.querySelector('.pageno b');
  items.forEach((li, k) => li.addEventListener('click', (e) => { e.stopPropagation(); show(chapters[k].slides[0]); }));

  /* --- Connectors measured from layout (ignores transforms, so builds don't skew them) --- */
  const box = (slide, el) => {
    let x = 0, y = 0, n = el;
    while (n && n !== slide) { x += n.offsetLeft; y += n.offsetTop; n = n.offsetParent; }
    return { x, y, w: el.offsetWidth, h: el.offsetHeight };
  };
  const anchor = (slide, spec) => {
    const [sel, side = 'r'] = spec.split(':');
    const el = slide.querySelector(sel);
    if (!el) return null;
    const b = box(slide, el);
    return { side, p: { r: [b.x + b.w, b.y + b.h / 2], l: [b.x, b.y + b.h / 2], t: [b.x + b.w / 2, b.y], b: [b.x + b.w / 2, b.y + b.h] }[side] };
  };
  const link = () => slides.forEach((slide) => slide.querySelectorAll('[data-link]').forEach((path) => {
    const [a, b] = path.dataset.link.split(/\s+/).map((x) => anchor(slide, x));
    if (!a || !b) return;
    const gap = +(path.dataset.gap ?? 10);
    const off = { r: [gap, 0], l: [-gap, 0], t: [0, -gap], b: [0, gap] };
    const A = [a.p[0] + off[a.side][0], a.p[1] + off[a.side][1]];
    const B = [b.p[0] + off[b.side][0], b.p[1] + off[b.side][1]];
    let d;
    if ('lr'.includes(a.side)) { const m = (A[0] + B[0]) / 2; d = `M${A} C${m},${A[1]} ${m},${B[1]} ${B}`; }
    else { const m = (A[1] + B[1]) / 2; d = `M${A} C${A[0]},${m} ${B[0]},${m} ${B}`; }
    path.setAttribute('d', d);
    if (!path.classList.contains('dots')) path.setAttribute('pathLength', '1');
  }));
  link();
  document.fonts?.ready.then(link);
  addEventListener('load', link);

  const maxStep = (s) => (s._max ??= Math.max(0, ...[...s.querySelectorAll('[data-step]')].map((e) => +e.dataset.step)));

  const updateBar = () => {
    const s = slides[cur], max = maxStep(s);
    bar.classList.toggle('hide', !s.dataset.chapter);
    pageno.textContent = String(cur + 1).padStart(2, '0');
    chapters.forEach((c, k) => {
      const first = c.slides[0], last = c.slides[c.slides.length - 1];
      let p = 0;
      if (cur > last) p = 1;
      else if (cur >= first) p = (c.slides.indexOf(cur) + (max ? at / max : 1)) / c.slides.length;
      items[k].classList.toggle('now', cur >= first && cur <= last);
      items[k].classList.toggle('done', cur > last);
      items[k].querySelector('b').style.transform = `scaleX(${p})`;
    });
  };

  /* --- Count-up for [data-count] when it becomes visible --- */
  const countUp = (el) => {
    const end = +el.dataset.count, dec = +(el.dataset.dec || 0), pre = el.dataset.pre || '', t0 = performance.now();
    const fmt = (v) => pre + v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
    if (reduce) return (el.textContent = fmt(end));
    const tick = (t) => {
      const p = Math.min(1, (t - t0) / 900);
      el.textContent = fmt(end * (1 - Math.pow(1 - p, 4)));
      if (p < 1 && el._run === t0) requestAnimationFrame(tick);
    };
    el._run = t0;
    requestAnimationFrame(tick);
  };
  const runCounters = (instant) => {
    slides[cur].querySelectorAll('[data-count]').forEach((el) => {
      const host = el.closest('[data-step]');
      const shown = !host || host.classList.contains('on');
      if (!shown) { el._done = false; return; }
      if (el._done) return;
      el._done = true;
      if (instant) { el._run = 0; el.textContent = (el.dataset.pre || '') + (+el.dataset.count).toLocaleString('en-US', { minimumFractionDigits: +(el.dataset.dec || 0), maximumFractionDigits: +(el.dataset.dec || 0) }); }
      else countUp(el);
    });
  };

  const applySteps = (instant = false) => {
    const s = slides[cur];
    s.querySelectorAll('[data-step]').forEach((e) => e.classList.toggle('on', +e.dataset.step <= at));
    s.dataset.at = at;
    runCounters(instant);
    updateBar();
    s.dispatchEvent(new CustomEvent('slide:step', { detail: at }));
    history.replaceState(null, '', `${location.search}#${cur + 1}`);
  };

  /* --- Show a slide. atEnd: fully built, entrance animations skipped --- */
  const show = (i, atEnd = false) => {
    i = Math.max(0, Math.min(i, slides.length - 1));
    slides[cur].querySelectorAll('[data-count]').forEach((el) => (el._done = false));
    slides.forEach((s) => s.classList.remove('active', 'visible', 'skip', 'snap'));
    cur = i;
    const s = slides[cur];
    if (atEnd) s.classList.add('skip', 'snap');
    s.classList.add('active');
    void s.offsetWidth; // reflow so CSS entrance animations replay
    s.classList.add('visible');
    at = atEnd ? maxStep(s) : 0;
    applySteps(atEnd);
    s.dispatchEvent(new CustomEvent('slide:enter', { detail: { atEnd } }));
    if (atEnd) requestAnimationFrame(() => requestAnimationFrame(() => s.classList.remove('snap')));
  };

  const next = () => { if (at < maxStep(slides[cur])) { at++; applySteps(); } else if (cur < slides.length - 1) show(cur + 1); };
  const prev = () => { if (at > 0) { at--; applySteps(); } else if (cur > 0) show(cur - 1, true); };

  addEventListener('keydown', (e) => {
    const k = e.key;
    if (['ArrowRight', ' ', 'PageDown', 'Enter'].includes(k)) next();
    else if (['ArrowLeft', 'PageUp', 'Backspace'].includes(k)) prev();
    else if (k === 'ArrowDown') { if (cur < slides.length - 1) show(cur + 1); else show(cur, true); }
    else if (k === 'ArrowUp') { if (cur > 0) show(cur - 1, true); }
    else if (k === 'Home') show(0);
    else if (k === 'End') show(slides.length - 1);
    else if (k === 'r' || k === 'R') show(cur);
    else if (k === 'f' || k === 'F') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    else return;
    e.preventDefault();
  });
  stage.addEventListener('click', (e) => { if (!e.target.closest('a,button')) next(); });
  stage.addEventListener('contextmenu', (e) => { e.preventDefault(); prev(); });

  let tx = null;
  addEventListener('touchstart', (e) => { tx = e.touches[0].clientX; }, { passive: true });
  addEventListener('touchend', (e) => {
    if (tx === null) return;
    const dx = e.changedTouches[0].clientX - tx;
    if (Math.abs(dx) > 40) (dx < 0 ? next : prev)();
    tx = null;
  });

  const qs = new URLSearchParams(location.search);
  const start = qs.has('s') ? +qs.get('s') : (parseInt(location.hash.slice(1)) || 1) - 1;
  show(start, qs.has('end') || qs.has('at'));
  if (qs.has('at')) { at = Math.min(+qs.get('at'), maxStep(slides[cur])); applySteps(true); }
})();
