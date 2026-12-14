(() => {
  const root = document.querySelector('.tour');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = 'true';
  const demo = JSON.parse(root.dataset.demo);
  const get = selector => root.querySelector(selector);
  const money = new Intl.NumberFormat('en-IN', {style:'currency', currency:'INR'});
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const replay = get('[data-replay]');
  const play = get('[data-play]');
  const bars = get('[data-bars]');
  const fan = get('[data-fan]');
  let stock, timer;

  const clamp = value => Math.max(0, Math.min(1, value));
  window.mountTradeScene(root, demo);

  function surface(canvas, values) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const scale = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = w * scale;
    canvas.height = h * scale;
    const ctx = canvas.getContext('2d');
    ctx.scale(scale, scale);
    const min = Math.min(...values), max = Math.max(...values);
    const y = value => 12 + (max - value) / (max - min || 1) * (h - 30);
    function line(points, color, width = 1) {
      ctx.beginPath();
      points.forEach(([x, v]) => ctx.lineTo(x, v));
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }
    for (let i = 1; i <= 5; i++) {
      const row = h * i / 6;
      line([[0, row], [w, row]], '#ffffff12');
    }
    return {ctx, w, h, y, line};
  }

  function drawBars() {
    const rows = stock.values.slice(0, Number(replay.value) + 1);
    const {ctx, w, h, y, line} = surface(bars, rows.flatMap(row => [row[1], row[2]]));
    const spacing = w / rows.length;
    const volume = Math.max(1, ...rows.map(row => row[4]));
    rows.forEach(([open, high, low, close, size], i) => {
      const x = (i + .5) * spacing;
      const color = close >= open ? '#c6f550' : '#ff8089';
      line([[x, y(high)*.81], [x, y(low)*.81]], color);
      ctx.fillStyle = color;
      ctx.fillRect(x-spacing*.3, Math.min(y(open), y(close))*.81, spacing*.6,
                   Math.max(1.5, Math.abs(y(open)-y(close))*.81));
      ctx.globalAlpha = .48;
      ctx.fillRect(x-spacing*.3, h, spacing*.6, -h*.17*size/volume);
      ctx.globalAlpha = 1;
    });
    const close = rows.at(-1)[3];
    get('[data-session]').textContent = rows.length + ' / ' + stock.values.length;
    const change = (close / rows.at(-2)[3] - 1) * 100;
    get('[data-date]').textContent = stock.dates[replay.value];
    replay.setAttribute('aria-valuetext', stock.dates[replay.value]);
    get('[data-quote]').textContent = money.format(close);
    const badge = get('[data-change]');
    badge.textContent = (change >= 0 ? '+' : '') + change.toFixed(2) + '% daily';
    badge.style.color = change >= 0 ? '#c6f550' : '#ff929c';
  }

  function pause() {
    clearInterval(timer);
    timer = null;
    play.textContent = 'play_arrow';
    play.setAttribute('aria-label', 'Play replay');
  }
  function select(tab) {
    pause();
    stock = demo.stocks[tab.dataset.symbol];
    root.querySelectorAll('[data-symbol]').forEach(el => el.setAttribute('aria-pressed', el === tab));
    replay.max = stock.values.length - 1;
    replay.value = replay.max;
    drawBars();
  }
  root.querySelectorAll('[data-symbol]').forEach(tab => tab.onclick = () => select(tab));
  select(get('[data-symbol="' + demo.symbol + '"]'));
  replay.oninput = () => { pause(); drawBars(); };
  play.onclick = () => {
    if (timer) return pause();
    if (replay.value === replay.max) replay.value = replay.min;
    drawBars();
    play.textContent = 'pause';
    play.setAttribute('aria-label', 'Pause replay');
    timer = setInterval(() => {
      replay.stepUp();
      drawBars();
      if (replay.value === replay.max || !root.isConnected) pause();
    }, 190);
  };
  const size = get('[data-size]');
  const depthBars = Array.from({length:50}, (_, i) => {
    const bar = document.createElement('i');
    bar.style.height = (22 + i*1.55) + '%';
    bar.style.transitionDelay = i*8 + 'ms';
    get('.order-depth').append(bar);
    return bar;
  });
  size.oninput = () => {
    depthBars.forEach((bar,i) => bar.classList.toggle('filled', i*2 < size.value));
    get('[data-quantity]').textContent = size.value;
    const profit = demo.trade_change * size.value;
    get('[data-return]').textContent = money.format(profit);
    get('[data-return]').style.color = profit >= 0 ? '#c6f550' : '#ff929c';
  };
  size.oninput();

  const actual = get('output');
  function drawFan() {
    const [low, mid, high] = demo.bands;
    const {ctx, w, y, line} = surface(fan, [...demo.history, ...low, ...high, ...demo.paths.flat(), ...(actual.hidden ? [] : [demo.actual])]);
    const step = (w-16) / (demo.history.length + mid.length - 2);
    const points = (values, offset = demo.history.length-1) =>
      values.map((v,i) => [8 + (i+offset)*step, y(v)]);
    line(points(demo.history, 0), '#80acff', 2.5);
    demo.paths.forEach(path => line(points(path), '#baff6b27', 1));
    line([...points(high), ...points(low).reverse()], '#c6f55088');
    ctx.fillStyle = '#c6f55024';
    ctx.fill();
    ctx.setLineDash([5,4]);
    line(points(mid), '#c6f550', 2);
    if (!actual.hidden) {
      ctx.beginPath();
      ctx.arc(w-8, y(demo.actual), 5, 0, 2*Math.PI);
      ctx.fillStyle = '#fff';
      ctx.fill();
    }
  }
  get('[data-reveal]').onclick = event => {
    actual.hidden = false;
    event.currentTarget.hidden = true;
    drawFan();
  };
  const resize = new ResizeObserver(() => { drawBars(); drawFan(); });
  resize.observe(bars);
  resize.observe(fan);
  if (!reduced.matches) {
    const track = get('.replay-track');
    const scene = get('.replay-scene');
    let scrollFrame, previousStep;
    function scrubScroll() {
      scrollFrame = null;
      const rect = track.getBoundingClientRect();
      const travel = rect.height - scene.offsetHeight;
      if (travel < 1 || !root.isConnected) return;
      const progress = clamp((80 - rect.top) / travel);
      const day = Math.round(Number(replay.min) + progress * (replay.max - replay.min));
      if (day !== previousStep) {
        previousStep = day;
        pause();
        replay.value = day;
        drawBars();
      }
    }
    window.addEventListener('scroll', () => {
      if (!scrollFrame) scrollFrame = requestAnimationFrame(scrubScroll);
    }, {passive:true});
    scrubScroll();
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add('arrived');
        observer.unobserve(entry.target);
      }
    }, {threshold:.12});
    root.querySelectorAll('.tour-step').forEach(section => observer.observe(section));
    root.classList.add('animated');
  }
})();
