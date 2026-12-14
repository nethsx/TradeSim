// Shared renderer for the public tour and the signed-in replay.
window.mountTradeScene = function(root, demo, desk = false) {
  const get = selector => root.querySelector(selector);
  const money = new Intl.NumberFormat('en-IN', {style:'currency', currency:'INR'});
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  // Project the last few weeks of candles onto a tilted, illuminated trading floor.
  const stage = get('.market-stage');
  const market = get('[data-market]');
  const ctx = market.getContext('2d');
  const motion = get('[data-motion]');
  let sample, candles, bottom, extent;
  const clamp = value => Math.max(0, Math.min(1, value));
  let running = !reduced.matches, visible = true, frame, lastTime = 0;
  let elapsed = running ? 0 : 3000, tilt = 0, aim = 0, selected = -1;
  let width, height, left, spacing, top, depth, compact;
  const particles = Array.from({length: 96}, (_, i) => ({
    x: (i * .61803) % 1, y: (i * .75488) % 1, speed: .02 + (i % 5) * .009,
  }));

  function resizeStage() {
    width = market.clientWidth;
    height = market.clientHeight;
    const scale = Math.min(devicePixelRatio, 2);
    market.width = width * scale;
    market.height = height * scale;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    compact = !desk && width <= 940;
    left = width * (compact ? .055 : .477);
    spacing = (width * .935 - left) / Math.max(1, candles.length - 1);
    top = compact ? Math.max(get('.tour-intro').offsetHeight + 30, height * .49) : height * .22;
    depth = Math.max(100, height * (compact ? .86 : .79) - top);
    if (desk) {
      left = width * .045;
      spacing = width * .90 / Math.max(1, candles.length - 1);
      top = height * .1;
      depth = height * .72;
    }
    schedule();
  }
  function readout(index) {
    const date = sample.dates.at(index - candles.length);
    get('[data-market-date]').textContent = demo.symbol + ' / ' + date;
    get('[data-market-close]').textContent = money.format(candles[index][3]);
  }
  function stroke(x, y, x2, y2, color, weight=1) {
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }
  function face(points, color) {
    ctx.fillStyle = color;
    ctx.beginPath();
    points.forEach(([x, y]) => ctx.lineTo(x, y));
    ctx.closePath();
    ctx.fill();
  }
  function paintMarket(now) {
    frame = null;
    if (!stage.isConnected || !visible || !width) return;
    if (running) elapsed += Math.min(48, now - lastTime);
    lastTime = now;
    tilt += (aim - tilt) * .09;
    const t = elapsed / 1000;
    const base = top + depth;
    const drift = (compact ? 2 : 7) * Math.sin(t * .92);
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    ctx.translate(tilt * 10, drift);
    const horizon = base - depth * .22;
    const origin = left + (width - left) * .53;
    const grid = ctx.createLinearGradient(left - width*.18, 0, width, 0);
    grid.addColorStop(0, 'transparent');
    grid.addColorStop(.52, '#59e6de33');
    grid.addColorStop(1, '#73adff0a');
    for (let i = -20; i <= 20; i++) {
      const offset = spacing * i * 1.9;
      stroke(origin + offset * .36, horizon, origin + offset * 1.8, height + 15, grid);
    }
    for (let i = 0; i < 18; i++) {
      const p = (i + (t*.5)%1) / 18;
      const y = horizon + (height - horizon + 15) * p*p;
      stroke(0, y, width, y, grid);
    }
    for (const dot of particles) {
      const x = left + (dot.x - .12) * (width - left) + tilt*18;
      const y = base - ((dot.y + t*dot.speed)%1) * depth * 1.19;
      ctx.fillStyle = 'rgba(160,246,231,' + (.35 + .25*Math.sin(dot.y*75+t)) + ')';
      ctx.fillRect(x,y,1.7,1.7);
    }
    const scene = candles.map(([open,high,low,close], i) => {
      const progress = 1 - (1 - clamp((t - i*.042) / .91)) ** 4;
      const priceY = value => base - progress * (depth * (.08 + .83*(value-bottom)/extent)
        + Math.sin(t*1.25+i*.34)*3 + tilt*(i-10)*.8);
      return {x:left+i*spacing, up:close>=open, open:priceY(open), high:priceY(high),
              low:priceY(low), close:priceY(close), progress};
    });
    // Flowing traces follow the observed closes; the middle trace is the price line.
    for (let j = -9; j <= 9; j++) {
      ctx.beginPath();
      for (let i=0; i<scene.length; i++) {
        const {x,close} = scene[i];
        const delta = j * depth * .015 * (1 + .65*Math.cos(t+i*.55));
        if (i === 0) ctx.moveTo(x, close + delta);
        else {
          const mid = x - spacing/2;
          ctx.bezierCurveTo(mid,scene[i-1].close+delta,mid,close+delta,x,close+delta);
        }
      }
      ctx.lineWidth = j === 0 ? 1.7 : .8;
      ctx.strokeStyle = j === 0 ? '#bdffdec9' : '#65e4ff24';
      ctx.stroke();
    }
    for (const [i,c] of scene.entries()) {
      if (!c.progress) continue;
      const active = selected === i;
      const light = c.up ? '#dcff79' : '#8ee8ff';
      const shade = c.up ? '#75c429' : '#327ff7';
      const edge = c.up ? '#4c8c19' : '#1658b0';
      const half = spacing * (active ? .39 : .287);
      const d = half*.56;
      const x = c.x, y = Math.min(c.open,c.close);
      const end = Math.max(c.open,c.close,y+half*.8);
      const reflection = ctx.createLinearGradient(x,end,x,base+depth*.17);
      reflection.addColorStop(0,light+'38');
      reflection.addColorStop(1,'transparent');
      ctx.fillStyle = reflection;
      ctx.fillRect(x-half,end,half*2,base+depth*.17-end);
      ctx.shadowColor = light;
      ctx.shadowBlur = active ? 24 : 9;
      stroke(x,c.high,x,c.low,light,Math.max(1.3,half*.25));
      const glass = ctx.createLinearGradient(x-half,y,x+half,end);
      glass.addColorStop(0,active ? 'white' : light);
      glass.addColorStop(.5,shade);
      glass.addColorStop(1,edge);
      ctx.fillStyle = glass;
      ctx.fillRect(x-half,y,2*half,end-y);
      ctx.shadowBlur = 0;
      face([[x-half,y],[x-half+d,y-d],[x+half+d,y-d],[x+half,y]],light);
      face([[x+half,y],[x+half+d,y-d],[x+half+d,end-d],[x+half,end]],edge);
      stroke(x-half,y,x-half,end,light,1.4);
      if (active) {
        ctx.setLineDash([3,5]);
        stroke(x,top-12,x,base+12,'#ffffffaa');
        ctx.setLineDash([]);
      }
    }
    const cursor = scene[selected >= 0 ? selected : Math.floor(t*4)%scene.length];
    ctx.beginPath();
    ctx.arc(cursor.x,cursor.close,4,0,Math.PI*2);
    ctx.fillStyle = 'white';
    ctx.shadowColor = '#c6f550';
    ctx.shadowBlur = 16;
    ctx.fill();
    ctx.restore();
    if (running) schedule();
  }
  function schedule() {
    if (visible && !frame && !document.hidden) frame = requestAnimationFrame(paintMarket);
  }
  function setMotion(enabled) {
    running = enabled;
    elapsed = Math.max(2000,elapsed);
    root.classList.toggle('paused', !enabled);
    motion.textContent = running ? 'pause' : 'play_arrow';
    motion.setAttribute('aria-label', running ? 'Pause animation' : 'Play animation');
    schedule();
  }
  motion.onclick = () => setMotion(!running);
  if (reduced.matches) setMotion(false);
  market.onpointermove = event => {
    aim = running ? event.offsetX / width * 2 - 1 : 0;
    const i = Math.round((event.offsetX-left-tilt*10)/spacing);
    selected = i >= 0 && i < candles.length ? i : -1;
    readout(selected < 0 ? candles.length-1 : selected);
    schedule();
  };
  market.onpointerleave = () => {
    selected = -1;
    aim = 0;
    readout(candles.length-1);
    schedule();
  };
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    schedule();
  }).observe(stage);
  document.addEventListener('visibilitychange', schedule);
  new ResizeObserver(resizeStage).observe(stage);
  function update(next) {
    demo = next;
    sample = demo.stocks[demo.symbol];
    candles = sample.values.slice(-21);
    bottom = Math.min(...candles.map(row => row[2]));
    extent = Math.max(...candles.map(row => row[1])) - bottom || 1;
    if (selected >= candles.length) selected = -1;
    readout(selected < 0 ? candles.length-1 : selected);
    resizeStage();
  }
  update(demo);
  return update;

};
