// Draw the supplied closing prices at the canvas's actual display resolution.
(() => {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const mounted = new WeakMap();
  function mount(canvas) {
    if (mounted.has(canvas)) return;
    const prices = canvas.dataset.prices.split(',').map(Number);
    const low = Math.min(...prices);
    const range = Math.max(...prices) - low || 1;
    const small = canvas.classList.contains('spark');
    const ctx = canvas.getContext('2d');
    let frame, pointer;
    const start = performance.now();
    function draw(now) {
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (!width || !height) return;
      const scale = window.devicePixelRatio || 1;
      canvas.width = width * scale;
      canvas.height = height * scale;
      ctx.scale(scale, scale);
      const progress = reduced.matches || small ? 1 : Math.min(1, (now - start) / 1250);
      const count = Math.max(1, Math.ceil(prices.length * progress));
      const x = i => 5 + i / Math.max(1, prices.length - 1) * (width - 10);
      const y = i => 8 + (height - 18) * (1 - (prices[i] - low) / range);
      const color = getComputedStyle(canvas).color;
      ctx.strokeStyle = color;
      ctx.lineWidth = small ? 1.6 : 2.5;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let i = 0; i < count; i++) ctx.lineTo(x(i), y(i));
      ctx.stroke();
      ctx.lineTo(x(count - 1), height);
      ctx.lineTo(x(0), height);
      const fade = ctx.createLinearGradient(0, 0, 0, height);
      fade.addColorStop(0, color);
      fade.addColorStop(1, 'transparent');
      ctx.globalAlpha = .22;
      ctx.fillStyle = fade;
      ctx.fill();
      ctx.globalAlpha = 1;
      const i = Math.min(count - 1, pointer ?? count - 1);
      ctx.beginPath();
      ctx.arc(x(i), y(i), small ? 2 : 4, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      if (pointer !== undefined) {
        ctx.font = 'bold 14px system-ui';
        ctx.fillText('₹' + prices[i].toFixed(2), Math.min(width - 90, x(i) + 8), Math.max(16, y(i) - 14));
      }
      if (progress < 1) frame = requestAnimationFrame(draw);
    }
    function redraw() {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(draw);
    }
    if (!small) {
      canvas.onpointermove = event => {
        pointer = Math.round(event.offsetX / canvas.clientWidth * (prices.length - 1));
        redraw();
      };
      canvas.onpointerleave = () => { pointer = undefined; redraw(); };
    }
    const resize = new ResizeObserver(redraw);
    resize.observe(canvas);
    mounted.set(canvas, () => {
      resize.disconnect();
      cancelAnimationFrame(frame);
      mounted.delete(canvas);
    });
  }
  function visit(node, action) {
    if (node.nodeType !== 1) return;
    if (node.matches('canvas.price-wave')) action(node);
    node.querySelectorAll('canvas.price-wave').forEach(action);
  }
  new MutationObserver(records => {
    for (const record of records) {
      record.removedNodes.forEach(node => visit(node, canvas => mounted.get(canvas)?.()));
      record.addedNodes.forEach(node => visit(node, mount));
    }
  }).observe(document, {childList: true, subtree: true});
})();

// Keep a single animation clock while the replay data and page change.
(() => {
  let current, update, page;
  const observer = new MutationObserver(() => {
    const scene = document.querySelector('.desk-scene[data-demo]');
    if (!scene || !scene.querySelector('[data-motion]')) return;
    if (page && page !== scene.dataset.page) window.scrollTo(0, 0);
    page = scene.dataset.page;
    const data = JSON.parse(scene.dataset.demo);
    if (current !== scene) {
      current = scene;
      update = window.mountTradeScene(scene, data, true);
      observer.disconnect();
      observer.observe(scene, {attributes: true, attributeFilter: ['data-demo', 'data-page']});
    } else {
      update(data);
    }
  });
  if (location.pathname === '/dashboard') {
    observer.observe(document, {childList: true, subtree: true});
  }
})();
