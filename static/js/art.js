// A 3D loss landscape, projected directly onto the homepage canvas.
function initSurface(canvas) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const { cos, sin, exp } = Math;
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let grid, frame, lastTime, touchTimer;
  let hovering = false, targetTurn = 0, targetTilt = 0;
  let turn = 0, tilt = 0, elapsed = 0, intensity = 0;

  function loss(x, y) {
    const peak = (u, v, a, b) => exp(-(((x - u) / a) ** 2 + ((y - v) / b) ** 2));
    return 1.04 * peak(-.62, .03, .37, .46)
      + 1.31 * peak(.29, -.62, .39, .39)
      + .38 * peak(.86, .25, .31, .38)
      - .30 * peak(.06, .19, .48, .58)
      + .10 * cos(4 * x - 3 * y);
  }

  function gradient(x, y) {
    const h = .001;
    return [
      (loss(x + h, y) - loss(x - h, y)) / (2 * h),
      (loss(x, y + h) - loss(x, y - h)) / (2 * h)
    ];
  }

  // The moving point and the lighting use the same surface derivatives.
  const path = [], steps = 64, learningRate = .024;
  let x = .171, y = -.565;
  for (let i = 0; i <= steps; i++) {
    path.push({x, y, z: loss(x, y), u: 0, v: 0});
    const [dx, dy] = gradient(x, y);
    x -= learningRate * dx;
    y -= learningRate * dy;
  }

  function mesh(n) {
    return Array.from({length: n + 1}, (_, row) => {
      const paint = ctx.createLinearGradient(-1, 0, 1, 0);
      const points = Array.from({length: n + 1}, (_, column) => {
        const x = 2 * column / n - 1, y = 2 * row / n - 1;
        const z = loss(x, y);
        const [dx, dy] = gradient(x, y);
        const light = (.65 * dx - .35 * dy + .68) / Math.hypot(dx, dy, 1);
        const t = Math.max(0, Math.min(1, .31 + z * .32 + light * .45));
        paint.addColorStop(column / n, `rgb(${18 + 220*t*t},${53 + 197*t},${203 + 52*Math.sqrt(t)})`);
        return {x, y, z, u: 0, v: 0};
      });
      return {points, paint};
    });
  }

  function draw() {
    const yaw = .60 + intensity * (.28 * sin(1.4 * elapsed) + turn);
    const pitch = .51 + intensity * (.10 * sin(1.8 * elapsed) + tilt);
    const c = cos(yaw), s = sin(yaw), h = cos(pitch), d = sin(pitch);
    let top = Infinity, bottom = -Infinity;
    function project(row) {
      for (const p of row) {
        p.u = p.x * c - p.y * s;
        p.v = (p.x * s + p.y * c) * d - p.z * h;
        top = Math.min(top, p.v);
        bottom = Math.max(bottom, p.v);
      }
    }
    for (const row of grid) project(row.points);
    project(path);

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.save();
    const scale = Math.min(canvas.width * .46 / (s + c), canvas.height * .89 / (bottom - top));
    ctx.translate(canvas.width / 2, (canvas.height - scale * (bottom + top)) / 2);
    ctx.scale(scale, scale);
    ctx.strokeStyle = "rgba(14,61,192,.75)";
    ctx.lineWidth = .0042;
    ctx.lineJoin = "round";
    // Draw strips back to front so the near slopes hide the far side.
    const n = grid.length - 1;
    for (let i = 0; i < n; i++) {
      const a = grid[i].points, b = grid[i + 1].points;
      ctx.beginPath();
      for (let j = 0; j <= n; j++) ctx.lineTo(a[j].u, a[j].v);
      for (let j = n; j >= 0; j--) ctx.lineTo(b[j].u, b[j].v);
      ctx.closePath();
      // Project each precomputed color ramp onto the strip's horizontal extent.
      ctx.save();
      ctx.translate(-a[0].y * s, 0);
      ctx.scale(c, 1);
      ctx.fillStyle = grid[i].paint;
      ctx.fill();
      ctx.restore();
      ctx.beginPath();
      for (let j = 0; j <= n; j++) ctx.lineTo(a[j].u, a[j].v);
      for (let j = 0; j <= n; j++) {
        ctx.moveTo(a[j].u, a[j].v);
        ctx.lineTo(b[j].u, b[j].v);
      }
      ctx.stroke();
    }
    ctx.beginPath();
    for (const p of grid[n].points) ctx.lineTo(p.u, p.v);
    ctx.stroke();

    ctx.beginPath();
    for (const p of path) ctx.lineTo(p.u, p.v);
    ctx.lineCap = "round";
    ctx.strokeStyle = "#1043c7";
    ctx.lineWidth = .024;
    ctx.stroke();
    ctx.strokeStyle = "white";
    ctx.lineWidth = .012;
    ctx.stroke();
    function marker(u, v, r, fill) {
      ctx.beginPath();
      ctx.arc(u, v, r, 0, 2 * Math.PI);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.stroke();
    }
    for (const i of [0, 3, 6, 12, 21, 28, 36, steps]) {
      marker(path[i].u, path[i].v, .019, "#164dda");
    }
    const t = steps * ((elapsed * .29) % 1) ** 1.5 * intensity;
    const a = path[Math.floor(t)], b = path[Math.floor(t) + 1];
    marker(a.u + (b.u - a.u) * (t % 1), a.v + (b.v - a.v) * (t % 1), .039, "#ff813b");
    ctx.restore();
  }

  function animate(now) {
    frame = 0;
    const dt = Math.max(0, Math.min((now - lastTime) / 1000, .05));
    lastTime = now;
    elapsed += dt;
    turn += (targetTurn - turn) * (1 - exp(-9 * dt));
    tilt += (targetTilt - tilt) * (1 - exp(-9 * dt));
    intensity += (Number(hovering) - intensity) * (1 - exp(-6 * dt));
    if (!hovering && intensity < .001) {
      reset();
      return;
    }
    draw();
    frame = requestAnimationFrame(animate);
  }

  function reset() {
    cancelAnimationFrame(frame);
    clearTimeout(touchTimer);
    frame = elapsed = intensity = turn = tilt = 0;
    hovering = false;
    if (grid && canvas.clientWidth) draw();
  }

  function follow(event) {
    if (motion.matches) return;
    const rect = canvas.getBoundingClientRect();
    clearTimeout(touchTimer);
    targetTurn = ((event.clientX - rect.left) / rect.width - .5) * .46;
    targetTilt = ((event.clientY - rect.top) / rect.height - .5) * .23;
    hovering = true;
    if (!frame) {
      lastTime = performance.now();
      frame = requestAnimationFrame(animate);
    }
  }

  canvas.addEventListener("pointerenter", follow);
  canvas.addEventListener("pointermove", follow);
  canvas.addEventListener("pointerleave", event => {
    if (event.pointerType !== "touch") hovering = false;
  });
  canvas.addEventListener("pointerup", event => {
    if (event.pointerType !== "touch") return;
    clearTimeout(touchTimer);
    touchTimer = setTimeout(() => { hovering = false; }, 2400);
  });
  canvas.addEventListener("pointercancel", reset);
  motion.addEventListener("change", reset);
  document.addEventListener("visibilitychange", reset);
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) reset();
  }).observe(canvas);
  new ResizeObserver(() => {
    if (!canvas.clientWidth) return reset();
    const density = Math.min(devicePixelRatio, 2);
    canvas.width = Math.round(canvas.clientWidth * density);
    canvas.height = Math.round(canvas.clientHeight * density);
    grid = mesh(canvas.clientWidth < 250 ? 30 : 56);
    draw();
  }).observe(canvas);
}
