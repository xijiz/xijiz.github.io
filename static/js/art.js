// Geometric illustrations drawn locally at the display's pixel density.
function drawArt(canvas) {
  const width = 520, height = 330;
  const scale = Math.min(window.devicePixelRatio, 3);
  canvas.width = Math.round(canvas.clientWidth * scale);
  canvas.height = Math.round(canvas.width * height / width);
  const ctx = canvas.getContext("2d");
  ctx.scale(canvas.width / width, canvas.height / height);
  const { sin, cos, PI } = Math;
  const tau = PI * 2;
  function path(points, color, weight) {
    ctx.beginPath();
    for (const [x, y] of points) ctx.lineTo(x, y);
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.stroke();
  }

  // Parallel contours following two turns around a twisted ribbon.
  ctx.translate(260,165);
  ctx.rotate(-.23);
  for (let i = 0; i <= 55; i++) {
    const contour = [];
    const v = i/55;
    for (let j = 0; j <= 480; j++) {
      const t = j*tau/240;
      const s = (v*72+10)*cos(1.5*t+.4);
      const z = (v*72+10)*sin(1.5*t+.4);
      const x = (137+s)*cos(t);
      const y = (137+s)*sin(t)*.43 + z*.91;
      contour.push([x,y]);
    }
    path(contour, 'rgba(21,77,218,'+(.48+.4*v)+')', 1.05);
  }
}
