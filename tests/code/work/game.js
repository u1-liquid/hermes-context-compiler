(function () {
  "use strict";

  const canvas = document.getElementById("game-canvas");
  const ctx = canvas.getContext("2d");

  const scoreEl = document.getElementById("score");
  const lastTargetEl = document.getElementById("last-target");
  const remainingEl = document.getElementById("remaining");
  const statusEl = document.getElementById("status");

  const WIDTH = canvas.width;
  const HEIGHT = canvas.height;
  const CENTER_X = WIDTH / 2;

  const PLAYER_SPEED = 290;
  const PLAYER_MIN_X = 42;
  const PLAYER_MAX_X = WIDTH - 42;
  const PLAYER_MIN_Y = 370;
  const PLAYER_MAX_Y = 424;

  const PROJECTILE_SPEED = 540;
  const PROJECTILE_HALF_W = 3;
  const PROJECTILE_HALF_H = 10;
  const ORDINARY_POINTS = 10;
  const UFO_POINTS = 100;

  const keys = {
    ArrowLeft: false,
    ArrowRight: false,
    ArrowUp: false,
    ArrowDown: false,
  };

  let spaceHeld = false;
  let lastTimestamp = 0;
  let nextTargetId = 1;
  let nextEffectId = 1;

  const stars = Array.from({ length: 56 }, function (_, i) {
    return {
      x: ((i * 137) % WIDTH) + 0.5,
      y: ((i * 89) % HEIGHT) + 0.5,
      size: (i % 3) === 0 ? 2 : 1.2,
      speed: 10 + (i % 4) * 7,
      phase: i * 0.7,
    };
  });

  const state = {
    elapsed: 0,
    score: 0,
    lastTarget: "None",
    won: false,
    player: { x: CENTER_X, y: 410 },
    targets: [],
    projectiles: [],
    particles: [],
    rings: [],
    pendingEffects: [],
  };

  function createTargets() {
    const targets = [];

    const frontRowX = [180, 280, CENTER_X, 480, 580];
    frontRowX.forEach(function (x, index) {
      const id = nextTargetId;
      nextTargetId += 1;
      targets.push({
        id: id,
        type: "ordinary",
        label: "Ordinary",
        x: x,
        baseY: 240,
        y: 240,
        halfW: 20,
        halfH: 16,
        phase: index * 0.8,
        alive: true,
      });
    });

    const midRowX = [140, 260, 500, 620];
    midRowX.forEach(function (x, index) {
      const id = nextTargetId;
      nextTargetId += 1;
      targets.push({
        id: id,
        type: "ordinary",
        label: "Ordinary",
        x: x,
        baseY: 165,
        y: 165,
        halfW: 20,
        halfH: 16,
        phase: 1.5 + index * 0.9,
        alive: true,
      });
    });

    const ufoId = nextTargetId;
    nextTargetId += 1;
    targets.push({
      id: ufoId,
      type: "ufo",
      label: "UFO",
      x: CENTER_X,
      baseY: 82,
      y: 82,
      halfW: 34,
      halfH: 15,
      phase: 0.4,
      alive: true,
    });

    return targets;
  }

  function countRemaining() {
    let count = 0;
    for (let i = 0; i < state.targets.length; i += 1) {
      if (state.targets[i].alive) {
        count += 1;
      }
    }
    return count;
  }

  function syncHud() {
    scoreEl.textContent = String(state.score);
    lastTargetEl.textContent = state.lastTarget;
    remainingEl.textContent = String(countRemaining());
    statusEl.textContent = state.won ? "Victory" : "Active";
  }

  function resetGame() {
    state.score = 0;
    state.lastTarget = "None";
    state.won = false;
    state.player.x = CENTER_X;
    state.player.y = 410;
    state.targets = createTargets();
    state.projectiles = [];
    state.particles = [];
    state.rings = [];
    state.pendingEffects = [];
    syncHud();
  }

  function fireProjectile() {
    if (state.won) {
      return;
    }
    state.projectiles.push({
      x: state.player.x,
      y: state.player.y - 22,
    });
  }

  function spawnBurst(target) {
    const effectId = nextEffectId;
    nextEffectId += 1;

    const palette =
      target.type === "ufo"
        ? ["#f472b6", "#fbbf24", "#fde68a"]
        : ["#2dd4bf", "#5eead4", "#a7f3d0"];

    state.rings.push({
      effectId: effectId,
      x: target.x,
      y: target.y,
      radius: target.type === "ufo" ? 18 : 12,
      maxRadius: target.type === "ufo" ? 56 : 38,
      life: 0.34,
      maxLife: 0.34,
      color: palette[0],
    });

    const count = target.type === "ufo" ? 18 : 12;
    for (let i = 0; i < count; i += 1) {
      const angle = (Math.PI * 2 * i) / count + (i % 2) * 0.14;
      const speed = 75 + (i % 4) * 38;
      state.particles.push({
        effectId: effectId,
        x: target.x,
        y: target.y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        size: target.type === "ufo" ? 4.5 : 3.5,
        life: 0.45,
        maxLife: 0.45,
        color: palette[i % palette.length],
      });
    }

    state.pendingEffects.push({
      id: effectId,
      targetId: target.id,
    });
  }

  function overlaps(projectile, target) {
    return (
      Math.abs(projectile.x - target.x) <= PROJECTILE_HALF_W + target.halfW &&
      Math.abs(projectile.y - target.y) <= PROJECTILE_HALF_H + target.halfH
    );
  }

  function findTargetById(targetId) {
    for (let i = 0; i < state.targets.length; i += 1) {
      if (state.targets[i].id === targetId) {
        return state.targets[i];
      }
    }
    return null;
  }

  function removeTargetById(targetId) {
    for (let i = 0; i < state.targets.length; i += 1) {
      if (state.targets[i].id === targetId) {
        state.targets.splice(i, 1);
        return;
      }
    }
  }

  function getTargetPoints(target) {
    if (target && target.type === "ufo") {
      return UFO_POINTS;
    }
    return ORDINARY_POINTS;
  }

  function hasActiveEffectVisuals(effectId) {
    for (let i = 0; i < state.rings.length; i += 1) {
      if (state.rings[i].effectId === effectId) {
        return true;
      }
    }
    for (let i = 0; i < state.particles.length; i += 1) {
      if (state.particles[i].effectId === effectId) {
        return true;
      }
    }
    return false;
  }

  function processCompletedEffects() {
    let scored = false;
    for (let i = state.pendingEffects.length - 1; i >= 0; i -= 1) {
      const effect = state.pendingEffects[i];
      if (!hasActiveEffectVisuals(effect.id)) {
        state.pendingEffects.splice(i, 1);
        const target = findTargetById(effect.targetId);
        state.score += getTargetPoints(target);
        scored = true;
      }
    }
    if (scored) {
      syncHud();
    }
  }

  function handleTargetHit(target) {
    removeTargetById(target.id);
    state.lastTarget = target.label;
    spawnBurst(target);

    if (countRemaining() === 0) {
      state.won = true;
    }
    syncHud();
  }

  function update(dt) {
    state.elapsed += dt;

    for (let i = 0; i < stars.length; i += 1) {
      const star = stars[i];
      star.y += star.speed * dt;
      if (star.y > HEIGHT) {
        star.y = -2;
      }
    }

    if (!state.won) {
      const dx = (keys.ArrowRight ? 1 : 0) - (keys.ArrowLeft ? 1 : 0);
      const dy = (keys.ArrowDown ? 1 : 0) - (keys.ArrowUp ? 1 : 0);

      state.player.x = Math.max(
        PLAYER_MIN_X,
        Math.min(PLAYER_MAX_X, state.player.x + dx * PLAYER_SPEED * dt)
      );
      state.player.y = Math.max(
        PLAYER_MIN_Y,
        Math.min(PLAYER_MAX_Y, state.player.y + dy * PLAYER_SPEED * 0.7 * dt)
      );
    }

    for (let i = 0; i < state.targets.length; i += 1) {
      const target = state.targets[i];
      if (!target.alive) {
        continue;
      }
      target.y = target.baseY + Math.sin(state.elapsed * 2.4 + target.phase) * 3.5;
    }

    for (let i = state.projectiles.length - 1; i >= 0; i -= 1) {
      const projectile = state.projectiles[i];
      projectile.y -= PROJECTILE_SPEED * dt;

      if (projectile.y < -PROJECTILE_HALF_H) {
        state.projectiles.splice(i, 1);
        continue;
      }

      for (let j = 0; j < state.targets.length; j += 1) {
        const target = state.targets[j];
        if (target.alive && overlaps(projectile, target)) {
          state.projectiles.splice(i, 1);
          handleTargetHit(target);
          break;
        }
      }
    }

    for (let i = state.particles.length - 1; i >= 0; i -= 1) {
      const p = state.particles[i];
      p.life -= dt;
      if (p.life <= 0) {
        state.particles.splice(i, 1);
        continue;
      }
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.vx *= 0.96;
      p.vy *= 0.96;
    }

    for (let i = state.rings.length - 1; i >= 0; i -= 1) {
      const ring = state.rings[i];
      ring.life -= dt;
      if (ring.life <= 0) {
        state.rings.splice(i, 1);
        continue;
      }
      const progress = 1 - ring.life / ring.maxLife;
      ring.radius = 12 + (ring.maxRadius - 12) * progress;
    }

    processCompletedEffects();
  }

  function drawBackground() {
    const bg = ctx.createLinearGradient(0, 0, 0, HEIGHT);
    bg.addColorStop(0, "#050914");
    bg.addColorStop(0.65, "#0b1428");
    bg.addColorStop(1, "#0f1c36");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    ctx.strokeStyle = "rgba(56, 189, 248, 0.06)";
    ctx.lineWidth = 1;
    for (let x = 38; x < WIDTH; x += 76) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, HEIGHT);
      ctx.stroke();
    }
    for (let y = 40; y < HEIGHT; y += 64) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(WIDTH, y);
      ctx.stroke();
    }

    for (let i = 0; i < stars.length; i += 1) {
      const star = stars[i];
      const alpha = 0.35 + 0.45 * (0.5 + 0.5 * Math.sin(state.elapsed * 2 + star.phase));
      ctx.fillStyle = "rgba(226, 232, 240, " + alpha.toFixed(2) + ")";
      ctx.fillRect(star.x, star.y, star.size, star.size);
    }

    ctx.strokeStyle = "rgba(56, 189, 248, 0.14)";
    ctx.setLineDash([5, 7]);
    ctx.beginPath();
    ctx.moveTo(0, PLAYER_MIN_Y - 22);
    ctx.lineTo(WIDTH, PLAYER_MIN_Y - 22);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawOrdinaryTarget(target) {
    const x = target.x;
    const y = target.y;

    ctx.save();
    ctx.translate(x, y);

    ctx.fillStyle = "#0f766e";
    ctx.strokeStyle = "#5eead4";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, -16);
    ctx.lineTo(20, -4);
    ctx.lineTo(14, 15);
    ctx.lineTo(-14, 15);
    ctx.lineTo(-20, -4);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#2dd4bf";
    ctx.beginPath();
    ctx.moveTo(0, -8);
    ctx.lineTo(9, 1);
    ctx.lineTo(0, 9);
    ctx.lineTo(-9, 1);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#ecfeff";
    ctx.fillRect(-2.5, -2.5, 5, 5);

    ctx.restore();
  }

  function drawUfoTarget(target) {
    const x = target.x;
    const y = target.y;
    const pulse = 0.5 + 0.5 * Math.sin(state.elapsed * 6);

    ctx.save();
    ctx.translate(x, y);

    ctx.fillStyle = "rgba(244, 114, 182, 0.18)";
    ctx.beginPath();
    ctx.ellipse(0, 2, 42, 18, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "rgba(224, 242, 254, 0.85)";
    ctx.strokeStyle = "#f9a8d4";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(0, -4, 14, Math.PI, 0);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    const hullGrad = ctx.createLinearGradient(-34, 0, 34, 0);
    hullGrad.addColorStop(0, "#be185d");
    hullGrad.addColorStop(0.5, "#f472b6");
    hullGrad.addColorStop(1, "#be185d");

    ctx.fillStyle = hullGrad;
    ctx.strokeStyle = "#fde68a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.ellipse(0, 3, 34, 11, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    const lights = [-18, 0, 18];
    for (let i = 0; i < lights.length; i += 1) {
      const lit = (i % 2 === 0 ? pulse : 1 - pulse) > 0.45;
      ctx.fillStyle = lit ? "#fef08a" : "#fb7185";
      ctx.beginPath();
      ctx.arc(lights[i], 3, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  function drawPlayer() {
    const x = state.player.x;
    const y = state.player.y;
    const flame = 9 + Math.sin(state.elapsed * 26) * 3;

    ctx.save();
    ctx.translate(x, y);

    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.moveTo(-6, 13);
    ctx.lineTo(0, 13 + flame);
    ctx.lineTo(6, 13);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#0284c7";
    ctx.strokeStyle = "#7dd3fc";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, -20);
    ctx.lineTo(22, 13);
    ctx.lineTo(8, 9);
    ctx.lineTo(0, 15);
    ctx.lineTo(-8, 9);
    ctx.lineTo(-22, 13);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#e0f2fe";
    ctx.beginPath();
    ctx.moveTo(0, -10);
    ctx.lineTo(5, 2);
    ctx.lineTo(0, 6);
    ctx.lineTo(-5, 2);
    ctx.closePath();
    ctx.fill();

    ctx.restore();
  }

  function drawProjectiles() {
    for (let i = 0; i < state.projectiles.length; i += 1) {
      const p = state.projectiles[i];
      ctx.fillStyle = "rgba(250, 204, 21, 0.35)";
      ctx.fillRect(p.x - 5, p.y - 12, 10, 24);
      ctx.fillStyle = "#fef08a";
      ctx.fillRect(p.x - 2.5, p.y - 10, 5, 20);
    }
  }

  function drawEffects() {
    for (let i = 0; i < state.rings.length; i += 1) {
      const ring = state.rings[i];
      const alpha = Math.max(0, ring.life / ring.maxLife);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = ring.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ring.x, ring.y, ring.radius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    for (let i = 0; i < state.particles.length; i += 1) {
      const p = state.particles[i];
      const alpha = Math.max(0, p.life / p.maxLife);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.translate(p.x, p.y);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = p.color;
      ctx.fillRect(-p.size / 2, -p.size / 2, p.size, p.size);
      ctx.restore();
    }
  }

  function drawVictoryOverlay() {
    if (!state.won) {
      return;
    }

    ctx.save();
    ctx.fillStyle = "rgba(5, 9, 20, 0.72)";
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    const cardW = 360;
    const cardH = 148;
    const cardX = (WIDTH - cardW) / 2;
    const cardY = (HEIGHT - cardH) / 2;

    ctx.fillStyle = "rgba(15, 23, 42, 0.94)";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.fillRect(cardX, cardY, cardW, cardH);
    ctx.strokeRect(cardX, cardY, cardW, cardH);

    ctx.textAlign = "center";
    ctx.fillStyle = "#7dd3fc";
    ctx.font = "700 26px system-ui, -apple-system, sans-serif";
    ctx.fillText("SECTOR CLEARED", WIDTH / 2, cardY + 50);

    ctx.fillStyle = "#f8fafc";
    ctx.font = "600 18px system-ui, -apple-system, sans-serif";
    ctx.fillText("Final Score: " + state.score, WIDTH / 2, cardY + 86);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "500 14px system-ui, -apple-system, sans-serif";
    ctx.fillText("Press R to Play Again", WIDTH / 2, cardY + 120);
    ctx.restore();
  }

  function render() {
    drawBackground();

    for (let i = 0; i < state.targets.length; i += 1) {
      const target = state.targets[i];
      if (!target.alive) {
        continue;
      }
      if (target.type === "ufo") {
        drawUfoTarget(target);
      } else {
        drawOrdinaryTarget(target);
      }
    }

    drawProjectiles();
    drawPlayer();
    drawEffects();
    drawVictoryOverlay();
  }

  function frame(now) {
    if (lastTimestamp === 0) {
      lastTimestamp = now;
    }
    const dt = Math.min((now - lastTimestamp) / 1000, 0.05);
    lastTimestamp = now;

    update(dt);
    render();
    window.requestAnimationFrame(frame);
  }

  window.addEventListener("keydown", function (event) {
    if (event.key in keys) {
      event.preventDefault();
      keys[event.key] = true;
      return;
    }

    if (event.code === "Space" || event.key === " ") {
      event.preventDefault();
      if (event.repeat || spaceHeld) {
        return;
      }
      spaceHeld = true;
      fireProjectile();
      return;
    }

    if (event.code === "KeyR" || event.key === "r" || event.key === "R") {
      if (!event.repeat) {
        resetGame();
      }
    }
  });

  window.addEventListener("keyup", function (event) {
    if (event.key in keys) {
      keys[event.key] = false;
      return;
    }

    if (event.code === "Space" || event.key === " ") {
      spaceHeld = false;
    }
  });

  window.addEventListener("blur", function () {
    keys.ArrowLeft = false;
    keys.ArrowRight = false;
    keys.ArrowUp = false;
    keys.ArrowDown = false;
    spaceHeld = false;
  });

  resetGame();
  window.requestAnimationFrame(frame);
})();
