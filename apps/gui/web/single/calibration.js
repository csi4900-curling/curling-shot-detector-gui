// Rink-template alignment for the calibration page of a static camera video (calibrate.html).
//
// Adapted from the workbench's calibration editor (services/gamestate/prototype/calibration_ui.js),
// template mode only: the broadcast shows two cameras side by side, and the operator drags a
// regulation rink template (window.CalibrationTemplate, served by the service) onto each half.
// Handles: yellow centre = move, white = resize, pink diamonds = perspective, round = rotate,
// far diamond = hog line (fitted by the service, which keeps the house in place).
// Coordinates are the workbench's: 1920×1080 "native" pixels of the whole frame; each camera is
// one 960×1080 half, drawn on a 960×1080 canvas.
"use strict";

const CalibrationEditor = (() => {
  const W = 960, H = 1080, PANELS = ["left", "right"];

  // opts: {canvas, hogEdit(body) -> Promise<{parameters, target_reached}>, onChange(), onMessage(text)}
  function create(opts) {
    const canvas = opts.canvas, ctx = canvas.getContext("2d");
    const T = () => window.CalibrationTemplate;
    const s = {
      active: "left", frames: {}, params: {}, undo: { left: [], right: [] }, selected: "move",
      drag: null, opacity: 0.85, hogTarget: {}, hogReference: {}, busy: false,
    };
    canvas.width = W; canvas.height = H;

    const offset = () => (s.active === "right" ? W : 0);
    const nativePerCss = () => { const r = canvas.getBoundingClientRect(); return r.width ? W / r.width : 1; };
    const params = (name = s.active) => s.params[name] || (s.params[name] = T().defaults(name));
    const say = (t) => opts.onMessage && opts.onMessage(t);
    const changed = () => opts.onChange && opts.onChange();

    function pointer(e) {
      const r = canvas.getBoundingClientRect();
      return [(e.clientX - r.left) * W / r.width + offset(), (e.clientY - r.top) * H / r.height];
    }
    function handles() { return T().visibleHandles(params(), s.active, s.hogTarget[s.active] || null); }
    function remember() {
      const u = s.undo[s.active]; u.push({ ...params() }); if (u.length > 30) u.shift();
    }

    function drawHalf(c, frameImage, panel) {
      const g = c.getContext("2d");
      g.fillStyle = "#20262b"; g.fillRect(0, 0, c.width, c.height);
      if (!frameImage) return g;
      const iw = frameImage.naturalWidth / 2, ih = frameImage.naturalHeight;
      g.drawImage(frameImage, panel === "right" ? iw : 0, 0, iw, ih, 0, 0, c.width, c.height);
      return g;
    }

    function draw() {
      const f = s.frames[s.active];
      drawHalf(canvas, f && f.image, s.active);
      if (!f) {
        ctx.fillStyle = "#c9d3d8"; ctx.font = "28px system-ui";
        ctx.fillText(`Load a frame for the ${s.active} camera`, 40, 90);
        return;
      }
      if (!T()) return;
      T().draw(ctx, params(), s.active, s.opacity, nativePerCss(), s.selected, s.hogTarget[s.active] || null,
        !!(s.drag && s.drag.id === "far") || s.busy);
    }

    function applyEdit(original, id, target) {
      delete s.hogReference[s.active]; delete s.hogTarget[s.active];
      const edit = T().edit(original, s.active, id, target);
      s.params[s.active] = edit.parameters;
      if (edit.pointer_error_px > 5 && id !== "rotate") say("The camera model cannot go further in this direction; try a smaller change.");
    }

    async function fitHog(original, target) {
      const r = canvas.getBoundingClientRect(), panel = s.active;
      s.hogReference[panel] = s.hogReference[panel] || { ...original };
      s.busy = true; draw();
      try {
        const edit = await opts.hogEdit({ parameters: original, house_parameters: s.hogReference[panel], panel,
          target_native_px: target, maximum_house_drift_px: Math.min(12, 2 * W / (r.width || W)) });
        s.params[panel] = edit.parameters;
        if (edit.target_reached) { delete s.hogTarget[panel]; say("Hog line adjusted; the house was kept in place."); }
        else say("The hog line could not reach that spot without moving the house (orange: where you put it). Adjust it, or Undo.");
      } catch (e) {
        s.params[panel] = original; delete s.hogTarget[panel];
        say("Moving the hog line failed: " + e.message);
      } finally { s.busy = false; draw(); changed(); }
    }

    canvas.addEventListener("pointerdown", (e) => {
      if (!s.frames[s.active] || s.busy || !T()) return;
      e.preventDefault();
      const start = pointer(e), reach = 18 * nativePerCss();
      const near = handles().map(h => ({ ...h, d: Math.hypot(h.pixel[0] - start[0], h.pixel[1] - start[1]) }))
        .filter(h => h.d <= reach).sort((a, b) => a.d - b.d)[0];
      s.selected = near ? near.id : "move";
      const origin = handles().find(h => h.id === s.selected);
      if (!origin) return;
      remember();
      s.drag = { start, origin: origin.pixel.slice(), parameters: { ...params() }, id: s.selected };
      canvas.setPointerCapture(e.pointerId); canvas.focus({ preventScroll: true });
      canvas.style.cursor = "grabbing";
    });
    canvas.addEventListener("pointermove", (e) => {
      const d = s.drag;
      if (d) {
        const now = pointer(e), k = e.shiftKey ? 0.2 : 1;
        const target = d.origin.map((v, i) => v + (now[i] - d.start[i]) * k);
        if (d.id === "far") { d.target = target; s.hogTarget[s.active] = target; }
        else applyEdit(d.parameters, d.id, target);
        draw(); return;
      }
      if (!s.frames[s.active] || !T()) return;
      const p = pointer(e), reach = 18 * nativePerCss();
      canvas.style.cursor = handles().some(h => Math.hypot(h.pixel[0] - p[0], h.pixel[1] - p[1]) < reach) ? "pointer" : "grab";
    });
    const end = async () => {
      const d = s.drag; if (!d) return;
      s.drag = null; canvas.style.cursor = "grab";
      if (d.id === "far" && d.target) await fitHog(d.parameters, d.target);
      else { draw(); changed(); }
    };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", () => {
      if (!s.drag) return;
      s.params[s.active] = s.drag.parameters; delete s.hogTarget[s.active]; s.undo[s.active].pop();
      s.drag = null; draw();
    });
    canvas.addEventListener("keydown", (e) => {
      const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!delta || !s.frames[s.active] || s.busy || !T()) return;
      e.preventDefault(); e.stopPropagation();
      if (s.selected === "far") { say("Drag the hog-line handle with the mouse; the arrow keys move the other handles."); return; }
      const h = handles().find(x => x.id === s.selected); if (!h) return;
      remember();
      applyEdit({ ...params() }, s.selected, h.pixel.map((v, i) => v + delta[i] * (e.shiftKey ? 0.2 : 2)));
      draw(); changed();
    });

    return {
      PANELS,
      get active() { return s.active; },
      setActive(name) { s.active = name; s.selected = "move"; draw(); },
      setOpacity(x) { s.opacity = x; draw(); },
      // frame: {id, time_s, image_url, ...}; image: a loaded HTMLImageElement. onlyActive: false also
      // gives it to a camera that has no frame yet (both cameras are halves of the same picture).
      setFrame(frame, image, onlyActive) {
        s.frames[s.active] = { frame, image };
        if (!onlyActive) for (const p of PANELS) if (!s.frames[p]) s.frames[p] = { frame, image };
        draw(); changed();
      },
      frame: (name) => s.frames[name] || null,
      hasFrames: () => PANELS.every(p => s.frames[p]),
      parameters: (name) => ({ ...params(name) }),
      setParameters(name, p) { s.params[name] = { ...p }; delete s.hogTarget[name]; delete s.hogReference[name]; draw(); },
      unresolvedHog: () => PANELS.find(p => s.hogTarget[p]) || null,
      busy: () => s.busy || !!s.drag,
      canUndo: () => s.undo[s.active].length > 0,
      undo() {
        const prev = s.undo[s.active].pop(); if (!prev) return;
        s.params[s.active] = prev; delete s.hogTarget[s.active]; delete s.hogReference[s.active]; draw(); changed();
      },
      reset() {
        remember(); s.params[s.active] = T().defaults(s.active);
        delete s.hogTarget[s.active]; delete s.hogReference[s.active]; draw(); changed();
      },
      clear() {
        s.frames = {}; s.params = {}; s.undo = { left: [], right: [] }; s.hogTarget = {}; s.hogReference = {};
        s.active = "left"; s.selected = "move"; draw();
      },
      draw,
      // one camera's half with cyan projected markings: lines normalized to the whole frame
      // (the service's overlay_lines_normalized, else the template's own lines)
      drawReview(c, name, lines) {
        const f = s.frames[name];
        const g = drawHalf(c, f && f.image, name);
        const sx = c.width / W, sy = c.height / H;
        g.strokeStyle = "#00ffff"; g.lineWidth = 3;
        for (const line of lines || T().lines(params(name), name)) {
          g.beginPath(); let on = false;
          for (const p of line) {
            if (!p) { on = false; continue; }
            const x = ((p[0] - (name === "right" ? 0.5 : 0)) * 1920) * sx, y = p[1] * 1080 * sy;
            if (Math.abs(x) > 1e5 || Math.abs(y) > 1e5) { on = false; continue; }
            g[on ? "lineTo" : "moveTo"](x, y); on = true;
          }
          g.stroke();
        }
      },
    };
  }

  return { create };
})();
