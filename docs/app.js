"use strict";
const $ = (selector) => document.querySelector(selector);
const all = (selector) => [...document.querySelectorAll(selector)];
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const local = location.hostname === "127.0.0.1" && location.pathname.startsWith("/H2E/");
if (local) {
  all("[data-repo]").forEach((a) => (a.href = "/repository/"));
  all("[data-model]").forEach((a) => (a.href = "/release/H2E-NavGPT3-8B.zip"));
}
function select(buttons, target) {
  buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === target)));
}
// Keep the moving light on the floor, occluded by the student's chassis.
const path = $("#route"),
  light = $("#bluepath"),
  spark = $("#spark");
light.setAttribute("d", path.getAttribute("d"));
const distance = path.getTotalLength();
let heroFrame = 0;
function trace(time) {
  const f = Math.min((time % 4600) / 3690, 1);
  const p = path.getPointAtLength(f * distance);
  spark.setAttribute("cx", p.x);
  spark.setAttribute("cy", p.y);
  light.style.strokeDashoffset = 0.12 - f;
  heroFrame = requestAnimationFrame(trace);
}
const heroMotion = matchMedia("(prefers-reduced-motion: reduce)");
let inView = false;
function updateHero() {
  cancelAnimationFrame(heroFrame);
  if (inView && !heroMotion.matches) heroFrame = requestAnimationFrame(trace);
}
new IntersectionObserver(([entry]) => {
  inView = entry.isIntersecting;
  updateHero();
}).observe($(".room"));
heroMotion.addEventListener("change", updateHero);
const prompts = {
  reach: [
    "Straighten the picture on the wall by the patio door in the mudroom",
    "picture on the wall by the patio door",
  ],
  stop: [
    "Go to the hallway with a cabinet of dolls and bring me the large center picture hanging on the left wall",
    "large center picture hanging on the left wall",
  ],
  recover: [
    "Go to the hallway on level 2 between the kitchen and the office with the refrigerators and bring me the flowerpot",
    "flowerpot",
  ],
};
const details = {
  reach: [
    "The picture by the mudroom patio door",
    "H2E stops facing the picture. The base VLA never reaches the goal region.",
    15.5526,
    2.428,
  ],
  stop: [
    "The large center picture on the left wall",
    "Both enter the goal region. The base VLA walks past it.",
    10.986,
    0.7208,
  ],
  recover: [
    "The flowerpot in the second-floor hallway",
    "Both go off course. H2E turns back and stops facing the flowers.",
    6.5519,
    0.8739,
  ],
};
const player = $("#player"),
  mesh = $("#mesh"),
  chart = $("#chart"),
  model = $("#maquette");
const play = $("#play"),
  seek = $("#seek"),
  cams = all(".eye video"),
  choices = all("#choices button");
let scene = "reach",
  angle = 6,
  view,
  step = 0,
  finalStep,
  last = [0, 0],
  moving = false,
  pace = 1;
let tick = 0,
  loadNumber = 0,
  manual = false,
  enabled = false,
  visible = false;
const cache = new Map();
const source = (s, i) => "assets/views/" + s + "-" + i + ".webp";
function preload(s, i) {
  const key = source(s, i);
  if (!cache.has(key)) {
    const img = new Image();
    img.src = key;
    cache.set(key, img);
  }
  return cache.get(key);
}
function resizeRoom() {
  const w = model.parentElement.clientWidth,
    h = model.parentElement.clientHeight;
  const ratio = view.w / view.h;
  const width = Math.min(w * 0.97, (h - (w < 500 ? 64 : 76)) * ratio);
  model.style.width = width + "px";
  model.style.height = width / ratio + "px";
  model.style.marginTop = w < 500 ? "0px" : "-3px";
  draw();
}
function showAngle(n) {
  angle = n;
  const s = scene;
  const apply = () => {
    if (n !== angle || scene !== s) return;
    view = scenes[s][n];
    mesh.src = source(s, n);
    chart.setAttribute("viewBox", "0 0 " + view.w + " " + view.h);
    $("#overhead span").textContent = n === 13 ? "3D view" : "Top view";
    resizeRoom();
  };
  const im = preload(s, n);
  if (im.complete && im.naturalWidth) apply();
  else im.onload = apply;
}
function orbit(dir) {
  showAngle(Math.max(0, Math.min(12, (angle === 13 ? 6 : angle) + dir)));
}
$("#prev").onclick = () => orbit(-2);
$("#next").onclick = () => orbit(2);
$("#overhead").onclick = () => showAngle(angle === 13 ? 6 : 13);
all(".solo").forEach(
  (b) =>
    (b.onclick = () => {
      const current = b.parentElement.dataset.arm;
      if (player.dataset.focus === current) delete player.dataset.focus;
      else player.dataset.focus = current;
      for (const other of all(".solo")) {
        const active = other.parentElement.dataset.arm === player.dataset.focus;
        other.setAttribute("aria-pressed", String(active));
        other.title = active ? "Restore both views" : "Enlarge camera";
      }
    }),
);
let drag = null;
model.onpointerdown = (e) => {
  drag = [e.clientX, angle === 13 ? 6 : angle];
  model.setPointerCapture(e.pointerId);
  for (let i = 0; i < 13; i++) preload(scene, i);
};
model.onpointermove = (e) => {
  if (!drag) return;
  const next = Math.max(0, Math.min(12, drag[1] + Math.round((e.clientX - drag[0]) / 16)));
  if (next !== angle) showAngle(next);
};
model.onlostpointercapture = () => (drag = null);
function draw() {
  if (!view) return;
  const k = view.w / Math.max(260, model.clientWidth);
  const dot = (p, r, fill, stroke = "white", w = 2) =>
    '<circle cx="' +
    p[0] +
    '" cy="' +
    p[1] +
    '" r="' +
    r * k +
    '" fill="' +
    fill +
    '" stroke="' +
    stroke +
    '" stroke-width="' +
    w * k +
    '"/>';
  const line = (points, w, c, dash = "") =>
    '<polyline points="' +
    points.join(" ") +
    '" stroke-width="' +
    w * k +
    '" fill="none" stroke="' +
    c +
    '" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="' +
    dash +
    '"/>';
  let drawing = dot(view.goal, 16, "#00cb9840", "#00cb98", 1.4) + dot(view.goal, 7, "#08ab83");
  const tracks = [view.base, view.model],
    colors = ["#ff682c", "#1555ff"];
  let end = "";
  tracks.forEach((track, i) => {
    const t = Math.min(step, track.length - 1),
      n = Math.floor(t);
    const a = track[n],
      b = track[Math.min(n + 1, track.length - 1)];
    const head = [a[0] + (b[0] - a[0]) * (t - n), a[1] + (b[1] - a[1]) * (t - n)];
    const on = track.slice(0, n + 1).concat([head]);
    const off = [head].concat(track.slice(n + 1));
    drawing += line(off, 2.4, "#ffffffae", 4 * k + " " + 5 * k);
    drawing += line(on, 7, "#ffffffea") + line(on, 4.1, colors[i]);
    end += dot(head, 8.2, colors[i], "white", 2.6);
  });
  chart.innerHTML = drawing + dot(view.base[0], 5.8, "#17223a") + end;
}
new ResizeObserver(() => {
  if (view) resizeRoom();
}).observe($(".world"));
function render(t) {
  step = Math.min(finalStep, Math.max(0, t));
  seek.value = step;
  seek.style.setProperty("--pos", (100 * step) / finalStep + "%");
  $("#counter").textContent = "Step " + (Math.floor(step + 0.0001) + 1) + " / " + (finalStep + 1);
  all(".eye output").forEach((el, i) => {
    el.textContent =
      step >= last[i] - 0.03 ? "Stop · " + details[scene][i + 2].toFixed(2) + " m" : "";
  });
  player.classList.toggle("arrived", step >= last[1] - 0.02);
  draw();
}
function setIcon() {
  const finished = step >= finalStep;
  $("#stops").textContent = finished ? "Replay" : "Final views";
  $("#stops").setAttribute(
    "aria-label",
    finished ? "Replay both paths" : "Show final camera views",
  );
  play.setAttribute(
    "aria-label",
    moving ? "Pause episode" : finished ? "Replay episode" : "Play episode",
  );
  play
    .querySelector("use")
    .setAttribute("href", moving ? "#i-pause" : finished ? "#i-reset" : "#i-play");
}
function pause() {
  loadNumber++;
  cancelAnimationFrame(tick);
  moving = false;
  cams.forEach((v) => v.pause());
  setIcon();
}
function scrub(t) {
  render(t);
  cams.forEach((v, i) => {
    if (v.readyState >= 1) v.currentTime = Math.min(step, last[i]) / 6;
  });
  setIcon();
}
function loadClips() {
  if (enabled) return;
  enabled = true;
  cams.forEach((v, i) => {
    v.src = "assets/" + scene + (i ? "-ours.mp4" : "-base.mp4");
    v.onloadedmetadata = () => {
      v.currentTime = Math.min(step, last[i]) / 6;
    };
    v.load();
  });
}
function frame() {
  if (!moving) return;
  const active = cams.filter((v, i) => step < last[i] && !v.ended);
  if (!active.length) {
    pause();
    scrub(finalStep);
    return;
  }
  const current = Math.min(...active.map((v) => v.currentTime));
  cams.forEach((v, i) => {
    if (v.currentTime > current + 0.095 && !v.seeking && step < last[i]) v.currentTime = current;
  });
  render(current * 6);
  if (step >= finalStep - 0.04) {
    pause();
    scrub(finalStep);
    return;
  }
  tick = requestAnimationFrame(frame);
}
async function start() {
  if (moving) return;
  loadClips();
  if (step >= finalStep - 0.05) scrub(0);
  moving = true;
  setIcon();
  const token = ++loadNumber;
  try {
    await Promise.all(
      cams.map((v, i) => {
        v.muted = true;
        v.playbackRate = pace;
        if (step < last[i]) return v.play();
      }),
    );
    if (token === loadNumber) frame();
  } catch (e) {
    if (token === loadNumber) {
      pause();
      if (e.name === "NotSupportedError")
        $("#remark").textContent =
          "Your browser could not play these H.264 videos. Drag the timeline to compare the routes.";
    }
  }
}
function choose(s, run = false) {
  pause();
  enabled = false;
  scene = s;
  view = scenes[s][6];
  last = [view.base.length - 1, view.model.length - 1];
  finalStep = Math.max(...last);
  seek.max = finalStep;
  select(
    choices,
    choices.find((b) => b.dataset.case === s),
  );
  player.dataset.episode = s;
  $("#sceneID").textContent = "REVERIE-CE  /  " + view.number;
  const [promptText, object] = prompts[s];
  const [before, after] = promptText.split(object);
  const emphasis = document.createElement("strong");
  emphasis.textContent = object;
  $("#instruction").replaceChildren(before, emphasis, after);
  $("#task").textContent = details[s][0];
  $("#remark").textContent = details[s][1];
  cams.forEach((v) => {
    v.removeAttribute("src");
    v.poster = "assets/" + s + ".jpg";
    v.load();
  });
  showAngle(6);
  scrub(0);
  if (visible || run) loadClips();
  if (run) start();
}
choices.forEach(
  (b) =>
    (b.onclick = () => {
      manual = true;
      choose(b.dataset.case, true);
    }),
);
$("#stops").onclick = () => {
  manual = true;
  if (step >= finalStep) {
    scrub(0);
    start();
    return;
  }
  pause();
  loadClips();
  scrub(finalStep);
};
play.onclick = () => {
  manual = true;
  moving ? pause() : start();
};
$("#reset").onclick = () => {
  manual = true;
  pause();
  scrub(0);
  start();
};
seek.oninput = () => {
  manual = true;
  pause();
  loadClips();
  scrub(+seek.value);
};
$("#pace").onclick = (e) => {
  pace = pace === 1 ? 1.5 : pace === 1.5 ? 0.5 : 1;
  cams.forEach((v) => (v.playbackRate = pace));
  e.currentTarget.textContent = pace + "×";
};
$("#expand").onclick = async () => {
  if (document.fullscreenElement) {
    await document.exitFullscreen();
    return;
  }
  if (player.classList.contains("big")) {
    player.classList.remove("big");
    document.body.style.overflow = "";
    return;
  }
  try {
    await player.requestFullscreen();
  } catch {
    player.classList.add("big");
    document.body.style.overflow = "hidden";
  }
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && player.classList.contains("big")) $("#expand").click();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
choose(scene);
new IntersectionObserver(
  (e) => {
    visible = e[0].isIntersecting;
    if (visible) {
      loadClips();
      if (!manual && !reduced && step < finalStep) start();
    } else if (moving) pause();
  },
  { threshold: 0.32 },
).observe(player);
$(".watch").addEventListener("click", () => {
  manual = true;
  if (!moving) {
    scrub(0);
    start();
  }
});
const experiments = [
  [
    "3,189 val-unseen episodes",
    [
      [35, 52, 26.5, 8.53],
      [34.9, 38.5, 33.2, 8.93],
      [44.9, 50.1, 38.4, 6.9],
      [50.6, 56.3, 40.8, 6.26],
    ],
  ],
  [
    "6,932 val-unseen episodes · H2E improves on the base VLA in all 11 scenes after two rounds.",
    [
      [21.3, 60.8, 14.1, 9.41],
      [21.4, 53.8, 17.5, 8.84],
      [31.8, 59.4, 23.8, 7.94],
      [32.4, 62.6, 20.6, 7.8],
    ],
  ],
  [
    "Uni-NaVid · REVERIE-CE · 3,189 val-unseen episodes",
    [
      [21.6, 48.7, 9.3, 10.18],
      [30.9, 51.5, 18.9, 9.02],
    ],
  ],
];
const sets = all("#bench button");
function result(n) {
  select(sets, sets[n]);
  const [scope, rows] = experiments[n];
  $("#scope").textContent = scope;
  const gain = document.createElement("strong");
  const srGain = (rows[rows.length - 1][0] - rows[0][0]).toFixed(1);
  gain.textContent = "SR +" + srGain + " pp vs " + (n === 2 ? "base Uni-NaVid" : "Base VLA");
  $("#scope").append(gain);
  const labels =
    rows.length === 2
      ? ["Uni-NaVid", "+ H2E"]
      : ["Base VLA", "Geodesic adaptation", "H2E · Round 1", "H2E · Round 2"];
  $("#scores").innerHTML = rows
    .map(
      (row, i) =>
        "<tr><td>" +
        labels[i] +
        '</td><td aria-hidden="true"><b style="width:' +
        row[0] +
        '%"></b></td>' +
        row.map((v, j) => "<td>" + v.toFixed(j === 3 ? 2 : 1) + "</td>").join("") +
        "</tr>",
    )
    .join("");
}
sets.forEach((b, i) => (b.onclick = () => result(i)));
result(0);
$("#copy").onclick = async () => {
  const text = $("#bib").textContent;
  try {
    await navigator.clipboard.writeText(text);
    $("#copy span").textContent = "Copied";
  } catch {
    window.getSelection().selectAllChildren($("#bib"));
    $("#copy span").textContent = "Text selected";
  }
  setTimeout(() => ($("#copy span").textContent = "Copy BibTeX"), 1800);
};
const ranks = new IntersectionObserver((list) => {
  if (list[0].isIntersecting) {
    $(".duo").classList.add("seen");
    ranks.disconnect();
  }
});
ranks.observe($(".duo"));
const navLinks = all("nav a");
addEventListener(
  "scroll",
  () => {
    let current = navLinks
      .filter((a) => $(a.hash).getBoundingClientRect().top < innerHeight * 0.4)
      .at(-1);
    if (scrollY + innerHeight >= document.documentElement.scrollHeight - 5)
      current = navLinks.at(-1);
    navLinks.forEach((a) => a.classList.toggle("active", a === current));
  },
  { passive: true },
);
