"use strict";
// Each panel illustrates a different training operation. The two distance examples
// come from the replay section and are used here only to explain the decision rule.
(() => {
  const box = document.querySelector("#experiment");
  const tabs = Array.from(document.querySelectorAll(".methodSteps button"));
  const lessons = [
    [
      "Give every move the same task.",
      "The planner may issue a sub-instruction or move the robot with a tool. H2E traces the resulting poses and turns every motion into VLA waypoints under the original instruction.",
      "Round one uses 2,395 successful sessions from 57 training scenes.",
    ],
    [
      "Which moves teach progress?",
      "H2E looks up to eight steps ahead. If the goal is more than 0.25 m farther away, H2E skips the loss on the current action unless the path visits the end region. The observation stays in the visual history.",
      "",
    ],
    [
      "Teach the VLA where to stop.",
      "At every visit within 1 m of the goal, with a 5 cm tolerance, H2E sets all eight waypoint targets to zero. The label stays even if the agent leaves.",
      "At test time the VLA stops after two consecutive predictions with last-waypoint displacement below 0.25 m and absolute yaw below 30°.",
    ],
    [
      "Restart at the failure.",
      "Run the first-round VLA in training scenes. When it finishes far from the goal, restart the agent there with the remaining step budget. Keep the failed prefix as visual history.",
      "The second round adds 435 successful recovery sessions. Only eligible steps of the continuation contribute to the loss.",
    ],
  ];
  const icon = (id) => '<img width="42" height="42" alt="" src="assets/' + id + '.svg">';
  function labels() {
    const parts = [
      ["VLA", "Follow the hall", "M8 26H110", "M99 17L110 26 99 35"],
      ["Planner tool", "Turn right", "M8 15H61Q85 15 85 38", "M75 28L85 38 95 28"],
      ["VLA", "Approach the chair", "M8 38Q56 38 75 21T110 11", "M100 2L110 11 98 19"],
    ];
    return (
      '<div class="labelsDemo"><div class="actorTitle">' +
      icon("teacher") +
      "<div><b>Agent session</b><span>Different instructions and tools</span></div></div>" +
      '<div class="motionParts">' +
      parts
        .map(
          ([actor, instruction, d, arrow], i) =>
            '<div class="motionCell" style="--delay:' +
            i * 0.55 +
            's"><strong>' +
            actor +
            '</strong><svg viewBox="0 0 120 48" aria-hidden="true"><path class="strokeIn" pathLength="1" d="' +
            d +
            '"/><path d="' +
            arrow +
            '"/></svg><small>' +
            instruction +
            "</small><i>↓</i></div>",
        )
        .join("") +
      '</div><div class="originalTask">' +
      icon("student") +
      "<div><b>“Find the blue armchair.”</b><span>One instruction for all three motions</span></div></div></div>"
    );
  }
  // Show the rule on the base policy's held-out pass in the Stopping example.
  // Values are metres for nodes 28–67. The sprite has eight columns, one pose per tile.
  const traceDistances = [
    4.43, 4.19, 3.95, 3.72, 3.49, 3.27, 3.05, 2.82, 2.58, 2.35, 2.13, 1.92, 1.72, 1.53, 1.35, 1.16,
    0.99, 0.84, 0.77, 0.74, 0.68, 0.7, 0.77, 0.89, 1.04, 1.19, 1.38, 1.59, 1.77, 1.97, 2.19, 2.42, 2.61,
    2.8, 3.01, 3.23, 3.42, 3.57, 3.76, 3.96,
  ];
  const picks = [32, 53, 48];
  const firstNode = 28;
  const lookAhead = 8;
  function masking() {
    return `<div class="maskDemo">
    <div class="miniTabs" role="group" aria-label="Example window">
      <button>Progress</button><button>Detour</button><button>Goal visit</button>
    </div>
    <div class="lookAhead">
      <div class="viewpoint"><div class="film" role="img"></div><div><span>Now</span><b></b></div></div>
      <div class="delta"><span>8 steps</span><svg viewBox="0 0 92 18" aria-hidden="true"><path d="M3 9H87M80 2L87 9 80 16"/></svg><strong></strong></div>
      <div class="viewpoint"><div class="film" role="img"></div><div><span>Ahead</span><b></b></div></div>
    </div>
    <div class="inspectHead"><b>Distance to goal</b><span><i></i>End region ≤ 1.05 m</span></div>
    <div class="scrubChart">
      <svg id="distProfile" aria-hidden="true" viewBox="0 0 520 104" preserveAspectRatio="none"></svg>
      <label class="sliderWrap"><input type="range" min="28" max="59" value="53" step="1" id="windowIndex" aria-label="Move the eight-step window on episode 1451" /></label>
    </div>
    <div class="maskFoot"><span>Drag the window · Base path 1451</span><output id="decision"></output></div>
  </div>`;
  }
  function maskExample(node) {
    const n = node - firstNode;
    const span = traceDistances.slice(n, n + lookAhead + 1);
    const a = span[0],
      b = span[lookAhead],
      delta = b - a;
    const inside = span.some((d) => d <= 1.05);
    const keep = inside || delta <= 0.25;
    const decision = keep ? "Keep loss" : "Mask loss";
    const tone = keep ? "#007c65" : "#c64619";
    const accent = keep ? "#009b7b" : "#eb6934";
    const slider = box.querySelector("#windowIndex");
    slider.value = String(node);
    slider.setAttribute(
      "aria-valuetext",
      "Nodes " +
        node +
        " to " +
        (node + 8) +
        ", " +
        a.toFixed(2) +
        " to " +
        b.toFixed(2) +
        " metres, " +
        decision,
    );
    const active = inside ? 2 : keep ? 0 : 1;
    box
      .querySelectorAll(".miniTabs button")
      .forEach((btn, j) => btn.setAttribute("aria-pressed", String(j === active)));
    box.querySelectorAll(".viewpoint").forEach((tile, j) => {
      const k = n + j * lookAhead;
      const frame = tile.querySelector(".film");
      frame.style.backgroundPosition = ((k % 8) / 7) * 100 + "% " + (Math.floor(k / 8) / 4) * 100 + "%";
      frame.setAttribute("aria-label", "Camera at node " + (k + firstNode));
      tile.querySelector("b").textContent = traceDistances[k].toFixed(2) + " m";
    });
    box.querySelector(".delta strong").textContent =
      (delta < 0 ? "−" : "+") + Math.abs(delta).toFixed(2) + " m";
    box.querySelector(".maskDemo").style.setProperty("--tone", tone);
    box.querySelector(".maskDemo").style.setProperty("--accent", accent);
    box.querySelector("#decision").textContent = decision;
    const change = Math.abs(delta).toFixed(2);
    const label = inside
      ? delta > 0.25
        ? "The goal ends up " + change + " m farther away, but a visit within 1.05 m keeps this target."
        : "The closest point is " +
          Math.min(...span).toFixed(2) +
          " m from the goal. This window contains an end label, so H2E keeps the target."
      : keep
        ? "The VLA moves " +
          change +
          " m closer to the goal. Its current action contributes to the loss."
        : "The VLA moves " +
          change +
          " m farther away. No point in the window is within 1.05 m of the goal, so H2E masks this target.";
    document.getElementById("insight").textContent = label;
    const x = (i) => 4 + (i * 512) / 39;
    const y = (d) => 100 - d * 20;
    const coords = traceDistances.map((d, j) => [x(j), y(d)]);
    const selected = coords.slice(n, n + lookAhead + 1);
    const lo = x(n),
      hi = x(n + lookAhead);
    const line = (points, color, w) =>
      '<polyline fill="none" stroke="' +
      color +
      '" stroke-width="' +
      w +
      '" stroke-linecap="round" stroke-linejoin="round" points="' +
      points.join(" ") +
      '"/>';
    box.querySelector("#distProfile").innerHTML =
      '<rect x="0" y="' +
      y(1.05) +
      '" width="520" height="25" fill="#e5f6ef"/>' +
      '<path d="M0 ' +
      y(1.05) +
      'h520" fill="none" stroke="#5bac93" stroke-width="1.6" stroke-dasharray="5 5"/>' +
      line(coords, "#b8c5db", 3.3) +
      '<rect x="' +
      lo +
      '" y="3" width="' +
      (hi - lo) +
      '" height="99" rx="9" fill="' +
      accent +
      '" fill-opacity=".08" stroke="' +
      accent +
      '" stroke-width="2"/>' +
      line(selected, accent, 4) +
      selected
        .map(
          ([u, v], j) =>
            '<circle cx="' +
            u +
            '" cy="' +
            v +
            '" r="' +
            (j === 0 || j === 8 ? 6 : 3.7) +
            '" fill="' +
            accent +
            '" stroke="white" stroke-width="1.5"/>',
        )
        .join("") +
      '<path d="M' +
      ((hi + lo) / 2 - 9) +
      ' 11v7m9-7v7m9-7v7" stroke="' +
      accent +
      '" stroke-linecap="round" stroke-width="2.6"/>';
  }
  function endLabels() {
    const distances = [1.72, 0.68, 1.77];
    return (
      '<div class="endDemo"><div class="distHead"><b>A brief visit</b><span>End region ≤ 1.05 m</span></div>' +
      '<div class="endGrid">' +
      [40, 48, 56]
        .map((n, i) => {
          const end = distances[i] <= 1.05;
          return (
            '<div class="moment ' +
            (end ? "inner" : "") +
            '" style="--delay:' +
            i * 0.48 +
            's"><span>' +
            ["Approach", "Inside", "Leave"][i] +
            '</span><img alt="Observation at node ' +
            n +
            '" src="assets/visit-' +
            n +
            '.jpg"><strong>' +
            distances[i].toFixed(2) +
            ' m</strong><div class="miniWaypoint" aria-hidden="true">' +
            Array.from({ length: 8 }, (_, k) => '<i style="--k:' + k + '"></i>').join("") +
            "</div><b>" +
            (end ? "Zero target" : "Outside") +
            "</b></div>"
          );
        })
        .join("") +
      '</div><p class="exampleRef">Illustrative labels on a held-out pass in episode 1451</p></div>'
    );
  }
  function recovery() {
    const prefix = "M31 143H93Q111 143 111 125V88Q111 68 131 68H208";
    const suffix =
      "M208 68H241Q260 68 260 88V126Q260 145 279 145H383Q405 145 405 123V83Q405 65 426 65H466";
    const trail = (d, color, cls) =>
      '<path d="' +
      d +
      '" stroke="' +
      color +
      '" class="' +
      cls +
      '" stroke-width="7" stroke-linecap="round" fill="none" pathLength="1"/>';
    return (
      '<div class="recoveryDemo"><div class="compareAgents"><div>' +
      icon("student") +
      "<b>Round 1 VLA</b></div><div>" +
      icon("teacher") +
      "<b>Agent recovery</b></div></div>" +
      '<svg viewBox="0 0 500 190" class="retry" role="img" aria-label="The VLA stops far from the goal. The agent begins at that exact pose and finishes the same task.">' +
      '<path d="M36 105V37H163M164 119V174H300M315 35V100H353M457 121V175H433" stroke="#e0e7f6" stroke-width="12" stroke-linecap="round" fill="none"/>' +
      '<path d="M208 8V180" stroke="#ef865d" stroke-width="1.8" stroke-dasharray="4 6"/>' +
      trail(prefix, "#dfe6f1", "") +
      trail(suffix, "#e1e8fc", "") +
      trail(prefix, "#8999b4", "strokeIn prefixPath") +
      trail(suffix, "#2654ef", "strokeIn suffixPath") +
      '<circle cx="31" cy="143" r="9" fill="#122449" stroke="white" stroke-width="3"/><circle cx="208" cy="68" r="12" fill="#e86b38" stroke="white" stroke-width="4"/>' +
      '<circle cx="466" cy="65" r="22" fill="#13aa831c"/><circle cx="466" cy="65" r="10" fill="#0c9674" stroke="white" stroke-width="3"/>' +
      '<g font-size="18" font-weight="650" text-anchor="middle"><text x="45" y="176" fill="#354966">Start</text><text x="208" y="37" stroke="white" stroke-width="8" paint-order="stroke" fill="#b94214">Restart</text><text x="458" y="32" fill="#0c866b">Goal</text></g></svg>' +
      '<div class="lossRow"><span>History only</span><span>Recovery supervision</span></div></div>'
    );
  }
  const content = [labels, masking, endLabels, recovery];
  function openStep(i) {
    tabs.forEach((btn, j) => btn.setAttribute("aria-pressed", String(i === j)));
    ["principle", "rule", "insight"].forEach(
      (id, k) => (document.getElementById(id).textContent = lessons[i][k]),
    );
    box.innerHTML = content[i]();
    if (i === 1) {
      box
        .querySelectorAll(".miniTabs button")
        .forEach((btn, j) => (btn.onclick = () => maskExample(picks[j])));
      box.querySelector("#windowIndex").oninput = (e) => maskExample(Number(e.target.value));
      maskExample(picks[1]);
    }
  }
  tabs.forEach((b, i) => (b.onclick = () => openStep(i)));
  const requested = Number(new URLSearchParams(location.search).get("step"));
  openStep([1, 2, 3, 4].includes(requested) ? requested - 1 : 0);
})();
