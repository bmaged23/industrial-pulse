// IndustrialPulse console: chart hover readouts. Loaded from 'self' (CSP: no inline scripts).
(function () {
  "use strict";
  function fmt(v) { return Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(2); }
  function bind(svg) {
    if (svg.dataset.bound) return;
    svg.dataset.bound = "1";
    var pts = JSON.parse(svg.dataset.points || "[]");
    if (!pts.length) return;
    var plot = svg.dataset.plot.split(",").map(Number);
    var x0 = +svg.dataset.x0, x1 = +svg.dataset.x1, lo = +svg.dataset.ylo, hi = +svg.dataset.yhi;
    var hover = svg.querySelector(".hover"), line = svg.querySelector(".hover-x");
    var dot = svg.querySelector(".hover-dot"), hit = svg.querySelector(".hit");
    var readout = svg.parentNode.querySelector(".readout");
    var unit = svg.dataset.unit || "", label = svg.dataset.ylabel || "";
    function sx(x) { return plot[0] + (x - x0) / (x1 - x0) * plot[2]; }
    function sy(y) { return plot[1] + plot[3] - (Math.min(Math.max(y, lo), hi) - lo) / (hi - lo) * plot[3]; }
    function move(ev) {
      var r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
      var x = (ev.clientX - r.left) * vb.width / r.width;
      var target = x0 + (x - plot[0]) / plot[2] * (x1 - x0), best = pts[0];
      for (var i = 1; i < pts.length; i++) if (Math.abs(pts[i][0] - target) < Math.abs(best[0] - target)) best = pts[i];
      var px = sx(best[0]), py = sy(best[1]);
      line.setAttribute("x1", px); line.setAttribute("x2", px);
      dot.setAttribute("cx", px); dot.setAttribute("cy", py);
      hover.setAttribute("visibility", "visible");
      if (readout) {
        readout.hidden = false;
        readout.textContent = "";
        var b = document.createElement("b"); b.textContent = "Flight " + best[0];
        readout.appendChild(b);
        readout.appendChild(document.createTextNode(" · " + label + ": " + fmt(best[1]) + unit));
        readout.style.left = (px * r.width / vb.width) + "px";
        readout.style.top = (py * r.height / vb.height) + "px";
      }
    }
    function leave() { hover.setAttribute("visibility", "hidden"); if (readout) readout.hidden = true; }
    hit.addEventListener("mousemove", move);
    hit.addEventListener("mouseleave", leave);
  }
  function localTimes(root) {
    root.querySelectorAll("time[data-local]").forEach(function (el) {
      var d = new Date(el.getAttribute("datetime"));
      if (!isNaN(d)) el.textContent = d.toLocaleString([], { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
    });
  }
  // The warning pop-up stays closed until there is a warning the engineer has not yet closed.
  function closed() { return (sessionStorage.getItem("seenWarnings") || "").split(" "); }
  function showWarning() {
    var box = document.querySelector("#warnings .toast");
    if (!box) return;
    var old = closed();
    box.hidden = box.dataset.ids.trim().split(" ").every(function (id) { return old.indexOf(id) >= 0; });
  }
  document.addEventListener("click", function (e) {
    if (!e.target.closest("#warnings [data-seen]")) return;
    var box = document.querySelector("#warnings .toast");
    sessionStorage.setItem("seenWarnings", closed().concat(box.dataset.ids.trim().split(" ")).join(" "));
    box.hidden = true;
  });
  function init(root) {
    root = root || document;
    root.querySelectorAll('svg[data-chart="line"]').forEach(bind);
    localTimes(root);
    showWarning();
  }
  // Without this a failed request is silent: a button just seems to do nothing.
  function offline(show) { var box = document.getElementById("offline"); if (box) box.hidden = !show; }
  document.addEventListener("htmx:responseError", function () { offline(true); });
  document.addEventListener("htmx:sendError", function () { offline(true); });
  document.addEventListener("htmx:afterRequest", function (e) { if (e.detail.successful) offline(false); });
  document.addEventListener("DOMContentLoaded", function () { init(document); });
  document.addEventListener("htmx:afterSettle", function () { init(document); });
})();
