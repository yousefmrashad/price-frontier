
<script>
(function () {
  var gd = document.getElementById("%s");
  var box = document.getElementById("pf-search");
  var count = document.getElementById("pf-count");
  if (!gd || !box || !count) return;
  // Keep the full series so clearing the query restores every point. Points
  // are removed from x/y/text rather than shrunk, because with
  // hoverdistance=-1 a zero-size marker still answers hover.
  var base = gd.data.map(function (trace) {
    return {
      x: (trace.x || []).slice(),
      y: (trace.y || []).slice(),
      text: (trace.text || []).slice(),
      size: Array.isArray(trace.marker && trace.marker.size)
        ? trace.marker.size.slice() : null,
      color: Array.isArray(trace.marker && trace.marker.color)
        ? trace.marker.color.slice() : null
    };
  });
  // Ranges come from the rendered layout, which already accounts for the log
  // y axis and plotly's padding, so they can be replayed verbatim.
  function snapshot() {
    var xa = gd._fullLayout && gd._fullLayout.xaxis;
    var ya = gd._fullLayout && gd._fullLayout.yaxis;
    if (!xa || !ya || !xa.range || !ya.range) return null;
    return {x: xa.range.slice(), y: ya.range.slice()};
  }

  // Clicking a point pins a selectable HTML tooltip. Plotly's native hover
  // label is SVG and disappears when the mouse moves, so it cannot be read
  // comfortably or copied from. While pinned, hover is disabled entirely so
  // the crosshair and nearest-point label do not fight the pinned text.
  var pinned = null;
  var pointClicked = false;
  var tip = document.createElement("div");
  tip.id = "pf-pin";
  tip.style.cssText = "position:absolute;display:none;z-index:10;max-width:360px;" +
    "background:#fff;border:1px solid #c8d1da;border-radius:6px;padding:8px 10px;" +
    "font:12px/1.45 system-ui,sans-serif;color:#24292f;text-align:left;" +
    "box-shadow:0 4px 16px rgba(0,0,0,.18);white-space:normal";
  var tipBody = document.createElement("div");
  tipBody.style.cssText = "user-select:text;-webkit-user-select:text;cursor:text";
  var tipHint = document.createElement("div");
  tipHint.textContent = "click point again or press Esc to unpin";
  tipHint.style.cssText = "margin-top:6px;padding-top:4px;border-top:1px solid #e5e9ee;" +
    "font-size:11px;color:#57606a;user-select:none";
  tip.appendChild(tipBody);
  tip.appendChild(tipHint);
  gd.style.position = "relative";
  gd.appendChild(tip);

  function setHover(enabled) {
    Plotly.relayout(gd, enabled ? {
      hovermode: "closest",
      hoverdistance: -1,
      "xaxis.showspikes": false,
      "yaxis.showspikes": false
    } : {
      hovermode: false,
      hoverdistance: 0,
      spikedistance: -1,
      "xaxis.showspikes": false,
      "yaxis.showspikes": false
    });
  }

  function unpin() {
    if (!pinned) return;
    pinned = null;
    tip.style.display = "none";
    if (gd._hoverlayer) gd._hoverlayer.style.display = "";
    setHover(true);
  }

  function pin(pt, ev) {
    pinned = {trace: pt.curveNumber, point: pt.pointNumber};
    tipBody.innerHTML = String(pt.text || "");
    tip.style.display = "block";
    var rect = gd.getBoundingClientRect();
    var cx = typeof ev.clientX === "number" ? ev.clientX - rect.left : rect.width / 2;
    var cy = typeof ev.clientY === "number" ? ev.clientY - rect.top : rect.height / 2;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    var x = cx + 14, y = cy + 14;
    if (x + w > gd.clientWidth - 8) x = cx - w - 14;
    if (y + h > gd.clientHeight - 8) y = cy - h - 14;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
    if (gd._hoverlayer) gd._hoverlayer.style.display = "none";
    setHover(false);
  }

  gd.on("plotly_click", function (data) {
    if (!data || !data.points || !data.points.length) return;
    pointClicked = true;
    var pt = data.points[0];
    var ev = data.event || {};
    if (pinned && pinned.trace === pt.curveNumber && pinned.point === pt.pointNumber) {
      unpin();
      return;
    }
    pin(pt, ev);
  });

  // A click that did not land on a point has no plotly_click event; clear the
  // pin after the event loop so a point click (and its pin/toggle) wins.
  gd.addEventListener("click", function (ev) {
    if (tip.contains(ev.target)) return;
    setTimeout(function () {
      if (pointClicked) {
        pointClicked = false;
        return;
      }
      if (pinned) unpin();
    }, 0);
  });

  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape" && pinned) unpin();
  });

  function apply() {
    if (pinned) unpin();
    // Hold the range that is on screen right now: restyling fewer points makes
    // plotly autoscale to the subset, which would move every remaining point.
    // Reading the live range (rather than a fixed initial one) also means a
    // zoom the user chose survives a search.
    var here = snapshot();
    var term = box.value.trim().toLowerCase();
    var total = 0, hits = 0;
    var pending = [];
    gd.data.forEach(function (trace, i) {
      var texts = base[i].text;
      var keep = [];
      texts.forEach(function (t, j) {
        if (!term || String(t).toLowerCase().indexOf(term) !== -1) keep.push(j);
      });
      // The frontier duplicates rows from the main trace, so only the main
      // trace contributes to the badge.
      if (trace.name !== "Pareto frontier") {
        hits += keep.length;
        total += texts.length;
      }
      var upd = {
        x: [keep.map(function (j) { return base[i].x[j]; })],
        y: [keep.map(function (j) { return base[i].y[j]; })],
        text: [keep.map(function (j) { return base[i].text[j]; })]
      };
      if (base[i].size) {
        upd["marker.size"] = [keep.map(function (j) { return base[i].size[j]; })];
      }
      if (base[i].color) {
        upd["marker.color"] = [keep.map(function (j) { return base[i].color[j]; })];
      }
      pending.push(Plotly.restyle(gd, upd, [i]));
    });
    if (here) {
      Promise.all(pending).then(function () {
        Plotly.relayout(gd, {
          "xaxis.range": here.x,
          "yaxis.range": here.y,
          "xaxis.autorange": false,
          "yaxis.autorange": false
        });
      });
    }
    count.textContent = term ? hits + " / " + total + " points" : total + " points";
  }

  box.addEventListener("input", apply);
  count.textContent = base.reduce(function (n, t, i) {
    return gd.data[i].name === "Pareto frontier" ? n : n + t.text.length;
  }, 0) + " points";
})();
</script>
