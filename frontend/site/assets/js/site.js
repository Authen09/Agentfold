/* agentfold site — shared behaviour: header navigation, dropdowns, copy buttons,
   scroll reveals. No dependencies, no network requests.
   Classic deferred script: ES modules are blocked when pages are opened from file://. */
(function () {
  "use strict";

  const DESKTOP_QUERY = window.matchMedia("(min-width: 768px)");

  /* ---------- screen-reader announcements ---------- */
  let announcer;
  function announce(message) {
    if (!announcer) {
      announcer = document.createElement("div");
      announcer.className = "sr-only";
      announcer.setAttribute("role", "status");
      announcer.setAttribute("aria-live", "polite");
      document.body.appendChild(announcer);
    }
    announcer.textContent = "";
    window.setTimeout(function () { announcer.textContent = message; }, 50);
  }

  /* ---------- dropdowns (disclosure pattern) ---------- */
  function initDropdowns() {
    const toggles = Array.from(document.querySelectorAll("[data-dropdown-toggle]"));

    function panelFor(toggle) {
      return document.getElementById(toggle.getAttribute("aria-controls"));
    }

    function setOpen(toggle, open) {
      const panel = panelFor(toggle);
      if (!panel) return;
      toggle.setAttribute("aria-expanded", String(open));
      panel.hidden = !open;
    }

    function closeAll(except) {
      toggles.forEach(function (t) { if (t !== except) setOpen(t, false); });
    }

    toggles.forEach(function (toggle) {
      const panel = panelFor(toggle);
      if (!panel) return;
      const container = toggle.closest(".dropdown") || toggle.parentElement;
      const items = function () { return Array.from(panel.querySelectorAll("a, button")); };

      toggle.addEventListener("click", function () {
        const open = toggle.getAttribute("aria-expanded") !== "true";
        closeAll(toggle);
        setOpen(toggle, open);
      });

      toggle.addEventListener("keydown", function (event) {
        if (event.key === "ArrowDown") {
          event.preventDefault();
          closeAll(toggle);
          setOpen(toggle, true);
          const first = items()[0];
          if (first) first.focus();
        }
      });

      panel.addEventListener("keydown", function (event) {
        const list = items();
        const index = list.indexOf(document.activeElement);
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          const step = event.key === "ArrowDown" ? 1 : -1;
          list[(index + step + list.length) % list.length].focus();
        }
      });

      // Safari doesn't focus clicked buttons/links, so a click inside the dropdown
      // blurs to <body>. Ignore that blur; the click handler decides instead.
      let pointerInside = false;
      container.addEventListener("pointerdown", function () {
        pointerInside = true;
        window.setTimeout(function () { pointerInside = false; }, 400);
      });

      container.addEventListener("focusout", function (event) {
        if (pointerInside) return;
        if (!container.contains(event.relatedTarget)) setOpen(toggle, false);
      });
    });

    document.addEventListener("keydown", function (event) {
      if (event.key !== "Escape") return;
      const open = toggles.find(function (t) { return t.getAttribute("aria-expanded") === "true"; });
      if (open) {
        setOpen(open, false);
        open.focus();
      }
    });

    document.addEventListener("click", function (event) {
      if (!event.target.closest(".dropdown")) closeAll(null);
    });
  }

  /* ---------- mobile navigation ---------- */
  function initMobileNav() {
    const toggle = document.querySelector("[data-menu-toggle]");
    if (!toggle) return;
    const menu = document.getElementById(toggle.getAttribute("aria-controls"));
    if (!menu) return;

    function setOpen(open) {
      menu.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
      toggle.setAttribute("aria-label", open ? "Close menu" : "Open menu");
      toggle.querySelectorAll("[data-icon]").forEach(function (icon) {
        icon.classList.toggle("hidden", (icon.dataset.icon === "close") !== open);
      });
    }

    toggle.addEventListener("click", function () { setOpen(menu.hidden); });
    menu.addEventListener("click", function (event) {
      if (event.target.closest("a")) setOpen(false);
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && !menu.hidden) {
        setOpen(false);
        toggle.focus();
      }
    });
    DESKTOP_QUERY.addEventListener("change", function (event) {
      if (event.matches) setOpen(false);
    });
  }

  /* ---------- copy buttons ---------- */
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      const area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      const ok = document.execCommand("copy");
      area.remove();
      if (ok) { resolve(); } else { reject(new Error("copy failed")); }
    });
  }

  function initCopyButtons() {
    document.querySelectorAll("[data-copy]").forEach(function (button) {
      const label = button.querySelector("[data-copy-label]") || button;
      const original = label.textContent;
      let timer;

      button.addEventListener("click", function () {
        const targetId = button.getAttribute("data-copy");
        const source = targetId
          ? document.getElementById(targetId)
          : button.closest(".code-block") && button.closest(".code-block").querySelector("pre");
        if (!source) return;

        copyText(source.innerText.replace(/\n$/, "")).then(
          function () {
            button.setAttribute("data-copied", "");
            label.textContent = "Copied";
            announce("Copied to clipboard");
          },
          function () {
            label.textContent = "Press ⌘C";
            announce("Copy failed. Select the text and copy it manually.");
          }
        ).finally(function () {
          window.clearTimeout(timer);
          timer = window.setTimeout(function () {
            button.removeAttribute("data-copied");
            label.textContent = original;
          }, 2000);
        });
      });
    });
  }

  /* ---------- horizontally scrolling code ---------- */
  // A region that scrolls must be reachable by keyboard (WCAG 2.1.1). Only code
  // blocks that actually overflow become tab stops.
  function initScrollRegions() {
    const blocks = Array.from(document.querySelectorAll("pre"));
    if (!blocks.length) return;
    function update() {
      blocks.forEach(function (pre) {
        if (pre.scrollWidth > pre.clientWidth) {
          pre.tabIndex = 0;
          pre.setAttribute("aria-label", "Code sample, scrolls horizontally");
        } else {
          pre.removeAttribute("tabindex");
          pre.removeAttribute("aria-label");
        }
      });
    }
    update();
    let frame;
    window.addEventListener("resize", function () {
      window.cancelAnimationFrame(frame);
      frame = window.requestAnimationFrame(update);
    });
    if (document.fonts) document.fonts.ready.then(update);
  }

  /* ---------- segmented toggles ----------
     <div data-toggle-group data-toggle-target="id" data-toggle-attr="data-x" [data-toggle-caption="id"]>
       <button data-value="a" aria-pressed="true" [data-caption="…"]> */
  function initToggleGroups() {
    document.querySelectorAll("[data-toggle-group]").forEach(function (group) {
      const target = document.getElementById(group.dataset.toggleTarget);
      const attr = group.dataset.toggleAttr;
      const caption = group.dataset.toggleCaption && document.getElementById(group.dataset.toggleCaption);
      const buttons = Array.from(group.querySelectorAll("button[data-value]"));
      if (!target || !attr) return;
      buttons.forEach(function (button) {
        button.addEventListener("click", function () {
          buttons.forEach(function (b) { b.setAttribute("aria-pressed", String(b === button)); });
          target.setAttribute(attr, button.dataset.value);
          target.dispatchEvent(new CustomEvent("togglechange", { detail: { attr: attr } }));
          if (caption && button.dataset.caption) caption.textContent = button.dataset.caption;
        });
      });
    });
  }

  /* ---------- routing flow: trace the path a request takes ---------- */
  function initFlowTrace() {
    document.querySelectorAll(".route-flow").forEach(function (flow) {
      const still = window.matchMedia("(prefers-reduced-motion: reduce)");
      let timers = [];

      function takenSteps() {
        const outcome = flow.getAttribute("data-outcome");
        return Array.from(flow.querySelectorAll(".route-step")).filter(function (step) {
          if (getComputedStyle(step).display === "none") return false;
          return !step.dataset.branch || step.dataset.branch === outcome;
        });
      }

      function trace() {
        timers.forEach(window.clearTimeout);
        timers = [];
        flow.querySelectorAll(".route-step").forEach(function (step) {
          step.removeAttribute("data-traced");
          step.classList.remove("is-tracing");
        });
        takenSteps().forEach(function (step, i) {
          if (still.matches) { step.setAttribute("data-traced", ""); return; }
          timers.push(window.setTimeout(function () {
            step.setAttribute("data-traced", "");
            step.classList.add("is-tracing");
            timers.push(window.setTimeout(function () { step.classList.remove("is-tracing"); }, 750));
          }, i * 160));
        });
      }

      flow.addEventListener("togglechange", trace);
      if ("IntersectionObserver" in window) {
        const seen = new IntersectionObserver(function (entries) {
          if (entries.some(function (e) { return e.isIntersecting; })) { trace(); seen.disconnect(); }
        }, { threshold: 0.4 });
        seen.observe(flow);
      }
    });
  }

  /* ---------- architecture pillars: one detail panel at a time ---------- */
  function initPillars() {
    const buttons = Array.from(document.querySelectorAll("[data-pillar]"));
    const details = Array.from(document.querySelectorAll("[data-pillar-detail]"));
    if (!buttons.length) return;
    buttons.forEach(function (button) {
      button.setAttribute("aria-controls", "pillar-" + button.dataset.pillar);
      button.addEventListener("click", function () {
        buttons.forEach(function (b) { b.setAttribute("aria-pressed", String(b === button)); });
        let shown;
        details.forEach(function (d) {
          const on = d.dataset.pillarDetail === button.dataset.pillar;
          d.classList.toggle("is-active", on);
          if (on) shown = d;
        });
        // On narrow screens the details sit below the whole diagram: bring them into view.
        if (shown && !window.matchMedia("(min-width: 1024px)").matches) {
          const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
          shown.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "nearest" });
        }
      });
    });
    details.forEach(function (d) { d.id = "pillar-" + d.dataset.pillarDetail; });
  }

  /* ---------- tabs (WAI-ARIA tabs pattern, automatic activation) ---------- */
  function initTabs() {
    document.querySelectorAll("[data-tabs]").forEach(function (root) {
      const tabs = Array.from(root.querySelectorAll('[role="tab"]'));
      const panels = tabs.map(function (t) { return document.getElementById(t.getAttribute("aria-controls")); });

      function select(index, focus) {
        tabs.forEach(function (tab, i) {
          const on = i === index;
          tab.setAttribute("aria-selected", String(on));
          tab.tabIndex = on ? 0 : -1;
          if (panels[i]) panels[i].hidden = !on;
        });
        if (focus) tabs[index].focus();
      }

      tabs.forEach(function (tab, i) {
        tab.addEventListener("click", function () { select(i, false); });
        tab.addEventListener("keydown", function (event) {
          const keys = { ArrowRight: 1, ArrowLeft: -1 };
          if (event.key in keys) {
            event.preventDefault();
            select((i + keys[event.key] + tabs.length) % tabs.length, true);
          } else if (event.key === "Home") {
            event.preventDefault(); select(0, true);
          } else if (event.key === "End") {
            event.preventDefault(); select(tabs.length - 1, true);
          }
        });
      });
      panels.forEach(function (p) { if (p) p.tabIndex = -1; });
      const initial = tabs.findIndex(function (t) { return t.getAttribute("aria-selected") === "true"; });
      select(initial < 0 ? 0 : initial, false);
    });
  }

  /* ---------- benchmark verdict filter ---------- */
  function initFilters() {
    document.querySelectorAll("[data-filter-group]").forEach(function (group) {
      const table = document.getElementById(group.dataset.filterTarget);
      if (!table) return;
      const rows = Array.from(table.querySelectorAll("tbody tr[data-verdict]"));
      const buttons = Array.from(group.querySelectorAll("button[data-filter]"));
      const status = group.parentElement.querySelector("[data-filter-status]");
      const labels = { all: "all verdicts", helps: "compile helps", mixed: "mixed", hurts: "compile hurts" };

      function count(filter) {
        return filter === "all" ? rows.length : rows.filter(function (r) { return r.dataset.verdict === filter; }).length;
      }
      group.querySelectorAll("[data-count]").forEach(function (el) { el.textContent = String(count(el.dataset.count)); });

      buttons.forEach(function (button) {
        button.addEventListener("click", function () {
          const filter = button.dataset.filter;
          buttons.forEach(function (b) { b.setAttribute("aria-pressed", String(b === button)); });
          rows.forEach(function (r) {
            r.classList.toggle("is-filtered", filter !== "all" && r.dataset.verdict !== filter);
          });
          if (status) {
            const n = count(filter);
            status.textContent = "Showing " + n + (n === 1 ? " workflow" : " workflows") + ": " + labels[filter] + ".";
          }
        });
      });
    });
  }

  /* ---------- scroll reveal ---------- */
  function initReveal() {
    const items = document.querySelectorAll("[data-reveal]");
    if (!items.length) return;
    if (!("IntersectionObserver" in window)) {
      items.forEach(function (el) { el.classList.add("is-visible"); });
      return;
    }
    const observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      });
    }, { rootMargin: "0px 0px -8% 0px" });
    items.forEach(function (el) { observer.observe(el); });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initDropdowns();
    initMobileNav();
    initCopyButtons();
    initScrollRegions();
    initToggleGroups();
    initFlowTrace();
    initPillars();
    initTabs();
    initFilters();
    initReveal();
  });
})();
