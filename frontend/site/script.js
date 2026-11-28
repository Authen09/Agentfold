/* agentfold site: navigation, result filters, audit form. No dependencies.
   Loaded as a classic deferred script (ES modules are blocked on file://). */
(function () {
  "use strict";

  const MOBILE_BREAKPOINT = 768;

  /* ---------- Mobile navigation ---------- */
  function initMobileNav() {
    const button = document.getElementById("menu-button");
    const menu = document.getElementById("mobile-menu");
    if (!button || !menu) return;

    const iconOpen = button.querySelector('[data-icon="open"]');
    const iconClose = button.querySelector('[data-icon="close"]');

    function setOpen(open) {
      menu.hidden = !open;
      button.setAttribute("aria-expanded", String(open));
      button.setAttribute("aria-label", open ? "Close menu" : "Open menu");
      iconOpen.classList.toggle("hidden", open);
      iconClose.classList.toggle("hidden", !open);
    }

    button.addEventListener("click", function () {
      setOpen(menu.hidden);
    });

    menu.addEventListener("click", function (event) {
      if (event.target.closest("a")) setOpen(false);
    });

    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && !menu.hidden) {
        setOpen(false);
        button.focus();
      }
    });

    document.addEventListener("click", function (event) {
      if (!menu.hidden && !menu.contains(event.target) && !button.contains(event.target)) {
        setOpen(false);
      }
    });

    window.addEventListener("resize", function () {
      if (window.innerWidth >= MOBILE_BREAKPOINT && !menu.hidden) setOpen(false);
    });
  }

  /* ---------- Results filter ---------- */
  function initResultFilters() {
    const grid = document.getElementById("results-grid");
    const buttons = Array.from(document.querySelectorAll(".filter-btn"));
    const status = document.getElementById("filter-status");
    if (!grid || !buttons.length) return;

    const cards = Array.from(grid.querySelectorAll(".result-card"));
    const labels = { all: "all verdicts", helps: "compile helps", mixed: "mixed", hurts: "compile hurts" };

    function countFor(filter) {
      return filter === "all" ? cards.length : cards.filter((c) => c.dataset.verdict === filter).length;
    }

    document.querySelectorAll("[data-count]").forEach(function (el) {
      el.textContent = String(countFor(el.dataset.count));
    });

    function apply(filter) {
      buttons.forEach(function (b) {
        b.setAttribute("aria-pressed", String(b.dataset.filter === filter));
      });
      cards.forEach(function (card) {
        const show = filter === "all" || card.dataset.verdict === filter;
        const wasHidden = card.classList.contains("is-hidden");
        card.classList.toggle("is-hidden", !show);
        card.classList.remove("is-entering");
        if (show && wasHidden) {
          void card.offsetWidth; // restart the entry animation
          card.classList.add("is-entering");
        }
      });
      const n = countFor(filter);
      status.textContent = "Showing " + n + (n === 1 ? " workflow" : " workflows") + ": " + labels[filter] + ".";
    }

    buttons.forEach(function (b) {
      b.addEventListener("click", function () {
        apply(b.dataset.filter);
      });
    });
  }

  /* ---------- Audit form ---------- */
  const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

  const RULES = {
    name: function (v) {
      if (!v) return "Please enter your name.";
      if (v.length < 2) return "Name should be at least 2 characters.";
      return "";
    },
    email: function (v) {
      if (!v) return "Please enter your email address.";
      if (!EMAIL_RE.test(v)) return "That doesn't look like a valid email, e.g. name@company.com.";
      return "";
    },
    workflow: function (v) {
      return v ? "" : "Please choose the workflow type closest to yours.";
    },
    message: function (v) {
      if (!v) return "Please tell us a little about your workflow.";
      if (v.length < 20) return "A bit more detail, please — at least 20 characters (" + v.length + " so far).";
      return "";
    },
  };

  function initAuditForm() {
    const form = document.getElementById("audit-form");
    const banner = document.getElementById("form-banner");
    if (!form || !banner) return;

    const submit = form.querySelector('button[type="submit"]');
    const touched = new Set();

    function validateField(name) {
      const field = form.elements[name];
      const error = document.getElementById(name + "-error");
      const message = RULES[name](field.value.trim());
      field.setAttribute("aria-invalid", message ? "true" : "false");
      error.textContent = message;
      error.hidden = !message;
      return !message;
    }

    Object.keys(RULES).forEach(function (name) {
      const field = form.elements[name];
      field.addEventListener("blur", function () {
        touched.add(name);
        validateField(name);
      });
      field.addEventListener(name === "workflow" ? "change" : "input", function () {
        if (touched.has(name)) validateField(name);
      });
    });

    function showBanner(title, body, ok) {
      banner.querySelector("[data-banner-title]").textContent = title;
      banner.querySelector("[data-banner-body]").textContent = body;
      banner.classList.toggle("border-emerald-300", ok);
      banner.classList.toggle("bg-emerald-50", ok);
      banner.classList.toggle("text-emerald-900", ok);
      banner.classList.toggle("border-red-300", !ok);
      banner.classList.toggle("bg-red-50", !ok);
      banner.classList.toggle("text-red-900", !ok);
      banner.hidden = false;
      banner.focus();
    }

    form.addEventListener("submit", async function (event) {
      event.preventDefault();
      const names = Object.keys(RULES);
      names.forEach(function (n) { touched.add(n); });
      const invalid = names.filter(function (n) { return !validateField(n); });
      const firstInvalid = invalid[0];
      if (firstInvalid) {
        banner.hidden = true;
        form.elements[firstInvalid].focus();
        return;
      }

      const data = Object.fromEntries(new FormData(form).entries());
      const firstName = String(data.name).trim().split(/\s+/)[0];
      const endpoint = (form.dataset.endpoint || "").trim();

      if (!endpoint) {
        showBanner(
          "Thanks, " + firstName + " — your request is ready.",
          "Preview mode: this form isn't connected to a backend yet, so nothing was sent.",
          true
        );
        form.reset();
        touched.clear();
        return;
      }

      submit.disabled = true;
      try {
        const response = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify(data),
        });
        if (!response.ok) throw new Error("HTTP " + response.status);
        showBanner(
          "Thanks, " + firstName + " — request received.",
          "We'll reply to " + data.email + " about your " + form.elements.workflow.selectedOptions[0].text.toLowerCase() + " workflow.",
          true
        );
        form.reset();
        touched.clear();
      } catch (err) {
        showBanner("Something went wrong — your request wasn't sent.", "Please try again in a moment.", false);
      } finally {
        submit.disabled = false;
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initMobileNav();
    initResultFilters();
    initAuditForm();
  });
})();
