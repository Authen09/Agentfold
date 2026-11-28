/* agentfold site: audit request form (get-started.html only).
   The only script on the site that can send data, and only when data-endpoint is set.
   Without an endpoint it validates and shows a preview banner; nothing leaves the page. */
(function () {
  "use strict";

  /* ---------- audit request form ---------- */
  const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
  const FORM_RULES = {
    name: function (v) {
      if (!v) return "Please enter your name.";
      return v.length < 2 ? "Name should be at least 2 characters." : "";
    },
    email: function (v) {
      if (!v) return "Please enter your email address.";
      return EMAIL_RE.test(v) ? "" : "That doesn't look like a valid email, e.g. name@company.com.";
    },
    workflow: function (v) {
      return v ? "" : "Please choose the workflow type closest to yours.";
    },
    message: function (v) {
      if (!v) return "Please tell us a little about your workflow.";
      return v.length < 20 ? "A bit more detail, please: at least 20 characters (" + v.length + " so far)." : "";
    },
  };

  function initAuditForm() {
    const form = document.querySelector("[data-audit-form]");
    const banner = document.getElementById("form-banner");
    if (!form || !banner) return;
    const submit = form.querySelector('button[type="submit"]');
    const touched = new Set();
    const names = Object.keys(FORM_RULES);

    function validate(name) {
      const field = form.elements[name];
      const error = document.getElementById(name + "-error");
      const message = FORM_RULES[name](field.value.trim());
      field.setAttribute("aria-invalid", message ? "true" : "false");
      error.textContent = message;
      error.hidden = !message;
      return !message;
    }

    names.forEach(function (name) {
      const field = form.elements[name];
      field.addEventListener("blur", function () { touched.add(name); validate(name); });
      field.addEventListener(name === "workflow" ? "change" : "input", function () {
        if (touched.has(name)) validate(name);
      });
    });

    function showBanner(title, body, ok) {
      banner.querySelector("[data-banner-title]").textContent = title;
      banner.querySelector("[data-banner-body]").textContent = body;
      banner.classList.toggle("callout-danger", !ok);
      banner.hidden = false;
      banner.focus();
    }

    function done(title, body) {
      showBanner(title, body, true);
      form.reset();
      touched.clear();
      names.forEach(function (n) { form.elements[n].removeAttribute("aria-invalid"); });
    }

    form.addEventListener("submit", function (event) {
      event.preventDefault();
      names.forEach(function (n) { touched.add(n); });
      const invalid = names.filter(function (n) { return !validate(n); });
      if (invalid.length) {
        banner.hidden = true;
        form.elements[invalid[0]].focus();
        return;
      }
      const data = Object.fromEntries(new FormData(form).entries());
      const firstName = String(data.name).trim().split(/\s+/)[0];
      const endpoint = (form.dataset.endpoint || "").trim();

      if (!endpoint) {
        done("Thanks, " + firstName + ". Your request is ready.",
             "Preview mode: this form isn't connected to a backend yet, so nothing was sent.");
        return;
      }

      submit.disabled = true;
      fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(data),
      }).then(function (response) {
        if (!response.ok) throw new Error("HTTP " + response.status);
        done("Thanks, " + firstName + ". Request received.", "We'll reply to " + data.email + ".");
      }).catch(function () {
        showBanner("Something went wrong. Your request wasn't sent.", "Please try again in a moment.", false);
      }).finally(function () {
        submit.disabled = false;
      });
    });
  }

  document.addEventListener("DOMContentLoaded", initAuditForm);
})();
