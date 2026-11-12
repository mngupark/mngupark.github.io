/* Shared behaviour for every page on mngupark.github.io.
   Load synchronously in <head> so the saved theme is applied before first paint. */

(function () {
  var root = document.documentElement;

  // ---- Theme (default: light) ----
  var theme = 'light';
  try { theme = localStorage.getItem('theme') || 'light'; } catch (e) {}
  root.setAttribute('data-theme', theme);

  document.addEventListener('DOMContentLoaded', function () {
    var toggle = document.querySelector('.theme-toggle');
    if (toggle) {
      toggle.addEventListener('click', function () {
        var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
        root.setAttribute('data-theme', next);
        try { localStorage.setItem('theme', next); } catch (e) {}
      });
    }

    // ---- Copy buttons: <button class="copy-btn" data-copy-target="#id"> ----
    document.querySelectorAll('.copy-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var target = document.querySelector(btn.getAttribute('data-copy-target'));
        if (!target || !navigator.clipboard) return;
        navigator.clipboard.writeText(target.textContent.trim()).then(function () {
          var label = btn.textContent;
          btn.textContent = 'Copied!';
          setTimeout(function () { btn.textContent = label; }, 1500);
        });
      });
    });
  });
})();
