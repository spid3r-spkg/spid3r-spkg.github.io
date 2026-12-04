/* Docs page controller — smooth anchor jumps + active section tracking */
(function () {
  'use strict';

  document.addEventListener('DOMContentLoaded', function () {
    var links = Array.prototype.slice.call(document.querySelectorAll('.docs-toc a'));
    if (!links.length) return;

    var entries = links.map(function (a) {
      return { link: a, el: document.getElementById(a.getAttribute('href').slice(1)) };
    }).filter(function (e) { return !!e.el; });

    function activate(id) {
      entries.forEach(function (e) {
        e.link.classList.toggle('active', e.el.id === id);
      });
    }

    var currentId = '';
    function onScroll() {
      var line = window.scrollY + 120;
      var current = entries[0];
      entries.forEach(function (e) {
        if (e.el.getBoundingClientRect().top + window.scrollY <= line) current = e;
      });
      if (current && current.el.id !== currentId) {
        currentId = current.el.id;
        activate(currentId);
      }
    }

    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();

    if (window.location.hash) {
      var target = document.getElementById(window.location.hash.slice(1));
      if (target) target.scrollIntoView({ behavior: 'smooth' });
    }
  });
})();
