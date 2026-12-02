/* Docs page controller — smooth anchor highlighting */
(function () {
  'use strict';

  document.addEventListener('DOMContentLoaded', function () {
    if (window.location.hash) {
      var target = document.getElementById(window.location.hash.slice(1));
      if (target) target.scrollIntoView({ behavior: 'smooth' });
    }
  });
})();
