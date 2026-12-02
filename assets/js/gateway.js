/* GitHub Pages root gateway: preserves all legacy hash links (#pkg/<name>/<ver>, #publish, #security, #quickstart)
   and forwards cleanly into the modular html/ portal. */

(function () {
  'use strict';

  var h = window.location.hash || '';
  var target = './html/index.html';

  if (h.indexOf('#pkg/') === 0) {
    var parts = h.slice(5).split('/');
    var name = decodeURIComponent(parts[0] || '');
    var ver = parts[1] ? decodeURIComponent(parts[1]) : '';
    if (name) {
      target = './html/package.html?name=' + encodeURIComponent(name) + (ver ? '&version=' + encodeURIComponent(ver) : '');
    }
  } else if (h === '#browse' || h === '#packages') {
    target = './html/packages.html';
  } else if (h === '#publish') {
    target = './html/publish.html';
  } else if (h === '#security') {
    target = './html/security.html';
  } else if (h === '#quickstart' || h === '#docs') {
    target = './html/docs.html';
  }

  window.location.replace(target);
})();
