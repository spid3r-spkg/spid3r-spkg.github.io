/* Shared Topbar, Global Search ('/' shortcut), and Footer across all html/*.html pages */

(function () {
  'use strict';

  var NAV = [
    { id: 'home',     label: 'Overview',     href: './index.html' },
    { id: 'packages', label: 'All Packages', href: './packages.html' },
    { id: 'publish',  label: 'Publish',      href: './publish.html' },
    { id: 'docs',     label: 'Docs',         href: './docs.html' },
    { id: 'security', label: 'Security',     href: './security.html' }
  ];

  function buildHeader(activeId) {
    var hdr = document.getElementById('site-header');
    if (!hdr) return;
    hdr.className = 'topbar';
    hdr.textContent = '';

    var inner = document.createElement('div');
    inner.className = 'topbar-in';

    var brand = document.createElement('a');
    brand.className = 'brand';
    brand.href = './index.html';
    var img = document.createElement('img');
    img.src = '../assets/spid3r.png';
    img.alt = 'Spid3r';
    var bWrap = document.createElement('span');
    var bName = document.createElement('span');
    bName.className = 'brand-name';
    bName.textContent = 'SPKG Registry';
    var bSub = document.createElement('span');
    bSub.className = 'brand-sub';
    bSub.textContent = 'Spid3r Package Registry';
    bWrap.appendChild(bName);
    bWrap.appendChild(bSub);
    brand.appendChild(img);
    brand.appendChild(bWrap);

    var nav = document.createElement('nav');
    nav.className = 'nav-links';
    nav.setAttribute('aria-label', 'Primary');
    NAV.forEach(function (item) {
      var a = document.createElement('a');
      a.className = 'nav-link' + (item.id === activeId ? ' active' : '');
      a.href = item.href;
      var sp = document.createElement('span');
      sp.textContent = item.label;
      a.appendChild(sp);
      nav.appendChild(a);
    });

    var searchBox = document.createElement('form');
    searchBox.className = 'top-search';
    searchBox.setAttribute('role', 'search');
    var inp = document.createElement('input');
    inp.id = 'globalSearchInput';
    inp.type = 'search';
    inp.placeholder = 'Search packages…';
    inp.setAttribute('aria-label', 'Search Spid3r packages');
    var kbd = document.createElement('span');
    kbd.className = 'kbd';
    kbd.textContent = '/';
    searchBox.appendChild(inp);
    searchBox.appendChild(kbd);

    searchBox.addEventListener('submit', function (ev) {
      ev.preventDefault();
      var q = inp.value.trim();
      window.location.href = './packages.html' + (q ? '?q=' + encodeURIComponent(q) : '');
    });

    inner.appendChild(brand);
    inner.appendChild(nav);
    inner.appendChild(searchBox);
    hdr.appendChild(inner);

    document.addEventListener('keydown', function (ev) {
      if (ev.key === '/' && document.activeElement && !/^(INPUT|TEXTAREA|SELECT)$/i.test(document.activeElement.tagName)) {
        ev.preventDefault();
        var localQ = document.getElementById('pkgSearchInput') || document.getElementById('heroSearchInput') || inp;
        localQ.focus();
      }
    });
  }

  function buildFooter() {
    var ftr = document.getElementById('site-footer');
    if (!ftr) return;
    ftr.textContent = '';

    var inner = document.createElement('div');
    inner.className = 'footer-in';

    var left = document.createElement('span');
    left.textContent = 'Spid3r Official Package Registry · Ed25519-signed thin-index for spkm & spkg';

    var links = document.createElement('div');
    links.className = 'footer-links';
    [
      ['catalog.txt', '../packages/catalog.txt', false],
      ['registry.toml', '../packages/registry.toml', false],
      ['registry.pub', '../registry.pub', false],
      ['GitHub Registry', 'https://github.com/spid3r-spkg/spid3r-spkg.github.io', true],
      ['Spid3r Language', 'https://github.com/needyamin/spid3r', true]
    ].forEach(function (pair) {
      var a = document.createElement('a');
      a.href = pair[1];
      a.textContent = pair[0];
      if (pair[2]) { a.target = '_blank'; a.rel = 'noopener noreferrer'; }
      links.appendChild(a);
    });

    inner.appendChild(left);
    inner.appendChild(links);
    ftr.appendChild(inner);

    if (!document.getElementById('toast')) {
      var t = document.createElement('div');
      t.id = 'toast';
      t.setAttribute('role', 'status');
      t.setAttribute('aria-live', 'polite');
      document.body.appendChild(t);
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    var active = document.body.getAttribute('data-page') || 'home';
    buildHeader(active);
    buildFooter();
    if (window.Spid3rRegistry) {
      window.Spid3rRegistry.highlightStaticCodeBlocks();
    }
  });
})();
