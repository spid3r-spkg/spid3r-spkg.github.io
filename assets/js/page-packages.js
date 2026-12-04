/* All Packages browser controller */
(function () {
  'use strict';

  var R = window.Spid3rRegistry;
  var allPackages = [];
  var activeCat = '';
  var listMode = false;

  function emptyState(msg) {
    var wrap = document.createElement('div');
    wrap.className = 'empty';
    var ico = document.createElement('div');
    ico.className = 'empty-ico';
    var svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '1.6');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true');
    [['circle', { cx: '11', cy: '11', r: '7' }], ['path', { d: 'm20 20-3.5-3.5' }]].forEach(function (spec) {
      var el = document.createElementNS('http://www.w3.org/2000/svg', spec[0]);
      Object.keys(spec[1]).forEach(function (k) { el.setAttribute(k, spec[1][k]); });
      svg.appendChild(el);
    });
    ico.appendChild(svg);
    var txt = document.createElement('div');
    txt.textContent = msg;
    wrap.appendChild(ico);
    wrap.appendChild(txt);
    return wrap;
  }

  function render() {
    var q = (document.getElementById('pkgSearchInput').value || '').trim().toLowerCase();
    var target = document.getElementById('targetFilter').value;
    var lic = document.getElementById('licenseFilter').value;
    var sort = document.getElementById('sortSelect').value;

    var rows = allPackages.filter(function (p) {
      if (activeCat && p.categories.indexOf(activeCat) === -1) return false;
      if (target && p.targets.indexOf(target) === -1) return false;
      if (lic && p.license !== lic) return false;
      if (q) {
        var hay = (p.name + ' ' + p.desc + ' ' + p.categories.join(' ') + ' ' + p.license).toLowerCase();
        if (hay.indexOf(q) === -1) return false;
      }
      return true;
    });

    rows.sort(function (a, b) {
      if (sort === 'releases') return (b.versions.length - a.versions.length) || a.name.localeCompare(b.name);
      if (sort === 'latest') return R.cmpSemverDesc(a.latest, b.latest) || a.name.localeCompare(b.name);
      return a.name.localeCompare(b.name);
    });

    var totalReleases = allPackages.reduce(function (n, p) { return n + p.versions.length; }, 0);
    document.getElementById('pkgSummary').textContent =
      rows.length === allPackages.length
        ? allPackages.length + ' packages · ' + totalReleases + ' releases · Ed25519 signed'
        : 'Showing ' + rows.length + ' of ' + allPackages.length + ' packages';

    var grid = document.getElementById('allPkgGrid');
    grid.className = 'pkg-grid' + (listMode ? ' list-mode' : '');
    grid.textContent = '';

    if (!rows.length) {
      grid.appendChild(emptyState('No packages match these filters.'));
      return;
    }
    rows.forEach(function (pkg) { grid.appendChild(R.makePkgCard(pkg)); });
  }

  function renderPills() {
    var cats = {};
    allPackages.forEach(function (p) {
      p.categories.forEach(function (c) { cats[c] = (cats[c] || 0) + 1; });
    });
    var wrap = document.getElementById('categoryPills');
    wrap.textContent = '';

    function addPill(label, val) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'pill' + (activeCat === val ? ' active' : '');
      b.textContent = label;
      b.addEventListener('click', function () {
        activeCat = val;
        renderPills();
        render();
      });
      wrap.appendChild(b);
    }

    addPill('All (' + allPackages.length + ')', '');
    Object.keys(cats).sort().forEach(function (c) {
      addPill(c + ' (' + cats[c] + ')', c);
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    var params = new URLSearchParams(window.location.search);
    if (params.get('q')) document.getElementById('pkgSearchInput').value = params.get('q');
    if (params.get('cat')) activeCat = params.get('cat');
    if (params.get('target')) document.getElementById('targetFilter').value = params.get('target');

    document.getElementById('pkgSearchInput').addEventListener('input', render);
    document.getElementById('targetFilter').addEventListener('change', render);
    document.getElementById('licenseFilter').addEventListener('change', render);
    document.getElementById('sortSelect').addEventListener('change', render);
    document.getElementById('clearFiltersBtn').addEventListener('click', function () {
      document.getElementById('pkgSearchInput').value = '';
      document.getElementById('targetFilter').value = '';
      document.getElementById('licenseFilter').value = '';
      document.getElementById('sortSelect').value = 'name';
      activeCat = '';
      renderPills();
      render();
    });
    var toggleBtn = document.getElementById('viewToggleBtn');
    toggleBtn.addEventListener('click', function () {
      listMode = !listMode;
      toggleBtn.textContent = listMode ? 'Grid view' : 'List view';
      render();
    });

    R.loadRegistryMeta().then(function (meta) {
      allPackages = meta.packages;
      var lics = {};
      allPackages.forEach(function (p) { if (p.license) lics[p.license] = true; });
      var sel = document.getElementById('licenseFilter');
      Object.keys(lics).sort().forEach(function (l) {
        var opt = document.createElement('option');
        opt.value = l;
        opt.textContent = l;
        sel.appendChild(opt);
      });
      renderPills();
      render();
    }).catch(function () {
      document.getElementById('pkgSummary').textContent = 'Catalog unavailable';
      var grid = document.getElementById('allPkgGrid');
      grid.textContent = '';
      grid.appendChild(emptyState('Unable to load packages/catalog.txt.'));
    });
  });
})();
