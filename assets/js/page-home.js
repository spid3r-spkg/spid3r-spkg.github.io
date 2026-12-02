/* Overview page controller */
(function () {
  'use strict';

  var R = window.Spid3rRegistry;

  document.addEventListener('DOMContentLoaded', function () {
    var form = document.getElementById('heroSearchForm');
    var inp = document.getElementById('heroSearchInput');
    if (form && inp) {
      form.addEventListener('submit', function (ev) {
        ev.preventDefault();
        var q = inp.value.trim();
        window.location.href = './packages.html' + (q ? '?q=' + encodeURIComponent(q) : '');
      });
    }

    R.loadRegistryMeta().then(function (meta) {
      document.getElementById('kpiPkgs').textContent = String(meta.packages.length);
      document.getElementById('kpiVers').textContent = String(meta.totalReleases);
      document.getElementById('kpiAdv').textContent = String(meta.advisories.length);

      var grid = document.getElementById('featuredGrid');
      grid.textContent = '';
      if (!meta.packages.length) {
        var em = document.createElement('div');
        em.className = 'empty';
        em.textContent = 'No packages found in catalog.txt.';
        grid.appendChild(em);
      } else {
        meta.packages.slice(0, 6).forEach(function (pkg) {
          grid.appendChild(R.makePkgCard(pkg));
        });
      }

      Promise.all([
        R.verifyEd25519(meta.pubKey, meta.registryTomlRaw, meta.registryTomlSig),
        R.verifyEd25519(meta.pubKey, meta.catalogRaw, meta.catalogSig)
      ]).then(function (st) {
        var el = document.getElementById('kpiTrust');
        var tag = document.getElementById('heroSigTag');
        if (st[0] === 'verified' && st[1] === 'verified') {
          el.textContent = 'Verified';
          tag.className = 'tag ok';
          tag.textContent = 'Ed25519 Verified Live';
        } else if (st[0] === 'invalid' || st[1] === 'invalid') {
          el.textContent = 'Mismatch!';
          tag.className = 'tag bad';
          tag.textContent = 'Signature Mismatch';
        } else {
          el.textContent = 'Signed';
        }
      });
    }).catch(function () {
      var grid = document.getElementById('featuredGrid');
      grid.textContent = '';
      var em = document.createElement('div');
      em.className = 'empty';
      em.textContent = 'Unable to load packages/catalog.txt (serve over HTTP/HTTPS or GitHub Pages).';
      grid.appendChild(em);
    });
  });
})();
