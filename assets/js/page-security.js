/* Security & Trust Center controller */
(function () {
  'use strict';

  var R = window.Spid3rRegistry;

  function renderChain(items) {
    var box = document.getElementById('rootVerifyChain');
    box.textContent = '';
    var allOk = true, anyBad = false;
    items.forEach(function (it) {
      var row = document.createElement('div');
      row.className = 'vc-row';
      var l = document.createElement('span');
      l.textContent = it.label;
      var t = document.createElement('span');
      if (it.status === 'verified') { t.className = 'tag ok'; t.textContent = 'Ed25519 Valid'; }
      else if (it.status === 'invalid') { t.className = 'tag bad'; t.textContent = 'INVALID'; allOk = false; anyBad = true; }
      else if (it.status === 'missing') { t.className = 'tag warn'; t.textContent = 'Not Present'; allOk = false; }
      else { t.className = 'tag blue'; t.textContent = 'Signed'; allOk = false; }
      row.appendChild(l);
      row.appendChild(t);
      box.appendChild(row);
    });
    var badge = document.getElementById('secLiveBadge');
    if (anyBad) { badge.className = 'tag bad'; badge.textContent = 'Verification Failed'; }
    else if (allOk) { badge.className = 'tag ok'; badge.textContent = 'Registry Signatures Verified'; }
    else { badge.className = 'tag blue'; badge.textContent = 'Ed25519 Signed'; }
  }

  document.addEventListener('DOMContentLoaded', function () {
    R.loadRegistryMeta().then(function (meta) {
      var pk = meta.pubKey || 'unavailable';
      var pkBox = document.getElementById('pubKeyBox');
      pkBox.textContent = '';
      pkBox.appendChild(R.makeCodeBox('registry.pub (Ed25519 32-byte hex)', pk, 'toml'));

      var iniBox = document.getElementById('pinIniBox');
      iniBox.textContent = '';
      iniBox.appendChild(R.makeCodeBox(
        'spid3r.ini',
        '[packages]\nregistry = https://spid3r-spkg.github.io/packages\ntrust_pk = ' + pk + '\n\n# Environment equivalents (CI / SPKM)\n# SPKM_TRUST_PK=' + pk + '\n# SPID3R_VERIFY_ON_RUN=1',
        'toml'
      ));

      var advWrap = document.getElementById('advisoriesWrap');
      advWrap.textContent = '';
      if (!meta.advisories.length) {
        var ok = document.createElement('div');
        ok.className = 'callout';
        ok.textContent = '0 active security advisories across all published packages.';
        advWrap.appendChild(ok);
      } else {
        var tbl = document.createElement('table');
        tbl.className = 'data-table';
        var thead = document.createElement('thead');
        thead.innerHTML = '<tr><th>ID</th><th>Package</th><th>Affected</th><th>Severity</th><th>Summary</th></tr>';
        tbl.appendChild(thead);
        var tbody = document.createElement('tbody');
        meta.advisories.forEach(function (a) {
          var tr = document.createElement('tr');
          [a.id, a.pkg, a.constraint, a.severity.toUpperCase(), a.summary].forEach(function (val) {
            var td = document.createElement('td');
            td.textContent = val;
            tr.appendChild(td);
          });
          tbody.appendChild(tr);
        });
        tbl.appendChild(tbody);
        advWrap.appendChild(tbl);
      }

      var checks = [
        R.verifyEd25519(meta.pubKey, meta.registryTomlRaw, meta.registryTomlSig),
        R.verifyEd25519(meta.pubKey, meta.catalogRaw, meta.catalogSig)
      ];
      if (meta.advisoriesRaw !== null) {
        checks.push(R.verifyEd25519(meta.pubKey, meta.advisoriesRaw, meta.advisoriesSig));
      }
      Promise.all(checks).then(function (res) {
        var items = [
          { label: 'packages/registry.toml.sig', status: res[0] },
          { label: 'packages/catalog.txt.sig', status: res[1] }
        ];
        if (res.length > 2) items.push({ label: 'packages/advisories.txt.sig', status: res[2] });
        renderChain(items);
      });
    });
  });
})();
