/* Security & Trust Center controller */
(function () {
  'use strict';

  var R = window.Spid3rRegistry;
  var NS = 'http://www.w3.org/2000/svg';

  function svg(paths) {
    var el = document.createElementNS(NS, 'svg');
    el.setAttribute('viewBox', '0 0 24 24');
    el.setAttribute('fill', 'none');
    el.setAttribute('stroke', 'currentColor');
    el.setAttribute('stroke-width', '2.4');
    el.setAttribute('stroke-linecap', 'round');
    el.setAttribute('stroke-linejoin', 'round');
    el.setAttribute('aria-hidden', 'true');
    paths.forEach(function (d) {
      var p = document.createElementNS(NS, 'path');
      p.setAttribute('d', d);
      el.appendChild(p);
    });
    return el;
  }

  var ICONS = {
    ok: ['M4.5 12.5 9.5 17.5 19.5 6.5'],
    bad: ['M6 6l12 12', 'M18 6 6 18'],
    warn: ['M12 5v9', 'M12 18h.01'],
    unknown: ['M12 3l7.5 3v5.5c0 4.6-3.1 7.8-7.5 9.5-4.4-1.7-7.5-4.9-7.5-9.5V6L12 3Z']
  };
  var LABELS = {
    verified: ['ok', 'Ed25519 valid'],
    invalid: ['bad', 'Invalid signature'],
    missing: ['warn', 'Not present'],
    signed: ['unknown', 'Signed']
  };

  function renderChain(items) {
    var box = document.getElementById('rootVerifyChain');
    box.textContent = '';
    var allOk = true, anyBad = false;

    items.forEach(function (it, i) {
      var meta = LABELS[it.status] || LABELS.signed;
      var kind = meta[0];
      if (kind !== 'ok') allOk = false;
      if (kind === 'bad') anyBad = true;

      if (i > 0) {
        var arrow = document.createElement('span');
        arrow.className = 'vc-arrow';
        arrow.appendChild(svg(['M4 12h14', 'm13 6 6 6-6 6']));
        box.appendChild(arrow);
      }

      var step = document.createElement('div');
      step.className = 'vc-step ' + kind;

      var ico = document.createElement('span');
      ico.className = 'vc-ico';
      ico.appendChild(svg(ICONS[kind]));
      step.appendChild(ico);

      var txt = document.createElement('span');
      txt.className = 'vc-txt';
      var b = document.createElement('b');
      b.textContent = String(it.label || '').replace(/^packages\//, '');
      var small = document.createElement('small');
      small.textContent = meta[1];
      txt.appendChild(b);
      txt.appendChild(small);
      step.appendChild(txt);

      box.appendChild(step);
    });

    var badge = document.getElementById('secLiveBadge');
    if (anyBad) { badge.className = 'tag bad'; badge.textContent = 'Verification failed'; }
    else if (allOk) { badge.className = 'tag ok'; badge.textContent = 'All signatures verified'; }
    else { badge.className = 'tag blue'; badge.textContent = 'Ed25519 signed'; }
  }

  function renderAdvisories(list) {
    var wrap = document.getElementById('advisoriesWrap');
    wrap.textContent = '';

    if (!list.length) {
      var state = document.createElement('div');
      state.className = 'sec-state';
      var ico = document.createElement('span');
      ico.className = 'sec-state-ico';
      ico.appendChild(svg(['M12 3l7.5 3v5.5c0 4.6-3.1 7.8-7.5 9.5-4.4-1.7-7.5-4.9-7.5-9.5V6L12 3Z', 'm9 12 2.2 2.2L15.5 10']));
      var txt = document.createElement('span');
      var b = document.createElement('b');
      b.textContent = '0 active advisories';
      var small = document.createElement('small');
      small.textContent = 'Every published package is clear right now.';
      txt.appendChild(b);
      txt.appendChild(small);
      state.appendChild(ico);
      state.appendChild(txt);
      wrap.appendChild(state);
      return;
    }

    var tbl = document.createElement('table');
    tbl.className = 'data-table';
    var thead = document.createElement('thead');
    ['ID', 'Package', 'Affected', 'Severity', 'Summary'].forEach(function (h) {
      var th = document.createElement('th');
      th.textContent = h;
      thead.appendChild(th);
    });
    tbl.appendChild(thead);
    var tbody = document.createElement('tbody');
    list.forEach(function (a) {
      var tr = document.createElement('tr');
      [a.id, a.pkg, a.constraint, a.severity.toUpperCase(), a.summary].forEach(function (val) {
        var td = document.createElement('td');
        td.textContent = val;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    tbl.appendChild(tbody);
    var scroller = document.createElement('div');
    scroller.className = 'table-scroll';
    scroller.appendChild(tbl);
    wrap.appendChild(scroller);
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

      renderAdvisories(meta.advisories);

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
