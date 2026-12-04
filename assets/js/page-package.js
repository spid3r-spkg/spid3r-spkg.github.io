/* Package Detail + Full 4-Artifact Ed25519 Verification Chain controller */
(function () {
  'use strict';

  var R = window.Spid3rRegistry;
  var metaCache = null;

  function setTab(tabName) {
    document.querySelectorAll('.tab-btn').forEach(function (b) {
      b.classList.toggle('active', b.getAttribute('data-tab') === tabName);
    });
    ['readme', 'install', 'versions', 'manifest'].forEach(function (id) {
      document.getElementById('panel-' + id).classList.toggle('hidden', id !== tabName);
    });
  }

  function renderInstallTab(pkg, ver, binNames) {
    var el = document.getElementById('panel-install');
    el.textContent = '';

    var p1 = document.createElement('p');
    p1.textContent = 'Install into your Spid3r project (or global ~/.spkm/global workspace) using spkm, spkm-gui, or spkg:';
    el.appendChild(p1);

    el.appendChild(R.makeCodeBox(
      'SPKM CLI (Self-Hosted Package Manager)',
      'spkm add ' + pkg.name + '\nspkm add ' + pkg.name + '==' + ver + '\nspkm verify && spkm audit',
      'bash'
    ));

    var spkgCmd = 'spkg install ' + pkg.name + '\nspkg install ' + pkg.name + '==' + ver;
    if (binNames.length) {
      spkgCmd += '\n\n# Install global CLI binary (' + binNames.join(', ') + ')\nspkg tool install ' + pkg.name;
    }
    el.appendChild(R.makeCodeBox('spkg CLI (Built-in Toolchain)', spkgCmd, 'bash'));

    el.appendChild(R.makeCodeBox(
      'spider.toml',
      '[dependencies]\n' + pkg.name + ' = { version = "^' + ver + '" }',
      'toml'
    ));

    el.appendChild(R.makeCodeBox(
      'Import in Spid3r (.matrix / .mt)',
      'import "' + pkg.name + '/lib" as ' + pkg.name.replace(/-/g, '_') + ';',
      'matrix'
    ));

    var tip = document.createElement('div');
    tip.className = 'callout blue';
    tip.textContent = 'Desktop GUI tip: Open Spid3r Control Panel → Package Manager (spkm-gui), search "' + pkg.name + '", and click Install.';
    el.appendChild(tip);
  }

  function renderVersionsTab(pkg, activeVer, versions, yankedSet) {
    var el = document.getElementById('panel-versions');
    el.textContent = '';
    var table = document.createElement('table');
    table.className = 'data-table';
    var thead = document.createElement('thead');
    thead.innerHTML = '<tr><th>Version</th><th>Status</th><th>Install Command</th><th></th></tr>';
    table.appendChild(thead);
    var tbody = document.createElement('tbody');

    versions.forEach(function (v) {
      var tr = document.createElement('tr');
      var tdV = document.createElement('td');
      var cV = document.createElement('code');
      cV.textContent = 'v' + v;
      tdV.appendChild(cV);

      var tdS = document.createElement('td');
      var st = document.createElement('span');
      if (yankedSet[v]) {
        st.className = 'tag bad';
        st.textContent = 'YANKED';
      } else if (v === pkg.latest) {
        st.className = 'tag ok';
        st.textContent = 'Latest';
      } else {
        st.className = 'tag';
        st.textContent = 'Published';
      }
      tdS.appendChild(st);

      var tdCmd = document.createElement('td');
      var cmd = 'spkm add ' + pkg.name + '==' + v;
      var chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'cmd-chip';
      chip.textContent = '$ ' + cmd;
      chip.addEventListener('click', function () { R.copyText(cmd, 'Copied: ' + cmd); });
      tdCmd.appendChild(chip);

      var tdAct = document.createElement('td');
      if (v === activeVer) {
        var cur = document.createElement('span');
        cur.className = 'tag blue';
        cur.textContent = 'Viewing';
        tdAct.appendChild(cur);
      } else {
        var link = document.createElement('a');
        link.className = 'btn sm';
        link.href = './package.html?name=' + encodeURIComponent(pkg.name) + '&version=' + encodeURIComponent(v);
        link.textContent = 'Open';
        tdAct.appendChild(link);
      }

      tr.appendChild(tdV);
      tr.appendChild(tdS);
      tr.appendChild(tdCmd);
      tr.appendChild(tdAct);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    el.appendChild(table);
  }

  function renderVerifyChain(results) {
    var box = document.getElementById('verifyChain');
    box.textContent = '';
    var allOk = true;
    var anyBad = false;
    results.forEach(function (item) {
      var row = document.createElement('div');
      row.className = 'vc-row';
      var lbl = document.createElement('span');
      lbl.textContent = item.label;
      var tag = document.createElement('span');
      if (item.status === 'verified') {
        tag.className = 'tag ok';
        tag.textContent = 'Valid';
      } else if (item.status === 'invalid') {
        tag.className = 'tag bad';
        tag.textContent = 'INVALID';
        allOk = false;
        anyBad = true;
      } else if (item.status === 'missing') {
        tag.className = 'tag warn';
        tag.textContent = 'Missing';
        allOk = false;
      } else {
        tag.className = 'tag blue';
        tag.textContent = 'Signed';
        allOk = false;
      }
      row.appendChild(lbl);
      row.appendChild(tag);
      box.appendChild(row);
    });

    var badge = document.getElementById('pkgSigBadge');
    if (anyBad) {
      badge.className = 'tag bad';
      badge.textContent = 'Signature Invalid!';
    } else if (allOk) {
      badge.className = 'tag ok';
      badge.textContent = 'Ed25519 Verified (' + results.length + '/' + results.length + ')';
    } else {
      badge.className = 'tag warn';
      badge.textContent = 'Signed (verify via spkm/spkg)';
    }
  }

  function loadVersion(pkg, ver) {
    var base = R.PKG_BASE + '/' + encodeURIComponent(pkg.name) + '/' + encodeURIComponent(ver) + '/';
    var pkgDir = R.PKG_BASE + '/' + encodeURIComponent(pkg.name) + '/';
    document.title = pkg.name + ' v' + ver + ' — Spid3r Package Registry';
    document.getElementById('metaVersion').textContent = 'v' + ver;
    document.getElementById('metaLicense').textContent = pkg.license || 'Unspecified';
    document.getElementById('metaTargets').textContent = pkg.targets.length ? pkg.targets.join(', ') : 'Universal';

    var rawLinks = document.getElementById('rawLinks');
    rawLinks.textContent = '';
    [
      ['spider.toml', base + 'spider.toml'],
      ['release.toml', base + 'release.toml'],
      ['sha256.txt', base + 'sha256.txt'],
      ['manifest.sha256', base + 'manifest.sha256'],
      ['index.txt', pkgDir + 'index.txt'],
      ['owners.toml', pkgDir + 'owners.toml']
    ].forEach(function (pair) {
      var a = document.createElement('a');
      a.className = 'pill';
      a.href = pair[1];
      a.textContent = pair[0];
      rawLinks.appendChild(a);
    });

    Promise.all([
      R.fetchTextOptional(pkgDir + 'README.md'),
      R.fetchTextOptional(base + 'spider.toml'),
      R.fetchTextOptional(base + 'release.toml'),
      R.fetchTextOptional(base + 'release.toml.sig'),
      R.fetchTextOptional(base + 'sha256.txt'),
      R.fetchTextOptional(base + 'sha256.txt.sig'),
      R.fetchTextOptional(base + 'manifest.sha256'),
      R.fetchTextOptional(base + 'manifest.sha256.sig'),
      R.fetchTextOptional(pkgDir + 'index.txt'),
      R.fetchTextOptional(pkgDir + 'index.txt.sig'),
      R.fetchTextOptional(pkgDir + 'owners.toml'),
      R.fetchTextOptional(pkgDir + 'yanked.txt')
    ]).then(function (r) {
      var readme = r[0], toml = r[1] || '', rel = r[2] || '', relSig = r[3] || '';
      var sha = r[4] || '', shaSig = r[5] || '', msha = r[6] || '', mshaSig = r[7] || '';
      var idx = r[8] || '', idxSig = r[9] || '', owners = r[10] || '', yanked = r[11] || '';

      // README
      var rEl = document.getElementById('panel-readme');
      if (readme && readme.trim()) {
        R.renderMarkdown(rEl, readme);
      } else {
        R.renderMarkdown(rEl, '# `' + pkg.name + '` (v' + ver + ')\n\n' + (pkg.desc || 'Verified Spid3r package.'));
      }

      // Manifest metadata
      var entry = R.tomlField(toml, 'entry') || 'src/lib.matrix';
      var spReq = R.tomlField(toml, 'spid3r') || 'Any';
      var lic = R.tomlField(toml, 'license') || pkg.license || 'Unspecified';
      document.getElementById('metaEntry').textContent = entry;
      document.getElementById('metaSpid3r').textContent = spReq;
      document.getElementById('metaLicense').textContent = lic;
      document.getElementById('metaSha256').textContent = sha.trim() || 'Missing';
      document.getElementById('metaPublisher').textContent = R.tomlField(rel, 'published_by') || '—';
      document.getElementById('metaPublished').textContent = R.tomlField(rel, 'published_at') || '—';

      var srcRepo = R.tomlField(rel, 'source_repo');
      var srcEl = document.getElementById('metaSource');
      srcEl.textContent = '';
      if (srcRepo && srcRepo.indexOf('https://') === 0) {
        var a = document.createElement('a');
        a.href = srcRepo;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = srcRepo.replace('https://github.com/', '');
        srcEl.appendChild(a);
      } else {
        srcEl.textContent = '—';
      }

      var binSec = (toml.split(/^\[bin\]\s*$/m)[1] || '').split(/^\[/m)[0] || '';
      var binNames = binSec.split(/\r?\n/).map(function (l) { return l.trim(); }).filter(function (l) {
        return l && l.charAt(0) !== '#' && l.indexOf('=') !== -1;
      }).map(function (l) { return l.split('=')[0].trim(); }).filter(Boolean);

      renderInstallTab(pkg, ver, binNames);

      // Yanks & Advisories
      var yankedSet = {};
      yanked.split(/\r?\n/).forEach(function (l) {
        var t = l.trim();
        if (t && t.charAt(0) !== '#') yankedSet[t] = true;
      });
      var pkgAdvs = (metaCache ? metaCache.advisories : []).filter(function (a) { return a.pkg === pkg.name; });
      var alertEl = document.getElementById('pkgAlert');
      if (yankedSet[ver]) {
        alertEl.classList.remove('hidden');
        alertEl.textContent = 'WARNING: Version v' + ver + ' has been YANKED by its maintainers. Upgrade to another version.';
      } else if (pkgAdvs.length) {
        alertEl.classList.remove('hidden');
        alertEl.textContent = 'Security Advisory (' + pkgAdvs[0].id + '): ' + pkgAdvs[0].summary + ' (affected: ' + pkgAdvs[0].constraint + ')';
      } else {
        alertEl.classList.add('hidden');
      }

      var versions = idx.split(/\r?\n/).map(function (s) { return s.trim(); }).filter(function (s) {
        return s && s.charAt(0) !== '#';
      });
      if (!versions.length) versions = pkg.versions.slice();
      versions.sort(R.cmpSemverDesc);
      renderVersionsTab(pkg, ver, versions, yankedSet);

      // Manifest tab
      var mEl = document.getElementById('panel-manifest');
      mEl.textContent = '';
      mEl.appendChild(R.makeCodeBox('spider.toml', toml || '# unavailable', 'toml'));
      if (rel) mEl.appendChild(R.makeCodeBox('release.toml', rel, 'toml'));
      if (owners) mEl.appendChild(R.makeCodeBox('owners.toml', owners, 'toml'));

      // Full 4-artifact Ed25519 verification chain
      var pk = metaCache ? metaCache.pubKey : '';
      Promise.all([
        R.verifyEd25519(pk, sha, shaSig),
        R.verifyEd25519(pk, msha, mshaSig),
        R.verifyEd25519(pk, rel, relSig),
        R.verifyEd25519(pk, idx, idxSig)
      ]).then(function (st) {
        renderVerifyChain([
          { label: 'sha256.txt.sig', status: st[0] },
          { label: 'manifest.sha256.sig', status: st[1] },
          { label: 'release.toml.sig', status: st[2] },
          { label: 'index.txt.sig', status: st[3] }
        ]);
      });
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    document.querySelectorAll('.tab-btn').forEach(function (b) {
      b.addEventListener('click', function () { setTab(b.getAttribute('data-tab')); });
    });

    var params = new URLSearchParams(window.location.search);
    var pkgName = (params.get('name') || '').trim();
    var reqVer = (params.get('version') || '').trim();

    R.loadRegistryMeta().then(function (meta) {
      metaCache = meta;
      var pkg = meta.packages.find(function (p) { return p.name === pkgName; }) || meta.packages[0];
      if (!pkg) {
        document.getElementById('pkgTitle').textContent = 'Package not found';
        return;
      }
      var ver = (reqVer && pkg.versions.indexOf(reqVer) !== -1) ? reqVer : pkg.latest;
      var iconSlot = document.getElementById('pkgIconSlot');
      if (iconSlot) {
        iconSlot.textContent = '';
        iconSlot.appendChild(R.makePkgIconEl(pkg, 'lg'));
      }
      document.getElementById('pkgTitle').textContent = pkg.name;
      document.getElementById('pkgDesc').textContent = pkg.desc || '';

      var sel = document.getElementById('versionSelect');
      sel.textContent = '';
      pkg.versions.forEach(function (v) {
        var opt = document.createElement('option');
        opt.value = v;
        opt.textContent = 'v' + v;
        if (v === ver) opt.selected = true;
        sel.appendChild(opt);
      });
      sel.addEventListener('change', function () {
        var next = sel.value;
        try {
          window.history.replaceState(null, '', './package.html?name=' + encodeURIComponent(pkg.name) + '&version=' + encodeURIComponent(next));
        } catch (e) {}
        loadVersion(pkg, next);
      });

      loadVersion(pkg, ver);
    });
  });
})();
