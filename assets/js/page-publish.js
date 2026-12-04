/* Publish Studio — live preview, visual preflight, and pre-filled GitHub Issue builder */
(function () {
  'use strict';

  var R = window.Spid3rRegistry;
  var NS = 'http://www.w3.org/2000/svg';
  var RESERVED = {
    assets: 1, scripts: 1, docs: 1, api: 1, index: 1, catalog: 1,
    registry: 1, advisories: 1, html: 1
  };
  var existingPkgs = [];
  var liveTimer = null;

  /* ---- DOM helpers (textContent only, CSP-safe) ---- */
  function icon(kind) {
    var svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '2.4');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true');
    var paths = kind === 'ok'
      ? ['M4.5 12.5 9.5 17.5 19.5 6.5']
      : (kind === 'bad' ? ['M6 6l12 12', 'M18 6 6 18'] : ['M12 5v9', 'M12 18h.01']);
    paths.forEach(function (d) {
      var p = document.createElementNS(NS, 'path');
      p.setAttribute('d', d);
      svg.appendChild(p);
    });
    return svg;
  }

  function addCheck(box, kind, msg) {
    var div = document.createElement('div');
    div.className = 'check-item ' + kind;
    div.appendChild(icon(kind));
    var span = document.createElement('span');
    span.textContent = msg;
    div.appendChild(span);
    box.appendChild(div);
  }

  function setStatus(kind, text) {
    var el = document.getElementById('pubStatus');
    if (!el) return;
    el.className = 'pub-status' + (kind ? ' ' + kind : '');
    el.textContent = text;
  }

  function setText(id, val) {
    var el = document.getElementById(id);
    if (el) el.textContent = val;
  }

  function normRepo(raw) {
    var s = String(raw || '').trim();
    s = s.replace(/^https?:\/\/github\.com\//i, '').replace(/^github\.com\//i, '').replace(/\.git$/i, '').replace(/^\/+|\/+$/g, '');
    return s;
  }

  function val(id) {
    var el = document.getElementById(id);
    return el ? el.value : '';
  }

  /* ---- Live preview of the catalog card ---- */
  function updatePreview() {
    var toml = val('pubToml');
    var repo = normRepo(val('pubRepo'));
    var tag = String(val('pubTag') || '').trim();

    var name = R.tomlField(toml, 'name') || repo.split('/')[1] || 'your-package';
    var ver = R.tomlField(toml, 'version') || tag.replace(/^v/i, '') || '0.1.0';
    var desc = R.tomlField(toml, 'description') || 'Your one-line summary appears here.';
    var lic = R.tomlField(toml, 'license') || 'MIT';
    var targets = R.tomlArray(toml, 'targets');

    setText('pubPvName', name);
    setText('pubPvVer', 'v' + ver);
    setText('pubPvDesc', desc);
    setText('pubPvLic', lic);
    setText('pubPvTargets', targets.length ? targets.length + ' targets' : 'all targets');
    setText('pubPvTile', (name.charAt(0) || 'p').toUpperCase());
  }

  /* ---- Preflight: build the check list, return error count ---- */
  function runChecks() {
    var checks = [];
    var repo = normRepo(val('pubRepo'));
    var tag = String(val('pubTag') || '').trim();
    var subdir = String(val('pubSubdir') || '').trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
    var toml = val('pubToml');

    if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repo)) {
      checks.push(['bad', 'Repository must look like owner/repo.']);
    } else {
      checks.push(['ok', 'Repository: ' + repo]);
    }

    if (!/^[A-Za-z0-9._+-]{1,128}$/.test(tag) || tag.indexOf('..') !== -1) {
      checks.push(['bad', 'Add a release tag, for example v0.1.0.']);
    } else {
      checks.push(['ok', 'Tag: ' + tag]);
    }

    if (subdir && (subdir.indexOf('..') !== -1 || subdir.indexOf(':') !== -1)) {
      checks.push(['bad', 'Subdirectory must be a relative path (no ".." or drive letters).']);
    }

    if (toml.trim()) {
      var name = R.tomlField(toml, 'name');
      var ver = R.tomlField(toml, 'version');
      var entry = R.tomlField(toml, 'entry');
      var desc = R.tomlField(toml, 'description');
      var lic = R.tomlField(toml, 'license');
      var iconRel = R.tomlField(toml, 'icon');

      if (!/^[a-z][a-z0-9_-]{0,63}$/.test(name) || RESERVED[name]) {
        checks.push(['bad', 'Invalid or reserved package name: "' + name + '".']);
      } else {
        checks.push(['ok', 'Package name: ' + name]);
        var normNew = name.replace(/-/g, '_');
        var collision = existingPkgs.find(function (p) {
          return p.name !== name && p.name.replace(/-/g, '_') === normNew;
        });
        if (collision) {
          checks.push(['bad', 'Name collides with existing package "' + collision.name + '".']);
        }
      }

      if (!/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/.test(ver)) {
        checks.push(['bad', 'Version must be SemVer, for example 0.1.0 (got "' + ver + '").']);
      } else {
        checks.push(['ok', 'Version: ' + ver]);
        var existing = existingPkgs.find(function (p) { return p.name === name; });
        if (existing && existing.versions.indexOf(ver) !== -1) {
          checks.push(['bad', name + '@' + ver + ' is already published — bump the version.']);
        }
        if (tag) {
          var tagNorm = tag.charAt(0).toLowerCase() === 'v' ? tag.slice(1) : tag;
          if (tagNorm !== ver && tag !== (name + '-' + ver) && tag !== (name + '-v' + ver)) {
            checks.push(['bad', 'Tag "' + tag + '" does not match version "' + ver + '".']);
          } else {
            checks.push(['ok', 'Tag matches version.']);
          }
        }
      }

      if (!entry || entry.indexOf('..') !== -1 || entry.indexOf('src/') !== 0) {
        checks.push(['bad', 'entry must point inside src/, for example src/lib.mt.']);
      } else {
        checks.push(['ok', 'Entry point: ' + entry]);
      }

      if (iconRel) {
        if (/\.(png|jpe?g|webp|gif)$/i.test(iconRel)) {
          checks.push(['ok', 'Package icon: ' + iconRel]);
        } else {
          checks.push(['bad', 'icon must be a raster file (.png, .jpg, .webp, .gif) — SVG is rejected.']);
        }
      }

      if (!desc) checks.push(['warn', 'Add a description so developers can find your package.']);
      if (!lic) checks.push(['warn', 'Add an SPDX license, for example MIT.']);
    }

    return checks;
  }

  function countErrors(checks) {
    return checks.filter(function (c) { return c[0] === 'bad'; }).length;
  }

  function issueUrl() {
    var repo = normRepo(val('pubRepo'));
    var tag = String(val('pubTag') || '').trim();
    var subdir = String(val('pubSubdir') || '').trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
    return R.REPO_URL + '/issues/new?template=publish.yml' +
      '&title=' + encodeURIComponent('[Publish]: ' + repo + '@' + tag) +
      '&repository=' + encodeURIComponent(repo) +
      '&tag=' + encodeURIComponent(tag) +
      (subdir ? '&subdir=' + encodeURIComponent(subdir) : '');
  }

  function syncStatus(checks) {
    var errors = countErrors(checks);
    var link = document.getElementById('launchIssueLink');
    var repo = normRepo(val('pubRepo'));
    var tag = String(val('pubTag') || '').trim();

    if (!repo && !tag) {
      setStatus('', 'Not checked yet');
      link.classList.add('hidden');
      return errors;
    }
    if (errors === 0) {
      setStatus('ready', 'Ready to submit');
      link.href = issueUrl();
      link.classList.remove('hidden');
    } else {
      setStatus('bad', errors + (errors === 1 ? ' issue to fix' : ' issues to fix'));
      link.classList.add('hidden');
    }
    return errors;
  }

  function validate(render) {
    var checks = runChecks();
    var errors = syncStatus(checks);

    if (render) {
      var box = document.getElementById('preflightResults');
      box.textContent = '';
      checks.forEach(function (c) { addCheck(box, c[0], c[1]); });
      if (errors === 0) R.toast('Preflight passed — ready to submit.');
      else R.toast('Fix ' + errors + ' issue(s) before publishing.');
    }
  }

  function liveUpdate() {
    updatePreview();
    clearTimeout(liveTimer);
    liveTimer = setTimeout(function () { validate(false); }, 220);
  }

  document.addEventListener('DOMContentLoaded', function () {
    ['pubRepo', 'pubTag', 'pubSubdir', 'pubToml'].forEach(function (id) {
      var el = document.getElementById(id);
      if (!el) return;
      el.addEventListener('input', liveUpdate);
      el.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' && id !== 'pubToml') {
          e.preventDefault();
          validate(true);
        }
      });
    });

    document.getElementById('runPreflightBtn').addEventListener('click', function () {
      validate(true);
    });

    var chip = document.getElementById('tagChip');
    if (chip) {
      chip.addEventListener('click', function () {
        R.copyText(chip.getAttribute('data-cmd') || chip.textContent, 'Command copied');
      });
    }

    updatePreview();
    R.loadRegistryMeta().then(function (m) {
      existingPkgs = m.packages || [];
      validate(false);
    }).catch(function () {});
  });
})();
