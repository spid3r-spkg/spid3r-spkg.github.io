/* Publish Studio preflight validator + pre-filled GitHub Issue URL builder */
(function () {
  'use strict';

  var R = window.Spid3rRegistry;
  var RESERVED = {
    assets: 1, scripts: 1, docs: 1, api: 1, index: 1, catalog: 1,
    registry: 1, advisories: 1, html: 1
  };
  var existingPkgs = [];

  function addCheck(box, kind, msg) {
    var div = document.createElement('div');
    div.className = 'check-item ' + kind;
    var prefix = kind === 'ok' ? '[PASS] ' : (kind === 'bad' ? '[FAIL] ' : '[WARN] ');
    div.textContent = prefix + msg;
    box.appendChild(div);
  }

  function normRepo(raw) {
    var s = String(raw || '').trim();
    s = s.replace(/^https?:\/\/github\.com\//i, '').replace(/^github\.com\//i, '').replace(/\.git$/i, '').replace(/^\/+|\/+$/g, '');
    return s;
  }

  function validate() {
    var box = document.getElementById('preflightResults');
    var link = document.getElementById('launchIssueLink');
    box.textContent = '';
    link.classList.add('hidden');

    var repo = normRepo(document.getElementById('pubRepo').value);
    var tag = (document.getElementById('pubTag').value || '').trim();
    var subdir = (document.getElementById('pubSubdir').value || '').trim().replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
    var toml = document.getElementById('pubToml').value || '';

    var errors = 0;

    if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repo)) {
      addCheck(box, 'bad', 'GitHub Repository must be in owner/repo format (e.g. yourname/my-pkg).');
      errors++;
    } else {
      addCheck(box, 'ok', 'Repository format valid: ' + repo);
    }

    if (!/^[A-Za-z0-9._+-]{1,128}$/.test(tag) || tag.indexOf('..') !== -1) {
      addCheck(box, 'bad', 'Git Tag is required and must be a clean tag name (e.g. v0.1.0).');
      errors++;
    } else {
      addCheck(box, 'ok', 'Git Tag syntax valid: ' + tag);
    }

    if (subdir && (subdir.indexOf('..') !== -1 || subdir.indexOf(':') !== -1)) {
      addCheck(box, 'bad', 'Subdirectory must be a relative path without ".." or drive letters.');
      errors++;
    }

    if (toml.trim()) {
      var name = R.tomlField(toml, 'name');
      var ver = R.tomlField(toml, 'version');
      var entry = R.tomlField(toml, 'entry');
      var desc = R.tomlField(toml, 'description');
      var lic = R.tomlField(toml, 'license');

      if (!/^[a-z][a-z0-9_-]{0,63}$/.test(name) || RESERVED[name]) {
        addCheck(box, 'bad', 'Invalid or reserved [package].name: "' + name + '" (lowercase letters, digits, _, -).');
        errors++;
      } else {
        addCheck(box, 'ok', '[package].name valid: ' + name);
        var normNew = name.replace(/-/g, '_');
        var collision = existingPkgs.find(function (p) {
          return p.name !== name && p.name.replace(/-/g, '_') === normNew;
        });
        if (collision) {
          addCheck(box, 'bad', 'Name "' + name + '" collides with existing package "' + collision.name + '" (typosquat protection).');
          errors++;
        }
      }

      if (!/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/.test(ver)) {
        addCheck(box, 'bad', '[package].version must be valid SemVer (e.g. 0.1.0), got "' + ver + '".');
        errors++;
      } else {
        addCheck(box, 'ok', '[package].version valid SemVer: ' + ver);
        var existing = existingPkgs.find(function (p) { return p.name === name; });
        if (existing && existing.versions.indexOf(ver) !== -1) {
          addCheck(box, 'bad', name + '@' + ver + ' is already published (releases are immutable — bump version).');
          errors++;
        }
        if (tag) {
          var tagNorm = tag.charAt(0) === 'v' ? tag.slice(1) : tag;
          if (tagNorm !== ver && tag !== (name + '-' + ver) && tag !== (name + '-v' + ver)) {
            addCheck(box, 'bad', 'Tag "' + tag + '" does not match spider.toml version "' + ver + '" (use v' + ver + ' or ' + ver + ').');
            errors++;
          } else {
            addCheck(box, 'ok', 'Git tag "' + tag + '" matches spider.toml version "' + ver + '".');
          }
        }
      }

      if (!entry || entry.indexOf('..') !== -1 || !(entry.indexOf('src/') === 0)) {
        addCheck(box, 'bad', '[package].entry should point to a file inside src/ (e.g. "src/lib.mt" or "src/lib.matrix").');
        errors++;
      } else {
        addCheck(box, 'ok', '[package].entry valid: ' + entry);
      }

      if (!desc) addCheck(box, 'warn', 'Add a concise [package].description so developers can discover your package.');
      if (!lic) addCheck(box, 'warn', 'Add an SPDX [package].license (e.g. "MIT", "Apache-2.0", "GPL-3.0-or-later").');
    }

    if (errors === 0) {
      var issueTitle = '[Publish]: ' + repo + '@' + tag;
      var url = R.REPO_URL + '/issues/new?template=publish.yml' +
        '&title=' + encodeURIComponent(issueTitle) +
        '&repository=' + encodeURIComponent(repo) +
        '&tag=' + encodeURIComponent(tag) +
        (subdir ? '&subdir=' + encodeURIComponent(subdir) : '');
      link.href = url;
      link.classList.remove('hidden');
      R.toast('Preflight passed! Ready to submit.');
    } else {
      R.toast('Fix ' + errors + ' preflight issue(s) before publishing.');
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    document.getElementById('runPreflightBtn').addEventListener('click', validate);
    R.loadRegistryMeta().then(function (m) { existingPkgs = m.packages; }).catch(function () {});
  });
})();
