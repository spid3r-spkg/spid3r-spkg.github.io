/* Spid3r Package Registry — Shared Core Client, Ed25519 Verifier & Safe DOM Renderer
   Zero dependencies · strict textContent-only DOM construction · CSP script-src 'self' safe. */

(function (global) {
  'use strict';

  var PKG_BASE = '../packages';
  var REPO_URL = 'https://github.com/spid3r-spkg/spid3r-spkg.github.io';
  var SPID3R_REPO = 'https://github.com/needyamin/spid3r';
  var CACHE_PREFIX = 'spid3r_reg_cache_v1:';
  var ICON_REL_RE = /^[a-z][a-z0-9_-]{0,63}\/icon\.(png|jpe?g|webp|gif)$/;

  function cacheGet(key) {
    try { return global.localStorage ? global.localStorage.getItem(CACHE_PREFIX + key) : null; } catch (e) { return null; }
  }

  function cacheSet(key, val) {
    try { if (global.localStorage && typeof val === 'string') global.localStorage.setItem(CACHE_PREFIX + key, val); } catch (e) {}
  }

  function sanitizeIconRel(raw) {
    var s = String(raw || '').trim();
    return ICON_REL_RE.test(s) ? s : '';
  }

  function makeDefaultPkgSvg() {
    var ns = 'http://www.w3.org/2000/svg';
    var svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '1.8');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('class', 'pkg-icon-svg');
    var p1 = document.createElementNS(ns, 'path');
    p1.setAttribute('d', 'M12 2L2 7l10 5 10-5-10-5z');
    var p2 = document.createElementNS(ns, 'path');
    p2.setAttribute('d', 'M2 17l10 5 10-5');
    var p3 = document.createElementNS(ns, 'path');
    p3.setAttribute('d', 'M2 12l10 5 10-5');
    svg.appendChild(p1);
    svg.appendChild(p2);
    svg.appendChild(p3);
    return svg;
  }

  function makePkgIconEl(pkg, sizeClass) {
    var box = document.createElement('span');
    box.className = 'pkg-icon-box' + (sizeClass ? ' ' + sizeClass : '');
    var rel = sanitizeIconRel(pkg && pkg.icon);
    if (rel) {
      box.classList.add('has-img');
      var img = document.createElement('img');
      img.className = 'pkg-icon-img';
      img.alt = '';
      img.loading = 'lazy';
      img.decoding = 'async';
      img.src = PKG_BASE + '/' + rel;
      img.addEventListener('error', function () {
        box.classList.remove('has-img');
        box.textContent = '';
        box.appendChild(makeDefaultPkgSvg());
      });
      box.appendChild(img);
    } else {
      box.appendChild(makeDefaultPkgSvg());
    }
    return box;
  }

  function toast(msg) {
    var el = document.getElementById('toast');
    if (!el) return;
    el.textContent = String(msg || '');
    el.classList.add('show');
    clearTimeout(el._timer);
    el._timer = setTimeout(function () { el.classList.remove('show'); }, 2600);
  }

  function copyText(text, label) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () {
        toast(label || 'Copied to clipboard');
      }).catch(function () {
        toast('Copy unavailable — select text manually');
      });
    } else {
      toast('Copy unavailable — select text manually');
    }
  }

  /* ---- Semver & TOML helpers ---- */
  function parseSemver(v) {
    var m = String(v || '').trim().match(/^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?/);
    if (!m) return [0, 0, 0, 0, String(v || '')];
    return [parseInt(m[1], 10), parseInt(m[2], 10), parseInt(m[3], 10), m[4] ? 0 : 1, m[4] || ''];
  }

  function cmpSemverDesc(a, b) {
    var pa = parseSemver(a), pb = parseSemver(b);
    for (var i = 0; i < 4; i++) {
      if (pa[i] !== pb[i]) return pb[i] - pa[i];
    }
    return pa[4] < pb[4] ? 1 : (pa[4] > pb[4] ? -1 : 0);
  }

  function tomlField(text, key) {
    var re = new RegExp('^' + key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\s*=\\s*"([^"]*)"', 'm');
    var m = String(text || '').match(re);
    return m ? m[1] : '';
  }

  function tomlArray(text, key) {
    var re = new RegExp('^' + key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\s*=\\s*\\[([^\\]]*)\\]', 'm');
    var m = String(text || '').match(re);
    if (!m) return [];
    var out = [];
    var reItem = /"([^"]+)"/g;
    var hit;
    while ((hit = reItem.exec(m[1])) !== null) out.push(hit[1]);
    return out;
  }

  /* ---- Thin-Index Data Fetchers ---- */
  function fetchText(path) {
    return fetch(path, { cache: 'no-cache' }).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.text();
    });
  }

  function fetchTextOptional(path) {
    return fetch(path, { cache: 'no-cache' })
      .then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.text().then(function (txt) {
          cacheSet(path, txt);
          return txt;
        });
      })
      .catch(function () {
        var cached = cacheGet(path);
        return cached !== null ? cached : null;
      });
  }

  function parseCatalog(text) {
    var totalReleases = 0;
    var packages = String(text || '').split(/\r?\n/).filter(function (line) {
      var t = line.trim();
      return t && t.charAt(0) !== '#';
    }).map(function (line) {
      var cols = line.split('\t');
      var vers = (cols[2] || cols[1] || '').split(',').map(function (s) { return s.trim(); }).filter(Boolean);
      totalReleases += vers.length || 1;
      return {
        name: (cols[0] || '').trim(),
        latest: (cols[1] || '').trim(),
        versions: vers.sort(cmpSemverDesc),
        desc: (cols[3] || '').trim(),
        categories: (cols[4] || '').split(',').map(function (s) { return s.trim(); }).filter(Boolean),
        targets: (cols[5] || '').split(',').map(function (s) { return s.trim(); }).filter(Boolean),
        license: (cols[6] || '').trim(),
        icon: sanitizeIconRel(cols[7] || '')
      };
    }).filter(function (p) { return !!p.name; });
    return { packages: packages, totalReleases: totalReleases };
  }

  function parseAdvisories(text) {
    if (!text) return [];
    return String(text).split(/\r?\n/).filter(function (l) {
      var t = l.trim();
      return t && t.charAt(0) !== '#';
    }).map(function (l) {
      var c = l.split('\t');
      return {
        pkg: (c[0] || '').trim(),
        constraint: (c[1] || '').trim(),
        severity: (c[2] || 'medium').trim().toLowerCase(),
        id: (c[3] || '').trim(),
        summary: (c[4] || '').trim()
      };
    }).filter(function (a) { return !!a.pkg; });
  }

  function loadRegistryMeta() {
    return Promise.all([
      fetchTextOptional(PKG_BASE + '/registry.toml'),
      fetchTextOptional(PKG_BASE + '/registry.toml.sig'),
      fetchTextOptional(PKG_BASE + '/registry.pub'),
      fetchTextOptional(PKG_BASE + '/catalog.txt'),
      fetchTextOptional(PKG_BASE + '/catalog.txt.sig'),
      fetchTextOptional(PKG_BASE + '/advisories.txt'),
      fetchTextOptional(PKG_BASE + '/advisories.txt.sig')
    ]).then(function (r) {
      var regToml = r[0] || '';
      var pubHex = (r[2] || tomlField(regToml, 'public_key') || '').trim().toLowerCase();
      var parsed = parseCatalog(r[3] || '');
      return {
        name: tomlField(regToml, 'name') || 'Spid3r Official Package Registry',
        apiVersion: tomlField(regToml, 'api_version') || '1',
        url: tomlField(regToml, 'url') || 'https://spid3r-spkg.github.io/packages',
        pubKey: pubHex,
        registryTomlRaw: regToml,
        registryTomlSig: (r[1] || '').trim(),
        catalogRaw: r[3] || '',
        catalogSig: (r[4] || '').trim(),
        packages: parsed.packages,
        totalReleases: parsed.totalReleases,
        advisoriesRaw: r[5],
        advisoriesSig: (r[6] || '').trim(),
        advisories: parseAdvisories(r[5])
      };
    });
  }

  /* ---- WebCrypto Ed25519 Verification ---- */
  function hexToBytes(hex) {
    var clean = String(hex || '').trim();
    if (!clean || clean.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(clean)) return null;
    var out = new Uint8Array(clean.length / 2);
    for (var i = 0; i < out.length; i++) {
      out[i] = parseInt(clean.substr(i * 2, 2), 16);
    }
    return out;
  }

  function verifyEd25519(pubHex, rawText, sigHex) {
    if (!pubHex || !sigHex || rawText === null || rawText === undefined) {
      return Promise.resolve('missing');
    }
    var pubBytes = hexToBytes(pubHex);
    var sigBytes = hexToBytes(sigHex);
    if (!pubBytes || pubBytes.length !== 32 || !sigBytes || sigBytes.length !== 64) {
      return Promise.resolve('invalid');
    }
    if (!global.crypto || !global.crypto.subtle) {
      return Promise.resolve('unsupported');
    }
    var dataBytes = new TextEncoder().encode(rawText);
    return global.crypto.subtle.importKey('raw', pubBytes, { name: 'Ed25519' }, false, ['verify'])
      .then(function (key) {
        return global.crypto.subtle.verify({ name: 'Ed25519' }, key, sigBytes, dataBytes);
      })
      .then(function (ok) { return ok ? 'verified' : 'invalid'; })
      .catch(function () { return 'unsupported'; });
  }

  /* ---- Zero-Dependency DOM Syntax Highlighter ---- */
  function addTok(parent, text, cls) {
    if (!text) return;
    if (!cls) {
      parent.appendChild(document.createTextNode(text));
      return;
    }
    var sp = document.createElement('span');
    sp.className = 'tok-' + cls;
    sp.textContent = text;
    parent.appendChild(sp);
  }

  function detectLang(raw, hint) {
    var h = String(hint || '').trim().toLowerCase();
    if (h === 'toml' || h === 'ini') return 'toml';
    if (h === 'matrix' || h === 'spid3r' || h === 'mt') return 'matrix';
    if (h === 'bash' || h === 'sh' || h === 'shell' || h === 'console' || h === 'cli') return 'bash';
    var s = String(raw || '').trim();
    if (/^\[[a-zA-Z0-9_.-]+\]/m.test(s) || /^[a-zA-Z0-9_-]+\s*=\s*["{\[]/m.test(s)) return 'toml';
    if (/\b(fn|let|const|public|import|return|if|elif|else|while|for)\b/.test(s)) return 'matrix';
    return 'bash';
  }

  function highlightBash(el, line) {
    var cIdx = line.indexOf('#');
    var body = cIdx >= 0 ? line.slice(0, cIdx) : line;
    var comment = cIdx >= 0 ? line.slice(cIdx) : '';
    var re = /("(?:\\.|[^"])*"|'(?:\\.|[^'])*'|[A-Z][A-Z0-9_]*=|--?[a-zA-Z0-9_-]+|\b(?:spkm|spkm-gui|spkg|spid3r|spid3r-control|sp|git|curl|python3?|node|gh)\b|==|[<>|&;])/g;
    var last = 0, m;
    while ((m = re.exec(body)) !== null) {
      if (m.index > last) addTok(el, body.slice(last, m.index), '');
      var t = m[0];
      if (t.charAt(0) === '"' || t.charAt(0) === "'") addTok(el, t, 'string');
      else if (t.charAt(t.length - 1) === '=') addTok(el, t, 'var');
      else if (t.charAt(0) === '-') addTok(el, t, 'flag');
      else if (t === '==' || t.length === 1) addTok(el, t, 'op');
      else addTok(el, t, 'cmd');
      last = re.lastIndex;
    }
    if (last < body.length) addTok(el, body.slice(last), '');
    if (comment) addTok(el, comment, 'comment');
  }

  function highlightToml(el, line) {
    var tr = line.trim();
    if (tr.charAt(0) === '#') { addTok(el, line, 'comment'); return; }
    if (/^\s*\[[^\]]+\]\s*$/.test(line)) { addTok(el, line, 'sec'); return; }
    var eq = line.indexOf('=');
    if (eq > 0) {
      addTok(el, line.slice(0, eq), 'key');
      addTok(el, '=', 'op');
      var rhs = line.slice(eq + 1);
      var re = /("(?:\\.|[^"])*"|\b(?:true|false)\b|\b\d+(?:\.\d+)?\b|#.*$)/g;
      var last = 0, m;
      while ((m = re.exec(rhs)) !== null) {
        if (m.index > last) addTok(el, rhs.slice(last, m.index), '');
        var t = m[0];
        if (t.charAt(0) === '"') addTok(el, t, 'string');
        else if (t.charAt(0) === '#') addTok(el, t, 'comment');
        else if (t === 'true' || t === 'false') addTok(el, t, 'kw');
        else addTok(el, t, 'num');
        last = re.lastIndex;
      }
      if (last < rhs.length) addTok(el, rhs.slice(last), '');
      return;
    }
    addTok(el, line, '');
  }

  function highlightMatrix(el, line) {
    var re = /(\/\/.*$|"(?:\\.|[^"])*"|'(?:\\.|[^'])*'|\b(?:public|private|fn|let|const|import|as|from|return|if|elif|else|while|for|in|try|catch|throw|class|new|true|false|null|and|or|not)\b|\b(?:string|int|float|bool|list|map|ok|err|some|none)\b|\b\d+(?:\.\d+)?\b|\b[a-zA-Z_][a-zA-Z0-9_]*(?=\s*\())/g;
    var last = 0, m;
    while ((m = re.exec(line)) !== null) {
      if (m.index > last) addTok(el, line.slice(last, m.index), '');
      var t = m[0];
      if (t.indexOf('//') === 0) addTok(el, t, 'comment');
      else if (t.charAt(0) === '"' || t.charAt(0) === "'") addTok(el, t, 'string');
      else if (/^\d/.test(t)) addTok(el, t, 'num');
      else if (/^(string|int|float|bool|list|map|ok|err|some|none)$/.test(t)) addTok(el, t, 'cmd');
      else if (/^(public|private|fn|let|const|import|as|from|return|if|elif|else|while|for|in|try|catch|throw|class|new|true|false|null|and|or|not)$/.test(t)) addTok(el, t, 'kw');
      else addTok(el, t, 'fn');
      last = re.lastIndex;
    }
    if (last < line.length) addTok(el, line.slice(last), '');
  }

  function highlightCode(codeEl, rawText, lang) {
    codeEl.textContent = '';
    var mode = detectLang(rawText, lang);
    var lines = String(rawText || '').replace(/\r\n/g, '\n').split('\n');
    for (var i = 0; i < lines.length; i++) {
      if (i > 0) codeEl.appendChild(document.createTextNode('\n'));
      if (mode === 'toml') highlightToml(codeEl, lines[i]);
      else if (mode === 'matrix') highlightMatrix(codeEl, lines[i]);
      else highlightBash(codeEl, lines[i]);
    }
  }

  function makeCodeBox(title, codeText, lang) {
    var box = document.createElement('div');
    box.className = 'code-box';
    var head = document.createElement('div');
    head.className = 'code-box-head';
    var sp = document.createElement('span');
    sp.textContent = title || lang || 'code';
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-btn';
    btn.textContent = 'Copy';
    btn.addEventListener('click', function () { copyText(codeText, 'Copied ' + (title || 'snippet')); });
    head.appendChild(sp);
    head.appendChild(btn);
    var pre = document.createElement('pre');
    var code = document.createElement('code');
    highlightCode(code, codeText, lang);
    pre.appendChild(code);
    box.appendChild(head);
    box.appendChild(pre);
    return box;
  }

  /* ---- Strict DOM-Only Safe Markdown Renderer ---- */
  function safeUrl(raw) {
    var s = String(raw || '').trim();
    if (!s) return null;
    if (s.charAt(0) === '#') return s;
    try {
      var u = new URL(s);
      if (u.protocol === 'https:' || u.protocol === 'http:') return s;
    } catch (e) {}
    return null;
  }

  function appendInlineMd(parent, text) {
    var s = String(text || '');
    var idx = 0;
    var re = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))/g;
    var m;
    while ((m = re.exec(s)) !== null) {
      if (m.index > idx) parent.appendChild(document.createTextNode(s.slice(idx, m.index)));
      var tok = m[0];
      if (tok.charAt(0) === '`') {
        var c = document.createElement('code');
        c.textContent = tok.slice(1, -1);
        parent.appendChild(c);
      } else if (tok.indexOf('**') === 0) {
        var st = document.createElement('strong');
        st.textContent = tok.slice(2, -2);
        parent.appendChild(st);
      } else if (tok.charAt(0) === '*') {
        var em = document.createElement('em');
        em.textContent = tok.slice(1, -1);
        parent.appendChild(em);
      } else if (tok.charAt(0) === '[') {
        var mid = tok.indexOf('](');
        var label = tok.slice(1, mid);
        var href = safeUrl(tok.slice(mid + 2, -1));
        if (href) {
          var a = document.createElement('a');
          a.href = href;
          a.textContent = label;
          if (href.indexOf('http') === 0) { a.target = '_blank'; a.rel = 'noopener noreferrer'; }
          parent.appendChild(a);
        } else {
          parent.appendChild(document.createTextNode(label));
        }
      }
      idx = re.lastIndex;
    }
    if (idx < s.length) parent.appendChild(document.createTextNode(s.slice(idx)));
  }

  function renderMarkdown(container, mdText) {
    container.textContent = '';
    container.classList.add('md');
    var lines = String(mdText || '').replace(/\r\n/g, '\n').split('\n');
    var i = 0;
    while (i < lines.length) {
      var line = lines[i];
      var tr = line.trim();
      if (!tr) { i++; continue; }

      if (tr.indexOf('```') === 0) {
        var lang = tr.slice(3).trim();
        i++;
        var buf = [];
        while (i < lines.length && lines[i].trim().indexOf('```') !== 0) {
          buf.push(lines[i]);
          i++;
        }
        if (i < lines.length) i++;
        container.appendChild(makeCodeBox(lang || 'code', buf.join('\n'), lang));
        continue;
      }

      var hm = line.match(/^(#{1,6})\s+(.*)$/);
      if (hm) {
        var h = document.createElement('h' + hm[1].length);
        appendInlineMd(h, hm[2].trim());
        container.appendChild(h);
        i++;
        continue;
      }

      if (tr.charAt(0) === '>') {
        var bq = document.createElement('blockquote');
        var bLines = [];
        while (i < lines.length && lines[i].trim().charAt(0) === '>') {
          bLines.push(lines[i].trim().replace(/^>\s?/, ''));
          i++;
        }
        appendInlineMd(bq, bLines.join(' '));
        container.appendChild(bq);
        continue;
      }

      if (tr.indexOf('|') !== -1 && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]+$/.test(lines[i + 1])) {
        var table = document.createElement('table');
        var thead = document.createElement('thead');
        var htr = document.createElement('tr');
        tr.replace(/^\||\|$/g, '').split('|').forEach(function (cell) {
          var th = document.createElement('th');
          appendInlineMd(th, cell.trim());
          htr.appendChild(th);
        });
        thead.appendChild(htr);
        table.appendChild(thead);
        i += 2;
        var tbody = document.createElement('tbody');
        while (i < lines.length && lines[i].trim().indexOf('|') !== -1) {
          var rtr = document.createElement('tr');
          lines[i].trim().replace(/^\||\|$/g, '').split('|').forEach(function (cell) {
            var td = document.createElement('td');
            appendInlineMd(td, cell.trim());
            rtr.appendChild(td);
          });
          tbody.appendChild(rtr);
          i++;
        }
        table.appendChild(tbody);
        container.appendChild(table);
        continue;
      }

      if (/^[-*+]\s+/.test(tr) || /^\d+\.\s+/.test(tr)) {
        var isOl = /^\d+\.\s+/.test(tr);
        var list = document.createElement(isOl ? 'ol' : 'ul');
        while (i < lines.length && (isOl ? /^\d+\.\s+/.test(lines[i].trim()) : /^[-*+]\s+/.test(lines[i].trim()))) {
          var li = document.createElement('li');
          appendInlineMd(li, lines[i].trim().replace(isOl ? /^\d+\.\s+/ : /^[-*+]\s+/, ''));
          list.appendChild(li);
          i++;
        }
        container.appendChild(list);
        continue;
      }

      var pLines = [];
      while (i < lines.length) {
        var t2 = lines[i].trim();
        if (!t2 || t2.indexOf('```') === 0 || /^#{1,6}\s/.test(lines[i]) || t2.charAt(0) === '>' || /^[-*+]\s+/.test(t2) || /^\d+\.\s+/.test(t2)) break;
        pLines.push(t2);
        i++;
      }
      if (pLines.length) {
        var p = document.createElement('p');
        appendInlineMd(p, pLines.join(' '));
        container.appendChild(p);
      } else {
        i++;
      }
    }
  }

  function makePkgCard(pkg) {
    var card = document.createElement('article');
    card.className = 'pkg-card';

    var top = document.createElement('div');
    top.className = 'pkg-top';
    var titleGroup = document.createElement('div');
    titleGroup.className = 'pkg-title-group';
    titleGroup.appendChild(makePkgIconEl(pkg, 'sm'));
    var nameLink = document.createElement('a');
    nameLink.className = 'pkg-name';
    nameLink.href = './package.html?name=' + encodeURIComponent(pkg.name) + '&version=' + encodeURIComponent(pkg.latest);
    nameLink.textContent = pkg.name;
    titleGroup.appendChild(nameLink);
    var verTag = document.createElement('span');
    verTag.className = 'tag ok';
    verTag.textContent = 'v' + pkg.latest;
    top.appendChild(titleGroup);
    top.appendChild(verTag);

    var desc = document.createElement('p');
    desc.className = 'pkg-desc';
    desc.textContent = pkg.desc || 'Verified Spid3r package.';

    var tags = document.createElement('div');
    tags.className = 'pkg-tags';
    pkg.categories.slice(0, 2).forEach(function (c) {
      var t = document.createElement('span');
      t.className = 'tag';
      t.textContent = c;
      tags.appendChild(t);
    });
    if (pkg.license) {
      var l = document.createElement('span');
      l.className = 'tag';
      l.textContent = pkg.license;
      tags.appendChild(l);
    }

    var plat = document.createElement('span');
    plat.className = 'pkg-plat';
    plat.textContent = pkg.targets.length ? pkg.targets.join(' · ') : 'all platforms';
    plat.title = 'Supported targets: ' + (pkg.targets.join(', ') || 'all');

    var meta = document.createElement('div');
    meta.className = 'pkg-meta';
    meta.appendChild(tags);
    meta.appendChild(plat);

    var foot = document.createElement('div');
    foot.className = 'pkg-foot';
    var cmd = 'spkm add ' + pkg.name;
    var chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'cmd-chip';
    chip.textContent = '$ ' + cmd;
    chip.title = 'Click to copy install command';
    chip.addEventListener('click', function () { copyText(cmd, 'Copied: ' + cmd); });

    var openBtn = document.createElement('a');
    openBtn.className = 'btn sm soft';
    openBtn.href = './package.html?name=' + encodeURIComponent(pkg.name) + '&version=' + encodeURIComponent(pkg.latest);
    openBtn.textContent = 'Inspect →';
    foot.appendChild(chip);
    foot.appendChild(openBtn);

    card.appendChild(top);
    card.appendChild(desc);
    card.appendChild(meta);
    card.appendChild(foot);
    return card;
  }

  function highlightStaticCodeBlocks() {
    document.querySelectorAll('pre[data-lang]').forEach(function (pre) {
      var lang = pre.getAttribute('data-lang') || 'bash';
      var title = pre.getAttribute('data-title') || lang;
      var raw = pre.textContent || '';
      var box = makeCodeBox(title, raw.trim(), lang);
      pre.parentNode.replaceChild(box, pre);
    });
  }

  global.Spid3rRegistry = {
    PKG_BASE: PKG_BASE,
    REPO_URL: REPO_URL,
    SPID3R_REPO: SPID3R_REPO,
    toast: toast,
    copyText: copyText,
    cmpSemverDesc: cmpSemverDesc,
    tomlField: tomlField,
    tomlArray: tomlArray,
    fetchText: fetchText,
    fetchTextOptional: fetchTextOptional,
    loadRegistryMeta: loadRegistryMeta,
    verifyEd25519: verifyEd25519,
    highlightCode: highlightCode,
    makeCodeBox: makeCodeBox,
    renderMarkdown: renderMarkdown,
    makePkgCard: makePkgCard,
    makePkgIconEl: makePkgIconEl,
    highlightStaticCodeBlocks: highlightStaticCodeBlocks
  };
})(window);
