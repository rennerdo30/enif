// Enif homepage: links the download buttons to the newest published GitHub release assets
// (Windows setup/zip, macOS arm64 tar.gz, Linux x64 tar.gz, SHA256SUMS.txt). Without this
// script or network access, every button keeps pointing at the GitHub Releases page.
(function () {
  'use strict';

  var API = 'https://api.github.com/repos/rennerdo30/enif/releases?per_page=10';
  if (!window.fetch) return;

  function all(name) { return document.querySelectorAll('[data-release="' + name + '"]'); }
  function link(name, url) {
    if (!url) return;
    all(name).forEach(function (a) { a.href = url; });
  }
  function asset(release, test) {
    var hit = (release.assets || []).filter(function (a) { return test.test(a.name); })[0];
    return hit && /^https:\/\/github\.com\//.test(hit.browser_download_url) ? hit.browser_download_url : null;
  }

  fetch(API, { headers: { Accept: 'application/vnd.github+json' } })
    .then(function (r) { return r.ok ? r.json() : null; })
    .then(function (list) {
      var r = (list || []).filter(function (x) {
        return !x.draft && /^v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?$/.test(x.tag_name || '') &&
          (x.assets || []).length > 0;
      })[0];
      if (!r) return;

      var setup = asset(r, /^enif-.*-setup\.exe$/i);
      var winZip = asset(r, /^enif-.*-windows-x64\.zip$/i);
      var macos = asset(r, /^enif-.*-macos-.*\.tar\.gz$/i);
      var linux = asset(r, /^enif-.*-linux-.*\.tar\.gz$/i);
      var sums = asset(r, /^SHA256SUMS\.txt$/);

      link('setup', setup);
      link('win-zip', winZip);
      link('macos', macos);
      link('linux', linux);
      link('sums', sums);

      // Tailor the hero primary button to the visitor's platform when possible.
      var ua = navigator.userAgent || '';
      var primary = setup;
      var primaryLabel = 'Download for Windows';
      if (/Mac/i.test(ua) && macos) {
        primary = macos;
        primaryLabel = 'Download for macOS';
      } else if (/Linux/i.test(ua) && !/Android/i.test(ua) && linux) {
        primary = linux;
        primaryLabel = 'Download for Linux';
      }
      if (primary) {
        all('primary').forEach(function (a) {
          a.href = primary;
          a.textContent = primaryLabel;
        });
      }

      var ver = r.tag_name.replace(/^v/, '');
      all('pill').forEach(function (e) { e.textContent = 'v' + ver; });
      all('version').forEach(function (e) { e.textContent = 'Enif ' + ver; });
      var date = new Date(r.published_at);
      if (!isNaN(date)) {
        all('date').forEach(function (e) {
          e.textContent = date.toLocaleDateString('en', { day: 'numeric', month: 'long', year: 'numeric' });
        });
        all('found').forEach(function (e) { e.hidden = false; });
      }
    })
    .catch(function () { /* offline or rate limited: keep release page fallbacks */ });
})();
