// The gallery and downloads remain usable as ordinary links without JavaScript.
const screenLink = document.querySelector('.screen');
const shot = screenLink.querySelector('img');
const gallery = document.querySelectorAll('figcaption a');
gallery[0].setAttribute('aria-current', 'true');
for (const link of gallery) {
  link.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    gallery.forEach(item => item.removeAttribute('aria-current'));
    link.setAttribute('aria-current', 'true');
    screenLink.href = shot.src = link.href;
    shot.alt = link.dataset.description;
    document.querySelector('figure small').textContent = shot.alt + '. Open the image for full size.';
  });
}

async function loadDownloads() {
  const repo = 'rennerdo30/enif';
  // /latest excludes prereleases. Keep the HTML fallbacks on errors or rate limits.
  const response = await fetch('https://api.github.com/repos/' + repo + '/releases?per_page=10');
  if (!response.ok) return;
  const releases = await response.json();
  const release = releases.find(r => !r.draft && /^v\d+\.\d+\.\d+(-[\w.-]+)?$/.test(r.tag_name) && r.assets.length);
  if (!release) return;
  const base = 'https://github.com/' + repo + '/releases/';
  const prefix = 'enif-' + release.tag_name.slice(1) + '-';
  const files = {
    setup: prefix + 'setup.exe',
    'win-zip': prefix + 'windows-x64.zip',
    macos: prefix + 'macos-aarch64.tar.gz',
    linux: prefix + 'linux-x86_64.tar.gz',
    server: prefix + 'linux-x86_64-server.tar.gz',
    arm: prefix + 'linux-aarch64-server.tar.gz',
    sums: 'SHA256SUMS.txt'
  };
  const links = {notes: base + 'tag/' + release.tag_name};
  for (const [key, name] of Object.entries(files)) {
    if (release.assets.some(asset => asset.name === name)) {
      links[key] = base + 'download/' + release.tag_name + '/' + name;
    }
  }
  document.querySelectorAll('[data-version]').forEach(el => el.textContent = release.tag_name);
  document.querySelectorAll('[data-release]').forEach(a => {
    if (links[a.dataset.release]) a.href = links[a.dataset.release];
  });

  // Only offer a shortcut for recognizable desktop platforms. macOS masks its CPU.
  const ua = navigator.userAgent;
  if (/Android|Mobile|iPad|iPhone|ARM64|aarch64/i.test(ua)) return;
  const primary = document.querySelector('[data-primary]');
  if (/Windows.*(Win64|x64|WOW64)/i.test(ua) && links.setup) {
    primary.href = links.setup;
    primary.querySelector('span').textContent = 'Download for Windows';
  } else if (/Linux x86_64/i.test(ua) && links.linux) {
    primary.href = links.linux;
    primary.querySelector('span').textContent = 'Download for Linux';
  }
}
loadDownloads().catch(() => {});
