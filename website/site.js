// Enif website behaviour. Without JavaScript every link still works and tabbed content is stacked.
(() => {
  'use strict';

  const REPO = 'rennerdo30/enif';
  const RELEASES_API = `https://api.github.com/repos/${REPO}/releases?per_page=10`;
  const RELEASES_URL = `https://github.com/${REPO}/releases/`;
  const TAG_PATTERN = /^v\d+\.\d+\.\d+(-[\w.-]+)?$/;
  const HEADER_SCROLL_PX = 8;
  const COPY_RESET_MS = 1600;
  const ROUTE_STEP_MS = 1500;
  const ROUTE_HOLD_MS = 3200;
  const THEME_ORDER = ['system', 'dark', 'light'];

  // User-facing strings in one place so they can be translated.
  const TEXT = {
    copy: 'Copy',
    copied: 'Copied',
    copyManual: 'Press Ctrl+C',
    theme: { system: 'Theme: system', dark: 'Theme: dark', light: 'Theme: light' },
    download: { windows: 'Download for Windows', linux: 'Download for Linux', macos: 'Get Enif for macOS' },
    route: {
      short: '2,140 tokens',
      long: '72,480 tokens',
      a: [
        'A request for coder arrives with a short prompt.',
        'The long-prompt rule does not match.',
        'Enif tries the first default target.',
        'The local model answers. No cloud call needed.',
      ],
      b: [
        'A request for coder arrives with a 72,480-token prompt.',
        'The long-prompt rule matches and brings its own targets.',
        'Enif tries the local long-context variant.',
        'Its queue is full, so the request moves to the next target.',
        'The provider answers. The client sees one normal response.',
      ],
    },
  };

  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const plainClick = event => !(event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button);

  // Header ------------------------------------------------------------------
  const header = $('.site-header');
  const onScroll = () => header?.classList.toggle('is-scrolled', scrollY > HEADER_SCROLL_PX);
  addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  const nav = $('#nav');
  const menuButton = $('[data-menu]');
  const setMenu = open => {
    nav.classList.toggle('is-open', open);
    menuButton.setAttribute('aria-expanded', String(open));
  };
  menuButton?.addEventListener('click', () => setMenu(!nav.classList.contains('is-open')));
  nav?.addEventListener('click', event => { if (event.target.closest('a')) setMenu(false); });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && nav?.classList.contains('is-open')) {
      setMenu(false);
      menuButton.focus();
    }
  });
  document.addEventListener('click', event => {
    if (nav?.classList.contains('is-open') && !event.target.closest('#nav, [data-menu]')) setMenu(false);
  });

  // Theme -------------------------------------------------------------------
  const themeButton = $('[data-theme-toggle]');
  const syncThemeLabel = () => themeButton?.setAttribute('aria-label', TEXT.theme[window.enifTheme?.get() ?? 'system']);
  themeButton?.addEventListener('click', () => {
    const current = window.enifTheme.get();
    window.enifTheme.set(THEME_ORDER[(THEME_ORDER.indexOf(current) + 1) % THEME_ORDER.length]);
    syncThemeLabel();
  });
  syncThemeLabel();

  // Tabs (WAI-ARIA tabs with automatic activation) ---------------------------
  function selectTab(tab, focus = false) {
    const tabs = $$('[role="tab"]', tab.closest('[role="tablist"]'));
    for (const other of tabs) {
      const selected = other === tab;
      other.setAttribute('aria-selected', String(selected));
      other.tabIndex = selected ? 0 : -1;
      const panel = document.getElementById(other.getAttribute('aria-controls'));
      if (panel) panel.hidden = !selected;
    }
    if (focus) tab.focus();
  }
  for (const list of $$('[data-tabs] [role="tablist"]')) {
    const tabs = $$('[role="tab"]', list);
    selectTab(tabs.find(tab => tab.getAttribute('aria-selected') === 'true') ?? tabs[0]);
    list.addEventListener('click', event => {
      const tab = event.target.closest('[role="tab"]');
      if (tab) selectTab(tab);
    });
    list.addEventListener('keydown', event => {
      const index = tabs.indexOf(document.activeElement);
      if (index < 0) return;
      const moves = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
      let next = null;
      if (event.key in moves) next = tabs[(index + moves[event.key] + tabs.length) % tabs.length];
      else if (event.key === 'Home') next = tabs[0];
      else if (event.key === 'End') next = tabs.at(-1);
      if (next) {
        event.preventDefault();
        selectTab(next, true);
        next.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      }
    });
  }

  // Copy buttons --------------------------------------------------------------
  for (const button of $$('[data-copy]')) {
    const label = $('span', button);
    let timer = 0;
    button.addEventListener('click', async () => {
      const source = $(button.dataset.copy);
      const text = source.innerText.trim();
      clearTimeout(timer);
      try {
        await navigator.clipboard.writeText(text);
        button.classList.add('is-copied');
        label.textContent = TEXT.copied;
      } catch {
        getSelection().selectAllChildren(source);
        label.textContent = TEXT.copyManual;
      }
      timer = setTimeout(() => {
        button.classList.remove('is-copied');
        label.textContent = TEXT.copy;
      }, COPY_RESET_MS);
    });
  }

  // Lightbox ----------------------------------------------------------------
  const lightbox = $('[data-lightbox]');
  const lightboxImg = $('[data-lightbox-img]');
  const lightboxCaption = $('[data-lightbox-caption]');
  document.addEventListener('click', event => {
    const link = event.target.closest('[data-zoom]');
    if (!link || !lightbox?.showModal || !plainClick(event)) return;
    event.preventDefault();
    lightboxImg.src = link.href;
    lightboxImg.alt = link.dataset.alt ?? '';
    lightboxCaption.textContent = link.dataset.alt ?? '';
    lightbox.showModal();
  });
  $('[data-lightbox-close]')?.addEventListener('click', () => lightbox.close());
  lightbox?.addEventListener('click', event => { if (event.target === lightbox) lightbox.close(); });

  // Chapter rail: mark the chapter that fills the middle of the screen. --------
  const railLinks = $$('[data-rail] a');
  if (railLinks.length && 'IntersectionObserver' in window) {
    const railObserver = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const name = entry.target.dataset.chapter;
        for (const link of railLinks) {
          // An empty aria-current counts as false, so set an explicit value.
          if (link.dataset.for === name) link.setAttribute('aria-current', 'true');
          else link.removeAttribute('aria-current');
        }
      }
    }, { rootMargin: '-50% 0px -50% 0px' });
    for (const chapter of $$('[data-chapter]')) railObserver.observe(chapter);
  }

  // Routing storyboard --------------------------------------------------------
  const demo = $('[data-route-demo]');
  if (demo && !reduceMotion.matches) {
    const step = name => $(`[data-route-step="${name}"]`, demo);
    const size = $('[data-route-size]', demo);
    const status = $('[data-route-status]', demo);
    const reset = () => {
      for (const el of $$('[data-route-step]', demo)) el.classList.remove('is-active', 'is-skipped', 'is-trying', 'is-hit', 'is-failed');
    };
    const mark = (name, state, code) => {
      const el = step(name);
      el.classList.remove('is-trying');
      el.classList.add(state);
      if (code) el.dataset.code = code;
    };
    const say = text => { status.textContent = text; };
    const frames = [
      () => { reset(); size.textContent = TEXT.route.short; say(TEXT.route.a[0]); },
      () => { mark('rule', 'is-active'); },
      () => { mark('rule', 'is-skipped'); step('rule').classList.remove('is-active'); mark('default', 'is-active'); say(TEXT.route.a[1]); },
      () => { mark('default-1', 'is-trying'); say(TEXT.route.a[2]); },
      () => { mark('default-1', 'is-hit', '200'); say(TEXT.route.a[3]); },
      () => { reset(); size.textContent = TEXT.route.long; say(TEXT.route.b[0]); },
      () => { mark('rule', 'is-active'); say(TEXT.route.b[1]); },
      () => { mark('rule-1', 'is-trying'); say(TEXT.route.b[2]); },
      () => { mark('rule-1', 'is-failed', '429'); say(TEXT.route.b[3]); },
      () => { mark('rule-2', 'is-trying'); },
      () => { mark('rule-2', 'is-hit', '200'); say(TEXT.route.b[4]); },
    ];
    const holdAfter = new Set([4, 10]);
    let frame = 0;
    let timer = 0;
    let visible = false;
    const tick = () => {
      frames[frame]();
      const delay = holdAfter.has(frame) ? ROUTE_HOLD_MS : ROUTE_STEP_MS;
      frame = (frame + 1) % frames.length;
      timer = setTimeout(tick, delay);
    };
    const update = () => {
      clearTimeout(timer);
      if (visible && !document.hidden) timer = setTimeout(tick, ROUTE_STEP_MS);
    };
    new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; update(); }).observe(demo);
    document.addEventListener('visibilitychange', update);
  }

  // Releases and downloads ----------------------------------------------------
  function detectPlatform() {
    const ua = navigator.userAgent;
    if (/Android|iPhone|iPad|Mobile/i.test(ua)) return null;
    if (/Windows NT/i.test(ua) && /Win64|x64|WOW64/i.test(ua) && !/ARM64/i.test(ua)) return 'windows';
    if (/Macintosh|Mac OS X/i.test(ua)) return 'macos';
    if (/Linux x86_64/i.test(ua)) return 'linux';
    return null;
  }

  const platform = detectPlatform();
  const primary = $('[data-primary]');
  if (platform) {
    const tab = $(`[data-download] [role="tab"][data-os="${platform}"]`);
    if (tab) selectTab(tab);
    // macOS hides the CPU type, so the button opens the macOS panel instead of a file.
    if (platform === 'macos' && primary) $('span', primary).textContent = TEXT.download.macos;
  }

  async function loadRelease() {
    // /releases/latest skips prereleases, so list recent releases and take the newest published tag.
    const response = await fetch(RELEASES_API, { headers: { Accept: 'application/vnd.github+json' } });
    if (!response.ok) return;
    const releases = await response.json();
    const release = releases.find(r => !r.draft && TAG_PATTERN.test(r.tag_name) && r.assets.length);
    if (!release) return;
    const tag = release.tag_name;
    const version = tag.slice(1);
    const prefix = `enif-${version}-`;
    const files = {
      setup: `${prefix}setup.exe`,
      'win-zip': `${prefix}windows-x64.zip`,
      macos: `${prefix}macos-aarch64.tar.gz`,
      linux: `${prefix}linux-x86_64.tar.gz`,
      server: `${prefix}linux-x86_64-server.tar.gz`,
      arm: `${prefix}linux-aarch64-server.tar.gz`,
      sums: 'SHA256SUMS.txt',
    };
    const links = { notes: `${RELEASES_URL}tag/${tag}` };
    for (const [key, name] of Object.entries(files)) {
      if (release.assets.some(asset => asset.name === name)) links[key] = `${RELEASES_URL}download/${tag}/${name}`;
    }
    for (const el of $$('[data-version]')) el.textContent = tag;
    for (const el of $$('[data-docker-tag]')) el.textContent = version;
    for (const a of $$('[data-release]')) {
      if (links[a.dataset.release]) a.href = links[a.dataset.release];
    }

    if (!primary) return;
    const label = $('span', primary);
    if (platform === 'windows' && links.setup) {
      primary.href = links.setup;
      label.textContent = TEXT.download.windows;
    } else if (platform === 'linux' && links.linux) {
      primary.href = links.linux;
      label.textContent = TEXT.download.linux;
    }
  }
  // Only pages with release links contact GitHub (the privacy page promises exactly that).
  if ($('[data-release], [data-version], [data-docker-tag]')) {
    loadRelease().catch(() => {
      // Offline or rate limited: the release links keep pointing at the releases page.
    });
  }
})();
