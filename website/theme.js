// Runs before first paint: applies the saved theme so the page never flashes the wrong one.
// data-theme always holds the resolved theme (light or dark); data-theme-pref holds the choice.
(() => {
  const STORAGE_KEY = 'enif-theme';
  const root = document.documentElement;
  const query = matchMedia('(prefers-color-scheme: dark)');
  let pref = 'system';
  try {
    pref = localStorage.getItem(STORAGE_KEY) || 'system';
  } catch {
    // Storage can be blocked; fall back to the system theme.
  }
  const apply = () => {
    const resolved = pref === 'system' ? (query.matches ? 'dark' : 'light') : pref;
    root.dataset.theme = resolved;
    root.dataset.themePref = pref;
  };
  root.classList.replace('no-js', 'js');
  // Lay the page out for the WebGL world before first paint so nothing shifts when it starts.
  // world.js removes the class again if WebGL 2 turns out to be unusable.
  const motionOk = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  const saveData = Boolean(navigator.connection && navigator.connection.saveData);
  if (motionOk && !saveData && 'WebGL2RenderingContext' in window) root.classList.add('world');
  apply();
  query.addEventListener('change', () => { if (pref === 'system') apply(); });
  window.enifTheme = {
    get: () => pref,
    set(next) {
      pref = next;
      try {
        if (next === 'system') localStorage.removeItem(STORAGE_KEY);
        else localStorage.setItem(STORAGE_KEY, next);
      } catch {
        // Not persisted; the choice still applies to this page view.
      }
      apply();
    },
  };
})();
