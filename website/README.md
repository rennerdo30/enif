# Publishing the Enif website

[enif.renner.dev](https://enif.renner.dev/) is a static GitHub Pages site. It is separate from the management UI in [web/](../web/). A push to `main` that changes this directory or [the workflow](../.github/workflows/pages.yml) deploys the site. The workflow excludes this file.

Keep assets relative to the page. The homepage reads public GitHub releases, including prereleases, to find the current packages. If the request fails, the platform links open the releases page. When updating the site, check the fallback version, social preview, screenshots, privacy page and each package name against the [release workflow](../.github/workflows/release.yml). Use example data for dashboard screenshots.

## How the homepage works

The page is a series of chapters (`[data-chapter]`) that scroll a camera through one WebGL scene. Each chapter pins a full-screen stage with a headline and a HUD panel while the camera dwells at its scene, then flies to the next.

| File | Role |
|---|---|
| `theme.js` | Runs before first paint: applies the saved light or dark theme and adds the `world` class when motion is allowed and WebGL 2 exists. |
| `world.js` | The three.js scene, camera path, bloom and labels. It removes `world` again if WebGL fails, leaving a normal document. |
| `scheduler.js` | The scheduling simulation behind the HUD and the 3D memory lanes. It follows the rules in [Scheduling](../docs/scheduling.md) with example models. |
| `site.js` | Theme toggle, tabs, copy buttons, releases and downloads, the routing demo, the chapter rail and the screenshot lightbox. |
| `vendor/three-0.187.0.min.js` | A tree-shaken, minified three.js build including the bloom pass. Its licence is in `vendor/three.LICENSE.txt`. |

The Content Security Policy allows only same-origin scripts, styles and images, so never add CDN links, inline scripts or inline styles. Check every change in the light theme (a blueprint of the same scenes), with reduced motion and without JavaScript. Both fallbacks show the static sky and the SVG constellation, and stacked panels without tabs.

To update three.js, check the new version for advisories, then build in an empty folder outside the repository. `vendor/three-entry.mjs` lists every class `world.js` uses; add any new ones there first. Copy the result to `vendor/three-<version>.min.js` and update `VENDOR_URL` in `world.js`:

```bash
npm install --no-save three@<version> esbuild@<version>
cp <repo>/website/vendor/three-entry.mjs .
npx esbuild three-entry.mjs --bundle --format=esm --minify --target=es2022 \
  --legal-comments=eof --outfile=three-<version>.min.js
```

The build must contain no `eval` or `new Function`, because the policy blocks them.

The social preview `assets/og.jpg` is a 1200 × 630 capture of the dark hero with the chapter rail, scroll cue and version pill hidden and the download button showing its default label. Leaving out the version means the image does not need a new capture for each release.

The version and Docker tag written into `index.html` are fallbacks for visitors without JavaScript or when the GitHub API is unavailable; `site.js` replaces them with the latest release. Update them when you publish a release.

## Domain and HTTPS

1. In [repository Pages settings](https://github.com/rennerdo30/enif/settings/pages), keep **GitHub Actions** as the source and set the custom domain to `enif.renner.dev`. GitHub ignores a repository `CNAME` file for this deployment method.
2. In Cloudflare DNS for `renner.dev`, use a CNAME named `enif` targeting `rennerdo30.github.io`. Leave out the scheme and project path. Use **DNS only** for direct validation and certificate provisioning.
3. Once GitHub issues the certificate, enable **Enforce HTTPS**. Verify that both the homepage and [privacy page](https://enif.renner.dev/privacy.html) load over HTTPS and that the previous [project URL](https://rennerdo30.github.io/enif/) redirects to the new domain.
4. If the domain changes, update canonical and social metadata in both HTML files and the links in the [project README](../README.md). If using a caching proxy, check for stale HTML and assets after publishing.

See [GitHub’s domain instructions](https://docs.github.com/en/pages/configuring-a-custom-domain-for-your-github-pages-site/managing-a-custom-domain-for-your-github-pages-site) and [Cloudflare’s proxy settings](https://developers.cloudflare.com/dns/proxy-status/).
