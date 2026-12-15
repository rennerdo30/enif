# Publishing the Enif website

[enif.renner.dev](https://enif.renner.dev/) is a static GitHub Pages site. It is separate from the management UI in [web/](../web/). A push to `main` that changes this directory or [the workflow](../.github/workflows/pages.yml) deploys the site. The workflow excludes this file.

Keep assets relative to the page. The homepage reads public GitHub releases, including prereleases, to find the current packages. If the request fails, the platform links open the releases page. When updating the site, check the fallback version, social preview, screenshots, privacy page and each package name against the [release workflow](../.github/workflows/release.yml). Use example data for dashboard screenshots.

## Domain and HTTPS

1. In [repository Pages settings](https://github.com/rennerdo30/enif/settings/pages), keep **GitHub Actions** as the source and set the custom domain to `enif.renner.dev`. GitHub ignores a repository `CNAME` file for this deployment method.
2. In Cloudflare DNS for `renner.dev`, use a CNAME named `enif` targeting `rennerdo30.github.io`. Leave out the scheme and project path. Use **DNS only** for direct validation and certificate provisioning.
3. Once GitHub issues the certificate, enable **Enforce HTTPS**. Verify that both the homepage and [privacy page](https://enif.renner.dev/privacy.html) load over HTTPS and that the previous [project URL](https://rennerdo30.github.io/enif/) redirects to the new domain.
4. If the domain changes, update canonical and social metadata in both HTML files and the links in the [project README](../README.md). If using a caching proxy, check for stale HTML and assets after publishing.

See [GitHub’s domain instructions](https://docs.github.com/en/pages/configuring-a-custom-domain-for-your-github-pages-site/managing-a-custom-domain-for-your-github-pages-site) and [Cloudflare’s proxy settings](https://developers.cloudflare.com/dns/proxy-status/).
