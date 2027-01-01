# Weijian Zhang

Source for [weijian.ai](https://weijian.ai), my personal website: writing about AI, and building it for finance.

The homepage and archive use static HTML and CSS with local fonts. Individual essays can run their own JavaScript. The homepage leads with writing and places to follow. Jekyll builds the site, including the writing archive, flagship open-source projects and professional profile.

## Editing

- `_pages/about.html`: homepage copy and section order.
- `_data/start_here.yml`: the highlighted essays on the homepage and writing page. Keep three entries.
- `_data/channels.yml`: the Substack, X and LinkedIn cards under “Where I write”.
- `_data/projects.yml`: legacy project screenshot data.
- `assets/editorial/work/`: project screenshots as 16:10 WebP, at 800px and 1600px wide (`<name>-800.webp`, `<name>-1600.webp`).
- `_pages/building.html` and `_pages/writing.html`: work page (flagship open-source projects, then other projects) and writing archive.
- `_pages/profile.html`: professional About page at `/about/`.
- `_layouts/editorial.liquid` and `_includes/editorial-*.liquid`: shared page shell, header, footer and post rows.
- `assets/editorial/`: styles, icons and fonts for every page. `og.png` (1200×630) is the preview image for shared links and is used by the social-sharing metadata.
- `lattice-graph.html`: interactive mental model graph.
- `_config.yml`: site settings and external writing sources.

## Run locally

Use Ruby with Bundler (CI uses Ruby 3.3.6 and the committed `Gemfile.lock`) and Python 3. Use Node.js 22 for article conversion, tests and formatting.

```sh
bundle install
bundle exec jekyll serve --livereload
```

Open [localhost:4000](http://localhost:4000). The committed feed cache lets you build without fetching new posts.

Before pushing:

```sh
JEKYLL_ENV=production bundle exec jekyll build
python3 bin/check-editorial-build.py
npm ci
npx prettier . --check
```

## Publish one HTML article

Run from the repo root with Node.js 22. The input can live outside this checkout. Use a dedicated folder containing only the trusted article and its public assets. Chromium executes the article’s scripts and the PR makes the source files public.

```sh
npm ci
npx playwright install chromium --only-shell
npm run article -- preview bin/articles/example.html
```

Open `.publishing/example/preview/site/writing/<year>/example/index.html` for the interactive page and `.publishing/example/preview/proof.html` for the static reading copy. The preview directory also contains the PNGs and both editor documents with local file references. Preview needs no credentials and makes no publishing requests. For scripts that fetch local data, serve the preview’s `site` directory over localhost.

### Send to all three destinations

```sh
npm run article -- stage /path/to/my-essay.html --publish
```

The command checks the selected accounts, opens a GitHub PR against the latest `main` from a temporary worktree, uploads the images separately to each platform, then creates both native drafts. Review the draft links and merge the site PR when ready. With `--publish`, the command waits up to one hour for the exact HTML to appear on weijian.ai, then publishes the drafts. It requests web publication only on Substack (`send: false`). To email subscribers, use the Substack editor instead.

**For draft review without a running process**, omit `--publish`. After merge and deployment, use `npm run article -- publish my-essay` to finish. If either platform is unavailable, use `--skip-x`, `--skip-substack` or both when staging. You can also copy the rendered proof into an editor and upload the numbered PNGs manually.

- The source filename supplies the slug. Override with `--slug my-essay`, `--date YYYY-MM-DD` (UTC, through today) or `--publication latticeworkofmodels`. The default publication comes from `SUBSTACK_SUBDOMAIN`, then `~/.config/substack/subdomain`, then `notesfromzero`.
- Git and the authenticated GitHub CLI need push and PR access. The PR includes only the dated HTML in `_posts` and its assets in `writing/<year>/<slug>/`. Jekyll preserves literal template syntax and puts the canonical page in Latest and the archives. A matching title from the same Substack feed is suppressed. If the syndicated title changes, set `substack_url` to the exact RSS link in the post’s JSON front matter.
- Substack uses the same local session as `substack-draft`. Supply `SUBSTACK_SID` or store the current session in `~/.config/substack/sid` with mode 600. Refresh on HTTP 401. The adapter checks the publication byline. Its unofficial endpoints may change.
- X requires an [Articles-eligible account](https://help.x.com/en/using-x/articles) and developer access. Set `X_USER_TOKEN` to a user-context OAuth 2.0 token for @Weijian with user read, post read/write and media upload access. Keep all credentials outside the repository and CI.
- Keep the ignored `.publishing/<slug>/state.json` on the staging machine. Rerun the same command for unchanged inputs. Completed operations are skipped. If a write was interrupted, inspect the remote editor before clearing `pending`. Record an existing draft under `drafts.<channel>` with `id` and `url`, or the published URL under `published.<channel>`, to avoid duplicates. Remove a stale `lock` directory only after the previous process has exited. Publishing across services is sequential and can partially succeed.

### Write for all three readers

Start with [the interactive example](bin/articles/example.html). Supply an `h1` or `title`. The exporter reads the first `article`, then falls back to `main` or `body`. The website keeps the full document. Use relative paths under the input directory or inline resources. Bundle libraries locally. Only assets loaded during rendering and declared image variants are copied, so check the printed PR file list for anything used exclusively after interaction.

| Source                                                   | weijian.ai                     | Substack and X Articles                                                                                               |
| -------------------------------------------------------- | ------------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| Headings, paragraphs, emphasis, links, lists, quotes     | Original HTML and styles       | Native blocks and links. Nested lists flatten. X uses two heading levels and plain inline code.                       |
| SVG, images, canvas, tables and `data-snapshot` elements | Original graphics and controls | 2× PNG at the rendered size, with captions and alt text. The copy ends with a link to the original.                   |
| Controls, scripts, animation                             | Live                           | Static initial state. Mark control-only elements `data-site-only`. Provide a still for embeds and a poster for video. |

Use one visual per `figure`, with a descriptive `alt`, `aria-label`, SVG `title` or `figcaption`. Put `data-snapshot` on a wrapper to capture the chart and its legend together. For async charts, set `data-export-pending` in the HTML and remove it after drawing. Mark one visual `data-cover` to also use it as the X cover. Check the PNG for legibility at phone width. A missing label, a broken resource or a PNG over 5 MB stops conversion.

### Format and API references

[Substack’s editor](https://support.substack.com/hc/en-us/articles/360037463152-Can-I-edit-the-CSS-or-HTML-on-Substack) excludes custom HTML and CSS. Its [public API terms](https://substack.com/api-tos) describe public data access. The adapter follows [community documentation of the editor endpoints](https://github.com/AnthonyDavidAdams/substack-api-reference/blob/main/ENDPOINTS.md) for ProseMirror, image uploads and drafts. [X’s OpenAPI schema](https://api.x.com/2/openapi.json) defines DraftJS-style blocks and entities for `POST /2/articles/draft` and a separate publish operation. [Media uploads](https://docs.x.com/x-api/media/upload-media) provide the image IDs. Run `npm test` to exercise conversion and simulated API calls without posting.

## Publishing and writing updates

Push site changes to `main` (including merged pull requests), or manually run **Deploy site** on `main` in [GitHub Actions](.github/workflows/deploy.yml), to publish. The workflow builds and checks the site, then updates `gh-pages`. GitHub Pages serves it at **weijian.ai**, configured by `CNAME`. Pull requests do not trigger the deployment workflow.

Each deployment run refreshes both Substack feeds; there are no scheduled deployments or feed refreshes. The homepage shows the three highlighted essays, then the five most recent other native articles and Notes from Zero posts, without duplicates. If a feed is unavailable or invalid, the build keeps the last successful cache.

To refresh feeds locally, run `./bin/update-feed-cache` from the repository root. To refresh, commit and push the cache in one step, run `./bin/publish-feeds`.

## License

Content © Weijian Zhang. The original al-folio theme is covered by [LICENSE](LICENSE). Font licenses are included in `assets/editorial/fonts/`.
