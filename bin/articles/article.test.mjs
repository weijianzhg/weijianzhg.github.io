import { main } from "../article.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { chromium } from "playwright";
import { render } from "./render.mjs";
import { substack, xArticle } from "./formats.mjs";
import { siteFiles } from "./site.mjs";
import { substackClient, xClient } from "./platforms.mjs";

const url = "https://weijian.ai/writing/2026/example/";
const sample = new URL("example.html", import.meta.url);
function fixture(t, html) {
  const dir = mkdtempSync(join(tmpdir(), "article-test-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(join(dir, "index.html"), html);
  return join(dir, "index.html");
}

test("site retains the interactive chart and editors get an accessible PNG", async (t) => {
  const article = await render(sample.pathname, url);
  const files = siteFiles(article, { slug: "example", date: "2026-01-01", publication: "notesfromzero" });
  const post = files.get("_posts/2026-01-01-example.html");
  assert.match(post, /render_with_liquid":false/);
  assert.match(post, /rel="canonical" href="https:\/\/weijian.ai\/writing\/2026\/example\/"/);
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 375, height: 812 } });
  await page.setContent(article.html);
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  await page.locator("input").press("End");
  assert.equal(await page.locator("#value").textContent(), "24 / 24 hours");
  const png = article.images.get("figure-1.png");
  assert.equal(png.toString("ascii", 1, 4), "PNG");
  assert.ok(png.readUInt32BE(16) >= 1200);
  assert.equal(article.blocks[1].caption, "A complete bar represents one day.");
  assert.equal(article.blocks.at(-1).runs[0].href, url);
  assert.equal(article.blocks.length, 3);
});

test("relative assets, canvas readiness, text order and native formats", async (t) => {
  const path = fixture(
    t,
    `<h1>A &amp; B</h1><h2>Notes</h2>
    <p>See <a href="#chart"><b>this</b></a> <em>chart</em>.</p><ol><li>One</li><li>Two</li></ol>
    <img src="curve.svg" alt="A line" data-cover>
    <canvas id="chart" aria-label="Trend" data-export-pending></canvas>
    <script>setTimeout(()=>{chart.getContext("2d").fillRect(0,0,50,50);chart.removeAttribute("data-export-pending")},50)</script>
    <pre>const x = "{{ raw }}";</pre><hr><blockquote>End</blockquote>`
  );
  writeFileSync(
    join(path, "../curve.svg"),
    '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="60"><path d="M0 0L200 60" stroke="black"/></svg>'
  );
  const article = await render(path, url);
  assert.equal(article.title, "A & B");
  assert.deepEqual([...article.assets.keys()], ["curve.svg"]);
  assert.equal(article.images.size, 2);
  const media = new Map([...article.images.keys()].map((key, i) => [key, String(i + 10)]));
  const x = xArticle(article, media);
  assert.equal(x.cover_media.media_id, "10");
  const { blocks, entities } = x.content_state;
  assert.equal(blocks[0].type, "header-one");
  assert.equal(blocks[1].text, "See this chart.");
  assert.deepEqual(blocks[1].inline_style_ranges, [
    { style: "bold", offset: 4, length: 4 },
    { style: "italic", offset: 9, length: 5 },
  ]);
  assert.equal(entities[0].value.data.url, url + "#chart");
  assert.equal(entities[blocks[5].entity_ranges[0].key].value.data.media_items[0].media_id, "11");
  assert.equal(entities[3].value.type, "markdown");
  const uploads = new Map(
    [...media].map(([file]) => [
      file,
      { url: "https://example.com/" + file, imageWidth: 400, imageHeight: 120, bytes: 432, contentType: "image/png" },
    ])
  );
  const pm = JSON.parse(substack(article, uploads).draft_body);
  assert.equal(pm.content[2].type, "ordered_list");
  assert.equal(pm.content[2].content.length, 2);
  assert.equal(pm.content[3].content[0].attrs.alt, "A line");
  assert.equal(pm.content[5].content[0].text, 'const x = "{{ raw }}";');
});

test("missing labels and remote dependencies fail before upload", async (t) => {
  await assert.rejects(render(fixture(t, "<h1>Title</h1><svg></svg>"), url), /alt text/);
  await assert.rejects(render(fixture(t, '<h1>Title</h1><img src="https://example.com/x.jpg">'), url), /Bundle external/);
});

test("draft and publish requests use separate uploads, metadata and no email", async (t) => {
  const article = await render(sample.pathname, url);
  const calls = [];
  const reply = {
    "/api/v1/user/profile/self": { id: 1, publicationUsers: [{ id: 2, publication: { subdomain: "notesfromzero" } }] },
    "/api/v1/image": { url: "https://example.com/chart.png", imageWidth: 900, imageHeight: 320, bytes: 5432, contentType: "image/png" },
    "/api/v1/drafts": { id: 4 },
    "/api/v1/drafts/4/prepublish": { errors: [] },
    "/api/v1/drafts/4/publish": { slug: "example" },
    "/2/users/me": { data: { username: "Weijian" } },
    "/2/media/upload": { data: { id: "50" } },
    "/2/media/metadata": { data: {} },
    "/2/articles/draft": { data: { id: "6" } },
    "/2/articles/6/publish": { data: { post_id: "7" } },
  };
  t.mock.method(globalThis, "fetch", async (address, opts) => {
    const path = new URL(address).pathname;
    assert.ok(path in reply, path);
    assert.equal(opts.redirect, "error");
    calls.push([path, opts.method, opts.body && JSON.parse(opts.body)]);
    return Response.json(reply[path]);
  });
  for (const client of [substackClient("notesfromzero", "test"), xClient("test")]) {
    await client.check();
    const draft = await client.draft(article);
    assert.equal(
      calls.some(([path]) => path.endsWith("/" + draft.id + "/publish")),
      false
    );
    await client.publish(draft);
  }
  const body = (path) => calls.find(([key]) => key === path)[2];
  const image = JSON.parse(body("/api/v1/drafts").draft_body).content[1].content[0];
  assert.equal(image.type, "image2");
  assert.equal(image.attrs.width, 900);
  assert.equal(image.attrs.src, "https://example.com/chart.png");
  assert.equal(body("/api/v1/drafts/4/publish").send, false);
  assert.equal(body("/2/media/metadata").metadata.alt_text.text, image.attrs.alt);
  assert.equal(body("/2/articles/draft").content_state.entities[0].value.data.media_items[0].media_id, "50");
});

test("stage resumes, checks the deployed HTML and never republishes a completed draft", async (t) => {
  const workspace = mkdtempSync(join(tmpdir(), "article-state-"));
  t.after(() => rmSync(workspace, { recursive: true, force: true }));
  const previous = process.env.X_USER_TOKEN;
  process.env.X_USER_TOKEN = "mock";
  t.after(() => {
    if (previous === undefined) delete process.env.X_USER_TOKEN;
    else process.env.X_USER_TOKEN = previous;
  });
  let prs = 0,
    drafts = 0,
    publishes = 0,
    deployed = "stale";
  const pr = () => {
    prs++;
    return "test-pr";
  };
  const run = (...args) => main(args, pr, workspace);
  t.mock.method(globalThis, "fetch", async (address) => {
    const path = new URL(address).pathname;
    if (path === "/2/users/me") return Response.json({ data: { username: "Weijian" } });
    if (path === "/2/articles/draft") {
      drafts++;
      return Response.json({ data: { id: "88" } });
    }
    if (path === "/2/articles/88/publish") {
      publishes++;
      return Response.json({ data: { post_id: "99" } });
    }
    if (path === "/writing/2026/example/") return new Response(deployed);
    throw Error("Unexpected request to " + path);
  });
  const input = fixture(t, "<h1>Example</h1><p>One paragraph</p>");
  const stage = () => run("stage", input, "--date", "2026-01-01", "--slug", "example", "--publication", "notesfromzero", "--skip-substack");
  await stage();
  await stage();
  assert.equal(prs, 1);
  assert.equal(drafts, 1);
  await assert.rejects(run("publish", "example"), /not live/);
  assert.equal(publishes, 0);
  deployed = readFileSync(join(workspace, "example/preview/site/writing/2026/example/index.html"));
  await run("publish", "example");
  await run("publish", "example");
  assert.equal(publishes, 1);
});
