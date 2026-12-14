import { chromium } from "playwright";
import { readFileSync, realpathSync } from "node:fs";
import { dirname, resolve, sep } from "node:path";

// Run in a blank document. Keep the original scripts, not the DOM they generate.
function website({ source, url }) {
  const doc = new DOMParser().parseFromString(source, "text/html");
  if (doc.querySelector("base")) throw Error("Use relative assets without a <base> element");
  const root = doc.querySelector("article") || doc.querySelector("main") || doc.body;
  const title = (root.querySelector("h1")?.textContent || doc.querySelector("h1")?.textContent || doc.title).trim().replace(/\s+/g, " ");
  if (!title) throw Error("Supply an h1 or title");
  doc.title ||= title;
  doc.documentElement.lang ||= "en";
  function head(tag, props) {
    const el = doc.createElement(tag);
    for (const [key, value] of Object.entries(props)) el.setAttribute(key, value);
    doc.head.prepend(el);
  }
  doc.querySelectorAll('link[rel="canonical"], meta[property="og:url"], meta[charset]').forEach((el) => el.remove());
  head("link", { rel: "canonical", href: url });
  head("meta", { property: "og:url", content: url });
  if (!doc.querySelector('meta[name="viewport"]')) head("meta", { name: "viewport", content: "width=device-width, initial-scale=1" });
  if (!doc.querySelector('meta[property="og:title"]')) head("meta", { property: "og:title", content: title });
  head("meta", { charset: "utf-8" });
  if (!doc.querySelector('style,link[rel="stylesheet"]')) {
    const style = doc.createElement("style");
    style.textContent =
      "body{font:1.15rem/1.65 system-ui,sans-serif;color:#17202b;margin:4rem auto;padding:0 5%;max-width:42rem;overflow-wrap:anywhere}h1,h2,h3{line-height:1.16;letter-spacing:-.03em}img,svg,canvas,video{max-width:100%;height:auto}pre{overflow:auto}figure{margin:2rem 0}figcaption{font-size:.9rem;color:#505969}";
    doc.head.append(style);
  }
  return { title, html: "<!doctype html>\n" + doc.documentElement.outerHTML + "\n" };
}

// Walk rendered content once so both editors see identical text, media order and links.
function extract(url) {
  const root = document.querySelector("article") || document.querySelector("main") || document.body;
  const blocks = [];
  const styles = { STRONG: "bold", B: "bold", I: "italic", EM: "italic", S: "strikethrough", DEL: "strikethrough", CODE: "code" };
  const media = "[data-snapshot],img,svg,canvas,table,video,iframe";
  let runs = [],
    serial = 0,
    group = 0;
  function flush(kind) {
    if (runs.length) {
      runs.at(-1).text = runs.at(-1).text.trimEnd();
      if (!runs.at(-1).text) runs.pop();
      if (runs.length) blocks.push({ ...kind, runs });
      runs = [];
    }
  }
  function walk(el, kind = { type: "paragraph" }, marks = {}) {
    if (el.nodeType === Node.TEXT_NODE) {
      let text = el.data.replace(/\s+/g, " ");
      if (!runs.length || /\s$/.test(runs.at(-1).text)) text = text.trimStart();
      if (text) runs.push({ text, ...marks });
      return;
    }
    if (
      el.nodeType !== Node.ELEMENT_NODE ||
      el.matches("script,style,noscript,template,nav,h1,[data-site-only],[hidden],head") ||
      getComputedStyle(el).display === "none"
    )
      return;
    if (el.matches(media)) {
      flush(kind);
      const figure = el.closest("figure");
      const caption = figure?.querySelector("figcaption")?.innerText.trim() || "";
      const alt = (el.getAttribute("alt") || el.getAttribute("aria-label") || el.querySelector("title")?.textContent || caption).trim();
      if (!alt || alt.length > 1000) throw Error("Provide 1–1000 characters of alt text, aria-label or a caption for " + el.tagName);
      if (el.matches("iframe") || (el.matches("video") && !el.poster)) throw Error("Use a poster or a static alternative for embedded media");
      const file = "figure-" + ++serial + ".png";
      el.setAttribute("data-export-file", file);
      blocks.push({ type: "image", file, alt, caption, cover: el.hasAttribute("data-cover") });
      return;
    }
    if (el.matches("figcaption") && el.closest("figure")?.querySelector(media)) return;
    if (el.matches("br")) {
      runs.push({ text: "\n" });
      return;
    }
    if (el.matches("pre,hr")) {
      flush(kind);
      if (el.matches("hr")) blocks.push({ type: "rule" });
      else if (el.textContent.trim()) blocks.push({ type: "code", text: el.textContent.trimEnd() });
      return;
    }
    if (el.matches("a[href]")) {
      const href = new URL(el.getAttribute("href"), url);
      if (!["https:", "http:", "mailto:"].includes(href.protocol)) throw Error("Unsupported link protocol");
      marks = { ...marks, href: href.href };
    }
    if (styles[el.tagName]) marks = { ...marks, [styles[el.tagName]]: true };
    const boundary = el.matches("p,h2,h3,h4,h5,h6,blockquote,ul,ol,li,section,article,div,figure,aside,header,footer,details,summary");
    if (boundary) flush(kind);
    if (el.matches("h2,h3,h4,h5,h6")) kind = { type: "heading", level: Number(el.tagName[1]) };
    if (el.matches("blockquote")) kind = { type: "quote" };
    if (el.matches("ol,ul")) kind = { type: "item", ordered: el.matches("ol"), group: ++group };
    for (const child of el.childNodes) walk(child, kind, marks);
    if (boundary) flush(kind);
  }
  walk(root);
  flush({ type: "paragraph" });
  if (!blocks.length) throw Error("No article body found");
  blocks.push({ type: "paragraph", runs: [{ text: "Read the original on weijian.ai", href: url }] });
  return blocks;
}

export async function render(input, url) {
  const source = readFileSync(input, "utf8");
  const dir = realpathSync(dirname(input));
  const assets = new Map(),
    images = new Map(),
    errors = [];
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 800, height: 900 }, deviceScaleFactor: 2, serviceWorkers: "block" });
    page.setDefaultTimeout(15000);
    const { title, html } = await page.evaluate(website, { source, url });
    page.on("pageerror", (error) => errors.push(error.message));
    function asset(target) {
      target.search = "";
      const address = target.href;

      if (!address.startsWith(url)) throw Error("Bundle external resources locally");
      const name = decodeURIComponent(address.slice(url.length));
      if (
        !/^[a-z0-9][a-z0-9 ._/-]*\.(png|jpe?g|svg|webp|gif|avif|woff2?|css|js|mjs|json|csv|mp4|webm)$/i.test(name) ||
        name.split("/").some((part) => !part || /^[._]/.test(part))
      )
        throw Error("Unsupported asset path");
      const path = realpathSync(resolve(dir, name));
      if (!path.startsWith(dir + sep)) throw Error("Asset outside article directory");
      const bytes = readFileSync(path);
      if (/^---\s*\n/.test(bytes.subarray(0, 16).toString())) throw Error("Unexpected Jekyll front matter");
      assets.set(name, bytes);
      return path;
    }
    await page.route("**/*", async (route) => {
      const target = new URL(route.request().url());
      if (target.href === url) return route.fulfill({ contentType: "text/html; charset=utf-8", body: html });
      try {
        await route.fulfill({ path: asset(target) });
      } catch (error) {
        errors.push(target.origin + target.pathname + " — " + error.message);
        await route.abort();
      }
    });
    await page.goto(url);
    await page.evaluate(() => document.querySelectorAll("img").forEach((img) => (img.loading = "eager")));
    await page.waitForFunction(() => !document.querySelector("[data-export-pending]") && [...document.images].every((i) => i.complete));
    await page.evaluate(() => document.fonts.ready);
    if (errors.length) throw Error(errors.join("\n"));
    if (await page.evaluate(() => [...document.images].some((i) => !i.naturalWidth))) throw Error("Broken image");
    // Chromium requests only the winning source at the export viewport.
    // Keep the smaller and larger alternatives for other readers, too.
    const alternatives = await page.evaluate(() => {
      const urls = [...document.querySelectorAll("img[src],source[src],video[src]")].map((el) => el.src);
      for (const el of document.querySelectorAll("[srcset]")) {
        for (const part of el.srcset.split(",")) urls.push(part.trim().split(/\s+/)[0]);
      }
      return urls;
    });
    for (const path of alternatives) if (path && !/^(data|blob):/.test(path)) asset(new URL(path, url));
    const blocks = await page.evaluate(extract, url);
    for (const block of blocks.filter((b) => b.type === "image")) {
      const element = page.locator('[data-export-file="' + block.file + '"]');
      const box = await element.boundingBox();
      if (!box || !box.width || !box.height || box.width * box.height > 6000000) throw Error("Missing or oversized visual: " + block.alt);
      const bytes = await element.screenshot({ animations: "disabled" });
      if (bytes.length > 5000000) throw Error("Reduce visual below 5 MB: " + block.alt);
      images.set(block.file, bytes);
    }
    if (errors.length) throw Error(errors.join("\n"));
    return { title, html, url, blocks, assets, images };
  } finally {
    await browser.close();
  }
}
