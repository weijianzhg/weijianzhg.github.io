import { proof, substack, xArticle } from "./formats.mjs";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { tmpdir } from "node:os";
import { createHash } from "node:crypto";

export const sha = (bytes) => createHash("sha256").update(bytes).digest("hex");

export function siteFiles(article, { date, slug, publication }) {
  const permalink = new URL(article.url).pathname;
  const metadata = {
    title: article.title,
    date,
    permalink,
    publication: publication + ".substack.com",
    native: true,
    layout: null,
    render_with_liquid: false,
    excerpt: "",
  };
  const post = "_posts/" + date + "-" + slug + ".html";
  const files = new Map([[post, "---\n" + JSON.stringify(metadata) + "\n---\n" + article.html]]);
  for (const [name, data] of article.assets) files.set(permalink.slice(1) + name, data);
  return files;
}

export function writeFiles(root, files) {
  for (const [name, bytes] of files) {
    const path = join(root, name);
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, bytes);
  }
}

// Prepare just this article against current main without switching the author's checkout.
export function openPR(article, config, files) {
  const branch = "writing/" + config.slug;
  const run = (cmd, args, cwd) => execFileSync(cmd, args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "inherit"] }).trim();
  const git = (...args) => run("git", args);
  git("fetch", "origin", "main");
  const work = mkdtempSync(join(tmpdir(), "article-"));
  git("worktree", "add", "--detach", work, "FETCH_HEAD");
  try {
    const inTree = (...args) => run("git", args, work);
    const posts = join(work, "_posts");
    if (existsSync(posts) && readdirSync(posts).some((name) => name.slice(11) === config.slug + ".html")) {
      throw Error("Already published on main: " + config.slug);
    }
    for (const name of files.keys()) if (existsSync(join(work, name))) throw Error("Already exists on main: " + name);
    writeFiles(work, files);
    inTree("add", "--force", "--", ...files.keys());
    inTree("commit", "-m", "Publish " + article.title);
    const remote = "refs/heads/" + branch;
    if (git("ls-remote", "--heads", "origin", remote)) {
      inTree("fetch", "origin", remote);
      if (inTree("rev-parse", "FETCH_HEAD^{tree}") !== inTree("rev-parse", "HEAD^{tree}")) throw Error("Different content on " + branch);
    } else inTree("push", "origin", "HEAD:" + remote);
    const existing = run("gh", ["pr", "list", "--head", branch, "--base", "main", "--json", "url", "--jq", ".[0].url // empty"]);
    return (
      existing ||
      run("gh", [
        "pr",
        "create",
        "--head",
        branch,
        "--base",
        "main",
        "--title",
        "Publish " + article.title,
        "--body",
        "Review the original HTML and bundled assets for " +
          article.url +
          ". Merging deploys the site. Syndication is handled separately by the local publishing command.",
      ])
    );
  } finally {
    git("worktree", "remove", "--force", work);
  }
}

export function savePreview(dir, article, files) {
  const mockSubstack = new Map(),
    mockX = new Map();
  for (const [file, bytes] of article.images) {
    mockSubstack.set(file, {
      url: file,
      imageWidth: bytes.readUInt32BE(16),
      imageHeight: bytes.readUInt32BE(20),
      bytes: bytes.length,
      contentType: "image/png",
    });
    mockX.set(file, file);
  }
  const pretty = (data) => JSON.stringify(data, null, 2) + "\n";
  const payload = substack(article, mockSubstack);
  const state = xArticle(article, mockX);
  rmSync(dir, { recursive: true, force: true });
  writeFiles(join(dir, "site"), files);
  writeFiles(dir, article.images);
  writeFiles(
    dir,
    new Map([
      ["proof.html", proof(article)],
      ["substack.json", pretty(JSON.parse(payload.draft_body))],
      ["x.json", pretty(state)],
    ])
  );
  const page = join(dir, "site", new URL(article.url).pathname, "index.html");
  mkdirSync(dirname(page), { recursive: true });
  writeFileSync(page, article.html);
  console.log("Preview:", page, "\nPR files:", [...files.keys()].join(", "));
}
