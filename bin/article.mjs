import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { existsSync, mkdirSync, readFileSync, writeFileSync, renameSync, rmdirSync } from "node:fs";
import { homedir } from "node:os";
import { basename, extname, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { render } from "./articles/render.mjs";
import { substackClient, xClient } from "./articles/platforms.mjs";
import { openPR, savePreview, siteFiles, sha } from "./articles/site.mjs";

const usage = `npm run article -- preview|stage ARTICLE.html [--slug name] [--date YYYY-MM-DD] [--publication notesfromzero|latticeworkofmodels]
  stage opens a site PR and creates remote drafts. Use --skip-x or --skip-substack to omit a channel.
  Add --publish to stage to wait for deployment and publish publicly (no subscriber email).
npm run article -- publish SLUG    Publish staged drafts once the original is live.`;
const configFile = (name) => {
  const path = join(homedir(), ".config/substack", name);
  return existsSync(path) ? readFileSync(path, "utf8").trim() : undefined;
};

export async function main(argsList, createPR = openPR, workspace = ".publishing") {
  const {
    values: args,
    positionals: [action, input, ...extra],
  } = parseArgs({
    args: argsList,
    allowPositionals: true,
    options: {
      slug: { type: "string" },
      date: { type: "string" },
      publication: { type: "string" },
      "skip-x": { type: "boolean" },
      "skip-substack": { type: "boolean" },
      publish: { type: "boolean" },
      help: { type: "boolean" },
    },
  });
  if (args.help) return console.log(usage);
  if (
    !["preview", "stage", "publish"].includes(action) ||
    !input ||
    extra.length ||
    (action === "publish" && Object.keys(args).length) ||
    (action === "preview" && args.publish)
  )
    throw Error(usage);
  const slug =
    action === "publish"
      ? input
      : args.slug ??
        basename(input, extname(input))
          .toLowerCase()
          .replace(/[^a-z0-9]+/g, "-")
          .replace(/^-|-$/g, "");
  if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(slug)) throw Error("Supply a lowercase --slug like chart-notes");
  const dir = resolve(workspace, slug);
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const lock = join(dir, "lock");
  mkdirSync(lock);
  try {
    const file = join(dir, "state.json");
    const saved = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : null;
    if (action === "publish" && !saved) throw Error("No staged article for " + slug);
    const today = new Date().toISOString().slice(0, 10);
    const date = args.date ?? saved?.date ?? today;
    if (!/^\d{4}-\d\d-\d\d$/.test(date) || new Date(date).toISOString().slice(0, 10) !== date || date > today)
      throw Error("Use a valid date through today (UTC)");
    const publication = args.publication ?? saved?.publication ?? process.env.SUBSTACK_SUBDOMAIN ?? configFile("subdomain") ?? "notesfromzero";
    if (!["notesfromzero", "latticeworkofmodels"].includes(publication)) throw Error("Unknown publication");
    const url = "https://weijian.ai/writing/" + date.slice(0, 4) + "/" + slug + "/";
    const state = saved ?? { date, publication, slug, drafts: {}, published: {} };
    function save() {
      writeFileSync(file + ".tmp", JSON.stringify(state, null, 2) + "\n", { mode: 0o600 });
      renameSync(file + ".tmp", file);
    }
    let article, files;
    if (action !== "publish") {
      article = await render(resolve(input), url);
      files = siteFiles(article, { slug, date, publication });
      savePreview(join(dir, "preview"), article, files);
      if (action === "preview") return;
      const channels = [];
      if (!args["skip-substack"]) channels.push("substack");
      if (!args["skip-x"]) channels.push("x");
      const digest = sha(JSON.stringify([...files].map(([key, data]) => [key, sha(data)]).sort()));
      if (saved && (saved.digest !== digest || saved.channels.join() !== channels.join()))
        throw Error("Article or channels changed since staging. Review " + file + " before proceeding.");
      Object.assign(state, { digest, channels, htmlHash: sha(article.html) });
    }
    if (state.pending) throw Error("Check " + state.pending + " remotely before retrying. See " + file);
    const clients = {};
    for (const key of state.channels) {
      if (state.published[key]) continue;
      clients[key] = key === "x" ? xClient(process.env.X_USER_TOKEN) : substackClient(publication, process.env.SUBSTACK_SID || configFile("sid"));
      await clients[key].check();
    }
    // Record uncertain writes before sending. Never replay on a lost response.
    async function record(kind, key, operation) {
      state.pending = kind + " " + key;
      save();
      state[kind][key] = await operation();
      delete state.pending;
      save();
    }
    if (action === "stage") {
      state.pr ??= createPR(article, state, files);
      save();
      console.log("Site PR:", state.pr);
      for (const [key, client] of Object.entries(clients)) {
        if (!state.drafts[key]) await record("drafts", key, () => client.draft(article));
        console.log(key, state.drafts[key].url);
      }
      if (!args.publish) return;
    }
    if (!state.pr || !state.channels.every((key) => state.drafts[key])) throw Error("Finish staging all drafts first");
    if (!Object.keys(clients).length) return console.log(state.published);
    console.log("Checking deployment of", url);
    const deadline = Date.now() + (args.publish ? 3600000 : 0);
    while (true) {
      const live = await fetch(url, { redirect: "error", cache: "no-store", signal: AbortSignal.timeout(20000) });
      if (live.ok && sha(await live.text()) === state.htmlHash) break;
      if (Date.now() >= deadline) throw Error("Staged HTML is not live. After deployment run npm run article -- publish " + slug);
      await sleep(30000);
    }
    for (const [key, client] of Object.entries(clients)) {
      await record("published", key, () => client.publish(state.drafts[key]));
      console.log(key, state.published[key]);
    }
  } finally {
    rmdirSync(lock);
  }
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  main(process.argv.slice(2)).catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
