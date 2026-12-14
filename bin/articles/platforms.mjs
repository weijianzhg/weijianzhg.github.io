import { setTimeout as sleep } from "node:timers/promises";
import { substack, xArticle } from "./formats.mjs";

async function request(url, headers, data, method = data ? "POST" : "GET") {
  const response = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(data),
    redirect: "error",
    signal: AbortSignal.timeout(60000),
  });
  if (!response.ok) throw Error(method + " " + url + " returned HTTP " + response.status);
  const result = await response.json();
  if (result.errors?.length) throw Error("API reported errors at " + url);
  return result;
}

function id(value) {
  if (!/^\d+$/.test(String(value))) throw Error("Missing or invalid ID in API response");
  return String(value);
}

export function substackClient(publication, sid) {
  if (!["notesfromzero", "latticeworkofmodels"].includes(publication)) throw Error("Unknown Substack publication");
  if (!sid) throw Error("Missing SUBSTACK_SID or ~/.config/substack/sid");
  const headers = { Cookie: "substack.sid=" + sid };
  const host = "https://" + publication + ".substack.com";
  const api = (path, body, method) => request(host + "/api/v1/" + path, headers, body, method);
  let byline;
  return {
    async check() {
      const profile = await request("https://substack.com/api/v1/user/profile/self", headers);
      const author = profile.publicationUsers?.find((user) => user.publication?.subdomain === publication);
      if (!author?.id || !profile.id) throw Error("No Substack byline found for " + publication);
      byline = { id: profile.id, publicationUserId: author.id };
    },
    async draft(article) {
      const uploads = new Map();
      for (const [name, bytes] of article.images) {
        const media = await api("image", { image: "data:image/png;base64," + bytes.toString("base64") });
        uploads.set(name, media);
      }
      const payload = substack(article, uploads);
      payload.draft_bylines = [byline];
      const draft = await api("drafts", payload);
      return { id: id(draft.id), url: host + "/publish/post/" + draft.id };
    },
    async publish(draft) {
      const path = "drafts/" + id(draft.id);
      const check = await api(path + "/prepublish");
      if (!Array.isArray(check.errors)) throw Error("Unexpected Substack prepublish response");
      const post = await api(path + "/publish", { send: false, share_automatically: false }, "PUT");
      if (!post.slug) throw Error("Check publication status in Substack");
      return host + "/p/" + post.slug;
    },
  };
}

export function xClient(token) {
  if (!token) throw Error("Missing X_USER_TOKEN (OAuth user access token)");
  const api = (path, body) => request("https://api.x.com/2/" + path, { Authorization: "Bearer " + token }, body);
  return {
    async check() {
      const { data } = await api("users/me");
      if (data?.username?.toLowerCase() !== "weijian") throw Error("X token does not belong to @Weijian");
    },
    async draft(article) {
      const uploads = new Map();
      for (const block of article.blocks.filter((b) => b.type === "image")) {
        const media = article.images.get(block.file).toString("base64");
        const { data } = await api("media/upload", { media, media_category: "tweet_image" });
        const mediaId = id(data.id);
        let info = data.processing_info;
        for (let attempt = 0; info && info.state !== "succeeded"; attempt++) {
          if (info.state === "failed" || attempt === 10) throw Error("X did not process " + block.file);
          await sleep((info.check_after_secs || 1) * 1000);
          info = (await api("media/upload?media_id=" + mediaId)).data.processing_info;
        }
        await api("media/metadata", { id: mediaId, metadata: { alt_text: { text: block.alt } } });
        uploads.set(block.file, mediaId);
      }
      const { data } = await api("articles/draft", xArticle(article, uploads));
      return { id: id(data.id), url: "https://x.com/compose/articles/edit/" + data.id };
    },
    async publish(draft) {
      const { data } = await request(
        "https://api.x.com/2/articles/" + id(draft.id) + "/publish",
        { Authorization: "Bearer " + token },
        undefined,
        "POST"
      );
      return "https://x.com/Weijian/status/" + id(data.post_id);
    },
  };
}
