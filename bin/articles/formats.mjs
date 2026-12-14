function textNode(run) {
  const marks = [];
  for (const [key, type] of Object.entries({ bold: "strong", italic: "em", strikethrough: "strike", code: "code" })) {
    if (run[key]) marks.push({ type });
  }
  if (run.href) marks.push({ type: "link", attrs: { href: run.href, target: "_blank", rel: "noopener" } });
  return { type: "text", text: run.text, marks };
}

export function substack({ title, blocks }, uploads) {
  const content = [];
  let previous;
  for (const block of blocks) {
    const paragraph = { type: "paragraph", content: block.runs?.map(textNode) };
    switch (block.type) {
      case "image": {
        const { url, imageWidth, imageHeight, bytes, contentType } = uploads.get(block.file);
        if (!url || !imageWidth || !imageHeight || !bytes) throw Error("Missing Substack upload metadata for " + block.file);
        const attrs = {
          src: url,
          width: imageWidth,
          height: imageHeight,
          bytes,
          type: contentType,
          alt: block.alt,
          srcNoWatermark: null,
          fullscreen: null,
          imageSize: null,
          resizeWidth: null,
          title: null,
          href: null,
          belowTheFold: false,
          topImage: block.cover,
          internalRedirect: null,
        };
        const children = [{ type: "image2", attrs }];
        if (block.caption) children.push({ type: "caption", content: [{ type: "text", text: block.caption }] });
        content.push({ type: "captionedImage", content: children });
        break;
      }
      case "rule":
        content.push({ type: "horizontal_rule" });
        break;
      case "code":
        content.push({ type: "code_block", content: [{ type: "text", text: block.text }] });
        break;
      case "heading":
        content.push({ ...paragraph, type: "heading", attrs: { level: Math.min(4, block.level) } });
        break;
      case "quote":
        content.push({ type: "blockquote", content: [paragraph] });
        break;
      case "item":
        if (previous?.group !== block.group) content.push({ type: block.ordered ? "ordered_list" : "bullet_list", content: [] });
        content.at(-1).content.push({ type: "list_item", content: [paragraph] });
        break;
      default:
        content.push(paragraph);
    }
    previous = block;
  }
  return { draft_title: title, draft_body: JSON.stringify({ type: "doc", content }), type: "newsletter", draft_bylines: [] };
}

export function xArticle({ title, blocks }, uploads) {
  const body = { title, content_state: { blocks: [], entities: [] } };
  const { entities, blocks: out } = body.content_state;
  function entity(type, data, offset, length) {
    const key = entities.length;
    const mutability = ["link", "markdown"].includes(type) ? "mutable" : "immutable";
    entities.push({ key: String(key), value: { type, mutability, data } });
    return { key, offset, length };
  }
  function atomic(type, data) {
    out.push({ type: "atomic", text: " ", entity_ranges: [entity(type, data, 0, 1)] });
  }
  for (const block of blocks) {
    if (block.type === "image") {
      const media = { media_category: "tweet_image", media_id: uploads.get(block.file) };
      if (!media.media_id) throw Error("Missing X media ID");
      if (block.cover) {
        if (body.cover_media) throw Error("Select only one data-cover");
        body.cover_media = media;
      }
      atomic("image", { media_items: [media], caption: block.caption });
    } else if (block.type === "rule") atomic("divider", {});
    else if (block.type === "code") {
      const fence = "`".repeat(Math.max(2, ...(block.text.match(/`+/g) || []).map((s) => s.length)) + 1);
      atomic("markdown", { markdown: fence + "\n" + block.text + "\n" + fence });
    } else {
      const type = {
        heading: block.level === 2 ? "header-one" : "header-two",
        item: block.ordered ? "ordered-list-item" : "unordered-list-item",
        quote: "blockquote",
        paragraph: "unstyled",
      }[block.type];
      const row = { type, text: "", inline_style_ranges: [], entity_ranges: [] };
      for (const run of block.runs) {
        const offset = row.text.length,
          length = run.text.length;
        row.text += run.text;
        for (const style of ["bold", "italic", "strikethrough"]) {
          if (run[style]) row.inline_style_ranges.push({ style, offset, length });
        }
        if (run.href) row.entity_ranges.push(entity("link", { url: run.href }, offset, length));
      }
      out.push(row);
    }
  }
  return body;
}

// Portable reading copy for proofing or pasting into an editor during an API outage.
export function proof({ title, blocks }) {
  const escape = (text) => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
  function inline(run) {
    let value = escape(run.text).replaceAll("\n", "<br>");
    for (const [mark, tag] of Object.entries({ bold: "strong", italic: "em", strikethrough: "s", code: "code" })) {
      if (run[mark]) value = "<" + tag + ">" + value + "</" + tag + ">";
    }
    return run.href ? '<a href="' + escape(run.href) + '">' + value + "</a>" : value;
  }
  const body = [
    '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
    "<title>" +
      escape(title) +
      "</title><style>body{max-width:42rem;margin:4rem auto;padding:0 5%;font:1.14rem/1.6 system-ui;color:#17202b}figure{margin:2rem 0}img{max-width:100%}figcaption{font-size:0.9rem;color:#505969}pre{overflow:auto}</style>",
    "<h1>" + escape(title) + "</h1>",
  ];
  blocks.forEach((block, i) => {
    if (block.type === "image") {
      body.push(
        '<figure><img src="' + block.file + '" alt="' + escape(block.alt) + '"><figcaption>' + escape(block.caption) + "</figcaption></figure>"
      );
    } else if (block.type === "rule") body.push("<hr>");
    else if (block.type === "code") body.push("<pre>" + escape(block.text) + "</pre>");
    else {
      const tag = { item: "li", heading: "h" + block.level, quote: "blockquote", paragraph: "p" }[block.type];
      const list = block.ordered ? "ol" : "ul";
      if (block.group && blocks[i - 1]?.group !== block.group) body.push("<" + list + ">");
      body.push("<" + tag + ">" + block.runs.map(inline).join("") + "</" + tag + ">");
      if (block.group && blocks[i + 1]?.group !== block.group) body.push("</" + list + ">");
    }
  });
  return body.join("\n") + "</html>";
}
