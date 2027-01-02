const tabs = Array.from(document.querySelectorAll(".tabs a"));
const footerNav = document.querySelector("footer nav");
footerNav.replaceChildren(...tabs.map(tab => tab.cloneNode(true)));
const sections = Array.from(document.querySelectorAll("main > section"));
const links = Array.from(document.querySelectorAll("a[href^='#']:not(.lang)"), link => ({
  link, page: link.hash.slice(1)
}));
const translations = Array.from(document.querySelectorAll("[data-en]"), element => ({
  element, zh: element.textContent, en: element.dataset.en
}));
const images = Array.from(document.querySelectorAll("[data-alt]"), image => ({
  image, zh: image.alt, en: image.dataset.alt
}));
const languageLink = document.querySelector(".lang");
const dialog = document.querySelector("dialog");
const drawing = document.querySelector("canvas");
const reader = document.querySelector(".reader");
const content = reader.querySelector(".post-content");
const posts = Array.from(document.querySelectorAll(".posts a"), link => ({
  link, slug: link.hash.split("/")[1]
}));
window.blogPosts = Object.create(null);

function icon(name) {
  return `<svg class="icon" aria-hidden="true"><use href="#${name}"/></svg>`;
}

// Scholar imports may contain punctuation or HTML characters in titles and author names.
function escapeText(text) {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}

function renderPapers(language) {
  document.querySelector(".papers").innerHTML = window.research.papers.map(paper => {
    const {title, authors, venue, year, url, pdf, figure} = paper;
    const thumbnail = figure ? `
      <a class="zoom" href="${figure.src}">
        <img loading="lazy" src="${figure.src}" alt="${escapeText(figure[language])}">
        ${icon("expand")}
      </a>` : "";
    const metadata = `<div class="meta"><time>${year}</time><span>${escapeText(venue)}</span></div>`;
    return `<li>
      ${thumbnail || metadata}
      <div class="citation">
        ${figure ? metadata : ""}
        <h2><a href="${escapeText(url)}">${escapeText(title)} ${icon("out")}</a></h2>
        <p>${escapeText(authors).replace(/\b(?:Xiangji|X) Zeng\b|曾祥极/g, "<b>$&</b>")}</p>
        ${pdf ? `<a class="action" href="${escapeText(pdf)}">PDF ${icon("out")}</a>` : ""}
      </div>
    </li>`;
  }).join("");
}

// Load only the selected post. Classic scripts also work in local file previews.
function loadPost(post) {
  if (post.loaded) return post.loaded;
  const script = document.createElement("script");
  script.src = "post/" + post.slug + ".js";
  post.loaded = new Promise((resolve, reject) => {
    script.onload = () => window.blogPosts[post.slug] ? resolve(window.blogPosts[post.slug]) : reject();
    script.onerror = reject;
    document.head.append(script);
  }).catch(error => {
    post.loaded = null;
    throw error;
  }).finally(() => script.remove());
  return post.loaded;
}

function renderPostNav(post, en) {
  const date = post.link.querySelector("time");
  reader.querySelector("time").replaceWith(date.cloneNode(true));
  const language = post.link.querySelector("small").textContent;
  reader.querySelector(".meta span").textContent = language;
  content.lang = language === "EN" ? "en" : "zh-CN";

  const pager = reader.querySelector(".post-pager");
  pager.setAttribute("aria-label", en ? "More posts" : "更多文章");
  pager.replaceChildren();
  const index = posts.indexOf(post);
  for (const offset of [-1, 1]) {
    const adjacent = posts[index + offset];
    if (!adjacent) continue;
    const next = offset === 1;
    const label = next ? (en ? "Next post" : "下一篇") : (en ? "Previous post" : "上一篇");
    const link = document.createElement("a");
    link.href = adjacent.link.hash;
    link.rel = next ? "next" : "prev";
    link.innerHTML = `<span>${icon("arrow")}${label}</span>`;
    link.append(adjacent.link.querySelector("h3").textContent);
    pager.append(link);
  }
}

function jumpToHeading(anchor) {
  const target = Array.from(content.querySelectorAll("[id]")).find(
    heading => encodeURIComponent(heading.id) === anchor
  );
  target?.scrollIntoView();
}

async function render() {
  const hash = location.hash;
  const parts = hash.slice(1).split("/");
  const lang = ["zh", "en"].includes(parts[0]) ? parts.shift() : "zh";
  const [id, slug, anchor] = parts;
  const page = sections.find(section => section.id === id) || sections[0];
  // Only slugs from the blog index can load files.
  const post = page.id === "blog" && posts.find(item => item.slug === slug);
  const route = post ? "blog/" + post.slug : page.id;
  const en = lang === "en";
  const previous = document.querySelector("main > section:not([hidden])");
  const samePost = post && previous === page && !reader.hidden && content.dataset.slug === post.slug;
  const switchingLanguage = samePost && !document.documentElement.lang.startsWith(lang);
  const focusPage = previous?.contains(document.activeElement) && !samePost;

  if (dialog.open) dialog.close();
  document.documentElement.lang = en ? "en" : "zh-CN";
  for (const item of translations) item.element.textContent = item[lang];
  for (const item of images) item.image.alt = item[lang];
  for (const section of sections) section.hidden = section !== page;
  document.querySelector(".blog-index").hidden = !!post;
  reader.hidden = !post;
  for (const item of links) item.link.href = "#" + lang + "/" + item.page;
  for (const tab of [...tabs, ...footerNav.children]) {
    if (tab.hash.endsWith("/" + page.id)) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  document.querySelector(".tabs").setAttribute("aria-label", en ? "Sections" : "栏目");
  footerNav.setAttribute("aria-label", en ? "Footer navigation" : "页尾导航");
  languageLink.href = "#" + (en ? "zh" : "en") + "/" + route + (post && anchor ? "/" + anchor : "");
  languageLink.lang = en ? "zh-CN" : "en";
  languageLink.setAttribute("aria-label", en ? "切换到中文" : "Switch to English");
  document.querySelector("dialog button").setAttribute("aria-label", en ? "Close" : "关闭");
  const name = en ? "Xiangji Zeng" : "曾祥极";
  document.title = page.id === "about" ? name + (en ? " | 曾祥极" : " | Xiangji Zeng")
    : page.querySelector("h1").textContent + " | " + name;
  if (page.id === "papers") renderPapers(lang);
  if (focusPage) {
    page.tabIndex = -1;
    page.focus({preventScroll: true});
  }
  if (!samePost) window.scrollTo(0, 0);
  if (!post) return;

  renderPostNav(post, en);
  if (!samePost) {
    content.textContent = en ? "Loading…" : "正在加载…";
    delete content.dataset.slug;
    try {
      const html = await loadPost(post);
      if (location.hash !== hash) return;
      content.innerHTML = html;
      content.dataset.slug = post.slug;
    } catch {
      if (location.hash === hash) content.textContent = en
        ? "Could not load this post. Please refresh the page."
        : "文章加载失败，请刷新页面重试。";
      return;
    }
  }
  document.title = content.querySelector("h1").textContent + " | " + name;
  for (const link of content.querySelectorAll('a[href^="#"]')) {
    link.dataset.heading ??= link.hash.slice(1);
    link.href = "#" + lang + "/" + route + "/" + link.dataset.heading;
  }
  if (history.state?.postHash === hash) window.scrollTo(0, history.state.readingY);
  else if (anchor && !switchingLanguage) jumpToHeading(anchor);
  else if (!switchingLanguage) window.scrollTo(0, 0);
}

document.addEventListener("click", event => {
  const link = event.target.closest("a");
  if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  if (!reader.hidden && link.matches('a[href^="#"]')) {
    if (link.hash === location.hash && link.dataset.heading) {
      event.preventDefault();
      jumpToHeading(link.dataset.heading);
      return;
    }
    // Save the reading position on this history entry before the tab changes.
    history.replaceState({postHash: location.hash, readingY: window.scrollY}, "");
  }
  if (!link.matches(".zoom") || !dialog.showModal) return;
  event.preventDefault();
  const img = link.querySelector("img");
  dialog.querySelector("img").src = link.href;
  dialog.querySelector("#caption").textContent = img.alt;
  dialog.showModal();
});
dialog.addEventListener("click", event => {
  if (event.target === dialog) dialog.close();
});
window.addEventListener("hashchange", render);
render();
new ResizeObserver(() => {
  if (drawing.clientWidth) drawArt(drawing);
}).observe(drawing);
