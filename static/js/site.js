const tabs = Array.from(document.querySelectorAll(".tabs a"));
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

function render() {
  const parts = location.hash.slice(1).split("/");
  const lang = parts[0] === "en" ? "en" : "zh";
  const page = sections.find(section => section.id === parts.at(-1)) || sections[0];
  const en = lang === "en";
  const previous = document.querySelector("main > section:not([hidden])");
  const focusPage = previous !== page && previous?.contains(document.activeElement);

  if (dialog.open) dialog.close();
  document.documentElement.lang = en ? "en" : "zh-CN";
  for (const item of translations) item.element.textContent = item[lang];
  for (const item of images) item.image.alt = item[lang];
  for (const section of sections) section.hidden = section !== page;
  for (const item of links) item.link.href = "#" + lang + "/" + item.page;
  for (const tab of tabs) {
    if (tab.hash.endsWith("/" + page.id)) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  document.querySelector(".tabs").setAttribute("aria-label", en ? "Sections" : "栏目");
  languageLink.href = "#" + (en ? "zh" : "en") + "/" + page.id;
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
  window.scrollTo(0, 0);
}

document.addEventListener("click", event => {
  const link = event.target.closest("a.zoom");
  if (!link || event.ctrlKey || event.metaKey || event.shiftKey || !dialog.showModal) return;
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
