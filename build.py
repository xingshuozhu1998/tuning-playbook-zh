#!/usr/bin/env python3
"""从原样保存的中文 Markdown 生成 GitHub Pages 阅读页，不修改译文源文件。"""
import html
import re
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.footnote import footnote_plugin

ROOT = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/google-research/tuning_playbook"
REVISION = "7554a51f5d3002ba90308d39701b586f5a9b962e"
MATH = re.compile(r"\$\$.*?\$\$|(?<!\$)\$[^$\n]+\$", re.S)

STYLE = """
:root{color-scheme:light;--ink:#17212f;--muted:#56647a;--line:#dfe5ed;--blue:#285be6;--paper:#f7f8fa}
*{box-sizing:border-box}html{scroll-padding-top:6rem}body{margin:0;color:var(--ink);background:var(--paper);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans SC","Microsoft YaHei",sans-serif;font-size:16px;line-height:1.85}
a{color:var(--blue);text-underline-offset:.2em;overflow-wrap:anywhere}a:hover{text-decoration-thickness:2px}a:focus-visible,button:focus-visible,summary:focus-visible{outline:3px solid var(--blue);outline-offset:4px}
.topbar{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line)}.topbar-inner{max-width:1440px;margin:auto;padding:1rem 2rem;display:flex;align-items:center;justify-content:space-between;gap:1rem}.brand{font-weight:700;text-decoration:none;color:var(--ink)}.topnav{display:flex;gap:1.25rem;font-size:.875rem;flex-wrap:wrap}
.layout{display:grid;grid-template-columns:255px minmax(0,1fr);max-width:1440px;margin:auto;gap:2.5rem;padding:2rem}.sidebar{position:sticky;top:6rem;align-self:start;max-height:calc(100vh - 7rem);overflow:auto;font-size:.875rem}.sidebar h2{font-size:1rem;margin:0 0 1rem}.sidebar ul{list-style:none;margin:0;padding:0}.sidebar li{margin:0 0 .65rem}.sidebar a{color:var(--muted);text-decoration:none}.sidebar a:hover{color:var(--blue)}
.content{min-width:0;background:white;border:1px solid var(--line);border-radius:14px;padding:clamp(1.25rem,4vw,3.5rem);max-width:1040px}.edition{color:var(--muted);font-size:.875rem;border-bottom:1px solid var(--line);padding-bottom:1.25rem;margin-bottom:1.5rem}.edition p{margin:.4rem 0}.controls{display:flex;gap:.75rem;flex-wrap:wrap;margin-top:1rem}button{font:inherit;font-size:.875rem;color:var(--ink);border:1px solid var(--line);background:white;border-radius:6px;padding:.4rem .8rem;cursor:pointer}button:hover{background:var(--paper)}
article{overflow-wrap:anywhere}article h1{font-size:clamp(1.8rem,3.5vw,2.65rem);line-height:1.25;margin:0 0 1.5rem;letter-spacing:-.035em}article h2{font-size:1.65rem;line-height:1.4;margin:3rem 0 1.25rem;padding-top:.5rem;border-top:1px solid var(--line)}article h3{font-size:1.3rem;line-height:1.5;margin:2.25rem 0 1rem}article h4,article h5{font-size:1.05rem;line-height:1.6;margin:1.75rem 0 .8rem}article p{margin:.9rem 0}article li{margin:.4rem 0}article ul,article ol{padding-left:1.5rem}article ul ul,article ol ul{margin:.4rem 0}article blockquote{margin:1rem 0;border-left:3px solid var(--blue);padding:.5rem 1.25rem;background:var(--paper)}
code,pre{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.875em}code{background:#eff2f7;padding:.1em .3em;border-radius:4px}pre{padding:1.25rem;background:#eff2f7;border-radius:8px;overflow:auto;line-height:1.7;white-space:pre}pre code{padding:0;background:transparent}img{max-width:100%;height:auto}article p:has(>img){overflow:auto}summary{cursor:pointer;color:var(--blue);padding:.5rem .75rem;background:var(--paper);border-radius:6px;font-size:.875rem}details{margin:1rem 0}details[open]>summary{margin-bottom:1rem}details>br{display:none}mjx-container[display="true"]{overflow-x:auto;overflow-y:hidden;padding:.6rem 0}table{display:block;max-width:100%;overflow:auto;border-collapse:collapse}th,td{padding:.6rem;border:1px solid var(--line)}.anchor-alias{scroll-margin-top:6rem}.footnotes{font-size:.875rem}.footer{padding-top:2rem;margin-top:3rem;border-top:1px solid var(--line);font-size:.875rem;color:var(--muted)}.skip{position:absolute;left:1rem;top:-5rem;background:white;padding:.5rem;z-index:10}.skip:focus{top:.5rem}
@media(max-width:960px){.layout{grid-template-columns:210px minmax(0,1fr);gap:1.25rem;padding:1.25rem}.topbar-inner{padding:1rem 1.25rem}}
@media(max-width:720px){.topbar{position:static}.topbar-inner{display:block}.topnav{margin-top:.5rem;gap:.75rem}.layout{display:block;padding:1rem}.sidebar{position:static;max-height:none;margin:0 0 1rem;border:1px solid var(--line);padding:1rem;background:white;border-radius:10px}.sidebar nav{columns:2;column-gap:1rem}.sidebar li{break-inside:avoid}.content{padding:1.2rem}.controls{gap:.5rem}article h2{font-size:1.4rem}article h3{font-size:1.15rem}article ul,article ol{padding-left:1.2rem}img[width="49%"]{width:100%}html{scroll-padding-top:1rem}}
@media print{.topbar,.sidebar,.controls,.skip{display:none}.layout{display:block;padding:0}.content{border:0;max-width:none;padding:0}details{display:block}a{color:inherit}}
"""

SCRIPT = """
// 原文目录包含大小写不同的 fragment；页面生成时保留其别名，并在跳转时打开所在折叠节。
function revealHash() {
  const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (!target) return;
  for (let node = target.parentElement; node; node = node.parentElement) {
    if (node.tagName === 'DETAILS') node.open = true;
  }
  requestAnimationFrame(() => target.scrollIntoView({block: 'start'}));
}
window.addEventListener('hashchange', revealHash);
window.addEventListener('load', revealHash);
document.querySelectorAll('[data-expand]').forEach(button => {
  button.addEventListener('click', () => {
    document.querySelectorAll('article details').forEach(section => { section.open = button.dataset.expand === 'true'; });
  });
});
"""


def render(source):
    """先保护 LaTeX，避免 Markdown 的转义和强调规则改写公式。"""
    formulas = []

    def hold(match):
        formulas.append(match.group())
        return f"TUNINGMATHPLACEHOLDER{len(formulas) - 1}END"

    prepared = MATH.sub(hold, source)
    parser = MarkdownIt("commonmark", {"html": True}).use(footnote_plugin)
    environment = {}
    tokens = parser.parse(prepared, environment)
    fragments = set(re.findall(r"\]\(#([^)]*)\)", source))
    headings = []
    counts = {}
    for index, token in enumerate(tokens):
        if token.type != "heading_open":
            continue
        inline = tokens[index + 1]
        label = "".join(child.content for child in inline.children if child.type in {"text", "code_inline"})
        slug = re.sub(r"[^\w\- ]", "", label.lower()).replace(" ", "-")
        occurrence = counts.get(slug, 0)
        counts[slug] = occurrence + 1
        slug = f"{slug}-{occurrence}" if occurrence else slug
        token.attrSet("id", slug)
        headings.append((token.tag, slug, label))
    rendered = parser.renderer.render(tokens, parser.options, environment)
    for _, slug, _ in headings:
        aliases = sorted(fragment for fragment in fragments if fragment != slug and fragment.lower() == slug)
        alias_html = "".join(f'<span class="anchor-alias" id="{html.escape(alias, quote=True)}"></span>' for alias in aliases)
        if alias_html:
            rendered = re.sub(rf'(<h[1-6] id="{re.escape(slug)}">)', lambda match: match[1] + alias_html, rendered)
    for index, formula in enumerate(formulas):
        rendered = rendered.replace(f"TUNINGMATHPLACEHOLDER{index}END", html.escape(formula))
    return rendered


def build_page(filename, output, title):
    source = (ROOT / filename).read_text()
    content = render(source)
    labels = [
        ("who-is-this-document-for", "适用读者"),
        ("guide-for-starting-a-new-project", "启动新项目"),
        ("a-scientific-approach-to-improving-model-performance", "实验设计与调优"),
        ("determining-the-number-of-steps-for-each-training-run", "确定训练步数"),
        ("additional-guidance-for-the-training-pipeline", "训练流程建议"),
        ("faqs", "常见问题"),
        ("citing", "引用原文"),
    ]
    prefix = "" if output == "index.html" else "index.html"
    navigation = "".join(f'<li><a href="{prefix}#{slug}">{label}</a></li>' for slug, label in labels)
    controls = '<div class="controls"><button type="button" data-expand="true">展开全部章节</button><button type="button" data-expand="false">收起全部章节</button></div>' if output == "index.html" else ""
    page = f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Tuning Playbook</title>
<meta name="description" content="Deep Learning Tuning Playbook 中文阅读站，涵盖 hyperparameter tuning、实验设计和训练调试，保留英文标题、专业术语、公式与代码。">
<meta name="theme-color" content="#f7f8fa">
<style>{STYLE}</style>
<script>window.MathJax = {{tex: {{inlineMath: [['$', '$']], displayMath: [['$$', '$$']]}}, svg: {{fontCache: 'global'}}, startup: {{pageReady: () => MathJax.startup.defaultPageReady().then(() => {{ if (location.hash) revealHash(); }})}}}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@4.0.0/tex-svg.js"></script>
</head>
<body>
<a class="skip" href="#reading">跳到正文</a>
<header class="topbar"><div class="topbar-inner"><a class="brand" href="index.html">Tuning Playbook · 中文阅读</a><nav class="topnav" aria-label="网站导航"><a href="https://xingshuozhu1998.github.io/">学习主页</a><a href="contributing.html">贡献指南</a><a href="{filename}" download>下载 Markdown</a><a href="{UPSTREAM}">英文原文</a></nav></div></header>
<div class="layout"><aside class="sidebar"><h2>阅读导航</h2><nav aria-label="主要章节"><ul>{navigation}</ul></nav></aside>
<main class="content" id="reading"><div class="edition"><p>Deep Learning Tuning Playbook 中文译本</p><p>保留英文标题和专业术语；中文翻译由 GPT-6.2-sol 生成并经审校。原作者及引用信息见正文。</p>{controls}</div>
<article>{content}</article>
<footer class="footer"><p>原作：Varun Godbole、George E. Dahl、Justin Gilmer、Christopher J. Shallue、Zachary Nado。</p><p>依据 <a href="{UPSTREAM}/tree/{REVISION}">google-research/tuning_playbook 的 {REVISION[:7]} 版本</a>翻译。原作采用 <a href="LICENSE">CC BY 4.0</a>；本仓库保留许可与 <a href="CITATION.bib">BibTeX 引用</a>。</p><p><a href="https://github.com/xingshuozhu1998/tuning-playbook-zh">本站源码</a> · <a href="#reading">返回正文开头</a></p></footer>
</main></div>
<script>{SCRIPT}</script>
</body></html>
'''
    (ROOT / output).write_text(page)
    print(f"生成 {output}：{len(page.encode())} bytes")


if __name__ == "__main__":
    build_page("README_zh.md", "index.html", "Deep Learning Tuning Playbook 中文版")
    build_page("CONTRIBUTING_zh.md", "contributing.html", "贡献指南")
