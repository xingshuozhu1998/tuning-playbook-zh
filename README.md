# Deep Learning Tuning Playbook 中文阅读站

本仓库发布 Google Research 的 [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) 中文译本。

- 阅读地址：<https://xingshuozhu1998.github.io/tuning-playbook-zh/>
- [中文 Markdown](README_zh.md) 与 [贡献指南译文](CONTRIBUTING_zh.md)
- [英文原作固定版本](https://github.com/google-research/tuning_playbook/tree/7554a51f5d3002ba90308d39701b586f5a9b962e)

译文由 GPT-6.2-sol 生成并经审校，保留英文标题、专业术语、原链接、代码、公式及 Markdown 结构。本站对原作的改动为中文翻译与网页排版。原作者为 Varun Godbole、George E. Dahl、Justin Gilmer、Christopher J. Shallue、Zachary Nado；原作许可见 [LICENSE](LICENSE)，引用信息见 [CITATION.bib](CITATION.bib)。本站是非官方译本。

## 生成和发布

`build.py` 从两份中文 Markdown 生成 `index.html` 与 `contributing.html`，保护公式不被 Markdown 转义规则改写，并保留原目录中大小写不同的锚点链接。网页由静态 HTML 提供正文；MathJax 从 jsDelivr 加载并显示公式。目录跳转会打开目标所在的折叠章节。

```bash
python -m pip install -r requirements.txt
python build.py
python -m http.server 8000 --bind 127.0.0.1
```

本地打开 <http://127.0.0.1:8000/>。修改译文后重新运行 `python build.py`，将 Markdown 与生成的 HTML 一起提交。GitHub Pages 发布源使用 `main` 分支的 `/(root)`；`.nojekyll` 使已生成的页面直接发布。

主页仓库 `xingshuozhu1998.github.io` 的 `knownSites` 配置保存本站中文介绍，主页会自动收录启用了 Pages 的公开仓库。
