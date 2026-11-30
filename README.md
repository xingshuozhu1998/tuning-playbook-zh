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

## 验证记录

本地浏览器检查已通过：1440px 桌面与 390px 手机视口均无横向溢出；正文 76 个标题、32 个 LaTeX 公式正常显示，未出现 JavaScript 或公式渲染错误；30 个折叠章节可统一展开、收起，目录跳转会自动展开目标所在章节。远端 Markdown 和生成页面已与本地文件逐字核对。

原文图 3 引用的 `have_we_sampled_enough.png` 返回 404，其余 10 张引用图片可访问。当前仍保留原始图片链接；仓库中的 `validation_error_vs_num_trials.png` 可作为网页替代候选，待维护者确认。此问题不影响正文、目录与公式阅读。
