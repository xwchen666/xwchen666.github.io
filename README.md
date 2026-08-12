# Xiaowei Personal Homepage

个人主页第一版，包含个人介绍、系列 Blog、Slides、Projects 与 CV 页面结构。

## 已发布内容

### 大模型基础科普

- GPT 网络结构：长文 + Slides
- Post-Training 算法：长文 + Slides

### 机器学习工程基础

- 机器学习基础知识：长文 + Slides

只有在 `learning` 工作区中明确审核通过的文章会复制到本仓库。未审核大纲、Notebook、视频笔记和中间产物不会进入发布目录。

## 内容结构

每篇文章是一个独立内容单元：

```text
content/blog/<series>/<article>/
├── article.md
├── slides.html
└── figures/
```

`scripts/prepare-content.mjs` 会在构建前生成网页所需的 Slides 和图片资源。`scripts/export-static.mjs` 会输出可由 GitHub Pages 直接托管的纯静态网站。

## 本地开发

需要 Node.js 22.13 或更新版本。

```bash
npm install
npm run dev
```

## GitHub Pages

将仓库命名为 `<github-username>.github.io`，推送到 `main` 分支后，GitHub Actions 会自动构建并发布 `pages-dist`。

首次发布时，在仓库的 **Settings → Pages → Build and deployment** 中选择 **GitHub Actions**。

