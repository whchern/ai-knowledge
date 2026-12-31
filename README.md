# ai-knowledge

个人 AI 知识库站点（VitePress），从飞书知识库迁移而来。

- 站点地址（推送后）：`https://<你的GitHub用户名>.github.io/ai-knowledge/`
- 内容已转入本仓库维护，飞书仅作历史存档（快照在 `ai-knowledge/_meta/snapshots/`）

## 目录结构

```
ai-knowledge-site/
├── docs/
│   ├── .vitepress/          # 站点配置（config.mts）+ 自定义主题（theme/）+ 动态侧边栏（sidebar.mts）
│   ├── public/              # 静态资源目录（VitePress 约定：构建时原样拷贝到站点根）
│   │   └── assets/          #   └─ 全部图片，按 <分类>/<文档名>/<序号> 归档
│   ├── math/ nlp/ cv/ ...   # 28 个主题域目录（沿用原飞书知识库层级）
│   ├── notes/               # 自由笔记区
│   ├── index.md             # 首页（含更新热力图）
│   └── map.md               # 全站地图
├── scripts/                 # 站点数据脚本（gen_activity.mjs 生成热力图数据，构建时自动跑）
├── node_modules/            # npm 依赖（自动生成、已 gitignore，不进仓库；npm install 可重建）
├── package.json             # 依赖清单与命令（dev/build/preview）
└── .github/workflows/deploy.yml   # push 自动部署
```

## 如何新增 / 修改文档

**两步完成**：把 `.md` 文件放进对应主题目录（或 `notes/`），顶部写上标题：

```markdown
---
title: 你的文档标题
---

正文……
```

- **侧边栏自动出现**新文档（扫描目录动态生成，无需注册）
- **文件名 = URL**：`docs/nlp/位置编码.md` → `/nlp/位置编码.html`
- 目录里放 `index.md` 可作为该分组的介绍页
- frontmatter 加 `order: 数字` 可控制排序（越小越靠前）
- 图片放 `docs/public/assets/<分类>/<文档名>/`，引用 `![说明](/assets/<分类>/<文档名>/01.png)`
- Markdown 里可直接内嵌 Vue 组件做动态可视化

详细说明见站内「我的笔记 → 如何新增文档」。

## 常用命令

```bash
npm run dev           # 本地实时预览
npm run build         # 构建验证（同时刷新热力图数据）
npm run gen:activity  # 单独刷新更新热力图数据
git add -A && git commit -m "更新内容" && git push   # 发布上线
```

- 每篇文档的「最后更新」日期来自 **git 提交时间**
- 首页热力图 = 飞书历史编辑记录 + git 提交记录的合并

## 部署

推送到 GitHub 后，在仓库 Settings → Pages → Build and deployment 选择
**Source: GitHub Actions**，之后每次 push 到 main 自动构建发布。
