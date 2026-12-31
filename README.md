# ai-knowledge

个人 AI 知识库，基于 [VitePress](https://vitepress.dev/) 构建。

- 在线站点：https://whchern.github.io/ai-knowledge/
- 代码仓库：https://github.com/whchern/ai-knowledge

> 说明：本知识库大部分内容为个人对互联网公开资料的整理与总结，部分文章标注了参考文献，部分存在遗漏；另有部分内容来自个人工作总结。

## 本地运行

```bash
npm install
npm run dev
```

开发服务器默认运行在 `http://localhost:5173/ai-knowledge/`。

| 命令 | 说明 |
| --- | --- |
| `npm run dev` | 启动本地开发服务器，支持热更新 |
| `npm run build` | 生成热力图数据并构建生产版本，产物输出至 `docs/.vitepress/dist` |
| `npm run preview` | 本地预览生产构建产物 |
| `npm run gen:activity` | 重新生成首页更新热力图数据 |

## 目录结构

```text
.
├── docs/
│   ├── .vitepress/        # 站点配置、主题与侧边栏生成逻辑
│   │   ├── config.mts     # 站点配置（base、导航、搜索、社交链接等）
│   │   ├── sidebar.mts    # 根据目录动态生成侧边栏
│   │   └── theme/         # 自定义主题
│   ├── public/assets/     # 静态图片资源，按「分类/文档名」归档
│   ├── notes/             # 自由笔记
│   ├── index.md           # 首页
│   └── map.md             # 全站地图
├── scripts/               # 构建辅助脚本
└── package.json
```

## 新增文档

在 `docs/` 下对应的主题目录（或 `docs/notes/`）新建 `.md` 文件，并在 frontmatter 中声明标题：

```markdown
---
title: 文档标题
order: 1
---

正文内容
```

- `title` 为必填项；`order` 可选，数值越小在侧边栏中越靠前。
- 侧边栏与全站地图根据目录结构自动生成，无需手动注册路由。
- 文件路径决定访问路径（站点 base 为 `/ai-knowledge/`）：`docs/nlp/example.md` 对应 `/nlp/example.html`。
- 在目录中放置 `index.md` 可作为该分组的默认页面。
- 图片放入 `docs/public/assets/<分类>/<文档名>/`，通过 `/assets/<分类>/<文档名>/01.png` 引用。

更多说明见 [如何新增文档](docs/notes/如何新增文档.md)。
