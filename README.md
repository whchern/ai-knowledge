# ai-knowledge

个人 AI 知识库站点（VitePress），从飞书知识库迁移而来。

- 站点地址（推送后）：`https://<你的GitHub用户名>.github.io/ai-knowledge/`
- 内容源：飞书知识库快照（`ai-knowledge/_meta/snapshots/`，54 万字）

## 目录结构

```
ai-knowledge-site/
├── docs/
│   ├── .vitepress/config.mts   # 站点配置（搜索/公式/Mermaid/base）
│   ├── .vitepress/generated/   # 转换脚本生成的 sidebar 等产物
│   ├── index.md                # 首页
│   ├── map.md                  # 全站地图（生成）
│   └── <token>.md              # 每个飞书节点一个页面（token 为稳定标识）
├── scripts/build_content.py    # 快照 → 站点内容 转换脚本
└── .github/workflows/deploy.yml
```

## 常用命令

```bash
# 重新生成内容（飞书快照更新后执行）
python3 scripts/build_content.py

# 本地开发预览
npm run dev

# 构建生产版本
npm run build
```

## 写新内容

直接在 `docs/` 下新建 `.md` 文件即可。要加动态可视化，可以在 Markdown 里内嵌 Vue 组件：

```md
<MyChart :data="[1, 2, 3]" />
```

组件放在 `docs/.vitepress/theme/` 下（需配 `theme/index.ts` 注册）。

## 部署

推送到 GitHub 后，在仓库 Settings → Pages → Build and deployment 选择
**Source: GitHub Actions**，之后每次 push 到 main 自动构建发布。
