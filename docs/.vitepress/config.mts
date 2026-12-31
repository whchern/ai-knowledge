import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'
import { sidebar } from './generated/sidebar.mjs'

// CJK 感知分词：中文按字切分 + 英文 camelCase 切分，索引端与查询端保持一致
const cjkTokenize = (text: string): string[] =>
  text
    .split(/[\s\-]+|(?=[A-Z])|(?<=[a-z])(?=[A-Z])|(?<=[\u4e00-\u9fa5])|(?=[\u4e00-\u9fa5])/u)
    .map((t) => t.trim().toLowerCase())
    .filter(Boolean)

export default withMermaid(
  defineConfig({
    // GitHub Pages 项目页路径，与仓库名一致
    base: '/ai-knowledge/',
    lang: 'zh-CN',
    title: 'AI Knowledge',
    description: '个人 AI 知识库：数学、深度学习、NLP、多模态、Agent、机器人',
    ignoreDeadLinks: true,
    themeConfig: {
      nav: [
        { text: '首页', link: '/' },
        { text: '全站地图', link: '/map' }
      ],
      sidebar,
      search: {
        provider: 'local',
        options: {
          miniSearch: {
            options: { tokenize: cjkTokenize }
          },
          searchOptions: {
            combineWith: 'AND',
            fuzzy: false,
            processTerm: cjkTokenize
          },
          locales: {
            root: {
              translations: {
                button: { buttonText: '搜索知识库' },
                modal: {
                  noResultsText: '没有找到相关结果',
                  resetButtonTitle: '清除查询',
                  footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' }
                }
              }
            }
          }
        }
      },
      socialLinks: [
        { icon: 'github', link: 'https://github.com/YOUR_GITHUB_NAME/ai-knowledge' }
      ],
      outline: { level: [2, 4] },
      docFooter: { prev: '上一篇', next: '下一篇' },
      lastUpdated: { text: '最后更新' },
      returnToTop: true
    },
    markdown: {
      math: true
    },
    lastUpdated: true
  })
)
