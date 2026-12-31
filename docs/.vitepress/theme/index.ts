import DefaultTheme from 'vitepress/theme'
import { h } from 'vue'
import DocUpdated from './components/DocUpdated.vue'
import ReturnToTop from './components/ReturnToTop.vue'
import ActivityHeatmap from './components/ActivityHeatmap.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  Layout: () =>
    h(DefaultTheme.Layout, null, {
      // 每篇文章开头：最后更新日期
      'doc-before': () => h(DocUpdated),
      // 全局右下角回到顶部按钮
      'doc-after': () => h(ReturnToTop),
      // 首页：features 下方直接展示更新记录矩阵（不设独立子页）
      'home-features-after': () =>
        h('div', { class: 'home-activity' }, [h(ActivityHeatmap)]),
    }),
}
