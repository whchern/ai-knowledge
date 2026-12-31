/**
 * 动态侧边栏：扫描 docs/ 目录结构自动生成。
 * - 目录 -> 分组（目录内有 index.md 则分组可点击跳转）
 * - md 文件 -> 页面项，标题取 frontmatter title，缺失则用文件名
 * - 排序：frontmatter 的 order 字段（越小越靠前），无 order 的排后面按名称排
 * - 新增文档只需放进对应目录，无需改配置
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const DOCS_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

// 顶层目录 -> 显示名（来自 scripts/section_titles.json，restructure 时生成）
const SECTION_TITLES = JSON.parse(
  fs.readFileSync(
    path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../scripts/section_titles.json'),
    'utf8',
  ),
)

const SKIP_DIRS = new Set(['assets', '.vitepress', 'node_modules', 'dist'])
const SKIP_FILES = new Set(['index.md', 'map.md'])

function readMeta(file) {
  try {
    const head = fs.readFileSync(file, 'utf8').slice(0, 800)
    const title = head.match(/^title:\s*["']?(.+?)["']?\s*$/m)?.[1]
    const order = head.match(/^order:\s*(\d+)\s*$/m)?.[1]
    return {
      title: title ? title.trim() : path.basename(file, '.md'),
      order: order !== undefined ? parseInt(order) : 9999,
    }
  } catch {
    return { title: path.basename(file, '.md'), order: 9999 }
  }
}

function buildDir(absDir, relDir, depth) {
  const entries = fs.readdirSync(absDir, { withFileTypes: true })
  const pages = []
  const sections = []
  let indexLink = null

  for (const e of entries) {
    if (e.name.startsWith('.')) continue
    const abs = path.join(absDir, e.name)
    if (e.isDirectory()) {
      if (SKIP_DIRS.has(e.name)) continue
      const sub = buildDir(abs, path.join(relDir, e.name), depth + 1)
      if (sub.items.length || sub.indexLink) {
        const isTop = depth === 0
        sections.push({
          text: isTop ? SECTION_TITLES[e.name] || e.name : e.name,
          link: sub.indexLink || undefined,
          collapsed: !isTop,
          items: sub.items,
        })
      }
    } else if (e.name.endsWith('.md')) {
      if (SKIP_FILES.has(e.name)) continue
      if (e.name === 'index.md' && relDir) {
        indexLink = '/' + relDir.replaceAll(path.sep, '/') + '/'
        continue
      }
      const meta = readMeta(abs)
      const link =
        '/' + path.join(relDir, e.name).replaceAll(path.sep, '/').replace(/\.md$/, '')
      pages.push({ text: meta.title, link, order: meta.order })
    }
  }

  pages.sort((a, b) => a.order - b.order || a.text.localeCompare(b.text, 'zh'))
  sections.sort((a, b) => a.text.localeCompare(b.text, 'zh'))
  // 分组排在页面之后（有 index 的分组仍保持其子项顺序）
  return { items: [...pages, ...sections], indexLink }
}

export const sidebar = buildDir(DOCS_DIR, '', 0).items.map((s) => ({
  ...s,
  collapsed: false, // 顶层分组默认展开
}))
