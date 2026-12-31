/**
 * 动态侧边栏：扫描 docs/ 目录结构自动生成。
 * - 目录 -> 分组（目录内有 index.md 则分组可点击跳转）
 * - md 文件 -> 页面项，标题取 frontmatter title，缺失则用文件名
 * - 排序：frontmatter 的 order 字段（越小越靠前，与飞书知识库原始顺序一致），
 *   页面用自身 order，目录用其 index.md 的 order；无 order 的排后面按名称排
 * - 折叠：所有层级默认折叠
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
  const items = [] // 页面与分组混排，按 order 恢复原树序
  let indexLink = null

  for (const e of entries) {
    if (e.name.startsWith('.')) continue
    const abs = path.join(absDir, e.name)
    if (e.isDirectory()) {
      if (SKIP_DIRS.has(e.name)) continue
      const sub = buildDir(abs, path.join(relDir, e.name), depth + 1)
      if (sub.items.length || sub.indexLink) {
        const isTop = depth === 0
        // 目录 order 取其 index.md frontmatter（restructure 按飞书树序写入）
        const order = sub.indexMeta.order
        items.push({
          text: isTop ? SECTION_TITLES[e.name] || e.name : e.name,
          link: sub.indexLink || undefined,
          collapsed: true, // 下级默认折叠
          items: sub.items,
          order,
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
      items.push({ text: meta.title, link, order: meta.order })
    }
  }

  items.sort((a, b) => a.order - b.order || a.text.localeCompare(b.text, 'zh'))
  return {
    items,
    indexLink,
    indexMeta: readMeta(path.join(absDir, 'index.md')),
  }
}

export const sidebar = buildDir(DOCS_DIR, '', 0).items
