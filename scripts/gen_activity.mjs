/**
 * 生成 activity.json（更新记录热力图数据）：
 * - 历史部分：来自飞书抓取的 edit_times（经 token_map.json 映射到新路径）
 * - 增量部分：来自 git 提交历史（每次提交记 1 次，文件最后提交日期）
 * - docs 列表：每篇文档的最后更新日期 = 飞书历史日期 ?? git 最后提交日期
 *
 * 本地 `npm run gen:activity` 或 CI 中执行；需要 git 仓库（首次提交后即可用）
 */
import { execSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const DOCS = path.join(SITE, 'docs')
const GEN_DIR = path.join(SITE, 'docs', '.vitepress', 'generated')
const SKIP_FILES = new Set(['index.md', 'map.md'])

// ---------- 1. 历史飞书数据 ----------
let feishuDays = {}
let feishuByPage = {}
const tokenMapPath = path.join(SITE, 'scripts', 'token_map.json')
if (fs.existsSync(tokenMapPath)) {
  const tm = JSON.parse(fs.readFileSync(tokenMapPath, 'utf8'))
  for (const v of Object.values(tm)) {
    if (!v.date) continue
    feishuDays[v.date] = (feishuDays[v.date] || 0) + 1
    feishuByPage[v.page] = { title: v.title, chars: v.chars, date: v.date }
  }
}

// ---------- 2. git 提交历史 ----------
let commitDays = {} // 日期 -> 提交数
let lastFileDate = {} // 相对路径 -> 最后提交日期
if (fs.existsSync(path.join(SITE, '.git'))) {
  const log = execSync(
    'git log --pretty=format:@%ad --date=short --name-only',
    { cwd: SITE, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 },
  )
  let cur = null
  for (const line of log.split('\n')) {
    if (line.startsWith('@')) {
      cur = line.slice(1)
      continue
    }
    if (!cur || !line.trim()) continue
    const rel = line.trim().replaceAll(path.sep, '/')
    if (!rel.startsWith('docs/') || !rel.endsWith('.md')) continue
    const base = path.basename(rel)
    if (SKIP_FILES.has(base) || rel.includes('/.vitepress/')) continue
    commitDays[cur] = (commitDays[cur] || 0) + 1
    lastFileDate[rel] = cur
  }
}

// ---------- 3. 合并 days ----------
const days = { ...feishuDays }
for (const [d, c] of Object.entries(commitDays)) {
  days[d] = (days[d] || 0) + c
}

// ---------- 4. docs 列表（全部页面，最近更新在前） ----------
function walk(dir) {
  const out = []
  // 仅根目录的 index.md/map.md 不算文档；分支目录的 index.md 是正常页面
  const isRoot = path.resolve(dir) === DOCS
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (e.name.startsWith('.')) continue
    const abs = path.join(dir, e.name)
    if (e.isDirectory()) {
      if (e.name === 'assets' || e.name === 'node_modules') continue
      out.push(...walk(abs))
    } else if (e.name.endsWith('.md') && !(isRoot && SKIP_FILES.has(e.name))) {
      out.push(abs)
    }
  }
  return out
}

const today = new Date().toISOString().slice(0, 10)
const docs = walk(DOCS).map((abs) => {
  const rel = path.relative(SITE, abs).replaceAll(path.sep, '/')
  // 目录首页 index.md 归一化为目录本身，与 token_map 的 page 对齐
  const page = '/' + rel.slice('docs/'.length).replace(/\.md$/, '').replace(/\/index$/, '')
  const raw = fs.readFileSync(abs, 'utf8')
  const title = raw.match(/^title:\s*["']?(.+?)["']?\s*$/m)?.[1]?.trim()
    || path.basename(abs, '.md')
  const body = raw.replace(/^---\n[\s\S]*?\n---\n/, '')
  const chars = body.replace(/\s+/g, '').length
  const feishu = feishuByPage[page]
  const date = feishu?.date || lastFileDate[rel] || today
  return { path: page.slice(1), title, date, chars }
})
docs.sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : 0))

const result = {
  generatedAt: today,
  days,
  docs: docs.slice(0, 30),
  totalDocs: docs.length,
}

fs.mkdirSync(GEN_DIR, { recursive: true })
fs.writeFileSync(
  path.join(GEN_DIR, 'activity.json'),
  JSON.stringify(result, null, 1),
)
console.log(
  `activity.json 生成完成：${Object.keys(days).length} 个活跃日，${docs.length} 篇文档`,
)
