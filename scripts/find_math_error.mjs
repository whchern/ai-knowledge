// 定位 MathJax 解析失败的 md 文件与具体行
// 用法: node scripts/find_math_error.mts docs/Yy0TwzhXxiZuR1ktCbEcWpz3n2e.md
import MarkdownIt from 'markdown-it'
import mh from 'markdown-it-mathjax3'
import fs from 'node:fs'

const file = process.argv[2]
const md = new MarkdownIt().use(mh)
const lines = fs.readFileSync(file, 'utf8').split('\n')

for (let i = 0; i < lines.length; i++) {
  const probe = 'x\n' + lines[i] + '\nx' // 前后加行避免边界效应
  try {
    md.render(probe)
  } catch (e) {
    console.log(`L${i + 1}: ${e.message}`)
    console.log('内容: ' + lines[i].slice(0, 300))
  }
}
console.log('扫描完成')
