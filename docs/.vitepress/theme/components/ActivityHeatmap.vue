<script setup>
import { computed, ref } from 'vue'
import activity from '../../generated/activity.json'

const daysMap = activity.days || {}

// 可选年份：取数据中出现的所有年份，倒序排列；默认最新年份
const years = computed(() => {
  const set = new Set(Object.keys(daysMap).map((k) => k.slice(0, 4)))
  return [...set].sort().reverse()
})
const selectedYear = ref(years.value[0])

// 选中年份的日历周网格：每列周一 -> 周日，覆盖 1/1 至 12/31
const weeks = computed(() => {
  const y = parseInt(selectedYear.value)
  const jan1 = new Date(Date.UTC(y, 0, 1))
  const dec31 = new Date(Date.UTC(y, 11, 31))
  // 起点对齐到周一（(day+6)%7: 周一=0），终点对齐到周日
  const start = new Date(jan1)
  start.setUTCDate(start.getUTCDate() - ((start.getUTCDay() + 6) % 7))
  const end = new Date(dec31)
  end.setUTCDate(end.getUTCDate() + (6 - ((end.getUTCDay() + 6) % 7)))
  end.setUTCHours(0, 0, 0, 0)

  const totalDays = Math.round((end - start) / 86400000) + 1
  const nCols = Math.ceil(totalDays / 7)
  const cols = []
  for (let w = 0; w < nCols; w++) {
    const col = []
    for (let d = 0; d < 7; d++) {
      const dt = new Date(start)
      dt.setUTCDate(dt.getUTCDate() + w * 7 + d)
      const key = dt.toISOString().slice(0, 10)
      col.push({ key, count: daysMap[key] || 0 })
    }
    cols.push(col)
  }
  return cols
})

const nCols = computed(() => weeks.value.length)

// 月份标签：每列上标注首次出现的月份
const monthLabels = computed(() => {
  const labels = []
  let lastMonth = -1
  weeks.value.forEach((col, i) => {
    const m = parseInt(col[3].key.slice(5, 7)) // 周中那天
    if (m !== lastMonth) {
      lastMonth = m
      labels.push({ index: i, label: `${m}月` })
    }
  })
  return labels
})

const level = (c) => (c === 0 ? 0 : c === 1 ? 1 : c <= 3 ? 2 : c <= 7 ? 3 : 4)
const fmt = (k) => `${k}：${daysMap[k] || 0} 篇更新`
const totalUpdates = computed(() => Object.values(daysMap).reduce((a, b) => a + b, 0))

const recentDocs = computed(() => (activity.docs || []).slice(0, 5))
</script>

<template>
  <div class="activity">
    <div class="toolbar">
      <div class="year-switch">
        <button
          class="arrow"
          :disabled="years.indexOf(selectedYear) >= years.length - 1"
          title="上一年"
          @click="selectedYear = years[years.indexOf(selectedYear) + 1]"
        >
          &lt;
        </button>
        <span class="year-label">{{ selectedYear }} 年</span>
        <button
          class="arrow"
          :disabled="years.indexOf(selectedYear) <= 0"
          title="下一年"
          @click="selectedYear = years[years.indexOf(selectedYear) - 1]"
        >
          &gt;
        </button>
      </div>
      <div class="legend">
        <span>{{ totalUpdates }} 次更新</span>
        <span>少</span>
        <span class="cell l0" /><span class="cell l1" /><span class="cell l2" /><span class="cell l3" /><span class="cell l4" />
        <span>多</span>
      </div>
    </div>

    <div class="heatmap-wrap">
      <div class="months" :style="{ '--cols': nCols }">
        <span v-for="ml in monthLabels" :key="ml.index + ml.label" :style="{ gridColumnStart: ml.index + 1 }">{{ ml.label }}</span>
      </div>
      <div class="heatmap" :style="{ '--cols': nCols }">
        <template v-for="(col, wi) in weeks" :key="wi">
          <div
            v-for="cell in col"
            :key="cell.key"
            class="cell"
            :class="'l' + level(cell.count)"
            :title="fmt(cell.key)"
          />
        </template>
      </div>
    </div>

    <h2 class="list-title">最近更新</h2>
    <ul class="doc-list">
      <li v-for="d in recentDocs" :key="d.token">
        <a :href="`/ai-knowledge/${d.token}.html`">{{ d.title }}</a>
        <span class="meta">{{ d.date }}</span>
        <span v-if="d.chars" class="meta">{{ d.chars.toLocaleString() }} 字</span>
      </li>
    </ul>
  </div>
</template>

<style scoped>
.activity {
  margin-top: 8px;
}
.toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 14px;
}
.year-switch {
  display: flex;
  align-items: center;
  gap: 10px;
}
.arrow {
  width: 26px;
  height: 26px;
  padding: 0;
  font-size: 14px;
  line-height: 1;
  border-radius: 50%;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-2);
  cursor: pointer;
  transition: all 0.15s;
  display: flex;
  align-items: center;
  justify-content: center;
}
.arrow:hover:not(:disabled) {
  color: var(--vp-c-brand-1);
  border-color: var(--vp-c-brand-1);
}
.arrow:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}
.year-label {
  min-width: 64px;
  text-align: center;
  font-size: 15px;
  font-weight: 600;
  color: var(--vp-c-text-1);
  font-variant-numeric: tabular-nums;
}
.legend {
  display: flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  color: var(--vp-c-text-2);
  white-space: nowrap;
}
.legend > span:first-child {
  margin-right: 8px;
}

/* 网格整体随容器宽度伸缩：列数由 --cols 决定，格子等分铺满左右边界 */
.months {
  display: grid;
  grid-template-columns: repeat(var(--cols), 1fr);
  gap: 3px;
  font-size: 11px;
  color: var(--vp-c-text-2);
  margin-bottom: 4px;
}
.months span {
  white-space: nowrap;
  overflow: visible;
}
.heatmap {
  display: grid;
  grid-template-rows: repeat(7, 1fr);
  grid-auto-flow: column;
  grid-template-columns: repeat(var(--cols), 1fr);
  gap: 3px;
}
.cell {
  width: 100%;
  aspect-ratio: 1;
  border-radius: 2.5px;
  background: var(--vp-c-bg-soft);
  outline: 1px solid var(--vp-c-gutter);
  outline-offset: -1px;
}
.l1 { background: color-mix(in srgb, var(--vp-c-brand-1) 22%, var(--vp-c-bg)); }
.l2 { background: color-mix(in srgb, var(--vp-c-brand-1) 45%, var(--vp-c-bg)); }
.l3 { background: color-mix(in srgb, var(--vp-c-brand-1) 70%, var(--vp-c-bg)); }
.l4 { background: var(--vp-c-brand-1); }

/* 图例色块：固定小尺寸，不参与热力图的自适应网格 */
.legend .cell {
  width: 12px;
  height: 12px;
  flex: 0 0 12px;
  aspect-ratio: auto;
}

.list-title {
  margin-top: 36px;
  font-size: 18px;
}
.doc-list {
  list-style: none;
  padding: 0;
  margin: 0;
  display: grid;
  grid-template-columns: 1fr;
  gap: 6px;
}
.doc-list li {
  display: flex;
  align-items: baseline;
  gap: 10px;
  padding: 8px 12px;
  border-radius: 6px;
  background: var(--vp-c-bg-soft);
}
.doc-list a {
  color: var(--vp-c-text-1);
  font-size: 13.5px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.doc-list a:hover {
  color: var(--vp-c-brand-1);
}
.meta {
  margin-left: auto;
  font-size: 11.5px;
  color: var(--vp-c-text-3);
  white-space: nowrap;
}
.doc-list li .meta + .meta {
  margin-left: 0;
}
</style>
