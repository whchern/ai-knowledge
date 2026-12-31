<script setup>
import { computed } from 'vue'
import { useData } from 'vitepress'

// git 提供的页面最后提交时间戳（config lastUpdated: true）
const { page } = useData()
const dateStr = computed(() => {
  const ts = page.value.lastUpdated
  if (!ts) return ''
  return new Date(ts).toISOString().slice(0, 10)
})
</script>

<template>
  <p v-if="dateStr" class="doc-updated-meta">
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <rect x="3" y="4" width="18" height="18" rx="2" ry="2" />
      <line x1="16" y1="2" x2="16" y2="6" />
      <line x1="8" y1="2" x2="8" y2="6" />
      <line x1="3" y1="10" x2="21" y2="10" />
    </svg>
    最后更新 <strong>{{ dateStr }}</strong>
  </p>
</template>

<style scoped>
.doc-updated-meta {
  display: flex;
  align-items: center;
  gap: 6px;
  margin: -6px 0 20px;
  font-size: 13px;
  color: var(--vp-c-text-2);
}
.doc-updated-meta strong {
  color: var(--vp-c-text-1);
  font-weight: 600;
}
</style>
