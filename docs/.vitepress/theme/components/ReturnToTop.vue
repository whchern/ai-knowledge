<script setup>
import { onMounted, onUnmounted, ref } from 'vue'

const show = ref(false)
const onScroll = () => {
  show.value = window.scrollY > 400
}
onMounted(() => {
  window.addEventListener('scroll', onScroll, { passive: true })
  onScroll()
})
onUnmounted(() => window.removeEventListener('scroll', onScroll))
const toTop = () => window.scrollTo({ top: 0, behavior: 'smooth' })
</script>

<template>
  <Transition name="rtt">
    <button v-show="show" class="return-to-top" aria-label="回到顶部" title="回到顶部" @click="toTop">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 19V5" />
        <path d="M5 12l7-7 7 7" />
      </svg>
    </button>
  </Transition>
</template>

<style scoped>
.return-to-top {
  position: fixed;
  right: 28px;
  bottom: 32px;
  z-index: 80;
  width: 44px;
  height: 44px;
  border-radius: 50%;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  box-shadow: 0 4px 14px rgba(0, 0, 0, 0.14);
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: color 0.25s, border-color 0.25s, transform 0.25s;
}
.return-to-top:hover {
  color: var(--vp-c-brand-1);
  border-color: var(--vp-c-brand-1);
  transform: translateY(-2px);
}
.rtt-enter-active,
.rtt-leave-active {
  transition: opacity 0.2s, transform 0.2s;
}
.rtt-enter-from,
.rtt-leave-to {
  opacity: 0;
  transform: translateY(14px);
}
</style>
