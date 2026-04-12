<template>
  <div
    class="tooltip-trigger"
    @mouseenter="showTooltip"
    @mouseleave="hideTooltip"
  >
    <slot />
    <Teleport to="body">
      <Transition name="fade">
        <div
          v-if="isVisible"
          class="tooltip-content"
          :style="{ left: `${tooltipX}px`, top: `${tooltipY}px` }"
        >
          {{ text }}
        </div>
      </Transition>
    </Teleport>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'

const props = defineProps<{ text: string }>()

const isVisible = ref(false)
const tooltipX = ref(0)
const tooltipY = ref(0)

function showTooltip(e: MouseEvent) {
  const target = e.currentTarget as HTMLElement
  const rect = target.getBoundingClientRect()
  tooltipX.value = rect.left - 10
  tooltipY.value = rect.top + rect.height / 2
  isVisible.value = true
}

function hideTooltip() {
  isVisible.value = false
}
</script>

<style scoped>
.tooltip-trigger {
  display: inline-flex;
  align-items: center;
}

.tooltip-content {
  position: fixed;
  transform: translate(-100%, -50%);
  background: rgba(0, 0, 0, 0.8);
  color: white;
  font-size: 12px;
  padding: 6px 12px;
  border-radius: 6px;
  max-width: 280px;
  white-space: normal;
  text-align: left;
  z-index: 9999;
  pointer-events: none;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3);
}

.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.15s ease;
}

.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
</style>
