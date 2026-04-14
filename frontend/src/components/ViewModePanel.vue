<template>
  <div
    class="absolute bg-white rounded shadow-lg p-2 z-20 flex flex-col items-center gap-1 select-none"
    :style="{ top: panelY + 'px', right: panelX + 'px' }"
    @mousedown="startDrag"
  >
    <div class="text-xs text-gray-500 uppercase pb-1 mb-1 border-b w-full text-center">
      View mode
    </div>
    <button
      v-for="mode in viewModes"
      :key="mode.id"
      :disabled="!mode.available"
      :class="[
        'w-8 h-8 rounded flex items-center justify-center',
        isActive(mode.id) ? 'bg-blue-100 border-2 border-blue-500' : 'hover:bg-gray-100',
        !mode.available && 'opacity-50 cursor-not-allowed'
      ]"
      :title="mode.label"
      @click.stop="handleClick(mode)"
      @mousedown.stop
    >
      <component :is="mode.icon" :size="18" />
    </button>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onUnmounted } from 'vue'
import { storeToRefs } from 'pinia'
import { useProjectStore } from '@/stores/project'
import { Image, Layers, Scan, ChartLine, Eye } from 'lucide-vue-next'
import type { ViewMode } from '@/types'

const store = useProjectStore()
const { viewMode, availableViewModes } = storeToRefs(store)
const { setViewMode } = store

const viewModes = computed(() => [
  { id: 'original' as ViewMode, icon: Image, label: 'Original', available: availableViewModes.value.includes('original') },
  { id: 'mask' as ViewMode, icon: Layers, label: 'Mask', available: availableViewModes.value.includes('mask') },
  { id: 'boundary' as ViewMode, icon: Scan, label: 'Boundary', available: availableViewModes.value.includes('boundary') },
  { id: 'pca' as ViewMode, icon: ChartLine, label: 'PCA', available: availableViewModes.value.includes('pca') },
  { id: 'attention' as ViewMode, icon: Eye, label: 'Attention', available: availableViewModes.value.includes('attention') }
])

const STORAGE_KEY = 'segprob_viewModePanel_position'
const DEFAULT_TOP = 16
const DEFAULT_RIGHT = 16

const panelY = ref(DEFAULT_TOP)
const panelX = ref(DEFAULT_RIGHT)

const isDragging = ref(false)
const dragStartX = ref(0)
const dragStartY = ref(0)
const dragStartPanelX = ref(0)
const dragStartPanelY = ref(0)

function isActive(mode: ViewMode) {
  console.log(`[ViewModePanel] isActive check: ${mode} vs ${viewMode.value}`)
  return viewMode.value === mode
}

function handleClick(mode: { id: ViewMode; available: boolean }) {
  console.log(`[ViewModePanel] handleClick: ${mode.id}, available: ${mode.available}`)
  if (mode.available) {
    setViewMode(mode.id)
  }
}

function startDrag(e: MouseEvent) {
  isDragging.value = true
  dragStartX.value = e.clientX
  dragStartY.value = e.clientY
  dragStartPanelX.value = panelX.value
  dragStartPanelY.value = panelY.value
  e.preventDefault()
}

function onDrag(e: MouseEvent) {
  if (!isDragging.value) return
  const dx = dragStartX.value - e.clientX
  const dy = e.clientY - dragStartY.value
  panelX.value = Math.max(0, dragStartPanelX.value + dx)
  panelY.value = Math.max(0, dragStartPanelY.value + dy)
}

function endDrag() {
  if (isDragging.value) {
    savePosition()
  }
  isDragging.value = false
}

function savePosition() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ top: panelY.value, right: panelX.value }))
}

function loadPosition() {
  const saved = localStorage.getItem(STORAGE_KEY)
  if (saved) {
    try {
      const { top, right } = JSON.parse(saved)
      panelY.value = Math.max(0, top)
      panelX.value = Math.max(0, right)
    } catch {
      panelY.value = DEFAULT_TOP
      panelX.value = DEFAULT_RIGHT
    }
  }
}

onMounted(() => {
  loadPosition()
  window.addEventListener('mousemove', onDrag)
  window.addEventListener('mouseup', endDrag)
})

onUnmounted(() => {
  window.removeEventListener('mousemove', onDrag)
  window.removeEventListener('mouseup', endDrag)
})
</script>
