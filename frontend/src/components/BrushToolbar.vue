<template>
  <div
    class="absolute bg-white rounded shadow-lg p-3 z-20 flex items-center gap-2 select-none"
    :style="{ top: toolbarY + 'px', left: toolbarX + 'px' }"
    @mousedown="startDrag"
  >
    <div class="flex items-center gap-2">
      <span class="text-sm text-gray-600 whitespace-nowrap">Size:</span>
      <input
        type="range"
        :value="brushSize"
        @input="setBrushSize(Number(($event.target as HTMLInputElement).value))"
        min="5"
        max="100"
        class="w-24"
        @mousedown.stop
      />
      <span class="text-sm text-gray-500 w-8">{{ brushSize }}px</span>
    </div>
    <div class="flex items-center gap-1 border-l pl-3">
      <button
        @click="setBrushShape('circle')"
        :class="[
          'w-6 h-6 rounded-full border-2 flex items-center justify-center',
          brushShape === 'circle'
            ? 'border-blue-500 bg-blue-100'
            : 'border-gray-300 hover:border-gray-400'
        ]"
        title="Circle brush"
      >
        <span class="w-3 h-3 rounded-full" :style="{ backgroundColor: selectedSegmentColor }"></span>
      </button>
      <button
        @click="setBrushShape('square')"
        :class="[
          'w-6 h-6 border-2 flex items-center justify-center',
          brushShape === 'square'
            ? 'border-blue-500 bg-blue-100'
            : 'border-gray-300 hover:border-gray-400'
        ]"
        title="Square brush"
      >
        <span class="w-3 h-3" :style="{ backgroundColor: selectedSegmentColor }"></span>
      </button>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onUnmounted } from 'vue'
import { storeToRefs } from 'pinia'
import { useProjectStore } from '@/stores/project'
import { turboColor } from '@/utils/maskUtils'
import type { BrushShape } from '@/types'

const store = useProjectStore()
const { brushSize, brushShape, selectedSegmentId, numSegments } = storeToRefs(store)

const selectedSegmentColor = computed(() => {
  if (selectedSegmentId.value === null || numSegments.value <= 1) {
    return 'rgb(75, 85, 99)'
  }
  const [r, g, b] = turboColor(selectedSegmentId.value, numSegments.value)
  return `rgb(${r}, ${g}, ${b})`
})

const toolbarX = ref(16)
const toolbarY = ref(56)

const isDragging = ref(false)
const dragStartX = ref(0)
const dragStartY = ref(0)
const dragStartToolbarX = ref(0)
const dragStartToolbarY = ref(0)

function setBrushSize(size: number) {
  store.brushSize = size
}

function setBrushShape(shape: BrushShape) {
  store.brushShape = shape
}

function startDrag(e: MouseEvent) {
  if ((e.target as HTMLElement).tagName === 'INPUT' || (e.target as HTMLElement).tagName === 'BUTTON') return
  isDragging.value = true
  dragStartX.value = e.clientX
  dragStartY.value = e.clientY
  dragStartToolbarX.value = toolbarX.value
  dragStartToolbarY.value = toolbarY.value
  e.preventDefault()
}

function onDrag(e: MouseEvent) {
  if (!isDragging.value) return
  const dx = e.clientX - dragStartX.value
  const dy = e.clientY - dragStartY.value
  toolbarX.value = Math.max(0, dragStartToolbarX.value + dx)
  toolbarY.value = Math.max(0, dragStartToolbarY.value + dy)
}

function endDrag() {
  isDragging.value = false
}

onMounted(() => {
  window.addEventListener('mousemove', onDrag)
  window.addEventListener('mouseup', endDrag)
})

onUnmounted(() => {
  window.removeEventListener('mousemove', onDrag)
  window.removeEventListener('mouseup', endDrag)
})
</script>
