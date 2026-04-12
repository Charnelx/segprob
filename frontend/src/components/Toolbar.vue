<template>
  <div class="bg-white border-b px-4 py-2 flex items-center justify-center gap-4">
    <div class="flex items-center gap-2">
      <span class="text-sm text-gray-600">Tool:</span>
      <select
        :value="activeTool"
        @change="setActiveTool(($event.target as HTMLSelectElement).value as EditTool)"
        class="border rounded px-2 py-1 text-sm"
      >
        <option value="none">None</option>
        <option value="pipette">Pipette</option>
        <option value="brush">Brush</option>
        <option value="merge">Merge</option>
      </select>
    </div>

    <div class="flex items-center gap-2">
      <span class="text-sm text-gray-600">View:</span>
      <select
        :value="viewMode"
        @change="setViewMode(($event.target as HTMLSelectElement).value as ViewMode)"
        class="border rounded px-2 py-1 text-sm"
      >
<option v-for="mode in availableViewModes" :key="mode" :value="mode">
        {{ viewModeLabel(mode) }}
      </option>
      </select>
    </div>

    <div class="flex items-center gap-2">
      <label class="flex items-center gap-1 text-sm">
        <input
          type="checkbox"
          :checked="showSegmentIds"
          @change="toggleSegmentIds"
          class="rounded"
        />
        Segment IDs
      </label>
      <label class="flex items-center gap-1 text-sm">
        <input
          type="checkbox"
          :checked="showSimilarityScores"
          @change="toggleSimilarityScores"
          class="rounded"
        />
        Scores
      </label>
      <label class="flex items-center gap-1 text-sm">
        <input
          type="checkbox"
          :checked="showBboxes"
          @change="toggleBboxes"
          class="rounded"
        />
        Bbox
      </label>
    </div>

    <div v-if="isDirty" class="flex items-center gap-1">
      <button
        @click="handleUndo"
        :disabled="undoStack.length === 0"
        class="px-2 py-1 bg-gray-200 text-gray-700 rounded hover:bg-gray-300 disabled:opacity-50 text-sm"
        title="Undo (Ctrl+Z)"
      >
        ↶
      </button>
      <button
        @click="handleRedo"
        :disabled="redoStack.length === 0"
        class="px-2 py-1 bg-gray-200 text-gray-700 rounded hover:bg-gray-300 disabled:opacity-50 text-sm"
        title="Redo (Ctrl+Y)"
      >
        ↷
      </button>
      <button
        @click="handleSave"
        class="px-3 py-1 bg-blue-500 text-white rounded hover:bg-blue-600 text-sm"
        title="Save (Ctrl+S)"
      >
        Save
      </button>
      <button
        @click="handleCancel"
        class="px-3 py-1 bg-red-400 text-white rounded hover:bg-red-500 text-sm"
      >
        Cancel
      </button>
    </div>

<button
  v-if="selectedImage"
  @click="handleAnalyze"
  :disabled="isAnalyzing || isSegmenting"
  class="px-4 py-1 bg-teal-500 text-white rounded hover:bg-teal-600 disabled:opacity-50"
>
  {{ isAnalyzing ? 'Analyzing...' : 'Analyze' }}
</button>

<button
  v-if="selectedImage"
  @click="handleSegment"
  :disabled="isAnalyzing || isSegmenting"
  class="px-4 py-1 bg-green-500 text-white rounded hover:bg-green-600 disabled:opacity-50"
>
  {{ isSegmenting ? 'Processing...' : 'Segment' }}
</button>

<button
  v-if="selectedImage && selectedImage.status === 'completed'"
  @click="showExportModal = true"
  :disabled="isAnalyzing || isSegmenting"
  class="px-4 py-1 bg-purple-500 text-white rounded hover:bg-purple-600 disabled:opacity-50"
>
  Export
</button>

    <ExportModal
      v-if="showExportModal"
      @close="showExportModal = false"
    />
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onUnmounted } from 'vue'
import { storeToRefs } from 'pinia'
import { useProjectStore } from '@/stores/project'
import type { ViewMode, EditTool } from '@/types'
import ExportModal from '@/components/modals/ExportModal.vue'

const store = useProjectStore()
const { viewMode, availableViewModes, showSegmentIds, showSimilarityScores, showBboxes, selectedImage, isSegmenting, isAnalyzing, isDirty, undoStack, redoStack, activeTool } = storeToRefs(store)
const { setViewMode, toggleSegmentIds, toggleSimilarityScores, toggleBboxes, segmentImage, analyzeImage, setActiveTool, undo, redo, saveMask, cancelEdits } = store

const showExportModal = ref(false)

function viewModeLabel(mode: string): string {
  const labels: Record<string, string> = {
    original: 'Original',
    mask: 'Mask',
    boundary: 'Boundary',
    pca: 'PCA',
    attention: 'ViT Attention Map',
  }
  return labels[mode] || mode.charAt(0).toUpperCase() + mode.slice(1)
}

async function handleSegment() {
  if (!selectedImage.value) return
  setActiveTool('none')
  isSegmenting.value = true
  try {
    await segmentImage(selectedImage.value.id)
  } catch (e) {
    console.error('Segmentation failed:', e)
  } finally {
    isSegmenting.value = false
  }
}

async function handleAnalyze() {
  if (!selectedImage.value) return
  setActiveTool('none')
  try {
    await analyzeImage(selectedImage.value.id)
    setViewMode('pca')
  } catch (e) {
    console.error('Analysis failed:', e)
  }
}

async function handleSave() {
  if (!selectedImage.value) return
  await saveMask(selectedImage.value.id)
}

function handleCancel() {
  cancelEdits()
}

function handleUndo() {
  undo()
}

function handleRedo() {
  redo()
}

function handleKeyDown(e: KeyboardEvent) {
  if (!isDirty.value && !['i', 'b', 'm'].includes(e.key.toLowerCase())) return

  if (e.ctrlKey && e.key === 's') {
    e.preventDefault()
    handleSave()
    return
  }
  if (e.ctrlKey && e.key === 'z') {
    e.preventDefault()
    handleUndo()
    return
  }
  if (e.ctrlKey && (e.key === 'y' || (e.shiftKey && e.key === 'Z'))) {
    e.preventDefault()
    handleRedo()
    return
  }
  if (e.ctrlKey && e.key === 'i') {
    e.preventDefault()
    setActiveTool('pipette')
    return
  }
  if (e.ctrlKey && e.key === 'b') {
    e.preventDefault()
    setActiveTool('brush')
    return
  }
  if (e.ctrlKey && e.key === 'm') {
    e.preventDefault()
    setActiveTool('merge')
    return
  }
}

onMounted(() => {
  window.addEventListener('keydown', handleKeyDown)
})

onUnmounted(() => {
  window.removeEventListener('keydown', handleKeyDown)
})
</script>
