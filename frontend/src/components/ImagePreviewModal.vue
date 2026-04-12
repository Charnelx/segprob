<template>
  <Teleport to="body">
    <div
      class="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50"
      @click.self="$emit('close')"
      @keydown.esc="$emit('close')"
      tabindex="0"
      ref="modalRef"
    >
      <div class="bg-white rounded-lg max-w-5xl w-full mx-4 max-h-[90vh] overflow-hidden flex flex-col">
        <div class="p-4 border-b flex justify-between items-center">
          <h2 class="text-lg font-semibold">Image Preview</h2>
          <div class="flex items-center gap-2">
            <button
              v-if="!isSelectionMode"
              @click="toggleSelectionMode"
              class="px-3 py-1 text-sm rounded bg-gray-200 text-gray-700 hover:bg-gray-300"
            >
              Select
            </button>
            <button
              v-else
              @click="toggleSelectionMode"
              class="px-3 py-1 text-sm rounded bg-blue-500 text-white hover:bg-blue-600"
            >
              Done Selecting
            </button>
            <button
              @click="$emit('close')"
              class="text-gray-500 hover:text-gray-700"
            >
              <svg xmlns="http://www.w3.org/2000/svg" class="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
        </div>

        <div v-if="isSelectionMode && selectedImageIds.size > 0" class="px-4 py-2 bg-gray-100 border-b flex items-center gap-3">
          <span class="text-sm font-medium">{{ selectedImageIds.size }} image(s) selected</span>
          <button
            @click="handleBatchSegment"
            :disabled="selectedImageIds.size < 2 || isBatchProcessing"
            class="px-3 py-1 text-sm rounded disabled:opacity-50 disabled:cursor-not-allowed"
            :class="selectedImageIds.size >= 2 ? 'bg-blue-500 text-white hover:bg-blue-600' : 'bg-gray-300 text-gray-500'"
            :title="isBatchProcessing ? 'Batch processing in progress' : ''"
          >
            <span class="flex items-center gap-1">
              <svg xmlns="http://www.w3.org/2000/svg" class="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                <path stroke-linecap="round" stroke-linejoin="round" d="M13 10V3L4 14h7v7l9-11h-7z" />
              </svg>
              Batch Segment
            </span>
          </button>
          <button
            @click="handleSelectAll"
            class="px-3 py-1 bg-indigo-500 text-white text-sm rounded hover:bg-indigo-600"
          >
            {{ isAllSelected ? 'Deselect All' : 'Select All' }}
          </button>
          <button
            @click="handleDeleteSelected"
            class="px-3 py-1 bg-red-500 text-white text-sm rounded hover:bg-red-600"
          >
            Delete
          </button>
          <button
            @click="clearImageSelection"
            class="px-3 py-1 bg-gray-300 text-gray-700 text-sm rounded hover:bg-gray-400"
          >
            Cancel
          </button>
        </div>

        <div class="flex-1 overflow-y-auto p-4 relative">
          <div class="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
            <div
              v-for="image in images"
              :key="image.id"
              :class="[
                'group aspect-square rounded-lg overflow-hidden cursor-pointer border-2 relative transition-colors',
                isSelectionMode
                  ? selectedImageIds.has(image.id)
                    ? 'border-blue-500 ring-2 ring-blue-300'
                    : 'border-gray-300 hover:border-gray-400'
                  : image.id === selectedImageId
                    ? 'border-blue-500'
                    : 'border-gray-300 hover:border-gray-400'
              ]"
              @click="handleImageClick(image.id)"
              @mousedown="!isSelectionMode && handleMouseDown(image.id, $event)"
              @mouseup="handleMouseUp"
              @mouseleave="handleMouseUp"
            >
              <img
                :src="`/api/v1/images/${image.id}/download`"
                :alt="image.original_filename"
                class="w-full h-full object-cover"
                draggable="false"
              />

              <div
                v-if="image.has_mask"
                class="absolute top-1 left-1 bg-black bg-opacity-50 rounded p-0.5 z-20"
                title="Has mask"
              >
                <svg xmlns="http://www.w3.org/2000/svg" class="h-4 w-4 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                </svg>
              </div>

              <div
                v-if="isSelectionMode"
                @click.stop="toggleImageSelection(image.id)"
                class="absolute top-1 right-1 z-20"
              >
                <div
                  :class="[
                    'w-5 h-5 rounded border-2 flex items-center justify-center bg-white bg-opacity-80',
                    selectedImageIds.has(image.id)
                      ? 'border-blue-500 bg-blue-500'
                      : 'border-gray-400'
                  ]"
                >
                  <span v-if="selectedImageIds.has(image.id)" class="text-green-500 text-xs font-bold">&#10003;</span>
                </div>
              </div>

              <button
                v-if="!isSelectionMode"
                @click.stop="handleDeleteImage(image.id)"
                class="absolute bottom-1 right-1 bg-black bg-opacity-50 rounded p-1 opacity-0 group-hover:opacity-100 transition-opacity z-20"
                title="Delete image"
              >
                <svg xmlns="http://www.w3.org/2000/svg" class="h-4 w-4 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                  <path stroke-linecap="round" stroke-linejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
                </svg>
              </button>
            </div>
          </div>

          <div
            v-if="previewImageId"
            class="absolute inset-0 bg-black bg-opacity-80 flex items-center justify-center"
            @mouseup="handleMouseUp"
            @mouseleave="handleMouseUp"
          >
            <img
              :src="`/api/v1/images/${previewImageId}/download`"
              class="max-w-[90%] max-h-[90%] object-contain"
              draggable="false"
            />
          </div>
        </div>
      </div>
    </div>
  </Teleport>
</template>

<script setup lang="ts">
import { ref, onMounted, computed } from 'vue'
import { storeToRefs } from 'pinia'
import { useProjectStore } from '@/stores/project'

const emit = defineEmits<{
  close: []
  batchSegment: [imageIds: string[]]
}>()

const store = useProjectStore()
const { images, selectedImageId, isSelectionMode, selectedImageIds, isBatchProcessing } = storeToRefs(store)
const { selectImage, toggleImageSelection, clearImageSelection, deleteImage, deleteImages } = store

const modalRef = ref<HTMLDivElement | null>(null)
const previewImageId = ref<string | null>(null)

const isAllSelected = computed(() => {
  return images.value.length > 0 && images.value.every(img => selectedImageIds.value.has(img.id))
})

function handleMouseDown(imageId: string, event: MouseEvent) {
  event.preventDefault()
  previewImageId.value = imageId
}

function handleMouseUp() {
  previewImageId.value = null
}

function handleImageClick(id: string) {
  if (isSelectionMode.value) {
    toggleImageSelection(id)
  } else {
    handleSelect(id)
  }
}

function handleSelect(imageId: string) {
  selectImage(imageId)
  emit('close')
}

async function handleDeleteImage(id: string) {
  if (confirm('Delete this image? This action cannot be undone.')) {
    await deleteImage(id)
  }
}

async function handleDeleteSelected() {
  if (selectedImageIds.value.size === 0) return
  if (confirm(`Delete ${selectedImageIds.value.size} image(s)? This action cannot be undone.`)) {
    await deleteImages(Array.from(selectedImageIds.value))
  }
}

function toggleSelectionMode() {
  isSelectionMode.value = !isSelectionMode.value
  if (!isSelectionMode.value) {
    clearImageSelection()
  }
}

function handleSelectAll() {
  if (isAllSelected.value) {
    clearImageSelection()
  } else {
    images.value.forEach(img => selectedImageIds.value.add(img.id))
  }
}

function handleBatchSegment() {
  if (selectedImageIds.value.size < 2) return
  emit('batchSegment', Array.from(selectedImageIds.value))
}

onMounted(() => {
  modalRef.value?.focus()
})
</script>
