<template>
  <div class="flex-1 p-4 overflow-y-auto">
    <div v-if="isSelectionMode && selectedImageIds.size > 0" class="mb-4 flex items-center gap-3 bg-gray-100 rounded-lg p-3">
      <span class="text-sm font-medium">{{ selectedImageIds.size }} image(s) selected</span>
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

    <div class="flex items-center justify-between mb-4">
      <button
        @click="toggleSelectionMode"
        :class="[
          'px-3 py-1 text-sm rounded',
          isSelectionMode
            ? 'bg-blue-500 text-white hover:bg-blue-600'
            : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
        ]"
      >
        {{ isSelectionMode ? 'Done Selecting' : 'Select' }}
      </button>
    </div>

    <div class="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
      <div
        v-for="image in images"
        :key="image.id"
        :class="[
          'group aspect-square rounded-lg overflow-hidden cursor-pointer border-2 relative',
          isSelectionMode
            ? selectedImageIds.has(image.id)
              ? 'border-blue-500 ring-2 ring-blue-300'
              : 'border-gray-300 hover:border-gray-400'
            : image.id === gridSelectedImageId
              ? 'border-blue-500'
              : 'border-transparent hover:border-gray-300'
        ]"
        @click="handleImageClick(image.id)"
      >
        <img 
          :src="`/api/v1/images/${image.id}/download`" 
          :alt="image.original_filename"
          class="w-full h-full object-cover"
        />
        <div class="absolute bottom-0 left-0 right-0 bg-gray-900 bg-opacity-75 text-white text-xs p-1 truncate">
          {{ image.original_filename }}
        </div>
        <div 
          v-if="image.status === 'processing'"
          class="absolute inset-0 bg-black bg-opacity-50 flex items-center justify-center z-10"
        >
          <span class="text-white text-sm">Processing...</span>
        </div>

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
          class="absolute bottom-7 right-1 bg-black bg-opacity-50 rounded p-1 opacity-0 group-hover:opacity-100 transition-opacity z-20"
          title="Delete image"
        >
          <svg xmlns="http://www.w3.org/2000/svg" class="h-4 w-4 text-green-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
            <path stroke-linecap="round" stroke-linejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
          </svg>
        </button>
      </div>
    </div>

    <div v-if="selectedProject" class="mt-4">
      <label class="block">
        <span class="sr-only">Choose image</span>
        <input 
          type="file" 
          accept="image/jpeg,image/png,image/bmp"
          @change="handleFileSelect"
          class="block w-full text-sm text-gray-500
            file:mr-4 file:py-2 file:px-4
            file:rounded-full file:border-0
            file:bg-blue-50 file:text-blue-700
            hover:file:bg-blue-100"
        />
      </label>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, watch } from 'vue'
import { storeToRefs } from 'pinia'
import { useProjectStore } from '@/stores/project'

const store = useProjectStore()
const { images, selectedProject, isSelectionMode, selectedImageIds } = storeToRefs(store)
const { selectImage, uploadImage, toggleImageSelection, clearImageSelection, deleteImage, deleteImages } = store

const gridSelectedImageId = ref<string | null>(null)

watch(images, () => {
  gridSelectedImageId.value = null
}, { deep: true })

function toggleSelectionMode() {
  isSelectionMode.value = !isSelectionMode.value
  if (!isSelectionMode.value) {
    clearImageSelection()
  }
}

function handleImageClick(id: string) {
  gridSelectedImageId.value = id
  if (!isSelectionMode.value) {
    selectImage(id)
  }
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

async function handleFileSelect(event: Event) {
  const input = event.target as HTMLInputElement
  if (input.files && input.files[0]) {
    await uploadImage(input.files[0])
    input.value = ''
  }
}
</script>
