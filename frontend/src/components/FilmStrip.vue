<template>
  <div
    class="bg-white border-t flex items-center transition-all duration-200 overflow-hidden"
    :style="{ height: filmStripCollapsed ? '40px' : '150px' }"
  >
    <div class="flex items-center gap-1 px-2 shrink-0 h-full">
      <button
        v-show="!filmStripCollapsed"
        @click="$emit('openPreview')"
        class="p-1 hover:bg-gray-100 rounded"
        title="Open grid view"
      >
        <svg xmlns="http://www.w3.org/2000/svg" class="h-5 w-5 text-gray-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
        </svg>
      </button>
      <button
        @click="toggleCollapse"
        class="p-1 hover:bg-gray-100 rounded"
        :title="filmStripCollapsed ? 'Expand' : 'Collapse'"
      >
          <span class="text-gray-600">{{ filmStripCollapsed ? '▲' : '▼' }}</span>
      </button>
    </div>

    <div
      v-show="!filmStripCollapsed"
      ref="scrollContainer"
      class="flex-1 flex gap-2 overflow-x-auto px-2"
      style="height: 134px;"
    >
      <div
        v-for="image in images"
        :key="image.id"
        :ref="el => setImageRef(image.id, el)"
        @click="$emit('select', image.id)"
        :class="[
          'group shrink-0 cursor-pointer rounded border-2 overflow-hidden transition-colors relative',
          image.id === selectedImageId ? 'border-blue-500' : 'border-gray-400 hover:border-gray-500'
        ]"
        :style="{ width: thumbnailWidth + 'px', height: '130px' }"
      >
        <img
          :src="`/api/v1/images/${image.id}/download`"
          :alt="image.original_filename"
          class="h-full w-full object-contain"
        />
        <div 
          v-if="image.has_mask"
          class="absolute top-1 left-1 bg-black bg-opacity-50 rounded p-0.5 z-10"
          title="Has mask"
        >
          <svg xmlns="http://www.w3.org/2000/svg" class="h-4 w-4 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
          </svg>
        </div>
        <button
          @click.stop="handleDeleteImage(image.id)"
          class="absolute bottom-1 right-1 bg-black bg-opacity-50 rounded p-1 opacity-0 group-hover:opacity-100 transition-opacity z-10"
          title="Delete image"
        >
          <svg xmlns="http://www.w3.org/2000/svg" class="h-4 w-4 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
            <path stroke-linecap="round" stroke-linejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
          </svg>
        </button>
      </div>
    </div>

    <div v-show="!filmStripCollapsed" class="shrink-0 px-2 h-full flex items-center">
      <label class="flex items-center justify-center w-10 h-10 bg-gray-100 hover:bg-gray-200 rounded cursor-pointer">
        <input
          type="file"
          accept="image/jpeg,image/png,image/bmp"
          multiple
          @change="handleFileSelect"
          class="hidden"
        />
        <span class="text-xl text-gray-600">+</span>
      </label>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, watch, nextTick } from 'vue'
import { storeToRefs } from 'pinia'
import { useProjectStore } from '@/stores/project'

defineEmits<{
  select: [imageId: string]
  openPreview: []
}>()

const store = useProjectStore()
const { images, selectedImageId, filmStripCollapsed } = storeToRefs(store)

const scrollContainer = ref<HTMLDivElement | null>(null)
const imageRefs = new Map<string, Element>()

const thumbnailWidth = computed(() => 130 * 1.5)

function setImageRef(id: string, el: unknown) {
  if (el instanceof Element) {
    imageRefs.set(id, el)
  } else {
    imageRefs.delete(id)
  }
}

function toggleCollapse() {
  filmStripCollapsed.value = !filmStripCollapsed.value
}

async function handleFileSelect(event: Event) {
  const input = event.target as HTMLInputElement
  if (input.files && input.files.length > 0) {
    const files = Array.from(input.files)
    await store.uploadImages(files)
    input.value = ''
  }
}

async function handleDeleteImage(id: string) {
  if (confirm('Delete this image? This action cannot be undone.')) {
    await store.deleteImage(id)
  }
}

watch(selectedImageId, async (newId) => {
  if (newId && scrollContainer.value) {
    await nextTick()
    const el = imageRefs.get(newId)
    if (el) {
      el.scrollIntoView({ block: 'nearest', inline: 'center', behavior: 'smooth' })
    }
  }
})
</script>
