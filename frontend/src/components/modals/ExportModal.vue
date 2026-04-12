<template>
  <div class="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50" @click.self="$emit('close')">
    <div class="bg-white rounded-lg p-6 w-full max-w-md">
      <h2 class="text-lg font-semibold mb-4">Export</h2>
      
      <form @submit.prevent="handleSubmit">
        <div class="mb-4 space-y-2">
          <label class="flex items-center gap-2">
            <input v-model="formats.png_mask" type="checkbox" class="rounded" />
            PNG Masks
          </label>
          <label class="flex items-center gap-2">
            <input v-model="formats.png_boundary" type="checkbox" class="rounded" />
            PNG Boundaries
          </label>
          <label class="flex items-center gap-2">
            <input v-model="formats.coco_json" type="checkbox" class="rounded" />
            COCO JSON
          </label>
          <label class="flex items-center gap-2">
            <input v-model="formats.yolo_txt" type="checkbox" class="rounded" />
            YOLO txt
          </label>
          <label class="flex items-center gap-2">
            <input v-model="formats.crops" type="checkbox" class="rounded" />
            Crop Images
          </label>
        </div>
        
        <div class="flex justify-end gap-2">
          <button 
            type="button"
            @click="$emit('close')"
            class="px-4 py-2 border rounded hover:bg-gray-50"
          >
            Cancel
          </button>
          <button 
            type="submit"
            :disabled="!hasSelectedFormat || isLoading"
            class="px-4 py-2 bg-purple-500 text-white rounded hover:bg-purple-600 disabled:opacity-50"
          >
            {{ isLoading ? 'Exporting...' : 'Export' }}
          </button>
        </div>
      </form>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, reactive } from 'vue'
import { useProjectStore } from '@/stores/project'
import { api } from '@/api/client'

const emit = defineEmits(['close'])
const store = useProjectStore()

const formats = reactive({
  png_mask: true,
  png_boundary: false,
  coco_json: false,
  yolo_txt: false,
  crops: false,
})

const isLoading = ref(false)

const hasSelectedFormat = computed(() => 
  Object.values(formats).some(v => v)
)

async function handleSubmit() {
  if (!hasSelectedFormat.value || !store.selectedImage) return
  
  isLoading.value = true
  try {
    const blob = await api.exportImage(store.selectedImage.id, formats)
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `export-${store.selectedImage.id}.zip`
    a.click()
    URL.revokeObjectURL(url)
    emit('close')
  } catch (e) {
    console.error('Export failed:', e)
  } finally {
    isLoading.value = false
  }
}
</script>
