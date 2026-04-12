<template>
  <div class="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-[100]">
    <div class="bg-white rounded-lg shadow-xl p-6 max-w-sm w-full mx-4">
      <h3 class="text-lg font-semibold text-gray-900 mb-2">Unsaved Changes</h3>
      <p class="text-sm text-gray-600 mb-4">
        You have unsaved mask edits. What would you like to do?
      </p>
      <div class="flex gap-2 justify-end">
        <button
          @click="resolveDiscard('cancel')"
          class="px-4 py-2 bg-gray-200 text-gray-700 rounded hover:bg-gray-300 text-sm"
        >
          Cancel
        </button>
        <button
          @click="resolveDiscard('discard')"
          class="px-4 py-2 bg-red-400 text-white rounded hover:bg-red-500 text-sm"
        >
          Discard
        </button>
        <button
          @click="handleSaveAndProceed"
          class="px-4 py-2 bg-blue-500 text-white rounded hover:bg-blue-600 text-sm"
        >
          Save
        </button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { storeToRefs } from 'pinia'
import { useProjectStore } from '@/stores/project'

const store = useProjectStore()
const { selectedImageId } = storeToRefs(store)

async function handleSaveAndProceed() {
  if (selectedImageId.value) {
    await store.saveMask(selectedImageId.value)
  }
  store.resolveDiscard('save')
}

function resolveDiscard(result: 'cancel' | 'discard') {
  store.resolveDiscard(result)
}
</script>
