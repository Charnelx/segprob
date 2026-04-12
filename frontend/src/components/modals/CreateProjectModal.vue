<template>
  <div class="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50" @click.self="$emit('close')">
    <div class="bg-white rounded-lg p-6 w-full max-w-md">
      <h2 class="text-lg font-semibold mb-4">Create Project</h2>
      
      <form @submit.prevent="handleSubmit">
        <div class="mb-4">
          <label class="block text-sm font-medium mb-1">Project Name *</label>
          <input 
            v-model="name"
            type="text" 
            required
            class="w-full border rounded px-3 py-2"
            placeholder="My Project"
          />
        </div>
        
        <div class="mb-4">
          <label class="block text-sm font-medium mb-1">Description</label>
          <textarea 
            v-model="description"
            class="w-full border rounded px-3 py-2"
            rows="3"
            placeholder="Optional description..."
          ></textarea>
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
            :disabled="!name || isLoading"
            class="px-4 py-2 bg-blue-500 text-white rounded hover:bg-blue-600 disabled:opacity-50"
          >
            {{ isLoading ? 'Creating...' : 'Create' }}
          </button>
        </div>
      </form>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { useProjectStore } from '@/stores/project'

const emit = defineEmits(['close', 'created'])
const store = useProjectStore()

const name = ref('')
const description = ref('')
const isLoading = ref(false)

async function handleSubmit() {
  if (!name.value) return

  isLoading.value = true
  try {
    await store.createProject(name.value, description.value || undefined)
    emit('created')
    emit('close')
  } catch (e) {
    console.error('Failed to create project:', e)
  } finally {
    isLoading.value = false
  }
}
</script>
