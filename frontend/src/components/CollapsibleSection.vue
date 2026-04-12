<template>
  <div class="border-b">
    <button
      @click="toggle"
      class="w-full px-3 py-2 flex items-center justify-between hover:bg-gray-50 text-left"
    >
      <span class="flex items-center gap-2">
        <span class="text-gray-500 text-sm">{{ collapsed ? '▶' : '▼' }}</span>
        <span class="font-medium text-sm">{{ title }}</span>
        <span
          v-if="badge"
          class="text-xs text-gray-400"
        >({{ badge }})</span>
      </span>
    </button>
    <div v-show="!collapsed" class="overflow-hidden">
      <slot />
    </div>
  </div>
</template>

<script setup lang="ts">

const props = defineProps<{
  title: string
  collapsed: boolean
  badge?: string | number
}>()

const emit = defineEmits<{
  'update:collapsed': [value: boolean]
}>()

function toggle() {
  emit('update:collapsed', !props.collapsed)
}
</script>
