<template>
  <aside class="bg-white border-r flex flex-col overflow-hidden transition-all duration-200" :class="sidebarCollapsed ? 'w-12' : 'w-64'">
    <div class="p-4 border-b flex items-center justify-between">
      <h1 v-if="!sidebarCollapsed" class="text-lg font-semibold">Segprob</h1>
      <button
        @click="toggleSidebar"
        class="text-gray-500 hover:bg-gray-100 rounded px-2 py-1"
        :title="sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'"
      >
        {{ sidebarCollapsed ? '▶' : '◀' }}
      </button>
    </div>

    <div v-show="!sidebarCollapsed" class="flex-1 flex flex-col overflow-hidden">
      <div class="p-2">
        <button
          @click="showCreateModal = true"
          class="w-full px-4 py-2 bg-blue-500 text-white rounded hover:bg-blue-600"
        >
          + New Project
        </button>
      </div>

      <CollapsibleSection
        title="Projects"
        :collapsed="projectListCollapsed"
        :badge="projects.length"
        @update:collapsed="setProjectListCollapsed"
      >
        <div class="overflow-y-auto" style="max-height: calc(100vh - 200px);">
          <div
            v-for="project in projects"
            :key="project.id"
            :class="[
              'p-3 border-b hover:bg-gray-50 flex items-center',
              project.id === selectedProjectId ? 'bg-blue-50 border-l-4 border-l-blue-500' : 'cursor-pointer'
            ]"
          >
            <div class="flex-1 min-w-0">
              <div
                v-if="renamingId !== project.id"
                class="font-medium truncate cursor-pointer"
                @click="selectProject(project.id)"
              >
                {{ project.name }}
              </div>
              <div v-else class="flex items-center gap-1">
                <input
                  ref="renameInputRef"
                  v-model="renameValue"
                  type="text"
                  class="flex-1 border rounded px-1 py-0.5 text-sm min-w-0"
                  @keydown.enter.prevent="submitRename"
                  @keydown.escape.prevent="cancelRename"
                />
                <button
                  @click.stop="submitRename"
                  class="text-gray-500 hover:bg-gray-100 rounded p-1"
                  title="OK"
                >
                  &#10003;
                </button>
                <button
                  @click.stop="cancelRename"
                  class="text-gray-500 hover:bg-gray-100 rounded p-1"
                  title="Cancel"
                >
                  &#10007;
                </button>
              </div>
              <div
                v-if="renamingId !== project.id"
                class="text-sm text-gray-500 cursor-pointer"
                @click="selectProject(project.id)"
              >
                {{ project.image_count }} images
              </div>
              <div v-if="renameError && renamingId === project.id" class="text-xs text-red-500 mt-1">
                {{ renameError }}
              </div>
            </div>
            <div class="flex flex-col gap-1 ml-1 shrink-0 justify-center self-stretch">
              <button
                v-if="renamingId !== project.id"
                @click.stop="startRename(project)"
                class="text-gray-500 hover:text-gray-700 rounded p-1 text-sm leading-none"
                title="Rename"
              >
                &#9998;
              </button>
              <button
                v-if="renamingId !== project.id"
                @click.stop="handleDelete(project)"
                class="text-gray-500 hover:text-red-500 rounded p-1 text-sm leading-none"
                title="Delete"
              >
                &#128465;
              </button>
            </div>
          </div>

          <div v-if="projects.length === 0" class="p-4 text-center text-gray-400">
            No projects yet
          </div>
        </div>
      </CollapsibleSection>
    </div>

    <CreateProjectModal
      v-if="showCreateModal"
      @close="showCreateModal = false"
      @created="handleProjectCreated"
    />
  </aside>
</template>

<script setup lang="ts">
import { ref, onMounted, nextTick } from 'vue'
import { storeToRefs } from 'pinia'
import { useProjectStore } from '@/stores/project'
import type { Project } from '@/types'
import CollapsibleSection from '@/components/CollapsibleSection.vue'
import CreateProjectModal from '@/components/modals/CreateProjectModal.vue'

const store = useProjectStore()
const { projects, selectedProjectId, projectListCollapsed } = storeToRefs(store)
const { selectProject, setProjectListCollapsed, deleteProject, renameProject } = store
const showCreateModal = ref(false)
const sidebarCollapsed = ref(false)

const renamingId = ref<string | null>(null)
const renameValue = ref('')
const renameError = ref('')
const renameInputRef = ref<HTMLInputElement | null>(null)

onMounted(() => {
  store.loadProjects()
})

function handleProjectCreated() {
  showCreateModal.value = false
}

function toggleSidebar() {
  sidebarCollapsed.value = !sidebarCollapsed.value
}

async function startRename(project: Project) {
  renamingId.value = project.id
  renameValue.value = project.name
  renameError.value = ''
  await nextTick()
  renameInputRef.value?.focus()
  renameInputRef.value?.select()
}

async function submitRename() {
  if (!renamingId.value || !renameValue.value.trim()) return
  const updated = await renameProject(renamingId.value, renameValue.value.trim())
  if (updated) {
    renamingId.value = null
    renameError.value = ''
  } else {
    if (store.error?.includes('409') || store.error?.includes('UNIQUE')) {
      renameError.value = 'A project with this name already exists'
    } else {
      renameError.value = 'Failed to rename project'
    }
  }
}

function cancelRename() {
  renamingId.value = null
  renameValue.value = ''
  renameError.value = ''
}

function handleDelete(project: Project) {
  if (confirm(`Delete project "${project.name}"? This cannot be undone.`)) {
    deleteProject(project.id)
  }
}
</script>
