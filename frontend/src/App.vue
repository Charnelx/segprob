<template>
  <div class="h-full flex">
    <ProjectSidebar />
    <main class="flex-1 flex flex-col overflow-hidden">
      <Toolbar v-if="selectedProject" />
      <div class="flex-1 flex overflow-hidden relative">
        <CanvasViewer v-if="selectedImage" />
<div v-else class="flex-1 flex items-center justify-center text-gray-400">
      Select an image to view
    </div>
    <BrushToolbar v-if="activeTool === 'brush'" />
    <ViewModePanel v-if="selectedProject" />
  </div>
      <FilmStrip
        v-if="selectedProject"
        @select="selectImage($event)"
        @openPreview="showPreviewModal = true"
      />
      <ImagePreviewModal
        v-if="showPreviewModal"
        @close="showPreviewModal = false"
        @batchSegment="handleBatchSegment"
      />
      <BatchSegmentModal
        v-if="showBatchModal"
        :images="batchImages"
        :project-id="selectedProject!.id"
        @close="showBatchModal = false"
        @done="refreshImages"
      />
      <ConfirmDiscardModal v-if="showConfirmDiscard" />
    </main>
    <ConfigSidebar v-if="selectedProject" />
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { useProjectStore } from '@/stores/project'
import { storeToRefs } from 'pinia'
import ProjectSidebar from '@/components/ProjectSidebar.vue'
import ConfigSidebar from '@/components/ConfigSidebar.vue'
import FilmStrip from '@/components/FilmStrip.vue'
import CanvasViewer from '@/components/CanvasViewer.vue'
import Toolbar from '@/components/Toolbar.vue'
import BrushToolbar from '@/components/BrushToolbar.vue'
import ViewModePanel from '@/components/ViewModePanel.vue'
import ImagePreviewModal from '@/components/ImagePreviewModal.vue'
import BatchSegmentModal from '@/components/modals/BatchSegmentModal.vue'
import ConfirmDiscardModal from '@/components/modals/ConfirmDiscardModal.vue'

const store = useProjectStore()
const { selectedProject, selectedImage, activeTool, showConfirmDiscard } = storeToRefs(store)
const { selectImage, loadImages } = store

const showPreviewModal = ref(false)
const showBatchModal = ref(false)
const batchImages = ref<{ id: string; original_filename: string }[]>([])

function handleBatchSegment(imageIds: string[]) {
  const projectImages = store.images.filter(img => imageIds.includes(img.id))
  batchImages.value = projectImages
  showPreviewModal.value = false
  showBatchModal.value = true
}

function refreshImages() {
  if (selectedProject.value) {
    loadImages(selectedProject.value.id)
  }
}
</script>
