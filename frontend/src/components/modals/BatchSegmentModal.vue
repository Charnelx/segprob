<template>
  <div class="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50" @click.self="handleClose">
    <div class="bg-white rounded-lg p-6 w-full max-w-lg max-h-[80vh] flex flex-col">
      <h2 class="text-lg font-semibold mb-4">Batch Segmentation</h2>

      <!-- CONFIG STATE -->
      <div v-if="modalState === 'config'" class="flex-1 flex flex-col">
        <p class="text-sm text-gray-600 mb-4">{{ imageCount }} images selected</p>

        <div class="mb-4 space-y-2">
          <p class="text-sm font-medium text-gray-700">Export formats:</p>
          <label class="flex items-center gap-2">
            <input v-model="formats.png_mask" type="checkbox" class="rounded" />
            Colorized mask (PNG)
          </label>
          <label class="flex items-center gap-2">
            <input v-model="formats.png_boundary" type="checkbox" class="rounded" />
            Boundary overlay (PNG)
          </label>
          <label class="flex items-center gap-2">
            <input v-model="formats.coco_json" type="checkbox" class="rounded" />
            COCO annotations (JSON)
          </label>
          <label class="flex items-center gap-2">
            <input v-model="formats.yolo_txt" type="checkbox" class="rounded" />
            YOLO labels (TXT)
          </label>
          <label class="flex items-center gap-2">
            <input v-model="formats.crops" type="checkbox" class="rounded" />
            Segment crops
          </label>
        </div>

        <div class="flex justify-end gap-2 mt-auto">
          <button
            type="button"
            @click="handleClose"
            class="px-4 py-2 border rounded hover:bg-gray-50"
          >
            Cancel
          </button>
          <button
            type="button"
            @click="handleProceed"
            class="px-4 py-2 bg-blue-500 text-white rounded hover:bg-blue-600"
          >
            Proceed
          </button>
        </div>
      </div>

      <!-- PROGRESS STATE -->
      <div v-else-if="modalState === 'progress'" class="flex-1 flex flex-col">
        <p class="text-sm text-gray-600 mb-2">
          Processing images... {{ progress }}/{{ total }}
        </p>
        <div class="w-full bg-gray-200 rounded-full h-3 mb-4">
          <div
            class="bg-blue-500 h-3 rounded-full transition-all duration-300"
            :style="{ width: `${progressPercent}%` }"
          />
        </div>

        <div class="flex-1 overflow-y-auto mb-4 space-y-1 min-h-[120px] max-h-[40vh]">
          <div
            v-for="img in imageLog"
            :key="img.id"
            class="flex items-center gap-2 text-sm py-1"
          >
            <span v-if="img.status === 'completed'" class="text-green-500 font-bold">&#10003;</span>
            <span v-else-if="img.status === 'failed'" class="text-red-500 font-bold">&#10007;</span>
            <span v-else-if="img.status === 'processing'" class="text-blue-500 animate-pulse">&#8635;</span>
            <span v-else class="text-gray-400">&#9675;</span>
            <span class="truncate flex-1" :title="img.name">{{ img.name }}</span>
            <span v-if="img.status === 'completed' && img.duration" class="text-gray-400 text-xs">
              ({{ img.duration }}s, {{ img.numSegments }} segments)
            </span>
            <span v-if="img.status === 'failed'" class="text-red-400 text-xs truncate max-w-[150px]" :title="img.error">
              {{ img.error }}
            </span>
          </div>
        </div>

        <div class="flex justify-end mt-auto">
          <button
            type="button"
            @click="handleCancel"
            :disabled="isCancelling"
            class="px-4 py-2 bg-red-500 text-white rounded hover:bg-red-600 disabled:opacity-50"
          >
            {{ isCancelling ? 'Stopping...' : 'Stop & Close' }}
          </button>
        </div>
      </div>

      <!-- COMPLETE STATE -->
      <div v-else-if="modalState === 'complete'" class="flex-1 flex flex-col">
        <p class="text-sm font-medium mb-2">
          {{ completedCount }} processed, {{ errorCount }} errors, {{ total }} total
        </p>

        <div class="flex-1 overflow-y-auto mb-4 space-y-1 min-h-[120px] max-h-[40vh]">
          <div
            v-for="img in imageLog"
            :key="img.id"
            class="flex items-center gap-2 text-sm py-1"
          >
            <span v-if="img.status === 'completed'" class="text-green-500 font-bold">&#10003;</span>
            <span v-else-if="img.status === 'failed'" class="text-red-500 font-bold">&#10007;</span>
            <span v-else-if="img.status === 'skipped'" class="text-gray-400">&#9675;</span>
            <span class="truncate flex-1" :title="img.name">{{ img.name }}</span>
            <span v-if="img.status === 'completed' && img.duration" class="text-gray-400 text-xs">
              ({{ img.duration }}s, {{ img.numSegments }} segments)
            </span>
            <span v-if="img.status === 'failed'" class="text-red-400 text-xs truncate max-w-[150px]" :title="img.error">
              {{ img.error }}
            </span>
          </div>
        </div>

        <div class="flex justify-end gap-2 mt-auto">
          <button
            v-if="completedCount > 0"
            type="button"
            @click="handleDownload"
            :disabled="isDownloading"
            class="px-4 py-2 bg-green-500 text-white rounded hover:bg-green-600 disabled:opacity-50"
          >
            {{ isDownloading ? 'Downloading...' : 'Download Export ZIP' }}
          </button>
          <button
            type="button"
            @click="handleClose"
            class="px-4 py-2 border rounded hover:bg-gray-50"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, reactive, computed, onUnmounted } from 'vue'
import { api } from '@/api/client'
import type { ExportFormats, Image } from '@/types'

const props = defineProps<{
  images: Image[]
  projectId: string
}>()

const emit = defineEmits<{
  close: []
  done: []
}>()

const formats = reactive<ExportFormats>({
  png_mask: true,
  png_boundary: false,
  coco_json: false,
  yolo_txt: false,
  crops: false,
})

const modalState = ref<'config' | 'progress' | 'complete'>('config')
const jobId = ref<string | null>(null)
const progress = ref(0)
const total = ref(0)
const currentImage = ref<string | null>(null)
const isCancelling = ref(false)
const isDownloading = ref(false)
const pollingInterval = ref<number | null>(null)
const results = ref<Record<string, { status: string; duration_seconds?: number; num_segments?: number; error_message?: string }>>({})

const imageCount = computed(() => props.images.length)

const progressPercent = computed(() => {
  if (total.value === 0) return 0
  return Math.round((progress.value / total.value) * 100)
})

const completedCount = computed(() =>
  Object.values(results.value).filter(r => r.status === 'completed').length
)

const errorCount = computed(() =>
  Object.values(results.value).filter(r => r.status === 'failed').length
)

interface ImageLogEntry {
  id: string
  name: string
  status: 'completed' | 'failed' | 'processing' | 'pending' | 'skipped'
  duration?: number
  numSegments?: number
  error?: string
}

const imageLog = computed<ImageLogEntry[]>(() => {
  return props.images.map(img => {
    const r = results.value[img.id]
    if (r) {
      if (r.status === 'completed') {
        return {
          id: img.id,
          name: img.original_filename,
          status: 'completed',
          duration: r.duration_seconds,
          numSegments: r.num_segments,
        }
      }
      if (r.status === 'failed') {
        return {
          id: img.id,
          name: img.original_filename,
          status: 'failed',
          error: r.error_message || 'Unknown error',
        }
      }
    }
    if (currentImage.value === img.id && modalState.value === 'progress') {
      return { id: img.id, name: img.original_filename, status: 'processing' }
    }
    return { id: img.id, name: img.original_filename, status: 'pending' }
  })
})

function handleClose() {
  stopPolling()
  emit('close')
}

async function handleProceed() {
  try {
    const response = await api.createBatchJob(props.projectId, props.images.map(i => i.id), { ...formats })
    jobId.value = response.job_id
    total.value = response.total
    modalState.value = 'progress'
    startPolling()
  } catch (e) {
    console.error('Failed to create batch job:', e)
  }
}

function startPolling() {
  pollingInterval.value = window.setInterval(async () => {
    if (!jobId.value) return
    try {
      const job = await api.getBatchJob(jobId.value)
      progress.value = job.progress ?? 0
      total.value = job.total ?? 0
      currentImage.value = job.current_image ?? null
      const newResults = job.results ?? {}
      results.value = Object.keys(newResults).length > 0 ? { ...newResults } : {}

      if (job.status === 'done' || job.status === 'cancelled' || job.status === 'error') {
        stopPolling()
        modalState.value = 'complete'
        emit('done')
      }
    } catch (e) {
      console.error('Polling error:', e)
    }
  }, 1500)
}

function stopPolling() {
  if (pollingInterval.value !== null) {
    clearInterval(pollingInterval.value)
    pollingInterval.value = null
  }
}

async function handleCancel() {
  if (!jobId.value) return
  isCancelling.value = true
  try {
    await api.cancelBatchJob(jobId.value)
  } catch (e) {
    console.error('Cancel error:', e)
  }
}

async function handleDownload() {
  if (!jobId.value) return
  isDownloading.value = true
  try {
    const blob = await api.downloadBatchExport(jobId.value)
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `batch_export_${jobId.value}.zip`
    a.click()
    URL.revokeObjectURL(url)
  } catch (e) {
    console.error('Download failed:', e)
  } finally {
    isDownloading.value = false
  }
}

onUnmounted(() => {
  stopPolling()
})
</script>
