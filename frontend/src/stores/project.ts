import { defineStore } from 'pinia'
import { ref, computed, onMounted, onUnmounted } from 'vue'
import type { Project, Image, SegmentationSettings, ViewMode, EditTool, BrushShape, AnalysisResult } from '@/types'
import { api } from '@/api/client'
import { wsClient } from '@/api/websocket'
import { decodeMaskFromPng } from '@/utils/maskUtils'

export const useProjectStore = defineStore('project', () => {
  const projects = ref<Project[]>([])
  const selectedProjectId = ref<string | null>(null)
  const images = ref<Image[]>([])
  const selectedImageId = ref<string | null>(null)
  const viewMode = ref<ViewMode>('original')
  const showSegmentIds = ref(false)
  const showSimilarityScores = ref(false)
  const isLoading = ref(false)
  const error = ref<string | null>(null)
  const filmStripCollapsed = ref(false)
  const isSegmenting = ref(false)
  const isAnalyzing = ref(false)
  const analysisResult = ref<AnalysisResult | null>(null)
  const projectListCollapsed = ref(localStorage.getItem('segprob_projectListCollapsed') === 'true')
  const configSectionCollapsed = ref(localStorage.getItem('segprob_configSectionCollapsed') === 'true')

  // UI preferences
  const showBboxes = ref(false)
  const bboxThreshold = ref(Number(localStorage.getItem('segprob_bboxThreshold')) || -1)

  // Edit tool state
  const activeTool = ref<EditTool>('none')
  const selectedSegmentId = ref<number | null>(null)
  const brushSize = ref(20)
  const brushShape = ref<BrushShape>('circle')

  // Mask editing state
  const maskData = ref<Uint8Array | null>(null)
  const maskWidth = ref(0)
  const maskHeight = ref(0)
  const isDirty = ref(false)
  const numSegments = ref(0)

  // Undo/redo state
  const undoStack = ref<Uint8Array[]>([])
  const redoStack = ref<Uint8Array[]>([])
  const MAX_HISTORY = 50

  // Merge sub-state
  const mergeSourceId = ref<number | null>(null)
  const mergeTargetHoverId = ref<number | null>(null)

  // Confirm discard modal state
  const showConfirmDiscard = ref(false)
  let pendingDiscardResolve: ((result: 'save' | 'discard' | 'cancel') => void) | null = null

  // Multi-select state
  const selectedImageIds = ref<Set<string>>(new Set())
  const isSelectionMode = ref(false)
  const isBatchProcessing = ref(false)

  const selectedProject = computed(() =>
    projects.value.find(p => p.id === selectedProjectId.value) || null
  )

const selectedImage = computed(() =>
  images.value.find(i => i.id === selectedImageId.value) || null
)

const hasAnalysis = computed(() => {
  const img = selectedImage.value
  return img ? img.has_analysis : false
})

const availableViewModes = computed<ViewMode[]>(() => {
  const modes: ViewMode[] = ['original']
  const img = selectedImage.value
  if (img?.has_mask) {
    modes.push('mask', 'boundary')
  }
  if (img?.has_analysis) {
    modes.push('pca', 'attention')
  }
  return modes
})

async function loadProjects() {
    isLoading.value = true
    error.value = null
    try {
      const result = await api.listProjects()
      projects.value = result
    } catch (e) {
      error.value = (e as Error).message
    } finally {
      isLoading.value = false
    }
  }

  async function createProject(name: string, description?: string, settings?: SegmentationSettings) {
    isLoading.value = true
    error.value = null
    try {
      const project = await api.createProject(name, description, settings)
      projects.value.unshift(project)
      selectedProjectId.value = project.id
      await selectProject(project.id)
      return project
    } catch (e) {
      error.value = (e as Error).message
      throw e
    } finally {
      isLoading.value = false
    }
  }

  async function confirmDiscard(): Promise<'save' | 'discard' | 'cancel'> {
    if (!isDirty.value) return 'discard'
    showConfirmDiscard.value = true
    return new Promise(resolve => {
      pendingDiscardResolve = resolve
    })
  }

  function resolveDiscard(result: 'save' | 'discard' | 'cancel') {
    showConfirmDiscard.value = false
    if (pendingDiscardResolve) {
      pendingDiscardResolve(result)
      pendingDiscardResolve = null
    }
  }

  function setActiveTool(tool: EditTool) {
    activeTool.value = tool
    mergeSourceId.value = null
    mergeTargetHoverId.value = null
  }

  function pushUndoState() {
    if (!maskData.value) return
    undoStack.value.push(new Uint8Array(maskData.value))
    if (undoStack.value.length > MAX_HISTORY) {
      undoStack.value.shift()
    }
    redoStack.value = []
  }

  function clearEditState() {
    maskData.value = null
    maskWidth.value = 0
    maskHeight.value = 0
    isDirty.value = false
    numSegments.value = 0
    undoStack.value = []
    redoStack.value = []
    selectedSegmentId.value = null
    mergeSourceId.value = null
    mergeTargetHoverId.value = null
    activeTool.value = 'none'
  }

  function undo() {
    if (undoStack.value.length === 0 || !maskData.value) return
    redoStack.value.push(new Uint8Array(maskData.value))
    maskData.value = undoStack.value.pop()!
    isDirty.value = maskData.value.length > 0
  }

  function redo() {
    if (redoStack.value.length === 0 || !maskData.value) return
    undoStack.value.push(new Uint8Array(maskData.value))
    maskData.value = redoStack.value.pop()!
    isDirty.value = maskData.value.length > 0
  }

  async function loadMaskData(imageId: string): Promise<ImageData | null> {
    try {
      const blob = await api.getMaskRaw(imageId)
      const bitmap = await createImageBitmap(blob)
      const offscreen = new OffscreenCanvas(bitmap.width, bitmap.height)
      const ctx = offscreen.getContext('2d')!
      ctx.drawImage(bitmap, 0, 0)
      const imageData = ctx.getImageData(0, 0, bitmap.width, bitmap.height)

      const decoded = decodeMaskFromPng(imageData)
      maskData.value = decoded.maskData
      maskWidth.value = decoded.width
      maskHeight.value = decoded.height
      numSegments.value = decoded.numSegments

      // DEBUG: Log mask decoding
      const uniqueVals = new Set(decoded.maskData)
      console.log(`[DEBUG loadMaskData] width=${decoded.width}, height=${decoded.height}, numSegments=${decoded.numSegments}, unique_values=[${[...uniqueVals].sort((a,b)=>a-b).join(', ')}]`)

      return imageData
    } catch (e) {
      console.error('Failed to load mask data:', e)
      return null
    }
  }

  async function saveMask(imageId: string) {
    if (!maskData.value) return
    const canvas = document.createElement('canvas')
    canvas.width = maskWidth.value
    canvas.height = maskHeight.value
    const ctx = canvas.getContext('2d')!
    const imageData = ctx.createImageData(maskWidth.value, maskHeight.value)
    for (let i = 0; i < maskData.value.length; i++) {
      const val = maskData.value[i]
      imageData.data[i * 4] = val
      imageData.data[i * 4 + 1] = val
      imageData.data[i * 4 + 2] = val
      imageData.data[i * 4 + 3] = 255
    }
    ctx.putImageData(imageData, 0, 0)

    const blob = await new Promise<Blob>(resolve => {
      canvas.toBlob(b => resolve(b!), 'image/png')
    })
    const file = new File([blob], 'mask.png', { type: 'image/png' })
await api.saveMask(imageId, file)

  undoStack.value = []
  redoStack.value = []
  isDirty.value = false
  activeTool.value = 'none'
  console.log('[saveMask] setting viewMode to mask')
  viewMode.value = 'mask'
}

  function cancelEdits() {
    maskData.value = null
    maskWidth.value = 0
    maskHeight.value = 0
    isDirty.value = false
    numSegments.value = 0
    undoStack.value = []
    redoStack.value = []
    selectedSegmentId.value = null
    mergeSourceId.value = null
    mergeTargetHoverId.value = null
    activeTool.value = 'none'
  }

  async function selectProject(id: string | null) {
    if (isDirty.value && selectedImageId.value) {
      const result = await confirmDiscard()
      if (result === 'cancel') return
      if (result === 'save' && selectedImageId.value) {
        await saveMask(selectedImageId.value)
      }
      clearEditState()
    }

    selectedProjectId.value = id
    if (id) {
      await loadImages(id)
      const savedImageId = loadSelectedImage(id)
      if (savedImageId && images.value.some(img => img.id === savedImageId)) {
        selectedImageId.value = savedImageId
      } else {
        selectedImageId.value = null
      }
    } else {
      images.value = []
      selectedImageId.value = null
    }
  }

  async function deleteProject(id: string) {
    await api.deleteProject(id)
    projects.value = projects.value.filter(p => p.id !== id)
    if (selectedProjectId.value === id) {
      selectedProjectId.value = null
      images.value = []
    }
  }

  async function renameProject(id: string, newName: string): Promise<Project | null> {
    try {
      const updated = await api.renameProject(id, newName)
      const idx = projects.value.findIndex(p => p.id === id)
      if (idx !== -1) {
        projects.value[idx] = updated
      }
      return updated
    } catch (e) {
      error.value = (e as Error).message
      return null
    }
  }

  async function loadImages(projectId: string) {
    isLoading.value = true
    error.value = null
    try {
      images.value = await api.listImages(projectId)
    } catch (e) {
      error.value = (e as Error).message
    } finally {
      isLoading.value = false
    }
  }

  async function uploadImage(file: File) {
    if (!selectedProjectId.value) return
    isLoading.value = true
    error.value = null
    try {
      const image = await api.uploadImage(selectedProjectId.value, file)
      images.value.unshift(image)
      const project = projects.value.find(p => p.id === selectedProjectId.value)
      if (project) project.image_count += 1
      return image
    } catch (e) {
      error.value = (e as Error).message
      throw e
    } finally {
      isLoading.value = false
    }
  }

  async function uploadImages(files: File[]) {
    if (!selectedProjectId.value) return
    isLoading.value = true
    error.value = null
    const uploadedImages: Image[] = []
    try {
      for (const file of files) {
        const image = await api.uploadImage(selectedProjectId.value, file)
        images.value.unshift(image)
        uploadedImages.push(image)
      }
      const project = projects.value.find(p => p.id === selectedProjectId.value)
      if (project) project.image_count += uploadedImages.length
      return uploadedImages
    } catch (e) {
      error.value = (e as Error).message
      throw e
    } finally {
      isLoading.value = false
    }
  }

  async function selectImage(id: string | null) {
    if (isDirty.value && selectedImageId.value && id !== selectedImageId.value) {
      const result = await confirmDiscard()
      if (result === 'cancel') return
      if (result === 'save') {
        await saveMask(selectedImageId.value)
      }
      clearEditState()
    } else if (id !== selectedImageId.value) {
      selectedSegmentId.value = null
      mergeSourceId.value = null
      mergeTargetHoverId.value = null
    }

    selectedImageId.value = id
    if (selectedProjectId.value) {
      saveSelectedImage(selectedProjectId.value, id)
    }
  }

  async function deleteImage(id: string) {
    await api.deleteImage(id)
    images.value = images.value.filter(i => i.id !== id)
    const project = projects.value.find(p => p.id === selectedProjectId.value)
    if (project) project.image_count -= 1
    if (selectedImageId.value === id) {
      selectedImageId.value = null
    }
  }

  function toggleImageSelection(id: string) {
    const set = selectedImageIds.value
    if (set.has(id)) {
      set.delete(id)
    } else {
      set.add(id)
    }
    selectedImageIds.value = new Set(set)
  }

  function clearImageSelection() {
    selectedImageIds.value = new Set()
    isSelectionMode.value = false
  }

  async function deleteImages(ids: string[]) {
    await api.deleteImages(ids)
    const deletedIds = new Set(ids)
    images.value = images.value.filter(i => !deletedIds.has(i.id))
    const project = projects.value.find(p => p.id === selectedProjectId.value)
    if (project) project.image_count -= ids.length
    if (selectedImageId.value && deletedIds.has(selectedImageId.value)) {
      selectedImageId.value = null
      clearEditState()
    }
    clearImageSelection()
  }

  async function segmentImage(imageId: string) {
    const imageIdx = images.value.findIndex(i => i.id === imageId)
    if (imageIdx !== -1) {
      images.value[imageIdx] = { ...images.value[imageIdx], status: 'processing' }
    }

    wsClient.connect(imageId)

    return new Promise<{ duration_seconds: number; num_segments: number }>((resolve, reject) => {
      const onComplete = async (msg: any) => {
        if (msg.image_id === imageId) {
          console.log(`[DEBUG wsComplete] received num_segments=${msg.num_segments}`)
          wsClient.off('complete', onComplete)
          wsClient.off('error', onError)
const idx = images.value.findIndex(i => i.id === imageId)
  if (idx !== -1) {
    images.value[idx] = { ...images.value[idx], status: 'completed', has_mask: true, updated_at: new Date().toISOString() }
  }
  console.log('[segmentImage complete] setting viewMode to mask')
  viewMode.value = 'mask'
          resolve({
            duration_seconds: msg.duration_seconds,
            num_segments: msg.num_segments,
          })
          wsClient.close()
        }
      }

      const onError = (msg: any) => {
        wsClient.off('complete', onComplete)
        wsClient.off('error', onError)
        const idx = images.value.findIndex(i => i.id === imageId)
        if (idx !== -1) {
          images.value[idx] = { ...images.value[idx], status: 'failed' }
        }
        reject(new Error(msg.error_message))
        wsClient.close()
      }

  wsClient.on('complete', onComplete)
  wsClient.on('error', onError)

  wsClient.send({ action: 'segment' })
  })
}

async function analyzeImage(imageId: string) {
  isAnalyzing.value = true

  const wsUrl = `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}/api/v1/ws/analyze/${imageId}`
  const analyzeWs = new WebSocket(wsUrl)

  return new Promise<AnalysisResult>((resolve, reject) => {
    analyzeWs.onopen = () => {
      analyzeWs.send(JSON.stringify({ action: 'analyze' }))
    }

    analyzeWs.onmessage = (event) => {
      const msg = JSON.parse(event.data)
      if (msg.type === 'analyze_start') {
        // Analysis started
      } else if (msg.type === 'analyze_complete') {
        isAnalyzing.value = false
        const result: AnalysisResult = {
          image_id: msg.image_id,
          pca_path: msg.pca_path,
          attention_path: msg.attention_path,
          metadata_json: '{}',
          duration_seconds: msg.duration_seconds,
          created_at: new Date().toISOString(),
        }
        analysisResult.value = result
        const idx = images.value.findIndex(i => i.id === imageId)
        if (idx !== -1) {
          images.value[idx] = { ...images.value[idx], has_analysis: true }
        }
analyzeWs.close()
          setViewMode('pca')
          resolve(result)
      } else if (msg.type === 'analyze_error') {
        isAnalyzing.value = false
        analyzeWs.close()
        reject(new Error(msg.error_message))
      }
    }

    analyzeWs.onerror = () => {
      isAnalyzing.value = false
      reject(new Error('WebSocket error'))
    }
  })
}

function setViewMode(mode: ViewMode) {
  const prevMode = viewMode.value
  console.log(`[setViewMode] changing from '${prevMode}' to '${mode}'`)
  console.trace('[setViewMode] call stack')
  viewMode.value = mode
}

  function toggleSegmentIds() {
    showSegmentIds.value = !showSegmentIds.value
  }

  function toggleSimilarityScores() {
    showSimilarityScores.value = !showSimilarityScores.value
  }

  function saveSelectedImage(projectId: string, imageId: string | null) {
    const key = `segprob_project_${projectId}_selectedImage`
    if (imageId) {
      localStorage.setItem(key, imageId)
    } else {
      localStorage.removeItem(key)
    }
  }

  function loadSelectedImage(projectId: string): string | null {
    const key = `segprob_project_${projectId}_selectedImage`
    return localStorage.getItem(key)
  }

  function setProjectListCollapsed(collapsed: boolean) {
    projectListCollapsed.value = collapsed
    localStorage.setItem('segprob_projectListCollapsed', String(collapsed))
  }

  function setConfigSectionCollapsed(collapsed: boolean) {
    configSectionCollapsed.value = collapsed
    localStorage.setItem('segprob_configSectionCollapsed', String(collapsed))
  }

  function toggleBboxes() {
    showBboxes.value = !showBboxes.value
  }

  function setBboxThreshold(val: number) {
    bboxThreshold.value = val
    localStorage.setItem('segprob_bboxThreshold', String(val))
  }

  async function updateImageSettings(imageId: string, settings: SegmentationSettings) {
    const settingsJson = JSON.stringify(settings)
    const updatedImage = await api.updateImageSettings(imageId, settingsJson)
    const idx = images.value.findIndex(i => i.id === imageId)
    if (idx !== -1) {
      images.value[idx] = updatedImage
    }
  }

  async function clearImageSettings(imageId: string) {
    const updatedImage = await api.updateImageSettings(imageId, undefined)
    const idx = images.value.findIndex(i => i.id === imageId)
    if (idx !== -1) {
      images.value[idx] = updatedImage
    }
  }

  // beforeunload listener for unsaved changes
  function handleBeforeUnload(e: BeforeUnloadEvent) {
    if (isDirty.value) {
      e.preventDefault()
      e.returnValue = ''
    }
  }

  onMounted(() => {
    window.addEventListener('beforeunload', handleBeforeUnload)
  })

  onUnmounted(() => {
    window.removeEventListener('beforeunload', handleBeforeUnload)
  })

  return {
    projects,
    selectedProjectId,
    selectedProject,
    images,
    selectedImageId,
    selectedImage,
  viewMode,
    availableViewModes,
    showSegmentIds,
    showSimilarityScores,
    isLoading,
    error,
    filmStripCollapsed,
  isSegmenting,
  isAnalyzing,
  analysisResult,
  hasAnalysis,
  projectListCollapsed,
    configSectionCollapsed,
    showBboxes,
    bboxThreshold,
    // Edit tool state
    activeTool,
    selectedSegmentId,
    brushSize,
    brushShape,
    // Mask editing state
    maskData,
    maskWidth,
    maskHeight,
    isDirty,
    numSegments,
    // Undo/redo
    undoStack,
    redoStack,
    // Merge sub-state
    mergeSourceId,
    mergeTargetHoverId,
    // Confirm discard
    showConfirmDiscard,
    // Multi-select
    selectedImageIds,
    isSelectionMode,
    isBatchProcessing,
    // Actions
    loadProjects,
    createProject,
    selectProject,
    deleteProject,
    renameProject,
    loadImages,
    uploadImage,
    uploadImages,
    selectImage,
    deleteImage,
    toggleImageSelection,
    clearImageSelection,
  deleteImages,
  segmentImage,
  analyzeImage,
  setViewMode,
    toggleSegmentIds,
    toggleSimilarityScores,
    saveSelectedImage,
    loadSelectedImage,
    setProjectListCollapsed,
    setConfigSectionCollapsed,
    toggleBboxes,
    setBboxThreshold,
    updateImageSettings,
    clearImageSettings,
    // Edit actions
    setActiveTool,
    pushUndoState,
    clearEditState,
    undo,
    redo,
    loadMaskData,
    saveMask,
    cancelEdits,
    confirmDiscard,
    resolveDiscard,
  }
})
