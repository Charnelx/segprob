import axios, { AxiosInstance } from 'axios'
import type { Project, Image, SegmentationSettings, ExportFormats, Result, BatchJob } from '@/types'

const API_BASE = '/api/v1'

class ApiClient {
  private client: AxiosInstance

  constructor() {
    this.client = axios.create({
      baseURL: API_BASE,
      headers: { 'Content-Type': 'application/json' },
    })
  }

  // Projects
  async createProject(name: string, description?: string, settings?: SegmentationSettings): Promise<Project> {
    const { data } = await this.client.post<Project>('/projects', { name, description, settings })
    return data
  }

  async listProjects(): Promise<Project[]> {
    const { data } = await this.client.get<{ projects: Project[] }>('/projects')
    return data.projects
  }

  async getProject(id: string): Promise<Project> {
    const { data } = await this.client.get<Project>(`/projects/${id}`)
    return data
  }

  async updateProject(id: string, name?: string, description?: string, settings?: SegmentationSettings): Promise<Project> {
    const { data } = await this.client.patch<Project>(`/projects/${id}`, { name, description, settings })
    return data
  }

  async deleteProject(id: string): Promise<void> {
    await this.client.delete(`/projects/${id}`)
  }

  async renameProject(id: string, newName: string): Promise<Project> {
    const { data } = await this.client.patch<Project>(`/projects/${id}`, { name: newName })
    return data
  }

  // Images
  async uploadImage(projectId: string, file: File): Promise<Image> {
    const formData = new FormData()
    formData.append('file', file)
    const { data } = await this.client.post<Image>(`/projects/${projectId}/images`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
    return data
  }

  async listImages(projectId: string): Promise<Image[]> {
    const { data } = await this.client.get<Image[]>(`/projects/${projectId}/images`)
    return data
  }

  async getImage(id: string): Promise<Image> {
    const { data } = await this.client.get<Image>(`/images/${id}`)
    return data
  }

  async updateImageSettings(id: string, customSettingsJson?: string): Promise<Image> {
    const { data } = await this.client.patch<Image>(`/images/${id}`, null, {
      params: { custom_settings_json: customSettingsJson },
    })
    return data
  }

  async deleteImage(id: string): Promise<void> {
    await this.client.delete(`/images/${id}`)
  }

  async deleteImages(ids: string[]): Promise<void> {
    await this.client.delete('/images/bulk', {
      params: { image_ids: ids },
    })
  }

  async downloadImage(id: string): Promise<Blob> {
    const { data } = await this.client.get(`/images/${id}/download`, { responseType: 'blob' })
    return data
  }

  async getImageResult(id: string): Promise<Result | null> {
    const { data } = await this.client.get<Result | null>(`/images/${id}/result`)
    return data
  }

  // Export
  async exportImage(imageId: string, formats: ExportFormats): Promise<Blob> {
    const { data } = await this.client.post(`/images/${imageId}/export`, formats, {
      responseType: 'blob',
    })
    return data
  }

  async batchExport(projectId: string, formats: ExportFormats): Promise<Blob> {
    const { data } = await this.client.post(`/projects/${projectId}/export`, formats, {
      responseType: 'blob',
    })
    return data
  }

  // Batch segmentation
  async createBatchJob(projectId: string, imageIds: string[], formats: ExportFormats): Promise<{ job_id: string; total: number }> {
    const { data } = await this.client.post('/batch/segment', {
      project_id: projectId,
      image_ids: imageIds,
      export_formats: formats,
    })
    return data
  }

  async getBatchJob(jobId: string): Promise<BatchJob> {
    const { data } = await this.client.get(`/batch/${jobId}`)
    return data
  }

  async cancelBatchJob(jobId: string): Promise<{ status: string; message: string }> {
    const { data } = await this.client.post(`/batch/${jobId}/cancel`)
    return data
  }

  async downloadBatchExport(jobId: string): Promise<Blob> {
    const { data } = await this.client.get(`/batch/${jobId}/export`, {
      responseType: 'blob',
    })
    return data
  }

  // Mask editing
  async getMaskRaw(id: string): Promise<Blob> {
    const { data } = await this.client.get(`/images/${id}/mask-raw`, { responseType: 'blob' })
    return data
  }

  async saveMask(id: string, file: File): Promise<void> {
    const formData = new FormData()
    formData.append('file', file)
    await this.client.post(`/images/${id}/mask`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
  }
}

export const api = new ApiClient()
