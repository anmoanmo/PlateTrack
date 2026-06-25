export const API_BASE = import.meta.env.VITE_API_BASE ?? ''

export interface TrackResult {
  track_id: number
  source_track_ids?: number[]
  plate_text: string
  confidence: number
  start_time: number
  end_time: number
  start_frame?: number
  end_frame?: number
  observation_count: number
  best_snapshot_path?: string
  snapshot_url?: string
  route?: number[][]
  direction?: string
  task_id?: string
  task_filename?: string
  task_kind?: string
  annotated_video_url?: string
  is_searchable?: boolean
  diagnostic_reason?: string
  legacy_recognizer?: boolean
}

export interface TaskResult {
  id: string
  kind: 'image' | 'video'
  status: 'pending' | 'completed' | 'failed'
  filename: string
  source_path: string
  source_media_url?: string
  error: string
  created_at: string
  updated_at: string
  result: {
    tracks?: TrackResult[]
    summary?: Record<string, unknown>
    warnings?: string[]
    annotated_image_path?: string
    annotated_image_url?: string
    annotated_video_path?: string
    annotated_video_url?: string
  }
  events_url?: string
}

export interface VideoJobEvent {
  type: 'progress' | 'completed' | 'failed' | 'pending'
  frame_index?: number
  timestamp?: number
  sampled_frames?: number
  max_frames?: number
  total_frames?: number
  progress?: number
  raw_preview_url?: string
  annotated_preview_url?: string
  preview_url?: string
  tracks?: TrackResult[]
  task?: TaskResult
  error?: string
}

export async function uploadImage(file: File): Promise<TaskResult> {
  const form = new FormData()
  form.append('file', file)
  return request('/api/images/recognize', { method: 'POST', body: form })
}

export async function uploadVideo(file: File, sampleFps: number, maxFrames: number): Promise<TaskResult> {
  const form = new FormData()
  form.append('file', file)
  form.append('sample_fps', String(sampleFps))
  form.append('max_frames', String(maxFrames))
  return request('/api/videos/analyze', { method: 'POST', body: form })
}

export async function createVideoJob(file: File, sampleFps: number, maxFrames: number): Promise<TaskResult> {
  const form = new FormData()
  form.append('file', file)
  form.append('sample_fps', String(sampleFps))
  form.append('max_frames', String(maxFrames))
  return request('/api/videos/jobs', { method: 'POST', body: form })
}

export async function listTasks(): Promise<TaskResult[]> {
  const data = await request<{ items: TaskResult[] }>('/api/tasks')
  return data.items
}

export async function deleteTask(taskId: string): Promise<void> {
  await request<{ deleted_id: string }>(`/api/tasks/${encodeURIComponent(taskId)}`, { method: 'DELETE' })
}

export async function searchTracks(query: string): Promise<TrackResult[]> {
  const params = new URLSearchParams({ plate_query: query })
  const data = await request<{ items: TrackResult[] }>(`/api/search?${params}`)
  return data.items
}

export async function getStats(): Promise<Record<string, number>> {
  return request('/api/stats')
}

export function mediaUrl(path?: string): string {
  if (!path) return ''
  return `${API_BASE}${path}`
}

export function videoJobEventsUrl(taskId: string): string {
  return `${API_BASE}/api/videos/jobs/${taskId}/events`
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, init)
  } catch (error) {
    throw new Error(
      `无法连接后端接口。Docker 复现请访问 http://localhost:8000；本地开发请确认 FastAPI 在 http://127.0.0.1:8000，Vite 在 http://127.0.0.1:5173。原始错误：${formatError(error)}`
    )
  }
  if (!response.ok) {
    throw new Error(await responseErrorMessage(response))
  }
  return response.json() as Promise<T>
}

async function responseErrorMessage(response: Response): Promise<string> {
  const text = await response.text()
  if (!text) return response.statusText
  try {
    const data = JSON.parse(text)
    const detail = data.detail
    if (typeof detail === 'string') return detail
    if (detail?.error) return detail.error
    if (detail?.result?.summary) return JSON.stringify(detail.result.summary)
  } catch {
    return text
  }
  return text
}

function formatError(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
