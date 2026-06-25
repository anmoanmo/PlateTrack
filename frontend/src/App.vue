<template>
  <main class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <span class="brand-mark">PT</span>
        <div>
          <h1>PlateTrack</h1>
          <p>动态车牌识别与视频检索</p>
        </div>
      </div>
      <nav class="nav-list" aria-label="PlateTrack 视图">
        <button v-for="item in views" :key="item.id" :class="{ active: view === item.id }" @click="view = item.id">
          <component :is="item.icon" :size="18" />
          <span>{{ item.label }}</span>
        </button>
      </nav>
      <button class="secondary-action" @click="refreshAll">
        <RefreshCw :size="17" />
        <span>刷新</span>
      </button>
    </aside>

    <section class="workspace">
      <header class="topbar">
        <div>
          <p class="eyebrow">{{ activeTitle }}</p>
          <h2>{{ activeSubtitle }}</h2>
        </div>
        <div class="status-pill" :class="{ busy: loading }">{{ loading ? '处理中' : '就绪' }}</div>
      </header>

      <section v-if="view === 'recognize'" class="content-band">
        <div class="tool-grid">
          <form class="tool-panel" @submit.prevent="submitImage">
            <div class="panel-title">
              <ImageUp :size="19" />
              <h3>图片识别</h3>
            </div>
            <input type="file" accept="image/*" @change="imageFile = fileFromEvent($event)" />
            <button class="primary-action" :disabled="!imageFile || loading">
              <ScanSearch :size="18" />
              <span>识别图片</span>
            </button>
          </form>

          <form class="tool-panel" @submit.prevent="submitVideo">
            <div class="panel-title">
              <FileVideo :size="19" />
              <h3>视频分析</h3>
            </div>
            <input type="file" accept="video/*" @change="videoFile = fileFromEvent($event)" />
            <label>抽样 FPS <input v-model.number="sampleFps" type="number" min="0.2" max="10" step="0.2" /></label>
            <label>最大帧数 <input v-model.number="maxFrames" type="number" min="1" max="2000" step="1" /></label>
            <button class="primary-action" :disabled="!videoFile || loading">
              <Route :size="18" />
              <span>分析视频</span>
            </button>
          </form>
        </div>
        <section v-if="imageSourceMediaPath || imageAnnotatedMediaPath" class="live-panel">
          <div class="section-heading">
            <h3>图片识别对比</h3>
            <span>{{ latestTracks.length }} 条</span>
          </div>
          <div class="live-media-grid">
            <div class="media-tile">
              <div class="media-label">原始图片</div>
              <img v-if="imageSourceMediaPath" :src="mediaUrl(imageSourceMediaPath)" alt="图片识别原图" />
              <div v-else class="empty-state">等待原图</div>
            </div>
            <div class="media-tile">
              <div class="media-label">含框识别</div>
              <img v-if="imageAnnotatedMediaPath" :src="mediaUrl(imageAnnotatedMediaPath)" alt="图片含框识别结果" />
              <div v-else class="empty-state">等待含框结果</div>
            </div>
          </div>
        </section>
        <section v-if="activeVideoTaskId || rawPreviewPath || annotatedPreviewPath || annotatedVideoPath" class="live-panel">
          <div class="section-heading">
            <h3>实时追踪预览</h3>
            <span>{{ percent(jobProgress) }}</span>
          </div>
          <div class="live-media-grid">
            <div class="media-tile">
              <div class="media-label">原始画面</div>
              <video v-if="annotatedVideoPath && liveSourceMediaPath" :src="mediaUrl(liveSourceMediaPath)" controls />
              <img v-else-if="rawPreviewPath" :src="mediaUrl(rawPreviewPath)" alt="实时原始预览" />
              <div v-else class="empty-state">等待原始预览</div>
            </div>
            <div class="media-tile">
              <div class="media-label">含框识别</div>
              <video v-if="annotatedVideoPath" :src="mediaUrl(annotatedVideoPath)" controls />
              <img v-else-if="annotatedPreviewPath" :src="mediaUrl(annotatedPreviewPath)" alt="实时标框预览" />
              <div v-else class="empty-state">等待标注预览</div>
            </div>
          </div>
          <div class="progress-track"><span :style="{ width: `${Math.round(jobProgress * 100)}%` }" /></div>
          <p class="live-meta">{{ liveStatus }}</p>
        </section>
        <ResultTable :tracks="latestTracks" title="最新结果" />
      </section>

      <section v-if="view === 'history'" class="content-band">
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>任务</th>
                <th>文件</th>
                <th>状态</th>
                <th>轨迹</th>
                <th>更新时间</th>
                <th>操作</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="task in tasks"
                :key="task.id"
                :class="{ selected: selectedTask?.id === task.id }"
                @click="selectTask(task)"
              >
                <td>{{ task.kind }}</td>
                <td>{{ task.filename }}</td>
                <td><span class="mini-pill">{{ task.status }}</span></td>
                <td>{{ task.result.tracks?.length ?? 0 }}</td>
                <td>{{ formatDate(task.updated_at) }}</td>
                <td>
                  <button
                    class="danger-action"
                    type="button"
                    :disabled="loading || task.status === 'pending'"
                    @click.stop="deleteHistoryTask(task)"
                  >
                    删除
                  </button>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <div v-if="!tasks.length" class="empty-state">暂无历史任务</div>
        <div v-if="historyDetailTask" class="modal-backdrop" @click.self="closeHistoryDetail">
          <section class="history-detail-modal" aria-label="历史任务详情">
            <div class="section-heading">
              <div>
                <h3>{{ historyDetailTask.filename }}</h3>
                <p class="live-meta">{{ formatDate(historyDetailTask.updated_at) }}</p>
              </div>
              <button class="icon-button" type="button" aria-label="关闭" @click="closeHistoryDetail">
                <X :size="18" />
              </button>
            </div>
            <div
              v-if="historyDetailTask.source_media_url || historyDetailTask.result.annotated_image_url || historyDetailTask.result.annotated_video_url"
              class="history-media-grid"
            >
              <div v-if="historyDetailTask.source_media_url" class="history-media-item">
                <div class="panel-title">
                  <component :is="historyDetailTask.kind === 'image' ? ImageUp : FileVideo" :size="18" />
                  <h3>原始{{ historyDetailTask.kind === 'image' ? '图片' : '视频' }}</h3>
                </div>
                <img
                  v-if="historyDetailTask.kind === 'image'"
                  :src="mediaUrl(historyDetailTask.source_media_url)"
                  alt="历史图片"
                />
                <video v-else :src="mediaUrl(historyDetailTask.source_media_url)" controls />
              </div>
              <div v-if="historyDetailTask.kind === 'image' && historyDetailTask.result.annotated_image_url" class="history-media-item">
                <div class="panel-title">
                  <ScanSearch :size="18" />
                  <h3>含框识别图</h3>
                </div>
                <img :src="mediaUrl(historyDetailTask.result.annotated_image_url)" alt="历史图片含框识别" />
              </div>
              <div v-if="historyDetailTask.result.annotated_video_url" class="history-media-item">
                <div class="panel-title">
                  <FileVideo :size="18" />
                  <h3>含框识别视频</h3>
                </div>
                <video :src="mediaUrl(historyDetailTask.result.annotated_video_url)" controls />
              </div>
            </div>
            <ResultTable :tracks="historyDetailTask.result.tracks ?? []" title="过车记录" />
          </section>
        </div>
      </section>

      <section v-if="view === 'search'" class="content-band">
        <form class="search-row" @submit.prevent="runSearch">
          <Search :size="18" />
          <input v-model="plateQuery" placeholder="输入车牌片段，例如 鲁A 或 12345" />
          <button class="primary-action" :disabled="loading">检索</button>
        </form>
        <ResultTable :tracks="searchResults" title="检索结果" />
      </section>

      <section v-if="view === 'stats'" class="content-band">
        <div class="stats-grid">
          <div v-for="(value, key) in stats" :key="key" class="stat-tile">
            <span>{{ statLabel(key) }}</span>
            <strong>{{ value }}</strong>
          </div>
        </div>
        <p class="note">系统优先使用 CBLPRD 训练得到的 CRNN 识别权重；历史任务、检索和统计使用同一套数据结构。</p>
      </section>

      <p v-if="error" class="error-line">{{ error }}</p>
    </section>
  </main>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { FileVideo, History, ImageUp, LayoutDashboard, RefreshCw, Route, ScanSearch, Search, X } from '@lucide/vue'
import {
  createVideoJob,
  deleteTask,
  getStats,
  listTasks,
  mediaUrl,
  searchTracks,
  TrackResult,
  TaskResult,
  uploadImage,
  VideoJobEvent,
  videoJobEventsUrl
} from './api/client'
import ResultTable from './components/ResultTable.vue'

const views = [
  { id: 'recognize', label: '识别', icon: LayoutDashboard },
  { id: 'history', label: '历史', icon: History },
  { id: 'search', label: '检索', icon: Search },
  { id: 'stats', label: '统计', icon: ScanSearch }
] as const

const view = ref<(typeof views)[number]['id']>('recognize')
const loading = ref(false)
const error = ref('')
const imageFile = ref<File | null>(null)
const videoFile = ref<File | null>(null)
const sampleFps = ref(2)
const maxFrames = ref(240)
const imageSourceMediaPath = ref('')
const imageAnnotatedMediaPath = ref('')
const activeVideoTaskId = ref('')
const liveSourceMediaPath = ref('')
const rawPreviewPath = ref('')
const annotatedPreviewPath = ref('')
const annotatedVideoPath = ref('')
const jobProgress = ref(0)
const liveStatus = ref('等待视频任务')
const tasks = ref<TaskResult[]>([])
const selectedTask = ref<TaskResult | null>(null)
const historyDetailTask = ref<TaskResult | null>(null)
const latestTracks = ref<TrackResult[]>([])
const plateQuery = ref('')
const searchResults = ref<TrackResult[]>([])
const stats = ref<Record<string, number>>({})
let videoEvents: EventSource | null = null

const activeTitle = computed(() => views.find((item) => item.id === view.value)?.label ?? '')
const activeSubtitle = computed(() => {
  if (view.value === 'recognize') return '图片识别、视频动态分析与轨迹聚合'
  if (view.value === 'history') return '历史任务与落库结果'
  if (view.value === 'search') return '按车牌片段定位视频、轨迹和时间段'
  return '任务、轨迹与识别结果统计'
})

function fileFromEvent(event: Event): File | null {
  const input = event.target as HTMLInputElement
  return input.files?.[0] ?? null
}

async function runWithState(action: () => Promise<void>) {
  loading.value = true
  error.value = ''
  try {
    await action()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
}

async function submitImage() {
  if (!imageFile.value) return
  closeVideoEvents()
  activeVideoTaskId.value = ''
  liveSourceMediaPath.value = ''
  rawPreviewPath.value = ''
  annotatedPreviewPath.value = ''
  annotatedVideoPath.value = ''
  jobProgress.value = 0
  liveStatus.value = '等待视频任务'
  await runWithState(async () => {
    const task = await uploadImage(imageFile.value as File)
    imageSourceMediaPath.value = task.source_media_url ?? ''
    imageAnnotatedMediaPath.value = task.result.annotated_image_url ?? ''
    latestTracks.value = task.result.tracks ?? []
    selectedTask.value = task
    await refreshAll()
  })
}

async function submitVideo() {
  if (!videoFile.value) return
  closeVideoEvents()
  loading.value = true
  error.value = ''
  latestTracks.value = []
  imageSourceMediaPath.value = ''
  imageAnnotatedMediaPath.value = ''
  liveSourceMediaPath.value = ''
  rawPreviewPath.value = ''
  annotatedPreviewPath.value = ''
  annotatedVideoPath.value = ''
  jobProgress.value = 0
  liveStatus.value = '正在创建视频分析任务'
  try {
    const task = await createVideoJob(videoFile.value as File, sampleFps.value, maxFrames.value)
    activeVideoTaskId.value = task.id
    liveSourceMediaPath.value = task.source_media_url ?? ''
    selectedTask.value = task
    liveStatus.value = '正在分析视频并生成标框预览'
    openVideoEvents(task.id)
  } catch (err) {
    loading.value = false
    error.value = err instanceof Error ? err.message : String(err)
  }
}

async function runSearch() {
  await runWithState(async () => {
    searchResults.value = await searchTracks(plateQuery.value)
  })
}

async function refreshAll() {
  const [taskRows, statRows] = await Promise.all([listTasks(), getStats()])
  const selectedTaskId = selectedTask.value?.id
  tasks.value = taskRows
  stats.value = statRows
  selectedTask.value = taskRows.find((task) => task.id === selectedTaskId) ?? taskRows[0] ?? null
  if (historyDetailTask.value) {
    historyDetailTask.value = taskRows.find((task) => task.id === historyDetailTask.value?.id) ?? historyDetailTask.value
  }
}

function selectTask(task: TaskResult) {
  selectedTask.value = task
  historyDetailTask.value = task
}

function closeHistoryDetail() {
  historyDetailTask.value = null
}

async function deleteHistoryTask(task: TaskResult) {
  if (task.status === 'pending') return
  const ok = window.confirm(`删除历史记录「${task.filename}」？相关原始文件、截图、预览帧和含框视频也会删除。`)
  if (!ok) return
  await runWithState(async () => {
    await deleteTask(task.id)
    if (selectedTask.value?.id === task.id) selectedTask.value = null
    if (historyDetailTask.value?.id === task.id) historyDetailTask.value = null
    await refreshAll()
  })
}

function formatDate(value: string) {
  return new Date(value).toLocaleString()
}

function statLabel(key: string) {
  const labels: Record<string, string> = {
    task_count: '任务总数',
    completed_count: '完成任务',
    image_task_count: '图片任务',
    video_task_count: '视频任务',
    track_count: '轨迹总数'
  }
  return labels[key] ?? key
}

function openVideoEvents(taskId: string) {
  const source = new EventSource(videoJobEventsUrl(taskId))
  videoEvents = source
  source.addEventListener('progress', (event) => {
    const data = parseVideoEvent(event)
    if (data.raw_preview_url) rawPreviewPath.value = data.raw_preview_url
    if (data.annotated_preview_url || data.preview_url) annotatedPreviewPath.value = data.annotated_preview_url ?? data.preview_url ?? ''
    latestTracks.value = data.tracks ?? latestTracks.value
    jobProgress.value = Math.max(jobProgress.value, Number(data.progress ?? 0))
    liveStatus.value = `已处理 ${data.sampled_frames ?? 0}/${data.max_frames ?? maxFrames.value} 个采样帧`
  })
  source.addEventListener('completed', (event) => {
    const data = parseVideoEvent(event)
    const task = data.task
    if (task) {
      latestTracks.value = task.result.tracks ?? []
      liveSourceMediaPath.value = task.source_media_url ?? liveSourceMediaPath.value
      annotatedVideoPath.value = task.result.annotated_video_url ?? ''
      selectedTask.value = task
    }
    jobProgress.value = 1
    liveStatus.value = '视频分析完成'
    loading.value = false
    closeVideoEvents()
    refreshAll().catch((err) => {
      error.value = err instanceof Error ? err.message : String(err)
    })
  })
  source.addEventListener('failed', (event) => {
    const data = parseVideoEvent(event)
    error.value = data.error || data.task?.error || '视频分析失败'
    liveStatus.value = '视频分析失败'
    loading.value = false
    closeVideoEvents()
  })
  source.onerror = () => {
    if (!loading.value) return
    error.value = '视频事件流连接中断，请在历史任务中刷新查看结果。'
    loading.value = false
    closeVideoEvents()
  }
}

function closeVideoEvents() {
  if (!videoEvents) return
  videoEvents.close()
  videoEvents = null
}

function parseVideoEvent(event: Event): VideoJobEvent {
  return JSON.parse((event as MessageEvent).data) as VideoJobEvent
}

function percent(value: number) {
  return `${Math.round(Number(value ?? 0) * 100)}%`
}

onMounted(() => {
  refreshAll().catch((err) => {
    error.value = err instanceof Error ? err.message : String(err)
  })
})

onBeforeUnmount(() => {
  closeVideoEvents()
})
</script>
