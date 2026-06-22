<template>
  <section class="result-section">
    <div class="section-heading">
      <h3>{{ title }}</h3>
      <span>{{ tracks.length }} 条</span>
    </div>
    <div v-if="!tracks.length" class="empty-state">暂无结果</div>
    <div v-else class="result-grid">
      <article v-for="track in tracks" :key="`${track.task_id ?? 'latest'}-${track.track_id}`" class="result-item">
        <img v-if="track.snapshot_url" :src="mediaUrl(track.snapshot_url)" alt="车牌截图" />
        <div v-else class="snapshot-placeholder">无截图</div>
        <dl>
          <div><dt>车牌</dt><dd>{{ track.plate_text || '未识别' }}</dd></div>
          <div><dt>轨迹</dt><dd>#{{ track.track_id }}</dd></div>
          <div><dt>时间</dt><dd>{{ formatSeconds(track.start_time) }} - {{ formatSeconds(track.end_time) }}</dd></div>
          <div><dt>置信度</dt><dd>{{ percent(track.confidence) }}</dd></div>
          <div><dt>方向</dt><dd>{{ track.direction || '未知' }}</dd></div>
          <div><dt>路线点</dt><dd>{{ track.route?.length ?? 0 }}</dd></div>
          <div v-if="track.start_frame !== undefined"><dt>帧范围</dt><dd>{{ track.start_frame }} - {{ track.end_frame }}</dd></div>
          <div v-if="track.source_track_ids?.length"><dt>来源轨迹</dt><dd>{{ track.source_track_ids.join(', ') }}</dd></div>
          <div v-if="track.task_filename"><dt>视频</dt><dd>{{ track.task_filename }}</dd></div>
          <div><dt>观测</dt><dd>{{ track.observation_count }}</dd></div>
        </dl>
        <button v-if="track.annotated_video_url" class="result-button" type="button" @click="openPlayback(track)">
          <Play :size="16" />
          <span>查看回放</span>
        </button>
      </article>
    </div>
    <div v-if="playbackTrack" class="modal-backdrop" @click.self="closePlayback">
      <section class="playback-modal" aria-label="标注回放">
        <div class="section-heading">
          <h3>{{ playbackTrack.plate_text || '未识别' }}</h3>
          <button class="icon-button" type="button" aria-label="关闭" @click="closePlayback">
            <X :size="18" />
          </button>
        </div>
        <video
          ref="playbackVideo"
          :src="mediaUrl(playbackTrack.annotated_video_url)"
          controls
          autoplay
          @loadedmetadata="seekPlayback"
        />
      </section>
    </div>
  </section>
</template>

<script setup lang="ts">
import { nextTick, ref } from 'vue'
import { Play, X } from '@lucide/vue'
import { TrackResult, mediaUrl } from '../api/client'

defineProps<{
  title: string
  tracks: TrackResult[]
}>()

const playbackTrack = ref<TrackResult | null>(null)
const playbackVideo = ref<HTMLVideoElement | null>(null)

async function openPlayback(track: TrackResult) {
  playbackTrack.value = track
  await nextTick()
  seekPlayback()
}

function closePlayback() {
  playbackTrack.value = null
}

function seekPlayback() {
  if (!playbackVideo.value || !playbackTrack.value) return
  const startTime = Number(playbackTrack.value.start_time ?? 0)
  if (Number.isFinite(startTime) && startTime > 0) {
    playbackVideo.value.currentTime = startTime
  }
}

function formatSeconds(value: number) {
  return `${Number(value ?? 0).toFixed(2)}s`
}

function percent(value: number) {
  return `${Math.round(Number(value ?? 0) * 100)}%`
}
</script>
