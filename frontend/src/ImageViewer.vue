<script setup lang="ts">
import { ref, watch } from 'vue'
import type { DetectionObject, WorkflowResult } from './api'

const props = defineProps<{
  source: string
  detection?: WorkflowResult['detection']
  selected: number[]
}>()
const emit = defineEmits<{ select: [id: number] }>()
const loaded = ref(false)
const failed = ref(false)
watch(() => props.source, () => { loaded.value = false; failed.value = false })

function position(object: DetectionObject) {
  const [left, top, right, bottom] = object.bbox
  const width = props.detection!.image_width
  const height = props.detection!.image_height
  // 容器紧贴图像本身，百分比相对于图像内容而非外部留白。
  return {
    left: `${left / width * 100}%`, top: `${top / height * 100}%`,
    width: `${(right - left) / width * 100}%`, height: `${(bottom - top) / height * 100}%`,
  }
}
</script>

<template>
  <p v-if="failed" class="notice error" role="alert">无法加载原图。</p>
  <div v-else class="image-stage">
    <div class="image-frame">
      <img :key="source" :src="source" alt="待分析原图" @load="loaded = true" @error="failed = true">
      <div v-if="loaded && detection" class="overlay">
        <button v-for="object in detection.objects" :key="object.id" type="button"
          class="box" :class="{ highlighted: selected.includes(object.id), muted: selected.length && !selected.includes(object.id), person: object.class_name === 'person' }"
          :style="position(object)" :aria-pressed="selected.includes(object.id)"
          :aria-label="`目标 ${object.id}，${object.class_name}，置信度 ${Math.round(object.confidence * 100)}%`"
          @click="emit('select', object.id)">
          <span>#{{ object.id }} {{ object.class_name }} {{ Math.round(object.confidence * 100) }}%</span>
        </button>
      </div>
    </div>
  </div>
</template>
