<script setup lang="ts">
import { computed, onUnmounted, ref } from 'vue'
import ImageViewer from './ImageViewer.vue'
import EvaluationPage from './EvaluationPage.vue'
import { ApiError, createTask, getTask, getTasks } from './api'
import type { Mode, Task, TaskDetail, TaskPage, Tokens, Verdict } from './api'

const modes: { value: Mode; label: string; detail: string }[] = [
  { value: 'cv-only', label: 'CV-only', detail: '本地目标检测' },
  { value: 'vlm-only', label: 'VLM-only', detail: '图像语义分析' },
  { value: 'hybrid', label: 'Hybrid', detail: '检测与分析协同' },
  { value: 'auto', label: 'Auto', detail: '按指令选择工具' },
]
const options = ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck', 'traffic light', 'stop sign']
const statuses = { running: '执行中', success: '已完成', failed: '失败' }
const verdicts: Record<Verdict, string> = { consistent: '一致', conflict: '冲突', not_comparable: '不可比较' }
const mode = ref<Mode>('cv-only')
const classes = ref(['person', 'bus'])
const instruction = ref('')
const confidence = ref(0.25)
const file = ref<File>()
const preview = ref('')
const tab = ref<'workbench' | 'history' | 'evaluation'>('workbench')
const busy = ref(false)
const formError = ref('')
const listError = ref('')
const detailError = ref('')
const history = ref<TaskPage>()
const historyLoading = ref(false)
const detailLoading = ref(false)
const latest = ref<TaskDetail>()
const detail = ref<TaskDetail>()
const selected = ref<number[]>([])
const visual = ref<HTMLElement>()
const pageSize = 10
let historyRequest = 0
let detailRequest = 0

const active = computed(() => tab.value === 'history' ? detail.value : latest.value)
const result = computed(() => active.value?.result)
const report = computed(() => result.value?.analysis?.report)
const image = computed(() => active.value?.image_url || (tab.value === 'workbench' ? preview.value : ''))
const usesConfidence = computed(() => mode.value === 'cv-only' || mode.value === 'hybrid')
const activeTokens = computed(() => ({
  routing: active.value?.token_usage?.routing ?? result.value?.route.token_usage,
  vlm: active.value?.token_usage?.vlm ?? result.value?.analysis?.token_usage,
}))

function selectFile(candidate?: File) {
  if (!candidate || busy.value) return
  formError.value = ''
  if (candidate.size > 10 * 1024 * 1024) {
    formError.value = '图片大小不得超过 10 MiB。'
    return
  }
  if (candidate.type && !['image/jpeg', 'image/png'].includes(candidate.type)) {
    formError.value = '请选择 JPEG 或 PNG 图片。'
    return
  }
  if (preview.value) URL.revokeObjectURL(preview.value)
  file.value = candidate
  preview.value = URL.createObjectURL(candidate)
  latest.value = undefined
  selected.value = []
}
onUnmounted(() => { if (preview.value) URL.revokeObjectURL(preview.value) })

function onFile(event: Event) {
  const input = event.target as HTMLInputElement
  selectFile(input.files?.[0])
  input.value = ''
}

async function submit() {
  if (busy.value) return
  formError.value = ''
  if (!file.value || !instruction.value.trim()) {
    formError.value = '请选择图片并填写分析指令。'
    return
  }
  if (usesConfidence.value && (!Number.isFinite(confidence.value) || confidence.value < 0 || confidence.value > 1)) {
    formError.value = '置信度阈值应在 0 到 1 之间。'
    return
  }
  busy.value = true
  selected.value = []
  latest.value = undefined
  try {
    latest.value = await createTask({
      image: file.value, instruction: instruction.value.trim(), mode: mode.value,
      classes: classes.value, confidence: usesConfidence.value ? confidence.value : undefined,
    })
  } catch (error) {
    formError.value = message(error)
    if (error instanceof ApiError && error.taskId) {
      try {
        latest.value = await getTask(error.taskId)
        formError.value = ''
      } catch {
        formError.value += ` 任务 ID：${error.taskId}`
      }
    }
  } finally {
    busy.value = false
    if (tab.value === 'history') void loadHistory(0)
  }
}

function message(error: unknown) {
  return error instanceof Error ? error.message : '请求失败，请稍后重试。'
}

async function loadHistory(offset = history.value?.offset ?? 0) {
  const requestId = ++historyRequest
  historyLoading.value = true
  listError.value = ''
  try {
    const page = await getTasks(offset, pageSize)
    if (requestId === historyRequest) history.value = page
  } catch (error) {
    if (requestId === historyRequest) listError.value = message(error)
  } finally {
    if (requestId === historyRequest) historyLoading.value = false
  }
}

async function openTask(task: Task) {
  const requestId = ++detailRequest
  detailLoading.value = true
  detailError.value = ''
  detail.value = undefined
  selected.value = []
  try {
    const taskDetail = await getTask(task.id)
    if (requestId === detailRequest) detail.value = taskDetail
  } catch (error) {
    if (requestId === detailRequest) detailError.value = message(error)
  } finally {
    if (requestId === detailRequest) detailLoading.value = false
  }
}

function changeTab(next: typeof tab.value) {
  tab.value = next
  selected.value = []
  if (next === 'history') void loadHistory()
}

function toggleEvidence(id: number) {
  selected.value = selected.value.includes(id)
    ? selected.value.filter(value => value !== id)
    : [...selected.value, id]
}

function hasBox(id: number) {
  return result.value?.detection?.objects.some(object => object.id === id) ?? false
}

function selectReference(id: number) {
  toggleEvidence(id)
  if (selected.value.includes(id)) visual.value?.scrollIntoView({ block: 'nearest' })
}

function ms(time: number | null | undefined) {
  return time == null ? '—' : `${time.toFixed(1)} ms`
}

function tokens(value: Tokens | null | undefined) {
  return value ? `${value.total_tokens}（输入 ${value.prompt_tokens} / 输出 ${value.completion_tokens}）` : '—'
}
</script>

<template>
  <header class="topbar">
    <div class="top-inner">
      <div class="brand"><span class="brand-mark" aria-hidden="true"><i></i></span>VisionFlow</div>
      <nav aria-label="主导航">
        <button type="button" :aria-current="tab === 'workbench' ? 'page' : undefined" @click="changeTab('workbench')">分析工作台</button>
        <button type="button" :aria-current="tab === 'history' ? 'page' : undefined" @click="changeTab('history')">历史任务</button>
        <button type="button" :aria-current="tab === 'evaluation' ? 'page' : undefined" @click="changeTab('evaluation')">模型评测</button>
      </nav>
    </div>
  </header>

  <main>
    <template v-if="tab === 'workbench'">
      <div class="page-heading">
        <h1>视觉分析工作台</h1>
        <p>上传道路场景图片，配置推理模式并查看分析结果。</p>
      </div>
    </template>

    <template v-if="tab === 'history'">
      <div class="page-heading">
        <h1>历史任务</h1>
        <p>查询已提交的分析任务与原图。</p>
      </div>
      <section class="card history" aria-label="任务历史">
        <div class="card-title">
          <h2>任务记录 <small v-if="history">· {{ history.total }} 条</small></h2>
          <button type="button" class="secondary" :disabled="historyLoading" @click="loadHistory()">刷新</button>
        </div>
        <p v-if="historyLoading" class="notice" role="status">正在读取任务列表…</p>
        <p v-if="listError" class="notice error" role="alert">{{ listError }}</p>
        <p v-if="history && !history.items.length && !historyLoading" class="notice">这一页暂无任务。</p>
        <div v-if="history?.items.length" class="table-scroll">
          <table>
            <thead><tr><th>分析指令</th><th>推理模式</th><th>状态</th><th>创建时间</th><th>操作</th></tr></thead>
            <tbody>
              <tr v-for="task in history.items" :key="task.id" :class="{ current: detail?.id === task.id }">
                <td class="task-instruction">{{ task.instruction }}<small v-if="task.error">{{ task.error }}</small></td>
                <td>{{ task.mode }}</td>
                <td><span :class="['status', task.status]">{{ statuses[task.status] }}</span></td>
                <td>{{ new Date(task.created_at).toLocaleString('zh-CN') }}</td>
                <td><button type="button" class="text-button" @click="openTask(task)">查看详情</button></td>
              </tr>
            </tbody>
          </table>
        </div>
        <div v-if="history?.total" class="pagination">
          <button type="button" class="secondary" :disabled="historyLoading || history.offset === 0" @click="loadHistory(Math.max(0, history.offset - pageSize))">上一页</button>
          <span>{{ Math.floor(history.offset / pageSize) + 1 }} / {{ Math.ceil(history.total / pageSize) }}</span>
          <button type="button" class="secondary" :disabled="historyLoading || history.offset + pageSize >= history.total" @click="loadHistory(history.offset + pageSize)">下一页</button>
        </div>
      </section>
      <p v-if="detailLoading" class="notice" role="status">正在读取任务详情…</p>
      <p v-if="detailError" class="notice error" role="alert">{{ detailError }}</p>
    </template>

    <EvaluationPage v-if="tab === 'evaluation'" />

    <div v-if="tab === 'workbench' || (tab === 'history' && detail)" class="workspace">
      <section ref="visual" class="card visual" aria-label="原图与检测结果">
        <div class="card-title">
          <h2>{{ tab === 'history' ? '任务原图' : '图像预览' }}</h2>
          <small v-if="result?.detection">{{ result.detection.image_width }} × {{ result.detection.image_height }} px</small>
          <label v-if="tab === 'workbench' && preview" class="secondary file-control">
            更换图片<input type="file" accept="image/png,image/jpeg" :disabled="busy" @change="onFile">
          </label>
        </div>
        <ImageViewer v-if="image" :source="image" :detection="result?.detection" :selected="selected" @select="toggleEvidence" />
        <label v-else class="dropzone" @dragover.prevent @drop.prevent="selectFile($event.dataTransfer?.files[0])">
          <input type="file" accept="image/png,image/jpeg" :disabled="busy" @change="onFile">
          <span class="upload-symbol" aria-hidden="true">↑</span>
          <strong>选择或拖入图片</strong>
          <span>JPEG 或 PNG · 最大 10 MiB</span>
        </label>
        <div v-if="result?.detection" class="detection">
          <div class="card-title inner">
            <h3>检测目标</h3>
            <button v-if="selected.length" type="button" class="text-button" @click="selected = []">清除高亮</button>
          </div>
          <div v-if="result.detection.objects.length" class="chips">
            <span v-for="(count, name) in result.detection.counts" :key="name" class="count">{{ name }} <strong>{{ count }}</strong></span>
          </div>
          <p v-else class="muted-copy">未检测到符合条件的目标。</p>
          <div v-if="result.detection.objects.length" class="object-list">
            <button v-for="object in result.detection.objects" :key="object.id" type="button"
              :class="['object-row', { current: selected.includes(object.id) }]"
              :aria-pressed="selected.includes(object.id)" @click="toggleEvidence(object.id)">
              <span><small>#{{ object.id }}</small> {{ object.class_name }}</span><strong>{{ (object.confidence * 100).toFixed(1) }}%</strong>
            </button>
          </div>
        </div>
      </section>

      <form v-if="tab === 'workbench'" class="card settings" @submit.prevent="submit">
        <div class="card-title"><h2>推理配置</h2></div>
        <fieldset :disabled="busy">
          <legend class="sr-only">分析参数</legend>
          <label class="field-label" for="instruction">分析指令</label>
          <textarea id="instruction" v-model="instruction" maxlength="4000" rows="3" placeholder="例如：统计公交车和行人"></textarea>
          <div class="field-label" id="mode-label">推理模式</div>
          <div class="modes" role="radiogroup" aria-labelledby="mode-label">
            <label v-for="item in modes" :key="item.value" :class="{ chosen: mode === item.value }">
              <input v-model="mode" type="radio" name="mode" :value="item.value">
              <strong>{{ item.label }}</strong><small>{{ item.detail }}</small>
            </label>
          </div>
          <p v-if="mode !== 'cv-only'" class="mode-note">提交时可能调用 DeepSeek 并产生费用。</p>
          <template v-if="mode !== 'auto'">
            <div class="field-label" id="classes-label">目标类别</div>
            <div class="chips" role="group" aria-labelledby="classes-label">
              <label v-for="name in options" :key="name" :class="['class-choice', { chosen: classes.includes(name) }]">
                <input v-model="classes" :value="name" type="checkbox">{{ name }}
              </label>
            </div>
            <p v-if="!classes.length" class="mode-note">未选择类别时使用后端默认的八类。</p>
          </template>
          <template v-if="usesConfidence">
            <label class="field-label threshold-label" for="confidence">置信度阈值 <output>{{ Number(confidence).toFixed(2) }}</output></label>
            <input id="confidence" v-model.number="confidence" class="slider" type="range" min="0" max="1" step="0.01">
          </template>
          <button class="primary" type="submit">{{ busy ? '分析执行中…' : '开始分析' }} <span aria-hidden="true">→</span></button>
        </fieldset>
        <p v-if="busy" class="notice" role="status">任务执行中，请等待结果。</p>
        <p v-if="formError" class="notice error" role="alert">{{ formError }}</p>
      </form>

      <section v-if="active" class="card summary" aria-label="执行结果">
        <div class="card-title">
          <h2>执行结果</h2>
          <span :class="['status', active.status]">{{ statuses[active.status] }}</span>
        </div>
        <div class="summary-body">
          <p class="original-instruction">{{ active.instruction }}</p>
          <p v-if="active.error" class="notice error" role="alert">{{ active.error }}</p>
          <button v-if="tab === 'history' && active.status === 'running'" class="secondary" type="button" @click="openTask(active)">刷新详情</button>
          <dl>
            <dt>任务 ID</dt><dd><code>{{ active.id }}</code></dd>
            <dt>推理模式</dt><dd>{{ active.mode }}</dd>
            <dt>任务执行耗时</dt><dd>{{ ms(active.elapsed_ms) }}</dd>
            <template v-if="result">
              <dt>路由工具</dt><dd><code>{{ result.route.tool_name }}</code></dd>
              <dt>路由来源</dt><dd>{{ result.route.source === 'explicit' ? '显式指定' : 'Function Calling' }}</dd>
              <dt>路由耗时</dt><dd>{{ ms(result.route.elapsed_ms) }}</dd>
              <dt>工作流执行 / 端到端</dt><dd>{{ ms(result.execution_ms) }} / {{ ms(result.end_to_end_ms) }}</dd>
              <dt v-if="result.detection">YOLO 模型推理</dt><dd v-if="result.detection">{{ ms(result.detection.inference_ms) }}</dd>
              <dt v-if="result.analysis">VLM 请求往返</dt><dd v-if="result.analysis">{{ ms(result.analysis.request_ms) }}</dd>
            </template>
            <dt>路由 Token</dt><dd>{{ tokens(activeTokens.routing) }}</dd>
            <dt>VLM Token</dt><dd>{{ tokens(activeTokens.vlm) }}</dd>
          </dl>
          <details v-if="result"><summary>路由参数</summary><pre>{{ JSON.stringify(result.route.arguments, null, 2) }}</pre></details>
        </div>
      </section>

      <section v-if="report" class="card report" aria-label="VLM 结构化报告">
        <div class="card-title"><h2>VLM 结构化报告</h2></div>
        <div class="report-body">
          <h3>场景描述</h3><p>{{ report.scene_description }}</p>
          <h3>目标计数</h3>
          <div v-if="Object.keys(report.object_counts).length" class="chips">
            <span v-for="(count, name) in report.object_counts" :key="name" class="count">{{ name }} <strong>{{ count }}</strong></span>
          </div>
          <p v-else class="muted-copy">模型未报告目标计数。</p>
          <div v-for="group in [{ label: '场景发现', items: report.findings }, { label: '潜在风险', items: report.potential_risks }]" :key="group.label">
            <h3>{{ group.label }}</h3>
            <p v-if="!group.items.length" class="muted-copy">无报告条目。</p>
            <ul v-else class="observations">
              <li v-for="(item, index) in group.items" :key="index">
                {{ item.description }}
                <div v-if="item.evidence_ids.length" class="chips">
                  <button v-for="id in [...new Set(item.evidence_ids)]" :key="id" type="button"
                    class="evidence" :disabled="!hasBox(id)" :aria-pressed="selected.includes(id)" @click="selectReference(id)">
                    #{{ id }}<template v-if="!hasBox(id)"> 未匹配</template>
                  </button>
                </div>
              </li>
            </ul>
          </div>
          <h3>局限性</h3>
          <ul v-if="report.limitations.length"><li v-for="(note, index) in report.limitations" :key="index">{{ note }}</li></ul>
          <p v-else class="muted-copy">无报告条目。</p>
          <h3>总结</h3><p>{{ report.summary }}</p>
        </div>
      </section>

      <section v-if="result?.consistency" class="card consistency" aria-label="一致性校验">
        <div class="card-title">
          <h2>一致性校验</h2><span :class="['status', result.consistency.status]">{{ verdicts[result.consistency.status] }}</span>
        </div>
        <div class="report-body">
          <p v-if="!result.consistency.checks.length" class="muted-copy">没有可比较的检查项。</p>
          <ul v-else class="checks">
            <li v-for="(check, index) in result.consistency.checks" :key="index">
              <span :class="['status', check.status]">{{ verdicts[check.status] }}</span>
              <div><strong>{{ check.subject }}</strong><p>{{ check.detail }}</p></div>
            </li>
          </ul>
        </div>
      </section>
    </div>
  </main>
</template>
