<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { getEvaluation, getEvaluations } from './api'
import type { EvaluationRun } from './api'

const page = ref<Awaited<ReturnType<typeof getEvaluations>>>()
const run = ref<EvaluationRun>()
const loading = ref(false)
const detailLoading = ref(false)
const listError = ref('')
const detailError = ref('')
const limit = 8
let detailRequest = 0
const sourceLabels = {
  local: '本地 CV', mock: 'Mock', 'local+mock': '本地 CV + Mock',
  live: '真实 VLM', 'local+live': '本地 CV + 真实 VLM',
}
const modes: Record<string, string> = {
  'cv-only': 'CV-only', 'vlm-only': 'VLM-only', hybrid: 'Hybrid', routing: 'Function Calling',
}
const matchLabels: Record<string, string> = { tool: '工具', classes: '类别', confidence: '阈值', all: '全部匹配' }
const countStates = { valid: '有效', missing: '缺失预测', failed: '执行失败' }
const metrics = computed(() => Object.entries(run.value?.metrics ?? {}))
const maxLatency = computed(() => Math.max(1, ...metrics.value.map(([, metric]) => metric.latency_ms.p95 ?? 0)))
const mockRecord = computed(() => Object.values(run.value?.config.sources ?? {}).some(source => source.includes('mock')))

function number(value?: number | null, digits = 1) {
  return value == null ? '—' : value.toFixed(digits)
}
function percent(value?: number | null) {
  return value == null ? '—' : `${(value * 100).toFixed(1)}%`
}
async function load(offset = page.value?.offset ?? 0) {
  if (loading.value) return
  loading.value = true
  listError.value = ''
  try {
    page.value = await getEvaluations(offset, limit)
  } catch (error) {
    listError.value = error instanceof Error ? error.message : '无法读取评测记录。'
  } finally {
    loading.value = false
  }
}
async function select(id: string) {
  const request = ++detailRequest
  run.value = undefined
  detailError.value = ''
  detailLoading.value = true
  try {
    const record = await getEvaluation(id)
    if (request === detailRequest) run.value = record
  } catch (error) {
    if (request === detailRequest) detailError.value = error instanceof Error ? error.message : '无法读取评测详情。'
  } finally {
    if (request === detailRequest) detailLoading.value = false
  }
}
onMounted(() => load())
</script>

<template>
  <div class="page-heading">
    <h1>模型评测</h1>
    <p>查看离线评测的模式对比、路由匹配和逐样本结果。</p>
  </div>
  <section class="card history" aria-label="评测历史">
    <div class="card-title">
      <h2>评测记录 <small v-if="page">· {{ page.total }} 条</small></h2>
      <button type="button" class="secondary" :disabled="loading" @click="load()">刷新</button>
    </div>
    <p v-if="loading" class="notice" role="status">正在读取评测记录…</p>
    <p v-if="listError" class="notice error" role="alert">{{ listError }}</p>
    <div v-if="page && !page.total" class="report-body">
      <p>暂无评测记录。在项目根目录运行离线评测后刷新。</p>
      <pre>python -m app.evaluation.cli evaluation_examples/bus.json</pre>
    </div>
    <div v-if="page?.items.length" class="table-scroll">
      <table>
        <thead><tr><th>类型</th><th>结果来源</th><th>创建时间</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="item in page.items" :key="item.id" :class="{ current: run?.id === item.id }">
            <td>{{ item.kind === 'vision' ? '视觉对照' : 'Function Calling 路由' }}</td>
            <td>{{ Object.entries(item.sources).map(([key, source]) => modes[key] + ' · ' + sourceLabels[source]).join(' / ') }}</td>
            <td>{{ new Date(item.created_at).toLocaleString('zh-CN') }}</td>
            <td><button class="text-button" type="button" @click="select(item.id)">查看评测</button></td>
          </tr>
        </tbody>
      </table>
    </div>
    <div v-if="page?.total" class="pagination">
      <button class="secondary" type="button" :disabled="loading || !page.offset" @click="load(page.offset - limit)">上一页</button>
      <span>{{ Math.floor(page.offset / limit) + 1 }} / {{ Math.ceil(page.total / limit) }}</span>
      <button class="secondary" type="button" :disabled="loading || page.offset + limit >= page.total" @click="load(page.offset + limit)">下一页</button>
    </div>
  </section>

  <p v-if="detailLoading" class="notice" role="status">正在读取评测详情…</p>
  <p v-if="detailError" class="notice error" role="alert">{{ detailError }}</p>
  <section v-if="run" class="card history" aria-label="评测结果">
    <div class="card-title">
      <h2>{{ run.kind === 'vision' ? '推理模式对比' : '路由匹配结果' }}</h2>
      <a class="secondary" :href="`/api/evaluations/${encodeURIComponent(run.id)}/export`">导出 JSON</a>
    </div>
    <p v-if="mockRecord" class="notice eval-notice">标记为 Mock 的结果用于验证评测程序，延迟和 Token 不代表真实云端性能。</p>
    <div v-if="run.kind === 'vision'" class="eval-charts report-body">
      <div>
        <h3>计数准确率</h3>
        <div v-for="[key, metric] in metrics" :key="key" class="eval-bar">
          <span>{{ modes[key] }}</span><progress :value="metric.counts?.exact_accuracy ?? 0" max="1" :aria-label="`${modes[key]} 计数准确率`"></progress>
          <strong>{{ percent(metric.counts?.exact_accuracy) }}</strong>
        </div>
      </div>
      <div>
        <h3>P95 延迟（ms）</h3>
        <div v-for="[key, metric] in metrics" :key="key" class="eval-bar">
          <span>{{ modes[key] }}</span><progress :value="metric.latency_ms.p95 ?? 0" :max="maxLatency" :aria-label="`${modes[key]} P95 延迟`"></progress>
          <strong>{{ number(metric.latency_ms.p95) }}</strong>
        </div>
      </div>
    </div>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>模式</th><th>来源</th><th>成功 / 失败</th><th>成功率</th><th>P50 / P95 (ms)</th><th>Token（有数据样本）</th>
            <template v-if="run.kind === 'vision'"><th>计数准确率</th><th>有效 / 缺失 / 失败计数</th><th>MAE</th><th>非零真值准确率</th><th>非零真值 MAE</th><th>格式通过率</th><th>证据合法率</th></template>
          </tr>
        </thead>
        <tbody>
          <tr v-for="[key, metric] in metrics" :key="key">
            <td>{{ modes[key] }}</td><td>{{ sourceLabels[run.config.sources[key]] }}</td>
            <td>{{ metric.successful }} / {{ metric.failed }}</td><td>{{ percent(metric.task_success_rate) }}</td>
            <td>{{ number(metric.latency_ms.p50) }} / {{ number(metric.latency_ms.p95) }}</td>
            <td>{{ metric.tokens.total_tokens ?? '—' }}（{{ metric.tokens.samples }}）</td>
            <template v-if="metric.counts">
              <td>{{ percent(metric.counts.exact_accuracy) }}（{{ metric.counts.exact }}/{{ metric.counts.expected }}）</td>
              <td>{{ metric.counts.valid }} / {{ metric.counts.missing }} / {{ metric.counts.failed }}</td>
              <td>{{ number(metric.counts.mae, 2) }}</td>
              <td>{{ percent(metric.nonzero_counts?.exact_accuracy) }}<template v-if="metric.nonzero_counts">（{{ metric.nonzero_counts.exact }}/{{ metric.nonzero_counts.expected }}）</template></td>
              <td>{{ number(metric.nonzero_counts?.mae, 2) }}</td>
              <td>{{ percent(metric.report?.pass_rate) }}</td><td>{{ percent(metric.evidence?.valid_rate) }}</td>
            </template>
          </tr>
        </tbody>
      </table>
    </div>
    <div v-if="run.metrics.routing?.matches" class="report-body">
      <div class="chips">
        <span v-for="(metric, key) in run.metrics.routing.matches" :key="key" class="count">
          {{ matchLabels[key] }} <strong>{{ percent(metric.accuracy) }}</strong>（{{ metric.matched }}/{{ metric.expected }}）
        </span>
      </div>
    </div>
  </section>

  <section v-if="run" class="card" aria-label="逐样本结果">
    <div class="card-title"><h2>逐样本结果</h2><small>{{ run.rows.length }} 条</small></div>
    <div class="table-scroll">
      <table>
        <thead><tr><th>样本</th><th>模式</th><th>状态</th><th>耗时（ms）</th><th>计数（真值 → 预测）或路由匹配</th></tr></thead>
        <tbody>
          <tr v-for="row in run.rows" :key="`${row.id}:${row.mode ?? 'routing'}`">
            <td>{{ row.id }}</td><td>{{ modes[row.mode ?? 'routing'] }}</td>
            <td><span :class="['status', row.status]">{{ row.status === 'success' ? '成功' : '失败' }}</span> <small v-if="row.error">{{ row.error }}</small></td>
            <td>{{ number(row.elapsed_ms) }}</td>
            <td>
              <div class="chips" v-if="row.counts">
                <span v-for="cell in row.counts" :key="cell.class" class="count">{{ cell.class }} {{ cell.truth }} → {{ cell.prediction ?? countStates[cell.status] }}</span>
              </div>
              <div class="chips" v-else>
                <span v-for="(matched, key) in row.matches" :key="key" class="count">{{ matchLabels[key] }} · {{ matched === null ? '不适用' : matched ? '匹配' : '未匹配' }}</span>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
