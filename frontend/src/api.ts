export type Mode = 'auto' | 'cv-only' | 'vlm-only' | 'hybrid'
export type TaskStatus = 'running' | 'success' | 'failed'
export type Verdict = 'consistent' | 'conflict' | 'not_comparable'
export type Counts = Record<string, number>

export interface Tokens {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
}

export interface DetectionObject {
  id: number
  class_name: string
  confidence: number
  bbox: [number, number, number, number]
}

export interface Observation {
  description: string
  evidence_ids: number[]
}

export interface WorkflowResult {
  route: {
    tool_name: string
    instruction: string
    source: 'explicit' | 'function_calling'
    arguments: Record<string, unknown>
    elapsed_ms: number
    token_usage: Tokens | null
  }
  detection: {
    model: string
    image_width: number
    image_height: number
    inference_ms: number
    objects: DetectionObject[]
    counts: Counts
  } | null
  analysis: {
    request_ms: number
    token_usage: Tokens | null
    report: {
      scene_description: string
      object_counts: Counts
      findings: Observation[]
      potential_risks: Observation[]
      limitations: string[]
      summary: string
    }
  } | null
  consistency: {
    status: Verdict
    checks: { subject: string; status: Verdict; detail: string }[]
  } | null
  execution_ms: number
  end_to_end_ms: number
}

export interface Task {
  id: string
  instruction: string
  mode: Mode
  status: TaskStatus
  created_at: string
  image_url: string
  model_config: Record<string, unknown>
  elapsed_ms: number | null
  error: string | null
  token_usage: { routing: Tokens | null; vlm: Tokens | null } | null
}

export type TaskDetail = Task & { result: WorkflowResult | null }
export interface TaskPage {
  items: Task[]
  total: number
  offset: number
  limit: number
}

export class ApiError extends Error {
  constructor(message: string, readonly taskId?: string) {
    super(message)
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, options)
  } catch {
    throw new ApiError('无法连接服务，请确认 FastAPI 已启动。')
  }
  const payload = await response.json().catch(() => null)
  if (!response.ok || payload === null) {
    throw new ApiError(
      payload?.error?.message ?? `服务返回异常（HTTP ${response.status}）。`,
      payload?.error?.task_id ?? undefined,
    )
  }
  return payload as T
}

export function createTask(input: {
  image: File; instruction: string; mode: Mode; classes: string[]; confidence?: number
}) {
  const form = new FormData()
  form.set('image', input.image)
  form.set('instruction', input.instruction)
  form.set('mode', input.mode)
  if (input.mode !== 'auto' && input.classes.length) form.set('classes', input.classes.join(','))
  if (input.confidence !== undefined && (input.mode === 'cv-only' || input.mode === 'hybrid')) {
    form.set('confidence', String(input.confidence))
  }
  return request<TaskDetail>('/api/tasks', { method: 'POST', body: form })
}

export function getTasks(offset: number, limit: number) {
  return request<TaskPage>(`/api/tasks?offset=${offset}&limit=${limit}`)
}

export function getTask(id: string) {
  return request<TaskDetail>(`/api/tasks/${encodeURIComponent(id)}`)
}

export interface EvaluationSummary {
  id: string
  kind: 'vision' | 'routing'
  created_at: string
  sources: Record<string, 'local' | 'mock' | 'local+mock' | 'live' | 'local+live'>
}

interface CountMetrics {
  expected: number; valid: number; exact: number; missing: number; failed: number
  exact_accuracy: number | null; valid_accuracy: number | null; mae: number | null
}

interface EvaluationMetrics {
  samples: number
  successful: number
  failed: number
  task_success_rate: number | null
  latency_ms: { samples: number; p50: number | null; p95: number | null }
  tokens: { samples: number; prompt_tokens: number | null; completion_tokens: number | null; total_tokens: number | null; mean_total_tokens: number | null }
  counts?: CountMetrics
  nonzero_counts?: CountMetrics
  report?: { expected: number; valid: number; pass_rate: number | null }
  evidence?: { total: number; valid: number; valid_rate: number | null }
  matches?: Record<string, { expected: number; matched: number; accuracy: number | null }>
}

export interface EvaluationRun extends Omit<EvaluationSummary, 'sources'> {
  config: { sources: EvaluationSummary['sources']; [key: string]: unknown }
  metrics: Record<string, EvaluationMetrics>
  rows: {
    id: string; mode?: Mode; status: 'success' | 'failed'; error: string | null; elapsed_ms: number
    counts?: { class: string; truth: number; prediction: number | null; status: 'valid' | 'missing' | 'failed' }[]
    matches?: Record<string, boolean | null>
    result: unknown
  }[]
}

export function getEvaluations(offset: number, limit: number) {
  return request<{ items: EvaluationSummary[]; total: number; offset: number; limit: number }>(
    `/api/evaluations?offset=${offset}&limit=${limit}`,
  )
}

export function getEvaluation(id: string) {
  return request<EvaluationRun>(`/api/evaluations/${encodeURIComponent(id)}`)
}
