import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  ChevronDown,
  ChevronRight,
  Download,
  FolderOpen,
  Plus,
  Search,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react'
import { api } from '../api'
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorNote,
  Field,
  InfoNote,
  Meter,
  Overline,
  Segmented,
  Select,
  TextInput,
  Toggle,
  cx,
  inputClass,
} from '../components/ui'
import { formatBytes, formatNumber, t } from '../i18n'
import { navigate } from '../router'
import { errorMessage, queryClient, run, useAppData, useCan } from '../state'
import type {
  ConversionKind,
  ConvertJobStatus,
  ConvertPhase,
  ConvertRequest,
  ConverterToolKind,
  ConverterToolsStatus,
  HfSafetensorsRepoInfo,
  QuantPlanEstimate,
  QuantRecipe,
  SafetensorsOutType,
  TensorTypeOverride,
} from '../types'
import { FitBadge } from './Models'

const GGUF_QUANTS = [
  'Q8_0',
  'Q6_K',
  'Q5_K_M',
  'Q5_K_S',
  'Q4_K_M',
  'Q4_K_S',
  'IQ4_XS',
  'IQ4_NL',
  'Q3_K_M',
  'Q3_K_L',
  'IQ3_M',
  'IQ3_XS',
  'Q2_K',
  'IQ2_M',
  'IQ2_XS',
] as const

const OUT_TYPES: SafetensorsOutType[] = ['q8_0', 'bf16', 'f16', 'f32']
const RECIPES: QuantRecipe[] = ['fit_server', 'standard', 'smart_moe_dynamic', 'custom']
const MLX_BITS = [2, 3, 4, 6, 8] as const
const MLX_GROUP_SIZES = [32, 64, 128] as const
const PLAN_DEBOUNCE_MS = 300

const ACTIVE_PHASES = new Set<ConvertPhase>([
  'queued',
  'downloading',
  'converting',
  'imatrix',
  'quantizing',
  'verifying',
])

export function isConvertActive(job: ConvertJobStatus | null | undefined): boolean {
  return job != null && ACTIVE_PHASES.has(job.phase)
}

function phaseTone(phase: ConvertPhase): 'accent' | 'green' | 'red' | 'neutral' {
  if (phase === 'done') return 'green'
  if (phase === 'failed') return 'red'
  if (phase === 'cancelled') return 'neutral'
  return 'accent'
}

const REMOTE_POLL_MS = 2000

function formatNodeCapabilities(tools: ConverterToolsStatus | null | undefined): string[] {
  if (!tools) return []
  const caps: string[] = []
  if (tools.mlx_converter?.installed) caps.push(t('cluster.capMlx'))
  if (tools.gguf_converter?.installed) caps.push(t('cluster.capGguf'))
  if (tools.llama_quantize) caps.push(t('cluster.capQuantize'))
  return caps
}

export function ConvertPanel({
  initialModelId,
  initialHfRepo,
  onDoneViewLibrary,
}: {
  initialModelId?: string | null
  initialHfRepo?: string | null
  onDoneViewLibrary: () => void
}) {
  const { snapshot } = useAppData()
  const isAdmin = useCan('admin')
  const onlineNodes = useMemo(
    () => snapshot.cluster.nodes.filter((n) => n.enabled && n.health === 'online'),
    [snapshot.cluster.nodes],
  )
  const [selectedNode, setSelectedNode] = useState<string>('')
  const activeNode = selectedNode.trim() || null
  const selectedWorker = activeNode ? snapshot.cluster.nodes.find((n) => n.name === activeNode) ?? null : null
  const selectedNodeOffline = Boolean(activeNode && (!selectedWorker || !selectedWorker.enabled || selectedWorker.health !== 'online'))

  const remoteTools = useQuery({
    queryKey: ['convert-tools', activeNode],
    enabled: activeNode != null && !selectedNodeOffline,
    queryFn: () => api.convertTools<ConverterToolsStatus>(activeNode),
    staleTime: 15_000,
  })
  const remoteJob = useQuery({
    queryKey: ['convert-job', activeNode],
    enabled: activeNode != null && !selectedNodeOffline,
    queryFn: () => api.convertStatus<ConvertJobStatus | null>(activeNode),
    refetchInterval: (query) => (isConvertActive(query.state.data) ? REMOTE_POLL_MS : false),
  })

  const tools = activeNode ? (remoteTools.data ?? selectedWorker?.converter_tools ?? undefined) : snapshot.converter_tools
  const install = activeNode ? undefined : snapshot.converter_install
  const job = activeNode ? (remoteJob.data ?? null) : (snapshot.convert ?? null)
  const jobRunning = isConvertActive(job)
  const anyMlxWorker = useMemo(
    () => onlineNodes.some((n) => n.converter_tools?.mlx_converter?.supported),
    [onlineNodes],
  )

  const ggufModels = useMemo(() => {
    if (activeNode) {
      return (selectedWorker?.models ?? []).map((m) => ({
        id: m.id,
        display_name: m.display_name,
        quant: null as string | null,
        total_bytes: m.total_bytes,
      }))
    }
    return snapshot.models
      .filter((m) => (m.engine ?? 'llama_cpp') === 'llama_cpp' && !m.variant_of)
      .map((m) => ({
        id: m.id,
        display_name: m.display_name,
        quant: m.quant,
        total_bytes: m.total_bytes,
      }))
  }, [activeNode, selectedWorker, snapshot.models])

  const [mode, setMode] = useState<ConversionKind>('quantize_gguf')
  const [modelId, setModelId] = useState<string>(() => initialModelId ?? ggufModels[0]?.id ?? '')
  const [recipe, setRecipe] = useState<QuantRecipe>('fit_server')
  const [quant, setQuant] = useState<string>('Q4_K_M')
  const [tensorRules, setTensorRules] = useState<TensorTypeOverride[]>([
    { pattern: 'token_embd\\.weight', quant_type: 'q6_k' },
  ])
  const [imatrixEnabled, setImatrixEnabled] = useState(false)
  const [calibrationText, setCalibrationText] = useState('')
  const [calibrationFile, setCalibrationFile] = useState('')
  const [threadsDraft, setThreadsDraft] = useState('')
  const [allowRequantize, setAllowRequantize] = useState(false)
  const [deleteSource, setDeleteSource] = useState(false)
  const [outputName, setOutputName] = useState('')
  const [advancedOpen, setAdvancedOpen] = useState(false)

  // Safetensors shared state
  const [sourceKind, setSourceKind] = useState<'hugging_face' | 'local_dir'>('hugging_face')
  const [hfRepo, setHfRepo] = useState(() => initialHfRepo ?? '')
  const [revision, setRevision] = useState('')
  const [inspectedTarget, setInspectedTarget] = useState<{ repo: string; revision: string } | null>(() =>
    initialHfRepo ? { repo: initialHfRepo, revision: '' } : null,
  )
  const [localDir, setLocalDir] = useState('')
  const [outType, setOutType] = useState<SafetensorsOutType>('q8_0')
  const [quantizeAfter, setQuantizeAfter] = useState(true)
  const [keepIntermediate, setKeepIntermediate] = useState(false)
  const [keepSourceDownload, setKeepSourceDownload] = useState(false)

  // MLX options
  const [mlxBits, setMlxBits] = useState<number>(4)
  const [mlxGroupSize, setMlxGroupSize] = useState<number>(64)
  const [mlxDtype, setMlxDtype] = useState<string>('')

  const [starting, setStarting] = useState(false)

  // Sync pre-selected model when jumping from a Library row's Quantize button.
  useEffect(() => {
    if (initialModelId) {
      setMode('quantize_gguf')
      setModelId(initialModelId)
    }
  }, [initialModelId])

  // Sync pre-selected HF repo when jumping from Discover (Safetensors → Convert).
  useEffect(() => {
    if (initialHfRepo) {
      setMode((prev) => (prev === 'safetensors_to_mlx' ? 'safetensors_to_mlx' : 'safetensors_to_gguf'))
      setSourceKind('hugging_face')
      setHfRepo(initialHfRepo)
      setRevision('')
      setInspectedTarget({ repo: initialHfRepo, revision: '' })
    }
  }, [initialHfRepo])

  useEffect(() => {
    if (ggufModels.length === 0) {
      if (modelId && (activeNode || !initialModelId)) {
        setModelId('')
      }
      return
    }
    if (!ggufModels.some((m) => m.id === modelId)) {
      setModelId(ggufModels[0].id)
    }
  }, [ggufModels, modelId, activeNode, initialModelId])

  // If imatrix binary vanishes, turn off the toggle cleanly.
  useEffect(() => {
    if (!tools?.llama_imatrix && imatrixEnabled) {
      setImatrixEnabled(false)
    }
  }, [tools?.llama_imatrix, imatrixEnabled])

  // Non-admins cannot submit local_dir or calibration_file or delete_source.
  const effectiveSourceKind = isAdmin ? sourceKind : 'hugging_face'
  const trimmedRevision = revision.trim()

  const hfInspect = useQuery({
    queryKey: ['convert-hf', inspectedTarget?.repo, inspectedTarget?.revision],
    enabled:
      mode !== 'quantize_gguf' &&
      effectiveSourceKind === 'hugging_face' &&
      inspectedTarget != null &&
      inspectedTarget.repo.length > 0,
    queryFn: () => {
      const repoParam = `repo=${encodeURIComponent(inspectedTarget!.repo)}`
      const revParam = inspectedTarget!.revision ? `&revision=${encodeURIComponent(inspectedTarget!.revision)}` : ''
      return api.get<HfSafetensorsRepoInfo>(`/api/convert/hf?${repoParam}${revParam}`)
    },
    retry: false,
  })

  const parsedThreads = useMemo(() => {
    const trimmed = threadsDraft.trim()
    if (!trimmed) return null
    const n = Number(trimmed)
    return Number.isInteger(n) && n > 0 ? n : null
  }, [threadsDraft])

  const request: ConvertRequest | null = useMemo(() => {
    const cleanedRules = tensorRules
      .map((r) => ({ pattern: r.pattern.trim(), quant_type: r.quant_type.trim() }))
      .filter((r) => r.pattern.length > 0 && r.quant_type.length > 0)

    const outName = outputName.trim() || null

    if (mode === 'quantize_gguf') {
      if (!modelId) return null
      return {
        kind: 'quantize_gguf',
        model_id: modelId,
        recipe,
        quant: recipe === 'fit_server' ? null : quant,
        tensor_type_rules: recipe === 'custom' ? cleanedRules : [],
        imatrix: {
          enabled: imatrixEnabled,
          calibration_text: imatrixEnabled && calibrationText.trim() ? calibrationText.trim() : null,
          calibration_file: isAdmin && imatrixEnabled && calibrationFile.trim() ? calibrationFile.trim() : null,
        },
        threads: parsedThreads,
        allow_requantize: allowRequantize,
        delete_source: isAdmin ? deleteSource : false,
        output_name: outName,
      }
    }

    const source =
      effectiveSourceKind === 'local_dir'
        ? localDir.trim()
          ? { type: 'local_dir' as const, path: localDir.trim() }
          : null
        : hfRepo.trim()
          ? {
              type: 'hugging_face' as const,
              repo_id: hfRepo.trim(),
              ...(trimmedRevision ? { revision: trimmedRevision } : {}),
            }
          : null
    if (!source) return null

    if (mode === 'safetensors_to_gguf') {
      return {
        kind: 'safetensors_to_gguf',
        source,
        out_type: outType,
        quantize_after: quantizeAfter,
        recipe,
        quant: quantizeAfter && recipe !== 'fit_server' ? quant : null,
        tensor_type_rules: quantizeAfter && recipe === 'custom' ? cleanedRules : [],
        imatrix: {
          enabled: quantizeAfter && imatrixEnabled,
          calibration_text: quantizeAfter && imatrixEnabled && calibrationText.trim() ? calibrationText.trim() : null,
          calibration_file:
            isAdmin && quantizeAfter && imatrixEnabled && calibrationFile.trim() ? calibrationFile.trim() : null,
        },
        threads: parsedThreads,
        keep_intermediate: quantizeAfter ? keepIntermediate : false,
        keep_source_download: effectiveSourceKind === 'hugging_face' ? keepSourceDownload : false,
        output_name: outName,
      }
    }

    return {
      kind: 'safetensors_to_mlx',
      source,
      mlx: {
        bits: mlxBits,
        group_size: mlxGroupSize,
        dtype: mlxDtype || null,
      },
      keep_source_download: effectiveSourceKind === 'hugging_face' ? keepSourceDownload : false,
      output_name: outName,
    }
  }, [
    mode,
    modelId,
    recipe,
    quant,
    tensorRules,
    imatrixEnabled,
    calibrationText,
    calibrationFile,
    isAdmin,
    parsedThreads,
    allowRequantize,
    deleteSource,
    outputName,
    effectiveSourceKind,
    localDir,
    hfRepo,
    trimmedRevision,
    outType,
    quantizeAfter,
    keepIntermediate,
    keepSourceDownload,
    mlxBits,
    mlxGroupSize,
    mlxDtype,
  ])

  const requestKey = useMemo(() => (request ? JSON.stringify(request) : null), [request])
  const [debouncedRequest, setDebouncedRequest] = useState<{ key: string; body: ConvertRequest } | null>(null)

  useEffect(() => {
    if (!request || !requestKey) {
      setDebouncedRequest(null)
      return
    }
    const timer = window.setTimeout(() => {
      setDebouncedRequest({ key: requestKey, body: request })
    }, PLAN_DEBOUNCE_MS)
    return () => window.clearTimeout(timer)
  }, [request, requestKey])

  const mlxUnsupported = mode === 'safetensors_to_mlx' && tools?.mlx_converter.supported === false
  const ggufToolMissing = mode === 'safetensors_to_gguf' && tools?.gguf_converter.installed === false
  const mlxToolMissing = mode === 'safetensors_to_mlx' && !mlxUnsupported && tools?.mlx_converter.installed === false
  const quantizeToolMissing =
    (mode === 'quantize_gguf' || (mode === 'safetensors_to_gguf' && quantizeAfter)) &&
    tools != null &&
    !tools.llama_quantize

  const plan = useQuery({
    queryKey: ['convert-plan', activeNode, debouncedRequest?.key],
    enabled: debouncedRequest != null && !mlxUnsupported && !selectedNodeOffline,
    queryFn: () => api.convertPlan<QuantPlanEstimate>(debouncedRequest!.body as unknown as Record<string, unknown>, activeNode),
    retry: false,
    staleTime: 10_000,
  })

  const planStale = requestKey != null && debouncedRequest?.key !== requestKey
  const lossyBlocked =
    mode === 'quantize_gguf' && Boolean(plan.data?.source_is_lossy) && !allowRequantize

  const prereqMissing = mlxUnsupported || ggufToolMissing || mlxToolMissing || quantizeToolMissing || selectedNodeOffline
  const canStart =
    !jobRunning &&
    !starting &&
    !prereqMissing &&
    request != null &&
    !plan.isError &&
    plan.data != null &&
    !planStale &&
    plan.data.disk_space_ok &&
    !lossyBlocked

  const startJob = async () => {
    if (!request || !canStart) return
    setStarting(true)
    const ok = await run(
      () => api.convertStart(request as unknown as Record<string, unknown>, activeNode),
      t('convert.started'),
    )
    if (ok && activeNode) {
      await queryClient.invalidateQueries({ queryKey: ['convert-job', activeNode] })
    }
    setStarting(false)
  }

  const installTool = (kind: ConverterToolKind) =>
    run(() => api.installConvertTool(kind, activeNode), t('hardware.toolsInstallStarted'))

  const showQuantConfig = mode === 'quantize_gguf' || (mode === 'safetensors_to_gguf' && quantizeAfter)
  const imatrixAvailable = Boolean(tools?.llama_imatrix)

  const nodeOptions = useMemo(() => {
    const opts = [{ value: '', label: t('convert.thisServer') }]
    for (const n of onlineNodes) {
      const caps = formatNodeCapabilities(n.converter_tools)
      opts.push({
        value: n.name,
        label: caps.length > 0 ? `${n.name} (${caps.join(', ')})` : n.name,
      })
    }
    if (activeNode && !onlineNodes.some((n) => n.name === activeNode)) {
      opts.push({ value: activeNode, label: activeNode })
    }
    return opts
  }, [onlineNodes, activeNode])

  return (
    <div className="flex flex-col gap-[0.875rem]">
      {job && <ActiveJobCard job={job} node={activeNode} onDoneViewLibrary={onDoneViewLibrary} />}

      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented<ConversionKind>
          ariaLabel={t('convert.modeAria')}
          value={mode}
          onChange={setMode}
          options={[
            { value: 'quantize_gguf', label: t('convert.mode.quantize_gguf') },
            { value: 'safetensors_to_gguf', label: t('convert.mode.safetensors_to_gguf') },
            { value: 'safetensors_to_mlx', label: t('convert.mode.safetensors_to_mlx') },
          ]}
        />
        {nodeOptions.length > 1 && (
          <div className="flex items-center gap-2">
            <span className="shrink-0 text-xs font-medium text-text-2">{t('convert.runOnNode')}</span>
            <Select
              ariaLabel={t('convert.runOnNode')}
              className="w-56"
              value={selectedNode}
              onChange={setSelectedNode}
              options={nodeOptions}
            />
          </div>
        )}
      </div>

      {selectedNodeOffline && <InfoNote tone="amber">{t('convert.nodeOffline')}</InfoNote>}
      {activeNode && remoteTools.isFetching && !remoteTools.data && (
        <InfoNote tone="accent">{t('convert.targetToolsLoading')}</InfoNote>
      )}

      <div className="grid grid-cols-1 gap-[0.875rem] xl:grid-cols-[minmax(0,1.25fr)_minmax(0,0.9fr)] xl:items-start">
        <Card title={t('convert.title')}>
          <div className="flex flex-col gap-4">
            {mode === 'quantize_gguf' && (
              <>
                {ggufModels.length === 0 ? (
                  <EmptyState
                    icon={<FolderOpen className="size-6" />}
                    title={activeNode ? t('convert.sourceModelEmptyRemote') : t('convert.sourceModelEmpty')}
                  />
                ) : (
                  <Field label={t('convert.sourceModel')}>
                    <Select
                      ariaLabel={t('convert.sourceModel')}
                      value={modelId}
                      onChange={setModelId}
                      options={ggufModels.map((m) => ({
                        value: m.id,
                        label: m.quant
                          ? `${m.display_name} · ${m.quant} · ${formatBytes(m.total_bytes, 1)}`
                          : activeNode
                            ? `${m.display_name} · ${formatBytes(m.total_bytes, 1)}`
                            : `${m.display_name} · GGUF · ${formatBytes(m.total_bytes, 1)}`,
                      }))}
                    />
                  </Field>
                )}
              </>
            )}

            {quantizeToolMissing && (
              <InfoNote tone="amber">
                <div className="flex flex-col gap-1.5">
                  <span>{t('convert.toolMissingQuantize')}</span>
                  <button
                    type="button"
                    className="w-fit text-xs font-medium text-accent underline underline-offset-2 hover:opacity-80"
                    onClick={() => navigate('/hardware')}
                  >
                    {t('convert.manageToolsLink')}
                  </button>
                </div>
              </InfoNote>
            )}

            {mode === 'safetensors_to_gguf' && ggufToolMissing && (
              <ToolMissingCallout
                message={t('convert.toolMissingGguf')}
                installLabel={t('convert.installGgufBtn')}
                kind="gguf_converter"
                isAdmin={isAdmin}
                install={install}
                onInstall={() => installTool('gguf_converter')}
              />
            )}

            {mode === 'safetensors_to_mlx' && mlxUnsupported && (
              <InfoNote tone="accent">
                <div className="flex flex-col gap-1.5">
                  <span>
                    {anyMlxWorker && !activeNode
                      ? t('convert.nodeMlxAvailable')
                      : (tools?.mlx_converter.unsupported_reason ?? t('convert.mlxUnsupportedNote'))}
                  </span>
                  <button
                    type="button"
                    className="w-fit text-xs font-medium text-accent underline underline-offset-2 hover:opacity-80"
                    onClick={() => navigate('/hardware')}
                  >
                    {t('convert.manageToolsLink')}
                  </button>
                </div>
              </InfoNote>
            )}

            {mode === 'safetensors_to_mlx' && mlxToolMissing && (
              <ToolMissingCallout
                message={t('convert.toolMissingMlx')}
                installLabel={t('convert.installMlxBtn')}
                kind="mlx_converter"
                isAdmin={isAdmin}
                install={install}
                onInstall={() => installTool('mlx_converter')}
              />
            )}

            {mode !== 'quantize_gguf' && (
              <div className="flex flex-col gap-3">
                {isAdmin && (
                  <Field label={t('convert.sourceKind')}>
                    <Segmented<'hugging_face' | 'local_dir'>
                      ariaLabel={t('convert.sourceKind')}
                      value={sourceKind}
                      onChange={setSourceKind}
                      options={[
                        { value: 'hugging_face', label: t('convert.sourceKind.hugging_face') },
                        { value: 'local_dir', label: t('convert.sourceKind.local_dir') },
                      ]}
                    />
                  </Field>
                )}

                {effectiveSourceKind === 'hugging_face' ? (
                  <div className="flex flex-col gap-2">
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(0,1fr)_12rem]">
                      <Field label={t('convert.hfRepo')}>
                        <div className="flex gap-2">
                          <TextInput
                            className="font-mono"
                            placeholder={t('convert.hfRepoPlaceholder')}
                            value={hfRepo}
                            onChange={(e) => setHfRepo(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter' && hfRepo.trim()) {
                                e.preventDefault()
                                setInspectedTarget({ repo: hfRepo.trim(), revision: trimmedRevision })
                              }
                            }}
                          />
                          <Button
                            icon={<Search className="size-3.5" />}
                            disabled={!hfRepo.trim()}
                            busy={hfInspect.isFetching}
                            onClick={() => setInspectedTarget({ repo: hfRepo.trim(), revision: trimmedRevision })}
                          >
                            {t('convert.inspect')}
                          </Button>
                        </div>
                      </Field>
                      <Field label={t('convert.revision')} hint={t('convert.revisionHint')}>
                        <TextInput
                          className="font-mono"
                          placeholder={t('convert.revisionPlaceholder')}
                          value={revision}
                          onChange={(e) => setRevision(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' && hfRepo.trim()) {
                              e.preventDefault()
                              setInspectedTarget({ repo: hfRepo.trim(), revision: e.currentTarget.value.trim() })
                            }
                          }}
                        />
                      </Field>
                    </div>
                    {hfInspect.isError && <ErrorNote>{errorMessage(hfInspect.error)}</ErrorNote>}
                    {hfInspect.data && !hfInspect.isFetching && (
                      <div className="flex flex-wrap items-center gap-2 rounded-md border border-line-soft bg-raised/40 px-3 py-2 text-xs">
                        <span className="tabular font-medium text-text-2">
                          {t('convert.hfSummary', {
                            count: hfInspect.data.safetensors_count,
                            size: formatBytes(hfInspect.data.total_bytes, 1),
                          })}
                        </span>
                        <Badge tone={hfInspect.data.has_config ? 'green' : 'amber'}>
                          {hfInspect.data.has_config ? t('convert.hfConfigOk') : t('convert.hfConfigMissing')}
                        </Badge>
                        <Badge tone={hfInspect.data.has_tokenizer ? 'green' : 'amber'}>
                          {hfInspect.data.has_tokenizer ? t('convert.hfTokenizerOk') : t('convert.hfTokenizerMissing')}
                        </Badge>
                      </div>
                    )}
                  </div>
                ) : (
                  <Field label={t('convert.localDir')} hint={t('convert.localDirHint')}>
                    <TextInput
                      className="font-mono"
                      placeholder={t('convert.localDirPlaceholder')}
                      value={localDir}
                      onChange={(e) => setLocalDir(e.target.value)}
                    />
                  </Field>
                )}
              </div>
            )}

            {mode === 'safetensors_to_gguf' && (
              <>
                <Field label={t('convert.outType')}>
                  <Select<SafetensorsOutType>
                    ariaLabel={t('convert.outType')}
                    value={outType}
                    onChange={setOutType}
                    options={OUT_TYPES.map((ot) => ({
                      value: ot,
                      label: t(`convert.outType.${ot}`),
                    }))}
                  />
                </Field>
                <Toggle
                  checked={quantizeAfter}
                  onChange={setQuantizeAfter}
                  label={t('convert.quantizeAfter')}
                  description={t('convert.quantizeAfterDesc')}
                />
              </>
            )}

            {mode === 'safetensors_to_mlx' && (
              <div className="flex flex-col gap-4">
                <Field label={t('convert.mlxBits')}>
                  <Segmented<number>
                    ariaLabel={t('convert.mlxBits')}
                    value={mlxBits}
                    onChange={setMlxBits}
                    disabled={mlxUnsupported}
                    options={MLX_BITS.map((b) => ({ value: b, label: `${b}-bit` }))}
                  />
                </Field>
                <Field label={t('convert.mlxGroupSize')}>
                  <Segmented<number>
                    ariaLabel={t('convert.mlxGroupSize')}
                    value={mlxGroupSize}
                    onChange={setMlxGroupSize}
                    disabled={mlxUnsupported}
                    options={MLX_GROUP_SIZES.map((g) => ({ value: g, label: String(g) }))}
                  />
                </Field>
                <Field label={t('convert.mlxDtype')}>
                  <Select<string>
                    ariaLabel={t('convert.mlxDtype')}
                    value={mlxDtype}
                    onChange={setMlxDtype}
                    disabled={mlxUnsupported}
                    options={[
                      { value: '', label: t('convert.mlxDtypeDefault') },
                      { value: 'float16', label: 'float16' },
                      { value: 'bfloat16', label: 'bfloat16' },
                      { value: 'float32', label: 'float32' },
                    ]}
                  />
                </Field>
              </div>
            )}

            {showQuantConfig && (
              <div className="flex flex-col gap-4 border-t border-line-soft pt-4">
                <Field label={t('convert.recipe')}>
                  <Segmented<QuantRecipe>
                    ariaLabel={t('convert.recipe')}
                    value={recipe}
                    onChange={setRecipe}
                    options={RECIPES.map((r) => ({ value: r, label: t(`convert.recipe.${r}`) }))}
                  />
                </Field>

                <Field
                  label={t('convert.targetQuant')}
                  hint={recipe === 'fit_server' ? t('convert.targetQuantAuto') : undefined}
                >
                  <Select<string>
                    ariaLabel={t('convert.targetQuant')}
                    value={quant}
                    onChange={setQuant}
                    disabled={recipe === 'fit_server'}
                    options={GGUF_QUANTS.map((q) => ({ value: q, label: q }))}
                  />
                </Field>

                {recipe === 'custom' && (
                  <div className="flex flex-col gap-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-medium text-text-2">{t('convert.tensorRules')}</span>
                      <Button
                        size="sm"
                        variant="ghost"
                        icon={<Plus className="size-3.5" />}
                        onClick={() => setTensorRules((rows) => [...rows, { pattern: '', quant_type: 'q6_k' }])}
                      >
                        {t('convert.addRule')}
                      </Button>
                    </div>
                    <span className="text-xs text-text-3">{t('convert.tensorRulesHint')}</span>
                    <div className="flex flex-col gap-2">
                      {tensorRules.map((rule, idx) => (
                        <div key={idx} className="flex items-center gap-2">
                          <TextInput
                            className="flex-1 font-mono"
                            placeholder={t('convert.tensorPatternPlaceholder')}
                            value={rule.pattern}
                            onChange={(e) =>
                              setTensorRules((rows) =>
                                rows.map((r, i) => (i === idx ? { ...r, pattern: e.target.value } : r)),
                              )
                            }
                          />
                          <Select<string>
                            className="w-28 font-mono"
                            ariaLabel={t('convert.tensorQuantPlaceholder')}
                            value={rule.quant_type}
                            onChange={(val) =>
                              setTensorRules((rows) =>
                                rows.map((r, i) => (i === idx ? { ...r, quant_type: val } : r)),
                              )
                            }
                            options={['F32', 'F16', 'BF16', ...GGUF_QUANTS].map((q) => ({ value: q.toLowerCase(), label: q }))}
                          />
                          <Button
                            size="sm"
                            variant="ghost"
                            title={t('convert.removeRule')}
                            icon={<Trash2 className="size-3.5" />}
                            onClick={() => setTensorRules((rows) => rows.filter((_, i) => i !== idx))}
                          >
                            <span className="sr-only">{t('convert.removeRule')}</span>
                          </Button>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <div className="flex flex-col gap-3 rounded-md border border-line-soft bg-raised/30 p-3">
                  <Toggle
                    checked={imatrixEnabled}
                    onChange={setImatrixEnabled}
                    disabled={!imatrixAvailable}
                    label={t('convert.imatrix')}
                    description={imatrixAvailable ? t('convert.imatrixDesc') : t('convert.imatrixMissing')}
                  />
                  {imatrixEnabled && imatrixAvailable && (
                    <div className="flex flex-col gap-3 pt-1">
                      <Field label={t('convert.calibrationText')}>
                        <textarea
                          rows={3}
                          value={calibrationText}
                          onChange={(e) => setCalibrationText(e.target.value)}
                          placeholder={t('convert.calibrationTextPlaceholder')}
                          className={cx(inputClass, 'h-auto w-full py-2 font-mono text-xs')}
                        />
                      </Field>
                      {isAdmin && (
                        <Field label={t('convert.calibrationFile')} hint={t('convert.calibrationFileHint')}>
                          <TextInput
                            className="font-mono"
                            placeholder={t('convert.calibrationFilePlaceholder')}
                            value={calibrationFile}
                            onChange={(e) => setCalibrationFile(e.target.value)}
                          />
                        </Field>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

            {mode === 'safetensors_to_gguf' && quantizeAfter && (
              <Toggle
                checked={keepIntermediate}
                onChange={setKeepIntermediate}
                label={t('convert.keepIntermediate')}
                description={t('convert.keepIntermediateDesc')}
              />
            )}

            {mode !== 'quantize_gguf' && effectiveSourceKind === 'hugging_face' && (
              <Toggle
                checked={keepSourceDownload}
                onChange={setKeepSourceDownload}
                label={t('convert.keepSourceDownload')}
                description={t('convert.keepSourceDownloadDesc')}
              />
            )}

            {mode === 'quantize_gguf' ? (
              <div className="border-t border-line-soft pt-3">
                <button
                  type="button"
                  onClick={() => setAdvancedOpen((v) => !v)}
                  className="flex items-center gap-1.5 text-xs font-semibold text-text-2 hover:text-text"
                >
                  {advancedOpen ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
                  {t('convert.advanced')}
                </button>
                {advancedOpen && (
                  <div className="mt-3 flex flex-col gap-4">
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <Field label={t('convert.threads')}>
                        <TextInput
                          inputMode="numeric"
                          placeholder={t('convert.threadsPlaceholder')}
                          value={threadsDraft}
                          onChange={(e) => setThreadsDraft(e.target.value)}
                        />
                      </Field>
                      <Field label={t('convert.outputName')}>
                        <TextInput
                          className="font-mono"
                          placeholder={t('convert.outputNamePlaceholder')}
                          value={outputName}
                          onChange={(e) => setOutputName(e.target.value)}
                        />
                      </Field>
                    </div>
                    <Toggle
                      checked={allowRequantize}
                      onChange={setAllowRequantize}
                      label={t('convert.allowRequantize')}
                      description={t('convert.allowRequantizeDesc')}
                    />
                    {isAdmin && (
                      <div className="rounded-md border border-transparent bg-red-soft/60 p-3">
                        <Toggle
                          checked={deleteSource}
                          onChange={setDeleteSource}
                          label={<span className="font-medium text-red">{t('convert.deleteSource')}</span>}
                          description={<span className="text-red/90">{t('convert.deleteSourceDesc')}</span>}
                        />
                      </div>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-3 border-t border-line-soft pt-4 sm:grid-cols-2">
                {mode === 'safetensors_to_gguf' && (
                  <Field label={t('convert.threads')}>
                    <TextInput
                      inputMode="numeric"
                      placeholder={t('convert.threadsPlaceholder')}
                      value={threadsDraft}
                      onChange={(e) => setThreadsDraft(e.target.value)}
                    />
                  </Field>
                )}
                <Field label={t('convert.outputName')} className={mode === 'safetensors_to_mlx' ? 'sm:col-span-2' : undefined}>
                  <TextInput
                    className="font-mono"
                    placeholder={t('convert.outputNamePlaceholder')}
                    value={outputName}
                    onChange={(e) => setOutputName(e.target.value)}
                  />
                </Field>
              </div>
            )}
          </div>
        </Card>

        <Card title={t('convert.planTitle')} subtitle={t('convert.planSubtitle')}>
          <div className="flex h-full flex-col gap-4">
            {mlxUnsupported ? (
              <InfoNote tone="accent">{tools?.mlx_converter.unsupported_reason ?? t('convert.mlxUnsupportedNote')}</InfoNote>
            ) : !request ? (
              <EmptyState icon={<Sparkles className="size-6" />} title={t('convert.planEmpty')} />
            ) : plan.isFetching || planStale ? (
              <div className="py-6 text-center text-xs text-text-3">{t('convert.planLoading')}</div>
            ) : plan.isError ? (
              <ErrorNote>{errorMessage(plan.error)}</ErrorNote>
            ) : plan.data ? (
              <PlanDetails plan={plan.data} showFit={mode !== 'safetensors_to_mlx'} />
            ) : null}

            {lossyBlocked && <InfoNote tone="amber">{t('convert.planLossyBlocked')}</InfoNote>}

            <div className="mt-auto border-t border-line-soft pt-4">
              <Button
                className="w-full"
                variant="primary"
                busy={starting}
                disabled={!canStart}
                onClick={startJob}
              >
                {mode === 'quantize_gguf' ? t('convert.startQuantize') : t('convert.startConvert')}
              </Button>
            </div>
          </div>
        </Card>
      </div>
    </div>
  )
}

function ToolMissingCallout({
  message,
  installLabel,
  kind,
  isAdmin,
  install,
  onInstall,
}: {
  message: string
  installLabel: string
  kind: ConverterToolKind
  isAdmin: boolean
  install: ReturnType<typeof useAppData>['snapshot']['converter_install']
  onInstall: () => void
}) {
  const installingThis = Boolean(install?.active && install.kind === kind)
  const pct = install && install.total > 0 ? (install.downloaded / install.total) * 100 : 0
  return (
    <InfoNote tone="amber">
      <div className="flex flex-col gap-2">
        <span>{message}</span>
        {installingThis && install && (
          <div>
            <div className="flex justify-between gap-2 text-xs text-text-2">
              <span className="truncate">{install.message}</span>
              {install.total > 0 && <span className="tabular shrink-0">{formatNumber(pct, 0)} %</span>}
            </div>
            <Meter className="mt-1" value={install.downloaded} max={install.total || 1} label={t('hardware.toolsInstalling')} />
          </div>
        )}
        <div className="flex flex-wrap items-center gap-3">
          {isAdmin && (
            <Button
              size="sm"
              variant="primary"
              icon={<Download className="size-3.5" />}
              busy={installingThis}
              disabled={Boolean(install?.active)}
              onClick={onInstall}
            >
              {installLabel}
            </Button>
          )}
          <button
            type="button"
            className="text-xs font-medium underline underline-offset-2 hover:opacity-80"
            onClick={() => navigate('/hardware')}
          >
            {t('convert.manageToolsLink')}
          </button>
        </div>
      </div>
    </InfoNote>
  )
}

function PlanDetails({ plan, showFit }: { plan: QuantPlanEstimate; showFit: boolean }) {
  const freeDisk = plan.available_disk_bytes
  const scratchRatio = freeDisk && freeDisk > 0 ? plan.estimated_peak_scratch_bytes / freeDisk : 0
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-line-soft bg-raised/40 p-3">
        <div className="min-w-0">
          <Overline>{t('convert.planRecommended')}</Overline>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <span className="font-mono text-lg font-semibold text-text">{plan.recommended_quant}</span>
            <Badge>{t(`convert.recipe.${plan.recipe}`)}</Badge>
          </div>
        </div>
        {showFit && (
          <div className="flex flex-col items-end gap-1">
            <Overline>{t('convert.planFit')}</Overline>
            <FitBadge fit={plan.estimated_fit} />
          </div>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-md border border-line-soft p-3">
          <Overline>{t('convert.planOutputSize')}</Overline>
          <div className="tabular mt-1 text-base font-semibold text-text">
            {formatBytes(plan.estimated_output_bytes, 1)}
          </div>
        </div>
        <div className="rounded-md border border-line-soft p-3">
          <div className="flex items-center justify-between gap-1">
            <Overline>{t('convert.planScratch')}</Overline>
            {freeDisk != null && (
              <Badge tone={plan.disk_space_ok ? 'green' : 'red'}>
                {plan.disk_space_ok ? t('convert.planDiskOk') : t('convert.planDiskLow')}
              </Badge>
            )}
          </div>
          <div className="tabular mt-1 text-base font-semibold text-text">
            {formatBytes(plan.estimated_peak_scratch_bytes, 1)}
          </div>
          <div className="tabular mt-0.5 text-xs text-text-3">
            {freeDisk != null ? t('convert.planFreeDisk', { size: formatBytes(freeDisk, 1) }) : t('convert.planDiskUnknown')}
          </div>
        </div>
      </div>

      {freeDisk != null && freeDisk > 0 && (
        <Meter
          value={plan.estimated_peak_scratch_bytes}
          max={freeDisk}
          tone={!plan.disk_space_ok ? 'red' : scratchRatio > 0.8 ? 'amber' : 'green'}
          label={t('convert.planScratch')}
        />
      )}

      {plan.tensor_type_rules.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <Overline>{t('convert.planRules')}</Overline>
          <ul className="flex flex-col gap-1 rounded-md border border-line-soft bg-raised/30 p-2 font-mono text-xs text-text-2">
            {plan.tensor_type_rules.map((r, i) => (
              <li key={i} className="truncate" title={`${r.pattern}=${r.quant_type}`}>
                {r.pattern}={r.quant_type}
              </li>
            ))}
          </ul>
        </div>
      )}

      {plan.warnings.length > 0 && (
        <div className="flex flex-col gap-2">
          {plan.warnings.map((w, i) => (
            <InfoNote key={i} tone="amber">
              {w}
            </InfoNote>
          ))}
        </div>
      )}
    </div>
  )
}

function ActiveJobCard({
  job,
  node,
  onDoneViewLibrary,
}: {
  job: ConvertJobStatus
  node: string | null
  onDoneViewLibrary: () => void
}) {
  const [logsOpen, setLogsOpen] = useState(job.phase === 'failed')
  useEffect(() => {
    if (job.phase === 'failed') setLogsOpen(true)
  }, [job.phase])
  const running = isConvertActive(job)
  const pct = Math.max(0, Math.min(100, job.progress * 100))

  return (
    <Card
      title={t('convert.jobTitle')}
      subtitle={`${job.source_label} → ${job.target_label}${node ? ` · ${node}` : ''}`}
      actions={
        <>
          <Badge tone={phaseTone(job.phase)}>{t(`convert.phase.${job.phase}`)}</Badge>
          {running && (
            <Button
              size="sm"
              variant="danger"
              icon={<X className="size-3.5" />}
              onClick={() =>
                run(async () => {
                  await api.convertCancel(node)
                  if (node) await queryClient.invalidateQueries({ queryKey: ['convert-job', node] })
                }, t('convert.cancelled'))
              }
            >
              {t('convert.cancel')}
            </Button>
          )}
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="truncate text-text-2">{job.step_label}</span>
          <span className="tabular shrink-0 font-mono text-text-3">{formatNumber(pct, 0)} %</span>
        </div>
        <Meter
          value={job.progress}
          max={1}
          tone={phaseTone(job.phase)}
          label={t('convert.jobTitle')}
        />

        {job.phase === 'done' && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-line-soft bg-raised/30 px-3 py-2">
            <div className="min-w-0 flex-1">
              <Overline>{t('convert.outputLabel')}</Overline>
              <div className="mt-0.5 flex flex-wrap items-center gap-2">
                {job.output_path && (
                  <code className="truncate font-mono text-xs text-text-2" title={job.output_path}>
                    {job.output_path}
                  </code>
                )}
                {job.output_bytes != null && <Badge>{formatBytes(job.output_bytes, 1)}</Badge>}
              </div>
            </div>
            <div className="flex shrink-0 flex-wrap gap-2">
              <Button size="sm" variant="primary" onClick={onDoneViewLibrary}>
                {t('convert.viewLibrary')}
              </Button>
              {job.kind !== 'safetensors_to_mlx' && (
                <Button
                  size="sm"
                  icon={<SlidersHorizontal className="size-3.5" />}
                  onClick={() => navigate('/presets')}
                >
                  {t('convert.openPresets')}
                </Button>
              )}
            </div>
          </div>
        )}

        {job.phase === 'failed' && job.error && <ErrorNote>{job.error}</ErrorNote>}

        <div>
          <button
            type="button"
            onClick={() => setLogsOpen((v) => !v)}
            className="flex items-center gap-1 text-xs font-medium text-text-3 hover:text-text"
          >
            {logsOpen ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
            {t('convert.logsToggle', { count: job.logs.length })}
          </button>
          {logsOpen && (
            <pre className="mt-2 max-h-48 overflow-y-auto rounded-md border border-line-soft bg-input p-2.5 font-mono text-[0.6875rem] leading-relaxed text-text-2">
              {job.logs.length ? job.logs.join('\n') : t('convert.logsEmpty')}
            </pre>
          )}
        </div>
      </div>
    </Card>
  )
}
