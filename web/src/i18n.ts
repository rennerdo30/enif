// Translatable UI text and locale-aware formatting. English ships by default; add a locale by
// providing another catalog with the same keys and selecting it in `catalogFor`.

type Plural = { one: string; other: string }
type Message = string | Plural

const en = {
  'common.actions': 'Actions',
  'common.cancel': 'Cancel',
  'common.close': 'Close',
  'common.copied': 'Copied',
  'common.copy': 'Copy',
  'common.delete': 'Delete',
  'common.done': 'Done',
  'common.loading': 'Loading…',
  'common.networkError': 'Cannot reach the Enif server. Check that it is running.',
  'common.of': 'of',
  'common.toggleTheme': 'Switch between dark and light theme',

  'units.ms': 'ms',
  'units.tps': 'tok/s',

  'nav.label': 'Main navigation',
  'nav.groupHosting': 'Hosting',
  'nav.groupUtility': 'Utility',
  'nav.groupAdmin': 'Administration',
  'nav.server': 'Local Server',
  'nav.stats': 'Statistics',
  'nav.cluster': 'Cluster',
  'nav.models': 'Models',
  'nav.hardware': 'Hardware & Runtime',
  'nav.playground': 'Playground',
  'nav.settings': 'Settings',
  'nav.access': 'Users & API keys',
  'nav.runtime': 'Runtime',
  'nav.runtimeMissing': 'Not installed',

  'cluster.title': 'Cluster',
  'cluster.subtitle': 'Spread /v1 requests over several Enif servers.',
  'cluster.enabled': 'Load-balance across nodes',
  'cluster.enabledDesc': 'Each request goes to the node where its model is loaded, or where it fits with the least waiting.',
  'cluster.serveLocally': 'Also run models on this server',
  'cluster.serveLocallyDesc': 'Turn off when this server only routes and has no suitable GPU.',
  'cluster.offHint': 'Load balancing is off. Requests run on this server only.',
  'cluster.nodes': 'Nodes',
  'cluster.nodesCount': { one: '{count} node, {online} online', other: '{count} nodes, {online} online' },
  'cluster.addNode': 'Add node',
  'cluster.noNodes': 'No nodes yet',
  'cluster.noNodesHint': 'Install Enif on another GPU server, create an Operator API key there, then add it here.',
  'cluster.thisServer': 'This server',
  'cluster.colNode': 'Node',
  'cluster.colStatus': 'Status',
  'cluster.colGpus': 'GPUs',
  'cluster.colVram': 'GPU memory',
  'cluster.colLoaded': 'Loaded models',
  'cluster.colLoad': 'Requests',
  'cluster.colLatency': 'Ping',
  'cluster.health.online': 'Online',
  'cluster.health.offline': 'Offline',
  'cluster.health.unauthorized': 'Key rejected',
  'cluster.health.disabled': 'Paused',
  'cluster.health.pending': 'Connecting',
  'cluster.noGpu': 'CPU only',
  'cluster.gpuCount': '{count}× {name}',
  'cluster.nothingLoaded': 'Nothing loaded',
  'cluster.models': { one: '{count} model available', other: '{count} models available' },
  'cluster.running': '{count} running',
  'cluster.queued': '{count} queued',
  'cluster.idle': 'Idle',
  'cluster.pause': 'Pause',
  'cluster.resume': 'Resume',
  'cluster.remove': 'Remove',
  'cluster.confirmRemove': 'Remove node “{name}”? Requests stop going to it.',
  'cluster.removed': 'Node “{name}” removed',
  'cluster.added': 'Node “{name}” added',
  'cluster.name': 'Name',
  'cluster.namePlaceholder': 'gpu-2',
  'cluster.url': 'Address',
  'cluster.urlHint': 'The worker’s Enif server, e.g. http://gpu-2:1234',
  'cluster.apiKey': 'Worker API key',
  'cluster.apiKeyHint': 'Create a key with Operator scope on the worker (Users & API keys).',
  'cluster.test': 'Test connection',
  'cluster.testOk': { one: 'Connected: {gpus}, {vram} GPU memory, {count} model', other: 'Connected: {gpus}, {vram} GPU memory, {count} models' },
  'cluster.add': 'Add node',
  'cluster.howTitle': 'How routing works',
  'cluster.how': 'Requests prefer a node that already has the model loaded. A busy model gets a second copy on a node with free GPU memory. Each node queues and swaps models for its own GPUs. If a node fails, the request is retried on the next one.',

  'stats.title': 'Statistics',
  'stats.subtitle': 'Every /v1 request, kept across restarts.',
  'stats.range': 'Time range',
  'stats.range.24h': '24 hours',
  'stats.range.7d': '7 days',
  'stats.range.30d': '30 days',
  'stats.range.90d': '90 days',
  'stats.clear': 'Clear statistics',
  'stats.confirmClear': 'Delete all usage statistics? This cannot be undone.',
  'stats.cleared': 'Statistics cleared',
  'stats.empty': 'No requests in this time range',
  'stats.emptyHint': 'Statistics fill in as clients use the /v1 API.',
  'stats.requests': 'Requests',
  'stats.failedShare': '{share} failed',
  'stats.tokens': 'Tokens',
  'stats.inOut': '{input} in · {output} out',
  'stats.cacheHits': 'Prompt cache hits',
  'stats.cachedTokens': '{tokens} tokens reused',
  'stats.noCacheData': 'Not reported',
  'stats.latency': 'Response time',
  'stats.firstToken': 'First token',
  'stats.p95': 'p95 {value}',
  'stats.speed': 'Generation speed',
  'stats.prefill': 'prefill {value} tok/s',
  'stats.cost': 'Estimated cost',
  'stats.queued': { one: '{count} request waited for a model swap', other: '{count} requests waited for a model swap' },
  'stats.avgWait': '(average {value})',
  'stats.requestsOverTime': 'Requests',
  'stats.tokensOverTime': 'Tokens',
  'stats.succeeded': 'Succeeded',
  'stats.failed': 'Failed',
  'stats.input': 'Input',
  'stats.output': 'Output',
  'stats.byModel': 'By model',
  'stats.byClient': 'By client',
  'stats.byRoute': 'By server',
  'stats.byPreset': 'By routing preset',
  'stats.byEndpoint': 'By endpoint',
  'stats.thisServer': 'This server',
  'stats.colName': 'Name',
  'stats.colRequests': 'Requests',
  'stats.colTokens': 'Tokens',
  'stats.colCache': 'Cache',
  'stats.colP95': 'p95',
  'stats.colFailed': 'Failed',
  'stats.colCost': 'Cost',
  'stats.colClient': 'Client',
  'stats.colError': 'Error',
  'stats.failures': 'Recent failures',
  'stats.noFailures': 'None in this time range',

  'role.viewer': 'Viewer',
  'role.operator': 'Operator',
  'role.admin': 'Admin',
  'role.viewerDesc': 'Sees models, telemetry and request logs.',
  'role.operatorDesc': 'Viewer rights plus loading models, downloads, presets and the playground.',
  'role.adminDesc': 'Full control, including settings, runtime installs, users and API keys.',

  'scope.inference': 'Inference only',
  'scope.viewer': 'Viewer',
  'scope.operator': 'Operator',
  'scope.admin': 'Admin',
  'scope.inferenceDesc': 'Only the OpenAI-compatible /v1 API. Use this for apps such as Open WebUI.',
  'scope.viewerDesc': 'Read-only management API access, plus /v1 is denied.',
  'scope.operatorDesc': 'Management API as an operator (e.g. the enif CLI) plus /v1.',
  'scope.adminDesc': 'Full management API access plus /v1. Keep it secret.',

  'auth.signInTitle': 'Sign in',
  'auth.signInSubtitle': 'Manage this Enif server.',
  'auth.username': 'Username',
  'auth.password': 'Password',
  'auth.signIn': 'Sign in',
  'auth.signOut': 'Sign out',
  'auth.or': 'or',
  'auth.continueWith': 'Continue with {provider}',
  'auth.passwordHint': 'At least {min} characters.',
  'auth.passwordMismatch': 'The passwords do not match.',
  'auth.proxyOnly': 'This server signs you in through your organization’s proxy. Open it through that address.',
  'auth.noMethod': 'No sign-in method is enabled. An administrator can enable one in the config file or with the enif CLI.',
  'auth.localTrust': 'Local access',
  'auth.secureBanner': 'No accounts exist yet. Anyone on this machine has full admin access, and nobody can sign in remotely.',
  'auth.secureAction': 'Create admin account',
  'auth.localTrustHint': 'No accounts exist yet; this machine has full access until the first admin is created.',

  'setup.title': 'Create the admin account',
  'setup.subtitle': 'This server has no accounts yet. The first account becomes an administrator.',
  'setup.token': 'Setup token',
  'setup.tokenHint': 'You are connecting from another machine. Enter the one-time setup token shown in the server console or log.',
  'setup.create': 'Create account and sign in',
  'setup.cliHint': 'You can also run: enif user add <name> --role admin',

  'account.title': 'Your account',
  'account.currentPassword': 'Current password',
  'account.newPassword': 'New password',
  'account.confirmPassword': 'Confirm password',
  'account.changePassword': 'Change password',
  'account.passwordChanged': 'Password changed. Other sessions were signed out.',
  'account.ssoOnly': 'You sign in with single sign-on. Setting a password also allows password sign-in.',

  'server.overline': 'Local server · OpenAI-compatible API',
  'server.serving': 'Serving',
  'server.stopped': 'Stopped',
  'server.error': 'Error',
  'server.statLoaded': 'Models loaded',
  'server.statQueue': 'Queue',
  'server.waitingUnit': 'waiting',
  'server.statThroughput': 'Throughput',
  'server.statTtft': 'First token',
  'server.statRequests': 'Requests',
  'server.served': 'served',
  'server.inMemory': 'Models in memory',
  'server.slotsOf': '{used} of {max} slots',
  'server.unloadAll': 'Unload all',
  'server.unload': 'Unload',
  'server.load': 'Load',
  'server.quickLoad': 'Model to load',
  'server.gpuMemory': 'GPU memory',
  'server.free': '{size} free',
  'server.otherApps': 'Other apps',
  'server.otherAppsHint': 'GPU memory used by processes outside Enif (other model servers, desktops, games).',
  'server.memorySummary': '{used} of {total} used · {free} free',
  'server.gpuN': 'GPU {n}',
  'server.noSlots': 'No models in memory',
  'server.noSlotsJit': 'Models load automatically when a request names them, or load one below.',
  'server.noSlotsManual': 'Load a model below or from the Models page.',
  'server.vramBarLabel': 'GPU memory used by loaded models',
  'server.budgetMarker': 'Scheduler VRAM budget',
  'server.throughput': 'Throughput',
  'server.throughputSub': 'generation speed per request',
  'server.throughputLabel': 'Generation speed of recent requests',
  'server.noThroughput': 'Completed requests appear here.',
  'server.avgTps': 'avg {value}',
  'server.tpsValue': '{value} tok/s',
  'server.ttftValue': 'first token {ms} ms',
  'server.queuedCount': { one: '{count} request queued', other: '{count} requests queued' },

  'slot.ready': 'Ready',
  'slot.busy': { one: '{count} running', other: '{count} running' },
  'slot.loading': 'Loading',
  'slot.unloading': 'Unloading',
  'slot.draining': 'Finishing requests',
  'slot.error': 'Error',
  'slot.ctx': 'ctx {ctx}',
  'slot.gpuAll': 'all layers on GPU',
  'slot.gpuLayers': '{layers} layers on GPU',
  'slot.moeOffload': 'MoE offload',
  'slot.served': { one: '{count} request', other: '{count} requests' },
  'slot.plan': 'Plan: weights {weights} · KV cache {kv} ({kvType}) · compute {compute}',
  'slot.planned': 'planned',
  'slot.ofPlanned': 'of {planned} planned',
  'slot.measuredHint': 'Measured by the GPU driver',
  'slot.plannedHint': "Enif's estimate; this GPU driver does not report per-process memory",

  'queue.title': 'Request queue',
  'queue.notice': { one: '{count} request waiting for {model}', other: '{count} requests waiting for {model}' },
  'queue.waiting': { one: '{count} waiting', other: '{count} waiting' },
  'queue.vramAware': 'VRAM-aware',
  'queue.slotOnly': 'Slot limit only',
  'queue.empty': 'No requests waiting',
  'queue.emptyHint': 'Requests for a model that does not fit next to the loaded ones wait here while Enif swaps models. They time out after {timeout}.',
  'queue.requests': { one: '{count} request', other: '{count} requests' },
  'queue.drainingCount': { one: 'finishing {count} request', other: 'finishing {count} requests' },
  'queue.explain': 'The oldest request decides the next swap. Busy models finish their running requests before they are unloaded, and every request waiting for a model runs before it can be swapped out again.',

  'connect.title': 'Connect',
  'connect.keyHint': 'This server requires an API key for /v1. Create one under Users & API keys.',
  'connect.openHint': 'This /v1 API currently accepts requests without a key.',
  'connect.keyRequired': 'an Enif API key with the “Inference only” scope',
  'connect.keyAny': 'any value (no key required)',
  'connect.openWebUi': 'Open WebUI → Admin Settings → Connections → OpenAI API → add a connection:\n\n  API Base URL:  {base}\n  API Key:       {key}\n\nEnif lists every library model, loads models on demand and queues requests while it swaps models.',

  'requests.title': 'Live requests',
  'requests.logged': '{count} logged',
  'requests.filter': 'Filter by model or endpoint',
  'requests.clear': 'Clear',
  'requests.empty': 'No requests yet',
  'requests.emptyHint': 'Requests to the /v1 API appear here with timing and token counts.',
  'requests.time': 'Time',
  'requests.status': 'Status',
  'requests.endpoint': 'Endpoint',
  'requests.node': 'Node',
  'requests.thisServer': 'This server',
  'requests.model': 'Model',
  'requests.queue': 'Queued',
  'requests.ttft': 'First token',
  'requests.speed': 'Speed',
  'requests.tokens': 'Tokens',
  'requests.duration': 'Duration',
  'requests.prompt': 'Prompt',
  'requests.response': 'Response',

  'models.tabLibrary': 'Library · {count}',
  'models.tabDiscover': 'Discover',
  'models.tabDownloads': 'Downloads',
  'models.tabDownloadsActive': 'Downloads · {count}',
  'models.library': 'Model library',
  'models.libraryCount': { one: '{count} model', other: '{count} models' },
  'models.filter': 'Filter models',
  'models.import': 'Import',
  'models.importPath': 'Path to a .gguf file on the server',
  'models.importCopy': 'Copy into the models folder',
  'models.imported': 'Model imported',
  'models.rescan': 'Rescan',
  'models.rescanned': 'Model folders rescanned',
  'models.noMatch': 'No models match the filter',
  'models.emptyLibrary': 'No models yet',
  'models.emptyLibraryHint': 'Download one from Discover, or put .gguf files into the models folder and rescan.',
  'models.colModel': 'Model',
  'models.colArch': 'Architecture',
  'models.colParams': 'Params',
  'models.colQuant': 'Quant',
  'models.colSize': 'Size',
  'models.colFit': 'Fit',
  'models.inMemory': 'In memory',
  'models.moe': 'MoE {experts}×{active}',
  'models.vision': 'Vision',
  'models.embedding': 'Embedding',
  'models.preset': 'Edit load preset',
  'models.loadStarted': 'Loading {model}…',
  'models.loaded': 'Loaded {model}',
  'models.loadFailed': 'Loading {model} failed: {error}',
  'models.downloadStarted': 'Downloading {name}',

  'fit.full_gpu': 'Fits in VRAM',
  'fit.partial_offload': 'Partial offload',
  'fit.nvme_streaming': 'NVMe streaming',
  'fit.too_large': 'Too large',
  'fit.unknown': 'Unknown',

  'discover.title': 'Hugging Face Hub',
  'discover.subtitle': 'GGUF repositories',
  'discover.search': 'Search',
  'discover.placeholder': 'e.g. Qwen3 Coder, Llama 3.3 70B',
  'discover.prompt': 'Search for a model to see its GGUF files',
  'discover.noResults': 'No GGUF repositories found',
  'discover.gated': 'Gated',
  'discover.files': 'Files',
  'discover.filesSub': 'quantizations with estimated fit on this server',
  'discover.pickRepo': 'Pick a repository on the left',
  'discover.projector': 'Vision projector',
  'discover.parts': { one: '{count} part', other: '{count} parts' },
  'discover.download': 'Download',

  'downloads.empty': 'No downloads',
  'downloads.emptyHint': 'Downloads started from Discover appear here and resume after interruptions.',
  'downloads.clearFinished': 'Clear finished',
  'downloads.queued': 'Queued',
  'downloads.downloading': 'Downloading',
  'downloads.paused': 'Paused',
  'downloads.verifying': 'Verifying',
  'downloads.completed': 'Completed',
  'downloads.cancelled': 'Cancelled',
  'downloads.failed': 'Failed',
  'downloads.speed': '{speed}/s',
  'downloads.pause': 'Pause',
  'downloads.resume': 'Resume',
  'downloads.cancel': 'Cancel',

  'hardware.summary': { one: '{os} · {count} accelerator · recommended backend: {backend}', other: '{os} · {count} accelerators · recommended backend: {backend}' },
  'hardware.gpuIndex': 'GPU {index}',
  'hardware.integrated': 'Integrated',
  'hardware.discrete': 'Discrete',
  'hardware.vram': 'VRAM',
  'hardware.ram': 'RAM',
  'hardware.cpuCores': '{physical} cores · {logical} threads',
  'hardware.cpuUsage': '{pct} % CPU',
  'hardware.cpuOnly': 'CPU only',
  'hardware.freeOf': '{size} free',

  'runtime.title': 'Inference runtime',
  'runtime.subtitle': 'llama.cpp server',
  'runtime.ready': 'Ready',
  'runtime.missing': 'Not installed',
  'runtime.backend': 'Accelerator backend',
  'runtime.auto': 'Auto',
  'runtime.autoHint': 'Auto picks {backend} for this server.',
  'runtime.active': 'Active binary',
  'runtime.missingHint': 'Install the official llama.cpp build for this hardware. Models cannot load until a runtime is installed.',
  'runtime.install': 'Install runtime',
  'runtime.update': 'Update runtime',
  'runtime.installing': 'Installing runtime',
  'runtime.source_managed': 'Managed by Enif',
  'runtime.source_custom': 'Custom binary',
  'runtime.source_system_path': 'From PATH',

  'preset.title': 'Load preset studio',
  'preset.subtitle': 'llama-server launch parameters',
  'preset.appliesTo': 'Applies to',
  'preset.defaultTarget': 'Default preset',
  'preset.inherits': 'This model uses the default preset. Saving creates its own preset.',
  'preset.reset': 'Reset',
  'preset.save': 'Save preset',
  'preset.saved': 'Preset saved',
  'preset.resetDone': 'Model now uses the default preset',
  'preset.gpuOffload': 'GPU offload',
  'preset.gpuOffloadHint': 'layers on the GPU',
  'preset.allLayers': 'All layers',
  'preset.context': 'Context length',
  'preset.flashAttention': 'Flash attention',
  'preset.flashAttentionHint': 'Faster attention, less memory',
  'preset.batch': 'Batch / micro-batch',
  'preset.ubatch': 'Micro-batch',
  'preset.memory': 'Memory',
  'preset.embeddings': 'Embeddings',
  'preset.moeOffload': 'MoE offload',
  'preset.moeOffloadHint': 'expert weights in host RAM',
  'preset.auto': 'Auto',
  'preset.off': 'Off',
  'preset.allCpu': 'All CPU',
  'preset.firstN': 'First N',
  'preset.kvCache': 'KV cache K / V',
  'preset.kvCacheHint': 'quantization',
  'preset.threads': 'CPU threads',
  'preset.threadsAuto': 'Auto ({count} physical cores)',
  'preset.split': 'Multi-GPU split',
  'preset.splitHint': '{count} GPUs · optional proportions',
  'preset.splitSingle': 'one GPU detected',
  'preset.splitLayer': 'Layer',
  'preset.splitRow': 'Row',
  'preset.splitNone': 'Single',
  'preset.tensorSplit': 'Tensor split proportions',
  'preset.parallel': 'Parallel slots',
  'preset.parallelHint': 'concurrent requests per model',
  'preset.moeCache': 'MoE VRAM cache (MiB)',
  'preset.directIo': 'MoE direct I/O',
  'preset.forceOn': 'Force on',
  'preset.forceOff': 'Force off',
  'preset.extraArgs': 'Extra arguments',
  'preset.budget': 'VRAM budget',
  'preset.budgetTotal': '{need} needed · {vram} VRAM',
  'preset.budgetWeights': 'Weights',
  'preset.budgetKv': 'KV cache',
  'preset.budgetCompute': 'Compute buffers',
  'preset.planFirstN': 'MoE plan: first {layers} layers’ experts in RAM ({host})',
  'preset.planAllCpu': 'MoE plan: all experts in RAM ({host})',

  'playground.subtitle': 'Quick checks against this server’s /v1 API',
  'playground.chat': 'Chat',
  'playground.clear': 'Clear',
  'playground.empty': 'Send a message to test a model',
  'playground.emptyHint': 'Responses stream from /v1/chat/completions. Models that are not loaded load on demand.',
  'playground.message': 'Message',
  'playground.placeholder': 'Type a message — Enter sends, Shift+Enter adds a line',
  'playground.send': 'Send',
  'playground.stop': 'Stop',
  'playground.settings': 'Parameters',
  'playground.system': 'System prompt',
  'playground.temperature': 'Temperature · {value}',
  'playground.maxTokens': 'Max tokens',
  'playground.loadedHint': 'Loaded and ready.',
  'playground.jitHint': 'Not loaded; the first message loads it.',
  'playground.viewerNote': 'Viewers cannot run inference. Ask an administrator for the operator role.',

  'settings.save': 'Save changes',
  'settings.saved': 'Settings saved',
  'settings.restartNeeded': 'Address or port changes take effect after the gateway restarts. Running requests are cut off.',
  'settings.restartNow': 'Restart gateway',
  'settings.restarting': 'Restarting gateway…',
  'settings.gateway': 'Gateway',
  'settings.gatewayDesc': 'where the API and this web UI listen',
  'settings.listen': 'Listen on',
  'settings.listenHint': 'Network makes the server reachable from other machines.',
  'settings.localhost': 'This machine',
  'settings.network': 'Network',
  'settings.custom': 'Custom',
  'settings.host': 'Host',
  'settings.port': 'Port',
  'settings.cors': 'Allow browser apps on other origins (CORS) to call /v1',
  'settings.corsDesc': 'Needed for browser-based clients served from another address.',
  'settings.scheduling': 'Model scheduling',
  'settings.schedulingDesc': 'loading, queueing and unloading',
  'settings.jit': 'Load models on request',
  'settings.jitDesc': 'A request naming a library model loads it automatically.',
  'settings.vramAware': 'VRAM-aware scheduling',
  'settings.vramAwareDesc': 'Only load a model next to others when its estimated VRAM fits; otherwise queue and swap.',
  'settings.maxModels': 'Max loaded models',
  'settings.maxModelsHint': 'upper limit, even when VRAM is free',
  'settings.idleUnload': 'Unload when idle',
  'settings.never': 'Never',
  'settings.minutes': { one: '{count} minute', other: '{count} minutes' },
  'settings.queueTimeout': 'Queue timeout',
  'settings.seconds': 'seconds',
  'settings.queueLength': 'Max queued requests',
  'settings.apiAccess': 'API access',
  'settings.apiAccessDesc': 'who may call /v1',
  'settings.requireKey': 'Require an API key for /v1',
  'settings.requireKeyDesc': 'Also enforced automatically once an “Inference only” key exists.',
  'settings.legacyKey': 'Shared API key',
  'settings.legacyKeyHint': 'A single key from the config file. Prefer named keys under Users & API keys.',
  'settings.storage': 'Storage',
  'settings.storageDesc': 'models, runtimes and Hugging Face access',
  'settings.modelsDir': 'Models folder',
  'settings.extraDirs': 'Additional model folders',
  'settings.listHint': 'Separate entries with commas.',
  'settings.runtimeDir': 'Runtime folder',
  'settings.customBinary': 'Custom llama-server binary',
  'settings.customBinaryHint': 'Overrides the managed runtime when set.',
  'settings.hfToken': 'Hugging Face token',
  'settings.hfTokenHint': 'Needed for gated repositories.',
  'settings.web': 'Web access & security',
  'settings.webDesc': 'addresses, proxies and sessions',
  'settings.publicUrl': 'Public URL',
  'settings.publicUrlHint': 'The address users open, e.g. behind a reverse proxy. Required for single sign-on.',
  'settings.sessionHours': 'Session lifetime (hours)',
  'settings.trustedProxies': 'Trusted proxy addresses',
  'settings.trustHeaders': 'Trust X-Forwarded-For / -Proto from trusted proxies',
  'settings.trustHeadersDesc': 'Enable when Enif runs behind a reverse proxy so client addresses and HTTPS are detected.',
  'settings.signIn': 'Sign-in methods',
  'settings.signInDesc': 'how people sign in to this UI',
  'settings.localLogin': 'Local accounts',
  'settings.localLoginDesc': 'Username and password stored on this server.',
  'settings.oidc': 'Single sign-on (OpenID Connect)',
  'settings.oidcEnable': 'Enable single sign-on',
  'settings.oidcDesc': 'GitLab, Keycloak, Authentik, Microsoft Entra ID, Google and other OpenID Connect providers.',
  'settings.enabled': 'Enabled',
  'settings.oidcName': 'Button label',
  'settings.oidcIssuer': 'Issuer URL',
  'settings.oidcIssuerHint': 'For GitLab, the GitLab base URL.',
  'settings.oidcClientId': 'Client ID',
  'settings.oidcSecret': 'Client secret',
  'settings.oidcSecretHint': 'Or set ENIF_OIDC_CLIENT_SECRET in the environment.',
  'settings.oidcScopes': 'Scopes',
  'settings.oidcGroupsClaim': 'Groups claim',
  'settings.allowedGroups': 'Allowed groups',
  'settings.allowedGroupsHint': 'Empty allows every account of the provider.',
  'settings.adminGroups': 'Admin groups',
  'settings.operatorGroups': 'Operator groups',
  'settings.defaultRole': 'Role for other users',
  'settings.autoCreate': 'Create accounts on first sign-in',
  'settings.autoCreateDesc': 'Otherwise an admin must create the account first.',
  'settings.callbackUrl': 'Redirect URI',
  'settings.proxyAuth': 'Reverse proxy authentication',
  'settings.proxyEnable': 'Trust identity headers from the proxy',
  'settings.proxyDesc': 'For oauth2-proxy, Authelia, Authentik outposts and similar.',
  'settings.userHeader': 'User header',
  'settings.emailHeader': 'Email header',
  'settings.groupsHeader': 'Groups header',
  'settings.proxyTrustNote': 'Headers are only honored from the trusted proxy addresses above. Never expose Enif directly when this is on.',
  'settings.secretSet': '•••••••• (stored — type to replace)',
  'settings.secretUnset': 'Not set',
  'settings.willClear': 'Will be removed on save',
  'settings.clear': 'Clear',

  'access.users': 'Users',
  'access.noUsers': 'No accounts yet',
  'access.noUsersHint': 'Until the first account exists, only this machine can manage Enif. Add an admin to allow remote sign-in.',
  'access.usersSub': 'people who can sign in',
  'access.addUser': 'Add user',
  'access.colUser': 'User',
  'access.colRole': 'Role',
  'access.colSignIn': 'Sign-in',
  'access.colLast': 'Last sign-in',
  'access.you': 'You',
  'access.disabled': 'Disabled',
  'access.password': 'Password',
  'access.sso': 'SSO',
  'access.proxyUser': 'Proxy',
  'access.never': 'Never',
  'access.setPassword': 'Set password',
  'access.setPasswordFor': 'Set password for {name}',
  'access.passwordSet': 'Password set for {name}',
  'access.passwordSignsOut': 'The user is signed out of all sessions.',
  'access.passwordOptional': 'Optional for SSO or proxy users. At least {min} characters.',
  'access.enable': 'Enable',
  'access.disable': 'Disable',
  'access.create': 'Create',
  'access.confirmDelete': 'Delete {name}? Their API keys are revoked too.',
  'access.deleted': 'Deleted {name}',
  'access.keys': 'API keys',
  'access.keysSub': 'for apps, scripts and the enif CLI',
  'access.createKey': 'Create key',
  'access.noKeys': 'No API keys',
  'access.noKeysHint': 'Create an “Inference only” key for apps like Open WebUI, or an operator key for the enif CLI.',
  'access.createdBy': '{date} by {user}',
  'access.cli': 'CLI',
  'access.expires': 'expires {date}',
  'access.noExpiry': 'no expiry',
  'access.revoke': 'Revoke',
  'access.confirmRevoke': 'Revoke {name}? Clients using it stop working immediately.',
  'access.revoked': 'Revoked {name}',
  'access.keyName': 'Name',
  'access.keyNamePlaceholder': 'e.g. open-webui',
  'access.scope': 'Scope',
  'access.expiresIn': 'Expires after (days)',
  'access.expiresHint': '0 = never',
  'access.keyCreated': 'Key “{name}” created',
  'access.copyNow': 'Copy the key now. It is not shown again.',
} satisfies Record<string, Message>

export type MessageKey = keyof typeof en

const LOCALE = navigator.language || 'en'
const catalog: Record<MessageKey, Message> = en
const plurals = new Intl.PluralRules(LOCALE)

/** Looks up `key` and fills `{name}` placeholders; a numeric `count` selects the plural form. */
export function t(key: MessageKey, vars?: Record<string, string | number>): string {
  const message = catalog[key] ?? key
  const template =
    typeof message === 'string'
      ? message
      : plurals.select(Number(vars?.count ?? 0)) === 'one'
        ? message.one
        : message.other
  if (!vars) return template
  return template.replace(/\{(\w+)\}/g, (match, name: string) => {
    const value = vars[name]
    if (value === undefined) return match
    return typeof value === 'number' ? formatNumber(value, 0) : value
  })
}

const numberFormats = new Map<number, Intl.NumberFormat>()

export function formatNumber(value: number, digits = 0): string {
  let fmt = numberFormats.get(digits)
  if (!fmt) {
    fmt = new Intl.NumberFormat(LOCALE, { minimumFractionDigits: digits, maximumFractionDigits: digits })
    numberFormats.set(digits, fmt)
  }
  return fmt.format(value)
}

const compactFormat = new Intl.NumberFormat(LOCALE, { notation: 'compact', maximumFractionDigits: 1 })

export function formatCompact(value: number): string {
  return compactFormat.format(value)
}

const percentFormat = new Intl.NumberFormat(LOCALE, { style: 'percent', maximumFractionDigits: 1 })

/** `share` is a fraction (0.25 → 25 %). */
export function formatPercent(share: number): string {
  return percentFormat.format(share)
}

const COST_DIGITS_SMALL = 4
const COST_DIGITS = 2
const COST_SMALL_BELOW = 1

/** US dollars, with more digits for sub-dollar amounts (provider prices are per million tokens). */
export function formatCost(usd: number): string {
  const digits = usd > 0 && usd < COST_SMALL_BELOW ? COST_DIGITS_SMALL : COST_DIGITS
  return new Intl.NumberFormat(LOCALE, { style: 'currency', currency: 'USD', maximumFractionDigits: digits }).format(usd)
}

const dayFormat = new Intl.DateTimeFormat(LOCALE, { month: 'short', day: 'numeric' })
const dayHourFormat = new Intl.DateTimeFormat(LOCALE, { month: 'short', day: 'numeric', hour: '2-digit' })
const hourFormat = new Intl.DateTimeFormat(LOCALE, { hour: '2-digit', minute: '2-digit' })

/** Chart label for a time bucket of `stepHours` hours. */
export function formatBucket(iso: string, stepHours: number): string {
  const d = new Date(iso)
  if (stepHours >= 24) return dayFormat.format(d)
  if (stepHours > 1) return dayHourFormat.format(d)
  return hourFormat.format(d)
}

const BYTE_UNITS = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
const KIB = 1024

export function formatBytes(bytes: number, digits = 1): string {
  let value = Math.max(0, bytes)
  let unit = 0
  while (value >= KIB && unit < BYTE_UNITS.length - 1) {
    value /= KIB
    unit++
  }
  return `${formatNumber(value, unit === 0 ? 0 : digits)} ${BYTE_UNITS[unit]}`
}

export function formatParams(count: number): string {
  if (count >= 1e9) return `${formatNumber(count / 1e9, count >= 1e11 ? 0 : 1)}B`
  if (count >= 1e6) return `${formatNumber(count / 1e6, 0)}M`
  return formatNumber(count, 0)
}

const MS_PER_SECOND = 1000
const SECONDS_PER_MINUTE = 60

export function formatDuration(ms: number): string {
  if (ms < MS_PER_SECOND) return `${formatNumber(ms, 0)} ms`
  const secs = ms / MS_PER_SECOND
  if (secs < SECONDS_PER_MINUTE) return `${formatNumber(secs, secs < 10 ? 1 : 0)} s`
  const minutes = Math.floor(secs / SECONDS_PER_MINUTE)
  const rest = Math.round(secs % SECONDS_PER_MINUTE)
  return rest ? `${formatNumber(minutes, 0)} min ${formatNumber(rest, 0)} s` : `${formatNumber(minutes, 0)} min`
}

const timeFormat = new Intl.DateTimeFormat(LOCALE, { hour: '2-digit', minute: '2-digit', second: '2-digit' })
const dateFormat = new Intl.DateTimeFormat(LOCALE, { dateStyle: 'medium', timeStyle: 'short' })

export function formatTime(iso: string): string {
  return timeFormat.format(new Date(iso))
}

export function formatDate(iso: string): string {
  return dateFormat.format(new Date(iso))
}
