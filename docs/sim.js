/**
 * Compute Kombinat — public demo simulation.
 * All data is fictional. No real IPs, credentials, or private cluster info.
 */
(function () {
  'use strict';

  const SIM_TAG = 'SIMULATED';
  const nowIso = () => new Date().toISOString();

  /** Fictional workers only — no Tailscale IPs or hostnames from production. */
  const WORKERS = [
    {
      id: 'core-pc',
      name: 'CORE-PC',
      role: 'coordinator',
      kind: 'desktop',
      ram_total_mib: 16384,
      ram_free_mib: 9200,
      gpu: { name: 'Demo GPU A (2 GB)', total_mib: 2048, free_mib: 1600 },
      membership: 'ActiveWorker',
    },
    {
      id: 'core-server',
      name: 'CORE-SERVER',
      role: 'server',
      kind: 'notebook',
      ram_total_mib: 16384,
      ram_free_mib: 12800,
      gpu: { name: 'Demo GPU B (2 GB)', total_mib: 2294, free_mib: 2100 },
      membership: 'ActiveWorker',
    },
    {
      id: 'reserve-phone-a',
      name: 'RESERVE-PHONE-A',
      role: 'mobile',
      kind: 'phone',
      ram_total_mib: 8192,
      ram_free_mib: 7072,
      gpu: null,
      membership: 'IndividuallyVerified',
    },
    {
      id: 'reserve-phone-b',
      name: 'RESERVE-PHONE-B',
      role: 'mobile',
      kind: 'phone',
      ram_total_mib: 6144,
      ram_free_mib: 4016,
      gpu: null,
      membership: 'Reachable',
    },
    {
      id: 'reserve-phone-c',
      name: 'RESERVE-PHONE-C',
      role: 'mobile',
      kind: 'phone',
      ram_total_mib: 8192,
      ram_free_mib: 5200,
      gpu: null,
      membership: 'Discovered',
    },
  ];

  const MODELS = [
    {
      id: 'demo-14b-q4',
      name: 'Demo-14B-Instruct',
      filename: 'Demo-14B-Instruct-Q4_K_M.gguf',
      quant: 'Q4_K_M',
      size_bytes: 9.0 * 1024 ** 3,
      n_layers: 48,
      size_label: '~9 GB',
    },
    {
      id: 'demo-7b-q4',
      name: 'Demo-7B-Instruct',
      filename: 'Demo-7B-Instruct-Q4_K_M.gguf',
      quant: 'Q4_K_M',
      size_bytes: 4.4 * 1024 ** 3,
      n_layers: 32,
      size_label: '~4.4 GB',
    },
  ];

  const state = {
    loaded: false,
    modelId: null,
    scheduleMode: 'fastest',
    decode: 1.58,
    prefill: 42.0,
    placement: null,
    history: [],
    logTail: [],
    probeAgeSec: 3,
    jitter: 0,
  };

  function jitter(base, amp) {
    return base + (Math.random() * 2 - 1) * amp;
  }

  function endpointLabel(w) {
    // Opaque fictional handles — never real host:port.
    return `sim://${w.id}`;
  }

  function coreWorkers() {
    return WORKERS.filter((w) => w.id === 'core-pc' || w.id === 'core-server');
  }

  function buildPlacement(model, mode) {
    const layers = model.n_layers;
    const cores = coreWorkers();
    // Illustrative hetero split inspired by public Stage A ratios (not production endpoints).
    const shares =
      mode === 'max_capacity'
        ? [0.1, 0.2, 0.1, 0.6]
        : mode === 'balanced'
          ? [0.15, 0.25, 0.15, 0.45]
          : [0.082, 0.19, 0.077, 0.651];

    const devices = [
      {
        id: 'RPC0',
        name: 'CORE-PC · CUDA',
        endpoint: endpointLabel(cores[0]),
        layers: Math.round(layers * shares[0]),
        weight_mib: Math.round((model.size_bytes / 1024 ** 2) * shares[0]),
        pool: 'vram',
      },
      {
        id: 'RPC1',
        name: 'CORE-PC · CPU',
        endpoint: endpointLabel(cores[0]),
        layers: Math.round(layers * shares[1]),
        weight_mib: Math.round((model.size_bytes / 1024 ** 2) * shares[1]),
        pool: 'ram',
      },
      {
        id: 'RPC2',
        name: 'CORE-SERVER · GPU',
        endpoint: endpointLabel(cores[1]),
        layers: Math.round(layers * shares[2]),
        weight_mib: Math.round((model.size_bytes / 1024 ** 2) * shares[2]),
        pool: 'vram',
      },
      {
        id: 'RPC3',
        name: 'CORE-SERVER · CPU',
        endpoint: endpointLabel(cores[1]),
        layers: Math.max(
          0,
          layers -
            Math.round(layers * shares[0]) -
            Math.round(layers * shares[1]) -
            Math.round(layers * shares[2])
        ),
        weight_mib: Math.round((model.size_bytes / 1024 ** 2) * shares[3]),
        pool: 'ram',
      },
    ];

    // Normalize layer sum.
    const sum = devices.reduce((a, d) => a + d.layers, 0);
    if (sum !== layers && devices.length) {
      devices[devices.length - 1].layers += layers - sum;
    }

    return {
      mode,
      n_layers: layers,
      tensor_split: devices.map((d) => (d.layers / layers).toFixed(3)).join(','),
      devices,
      predicted_devices: devices,
      note: `${SIM_TAG} layer plan for ${model.name}`,
    };
  }

  function machineRows() {
    return WORKERS.map((w) => {
      const serving =
        state.loaded &&
        state.placement &&
        state.placement.devices.some((d) => d.endpoint === endpointLabel(w));
      const layerShare = serving
        ? state.placement.devices
            .filter((d) => d.endpoint === endpointLabel(w))
            .reduce((a, d) => a + d.layers, 0) / (state.placement.n_layers || 1)
        : null;
      const workerUp =
        w.membership === 'ActiveWorker' ||
        w.membership === 'InferenceQualified' ||
        w.membership === 'JointlyVerified' ||
        w.membership === 'IndividuallyVerified';
      return {
        name: w.name,
        title: `${w.name} · ${SIM_TAG}`,
        ip: '', // intentionally blank — no real addresses
        os: w.kind === 'phone' ? 'mobile' : w.kind === 'notebook' ? 'linux' : 'windows',
        online: true,
        // Operational dashboard expects the string flag "up", not a boolean.
        worker: workerUp ? 'up' : 'down',
        ram_total: w.ram_total_mib * 1024 ** 2,
        ram_free: Math.max(0, (w.ram_free_mib - state.jitter) * 1024 ** 2),
        gpus: w.gpu
          ? [
              {
                name: w.gpu.name,
                total: w.gpu.total_mib * 1024 ** 2,
                free: Math.max(0, (w.gpu.free_mib - state.jitter * 0.2) * 1024 ** 2),
                note: SIM_TAG,
              },
            ]
          : [],
        layer_share: layerShare,
        layer_actual: layerShare,
        layer_predicted: layerShare,
        detail: `${SIM_TAG} · membership ${w.membership}`,
      };
    });
  }

  function workersStatus() {
    return WORKERS.map((w) => ({
      name: w.name,
      endpoint: endpointLabel(w),
      state:
        w.membership === 'ActiveWorker'
          ? 'READY'
          : w.membership === 'Quarantined'
            ? 'DOWN'
            : 'STANDBY',
      membership: w.membership,
      inference_member: w.membership === 'ActiveWorker' || w.membership === 'InferenceQualified',
      detail: `${SIM_TAG} · ${w.role}`,
      last_ok_age_s: 2 + Math.floor(Math.random() * 8),
    }));
  }

  function buildState() {
    state.jitter = Math.random() * 40;
    state.probeAgeSec = 2 + Math.floor(Math.random() * 6);
    if (state.loaded) {
      state.decode = jitter(1.55, 0.12);
      state.prefill = jitter(40, 5);
    }

    const model = MODELS.find((m) => m.id === state.modelId) || null;
    const online = WORKERS.length;
    const workersUp = WORKERS.filter(
      (w) =>
        w.membership === 'ActiveWorker' ||
        w.membership === 'InferenceQualified' ||
        w.membership === 'JointlyVerified' ||
        w.membership === 'IndividuallyVerified'
    ).length;

    const placement = state.placement;
    const llama = {
      running: state.loaded,
      model: model ? model.name : '',
      model_info: model
        ? { quant: model.quant, ctx: 2048, n_layers: model.n_layers, filename: model.filename }
        : null,
      rpc: state.loaded
        ? coreWorkers()
            .map(endpointLabel)
            .join(',')
        : '',
      placement: placement,
      predicted: placement,
      actual: placement
        ? {
            tensor_split: placement.tensor_split,
            devices: placement.devices.map((d) => ({
              id: d.id,
              layers: d.layers,
              endpoint: d.endpoint,
            })),
          }
        : null,
      log_tail: state.logTail.slice(-20),
    };

    const machines = machineRows();
    const ramTotal = machines.reduce((a, m) => a + (m.ram_total || 0), 0);
    const ramFree = machines.reduce((a, m) => a + (m.ram_free || 0), 0);
    const vramTotal = machines.reduce(
      (a, m) => a + ((m.gpus && m.gpus[0] && m.gpus[0].total) || 0),
      0
    );
    const vramFree = machines.reduce(
      (a, m) => a + ((m.gpus && m.gpus[0] && m.gpus[0].free) || 0),
      0
    );

    return {
      demo: true,
      simulated: true,
      simulation_label: SIM_TAG,
      updated: nowIso(),
      online,
      total_machines: WORKERS.length,
      workers_up: workersUp,
      ram_total: ramTotal,
      ram_free: ramFree,
      memory_total_free_bytes: ramFree,
      gpu_total: vramTotal,
      gpu_free: vramFree,
      vram_total: vramTotal,
      vram_free: vramFree,
      error: null,
      schedule_mode: state.scheduleMode,
      active_profile: state.loaded ? 'core' : null,
      selected_profile: 'core',
      llama_running: state.loaded,
      coordinator: {
        status: state.loaded ? 'running' : 'idle',
        pid: state.loaded ? 4242 : null,
        orphaned: false,
      },
      backend_info: {
        api_schema_version: 2,
        source_stale: false,
        loaded_source_mtime_ns: Date.now() * 1e6,
        current_source_mtime_ns: Date.now() * 1e6,
        started_at: nowIso(),
        note: `${SIM_TAG} public GitHub Pages demo — not a live cluster`,
      },
      machines,
      workers_status: workersStatus(),
      worker_ladder: workersStatus().map((w) => ({
        endpoint: w.endpoint,
        membership: w.membership,
        detail: w.detail,
      })),
      inference_members: workersStatus()
        .filter((w) => w.inference_member)
        .map((w) => w.endpoint),
      gguf_models: MODELS.map((m) => ({
        id: m.id,
        name: m.name,
        filename: m.filename,
        size_bytes: m.size_bytes,
        n_layers: m.n_layers,
        quant: m.quant,
        present: true,
        available: true,
        label: `${m.name} · ${m.quant} · ${SIM_TAG}`,
      })),
      llama: {
        ...llama,
        port: 8080,
        host: 'demo-local',
      },
      schedule_plan: placement,
      layer_note: placement
        ? placement.note
        : `${SIM_TAG} — select a model and Optimize / Deploy`,
      inference: state.loaded
        ? {
            decode_tok_s: state.decode,
            prefill_tok_s: state.prefill,
            ctx: 2048,
            engine: 'RPC',
            note: SIM_TAG,
          }
        : null,
      metrics: state.loaded
        ? { decode_tok_s: state.decode, prefill_tok_s: state.prefill }
        : null,
      benchmark: {
        light: {
          decode_tok_s: 1.62,
          wall_tok_s: 1.06,
          samples: 10,
          ttft_ms: 2100,
          label: SIM_TAG,
        },
        sustained: {
          decode_tok_s: 1.71,
          wall_tok_s: 0.9,
          duty_cycle: 0.17,
          soak_minutes: 10,
          label: SIM_TAG,
        },
      },
      benchmark_history: state.history,
      phone_hosts: [],
      scan_message: `${SIM_TAG} fictional peer scan — 5 demo nodes`,
    };
  }

  function jsonResponse(obj, status) {
    return new Response(JSON.stringify(obj), {
      status: status || 200,
      headers: { 'Content-Type': 'application/json' },
    });
  }

  function ndjsonStream(chunks) {
    const encoder = new TextEncoder();
    let i = 0;
    return new Response(
      new ReadableStream({
        pull(controller) {
          if (i >= chunks.length) {
            controller.close();
            return;
          }
          controller.enqueue(encoder.encode(JSON.stringify(chunks[i++]) + '\n'));
        },
      }),
      { status: 200, headers: { 'Content-Type': 'application/x-ndjson' } }
    );
  }

  async function handleApi(url, opts) {
    const u = new URL(url, location.href);
    const path = u.pathname;
    const method = (opts && opts.method) || 'GET';
    let body = {};
    if (opts && opts.body) {
      try {
        body = JSON.parse(opts.body);
      } catch (_) {
        body = {};
      }
    }

    if (path === '/api/state' && method === 'GET') {
      return jsonResponse(buildState());
    }

    if (path === '/api/layers/optimize' && method === 'POST') {
      const model = MODELS.find((m) => m.id === body.model) || MODELS[0];
      state.scheduleMode = body.mode || body.schedule_mode || 'fastest';
      state.placement = buildPlacement(model, state.scheduleMode);
      state.logTail.push(`[${SIM_TAG}] optimize ${model.name} / ${state.scheduleMode}`);
      return jsonResponse({
        ok: true,
        layer_note: state.placement.note,
        schedule_plan: state.placement,
        message: `${SIM_TAG} scheduler plan ready`,
      });
    }

    if (path === '/api/llama/load' && method === 'POST') {
      const model = MODELS.find((m) => m.id === body.model) || MODELS[0];
      state.modelId = model.id;
      state.scheduleMode = body.mode || body.schedule_mode || state.scheduleMode;
      state.placement = buildPlacement(model, state.scheduleMode);
      state.loaded = true;
      state.decode = 1.55;
      state.prefill = 38;
      state.logTail.push(`[${SIM_TAG}] loaded ${model.filename} on CORE-PC + CORE-SERVER`);
      state.history.unshift({
        created_at: nowIso(),
        configuration: `${model.name} · core hetero · ${SIM_TAG}`,
        ttft_ms: 2200,
        prefill_tok_s: 38.2,
        decode_tok_s: 1.55,
        e2e_s: 42.1,
      });
      if (state.history.length > 8) state.history.length = 8;
      return jsonResponse({
        ok: true,
        message: `${SIM_TAG} model deployed across fictional core workers`,
        layer_note: state.placement.note,
      });
    }

    if (path === '/api/llama/unload' && method === 'POST') {
      state.loaded = false;
      state.modelId = null;
      state.placement = null;
      state.logTail.push(`[${SIM_TAG}] unloaded`);
      return jsonResponse({ ok: true, message: `${SIM_TAG} model unloaded` });
    }

    if (path === '/api/layers/rebalance' && method === 'POST') {
      if (!state.loaded) {
        return jsonResponse({ ok: false, error: `${SIM_TAG} load a model first` }, 400);
      }
      const model = MODELS.find((m) => m.id === state.modelId) || MODELS[0];
      state.placement = buildPlacement(model, state.scheduleMode);
      state.logTail.push(`[${SIM_TAG}] rebalance`);
      return jsonResponse({
        ok: true,
        message: `${SIM_TAG} layers rebalanced`,
        layer_note: state.placement.note,
      });
    }

    if (path === '/api/tailnet/scan' && method === 'POST') {
      state.probeAgeSec = 1;
      return jsonResponse({
        ok: true,
        scan_message: `${SIM_TAG} discovered ${WORKERS.length} fictional peers (no real network)`,
        message: `${SIM_TAG} scan complete`,
      });
    }

    if (path === '/api/chat' && method === 'POST') {
      if (!state.loaded) {
        return jsonResponse({ error: `${SIM_TAG} deploy a model first` }, 400);
      }
      const messages = body.messages || [];
      const last = [...messages].reverse().find((m) => m.role === 'user');
      const prompt = (last && last.content) || 'Hello';
      const reply =
        `[${SIM_TAG} reply] Compute Kombinat demo heard: “${String(prompt).slice(0, 120)}”. ` +
        `This is a scripted response — no private cluster was contacted. ` +
        `Illustrative decode ≈ ${state.decode.toFixed(2)} tok/s.`;
      const words = reply.split(/(\s+)/);
      const chunks = [];
      let acc = '';
      for (const w of words) {
        acc += w;
        chunks.push({ message: { content: w } });
      }
      chunks.push({
        message: { content: '' },
        done: true,
        eval_count: Math.max(8, words.filter((x) => x.trim()).length),
        eval_duration: 4.5e9,
        prompt_eval_count: 24,
        prompt_eval_duration: 0.6e9,
      });
      return ndjsonStream(chunks);
    }

    return jsonResponse({ error: `${SIM_TAG} unknown route ${path}` }, 404);
  }

  const nativeFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    const url = typeof input === 'string' ? input : input && input.url;
    if (url && String(url).includes('/api/')) {
      return handleApi(url, init || (typeof input === 'object' ? input : {}));
    }
    return nativeFetch(input, init);
  };

  window.__KOMBINAT_DEMO__ = {
    simulated: true,
    label: SIM_TAG,
    workers: WORKERS.map((w) => w.name),
  };

  document.addEventListener('DOMContentLoaded', () => {
    const compact = window.matchMedia('(max-width: 550px)').matches;
    document.querySelectorAll('.emblem').forEach((emblem) => {
      emblem.src = 'robot-emblem.png';
      emblem.alt = 'Compute Kombinat robot emblem';
      emblem.style.width = compact ? '59px' : '93px';
      emblem.style.height = compact ? '66px' : '96px';
      emblem.style.objectFit = 'contain';
      emblem.style.imageRendering = 'pixelated';
    });
    const bar = document.createElement('div');
    bar.id = 'simBanner';
    bar.setAttribute('role', 'status');
    bar.innerHTML =
      '<strong>PUBLIC DEMO · ALL DATA SIMULATED</strong> — fictional workers and metrics. ' +
      'No live cluster, Tailscale, SSH, or credentials are used.';
    document.body.prepend(bar);
  });
})();
