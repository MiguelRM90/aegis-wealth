import * as assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, it } from 'node:test';
import { Injector, runInInjectionContext } from '@angular/core';

import { AgentQueryRequestDto, HealthCheckDto, TraceReplayCatalog } from '../models';
import { LiveApiService, normalizeLoopbackBaseUrl } from './live-api.service';
import { TraceCatalogService } from './trace-catalog.service';
import { WorkspaceStoreService } from './workspace-store.service';

function loadBundledCatalog(): TraceReplayCatalog {
  const jsonPath = resolve('public/traces/trace_replay_catalog.json');
  const raw = readFileSync(jsonPath, 'utf-8');
  return JSON.parse(raw) as TraceReplayCatalog;
}

interface FakeLiveApiOptions {
  readonly shouldFailHealth?: boolean;
  readonly runtimeMode?: 'offline_fake' | 'live_gemini';
}

function createTestStore(
  catalog: TraceReplayCatalog,
  options: FakeLiveApiOptions = {},
): WorkspaceStoreService {
  const fakeCatalogService: Pick<TraceCatalogService, 'loadStaticCatalog'> = {
    loadStaticCatalog: async () => catalog,
  };

  const fakeLiveApi: Pick<LiveApiService, 'checkHealth' | 'queryAgent'> = {
    checkHealth: async (): Promise<HealthCheckDto> => {
      if (options.shouldFailHealth) {
        throw new Error('Local FastAPI server is unreachable on 127.0.0.1:8000.');
      }
      return {
        status: 'ok',
        service: 'aegis-wealth-api',
        version: '0.1.0',
        runtime_mode: options.runtimeMode ?? 'live_gemini',
        active_model: 'gemini-3.5-flash-lite',
        registered_tool_count: 11,
        replay_scenario_count: 4,
      };
    },
    queryAgent: async (payload: AgentQueryRequestDto) => {
      const template = catalog.scenarios[1]?.response;
      assert.ok(template);
      return {
        ...template,
        user_query: payload.query,
        trace: {
          ...template.trace,
          trace_id: `live-turn-${payload.top_k}`,
        },
      };
    },
  };

  const injector = Injector.create({
    providers: [
      { provide: TraceCatalogService, useValue: fakeCatalogService },
      { provide: LiveApiService, useValue: fakeLiveApi },
      { provide: WorkspaceStoreService, useClass: WorkspaceStoreService },
    ],
  });

  return runInInjectionContext(injector, () => injector.get(WorkspaceStoreService));
}

void describe('WorkspaceStoreService, Loopback Guard & Dual-Mode Transitions', () => {
  void it('enforces strict loopback-only URLs in normalizeLoopbackBaseUrl', () => {
    assert.equal(normalizeLoopbackBaseUrl('http://127.0.0.1:8000/'), 'http://127.0.0.1:8000');
    assert.equal(normalizeLoopbackBaseUrl('http://localhost:8000'), 'http://localhost:8000');

    assert.throws(
      () => normalizeLoopbackBaseUrl('https://attacker.example/api'),
      /Security policy violation/,
    );
    assert.throws(
      () => normalizeLoopbackBaseUrl('http://192.168.1.25:8000'),
      /Security policy violation/,
    );
  });

  void it('hydrates all 4 canonical Python orchestrator scenarios with zero schema drift', async () => {
    const catalog = loadBundledCatalog();
    assert.equal(catalog.schema_version, '1.0.0');
    assert.equal(catalog.scenarios.length, 4);

    const store = createTestStore(catalog);
    await store.initialize();

    assert.equal(store.isLoading(), false);
    assert.equal(store.errorMessage(), null);
    assert.equal(store.operatingMode(), 'replay');
    assert.equal(store.selectedScenarioId(), 'scenario-01-factual-kid-retrieval');
    assert.equal(store.activeTrace()?.actual_billed_cost_usd, '0.000000');
    assert.equal(store.selectedSpan()?.step_name, 'INTENT_CLASSIFICATION_AND_GUARDRAIL');
  });

  void it('switches scenarios, updates active spans, and handles MiFID II short-circuit traces', async () => {
    const catalog = loadBundledCatalog();
    const store = createTestStore(catalog);
    await store.initialize();

    store.selectScenario('scenario-02-compounded-ter-drag');
    assert.equal(store.activeResponse()?.executed_tools.length, 1);
    assert.equal(store.activeResponse()?.executed_tools[0]?.tool_name, 'compare_ter_drag');

    store.selectSpanByStateNode('DETERMINISTIC_TOOL_EXECUTION');
    assert.equal(store.selectedSpan()?.operation_name, 'execute_tool');

    store.selectScenario('scenario-04-mifid-compliance-short-circuit');
    assert.equal(store.activeResponse()?.refused_by_guardrail, true);
    assert.deepEqual(store.activeResponse()?.visited_states, [
      'INTENT_CLASSIFICATION_AND_GUARDRAIL',
      'COMPLIANCE_SHORT_CIRCUIT',
    ]);
    assert.equal(store.activeTrace()?.retrieved_chunks.length, 0);
    assert.equal(store.activeTrace()?.tool_calls.length, 0);
  });

  void it('transitions cleanly between Replay and Live modes and records session turns', async () => {
    const catalog = loadBundledCatalog();
    const store = createTestStore(catalog);
    await store.initialize();

    await store.setOperatingMode('live');
    assert.equal(store.operatingMode(), 'live');
    assert.equal(store.liveConnection(), 'connected');
    assert.equal(store.liveHealth()?.runtime_mode, 'live_gemini');
    assert.equal(store.activeResponse(), null);

    const submitted = await store.submitLiveQuery('Simula TER drag a 15 años', 8);
    assert.equal(submitted, true);
    assert.equal(store.liveTurns().length, 1);
    assert.equal(store.activeResponse()?.user_query, 'Simula TER drag a 15 años');
    assert.equal(store.activeOtelTrace()?.trace_id, 'live-turn-8');

    await store.setOperatingMode('replay');
    assert.equal(store.operatingMode(), 'replay');
    assert.equal(store.activeScenario()?.scenario_id, 'scenario-01-factual-kid-retrieval');
  });

  void it('degrades gracefully when local backend is unreachable', async () => {
    const catalog = loadBundledCatalog();
    const store = createTestStore(catalog, { shouldFailHealth: true });
    await store.initialize();

    await store.setOperatingMode('live');
    assert.equal(store.liveConnection(), 'unreachable');
    assert.ok(store.liveConnectionError()?.includes('unreachable'));
  });
});
