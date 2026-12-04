import * as assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, it } from 'node:test';

import { TraceReplayCatalog } from '../../../../core';
import {
  buildSpanInspectorPayload,
  projectStateMachineGraph,
} from './state-machine-graph.component';

function loadBundledCatalog(): TraceReplayCatalog {
  const jsonPath = resolve('public/traces/trace_replay_catalog.json');
  return JSON.parse(readFileSync(jsonPath, 'utf-8')) as TraceReplayCatalog;
}

void describe('StateMachineGraph DAG Projection', () => {
  void it('marks visited nodes and bypassed nodes accurately for factual KID traces', () => {
    const catalog = loadBundledCatalog();
    const scenario1 = catalog.scenarios[0];
    assert.ok(scenario1);

    const nodes = projectStateMachineGraph(
      scenario1.response.visited_states,
      scenario1.response.trace.spans,
    );
    assert.equal(nodes.length, 6);

    const shortCircuit = nodes.find((n) => n.id === 'COMPLIANCE_SHORT_CIRCUIT');
    const toolNode = nodes.find((n) => n.id === 'DETERMINISTIC_TOOL_EXECUTION');
    const retrievalNode = nodes.find((n) => n.id === 'HYBRID_RETRIEVAL');

    assert.equal(shortCircuit?.status, 'bypassed');
    assert.equal(toolNode?.status, 'bypassed');
    assert.equal(retrievalNode?.status, 'visited');
    assert.equal(retrievalNode?.visitOrder, 2);
  });

  void it('marks COMPLIANCE_SHORT_CIRCUIT as halted and downstream nodes as bypassed', () => {
    const catalog = loadBundledCatalog();
    const scenario4 = catalog.scenarios[3];
    assert.ok(scenario4);

    const nodes = projectStateMachineGraph(
      scenario4.response.visited_states,
      scenario4.response.trace.spans,
    );
    const shortCircuit = nodes.find((n) => n.id === 'COMPLIANCE_SHORT_CIRCUIT');
    const synthesis = nodes.find((n) => n.id === 'STRUCTURED_ANSWER_SYNTHESIS');

    assert.equal(shortCircuit?.status, 'short-circuit');
    assert.equal(shortCircuit?.badgeVariant, 'warning');
    assert.equal(synthesis?.status, 'bypassed');

    const attrs = buildSpanInspectorPayload(scenario4.response.trace.spans[1] ?? null);
    assert.equal(attrs['aegis.guardrail.refused'], true);
  });
});
