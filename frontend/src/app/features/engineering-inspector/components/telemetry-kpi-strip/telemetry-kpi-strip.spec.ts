import * as assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
  evaluateLatencySloBadge,
  evaluateUnitCostSloBadge,
} from './telemetry-kpi-strip.component';

void describe('TelemetryKpiStrip Dynamic SLO Evaluation ("Measured, Not Claimed")', () => {
  void it('flags throttled > 8,000 ms live runs as warning instead of false-green SLO pass', () => {
    assert.deepEqual(evaluateLatencySloBadge(105.0), {
      label: 'SLO <= 8s',
      variant: 'success',
    });
    assert.deepEqual(evaluateLatencySloBadge(8000.0), {
      label: 'SLO <= 8s',
      variant: 'success',
    });
    assert.deepEqual(evaluateLatencySloBadge(27035.7), {
      label: 'Throttled > 8s',
      variant: 'warning',
    });
  });

  void it('evaluates theoretical shadow cost against $0.003 SLO lexically', () => {
    assert.deepEqual(evaluateUnitCostSloBadge('0.000310'), {
      label: 'SLO < $0.003',
      variant: 'success',
    });
    assert.deepEqual(evaluateUnitCostSloBadge('0.003000'), {
      label: 'Over $0.003 Cap',
      variant: 'warning',
    });
    assert.deepEqual(evaluateUnitCostSloBadge('0.007379'), {
      label: 'Over $0.003 Cap',
      variant: 'warning',
    });
  });
});
