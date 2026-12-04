import * as assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { DecimalDisplayPipe } from './decimal-display.pipe';

void describe('DecimalDisplayPipe', () => {
  void it('formats money, micro-USD, rates, shares, and empty values without float math', () => {
    const pipe = new DecimalDisplayPipe();
    assert.equal(pipe.transform('100.000000', 'shares'), '100.000000');
    assert.equal(pipe.transform('9519.27', 'money', 'EUR'), '9,519.27 EUR');
    assert.equal(pipe.transform('0.000172', 'usdMicro'), '$0.000172');
    assert.equal(pipe.transform('0.0007', 'percent'), '0.07%');
    assert.equal(pipe.transform('0.2459960188253947370652692424', 'percentExact'), '24.59960188253947370652692424%');
    assert.equal(pipe.transform(null, 'money'), '—');
    assert.equal(pipe.transform('   ', 'money'), '—');
  });
});
