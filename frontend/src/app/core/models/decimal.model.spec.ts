import * as assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import {
  compareLexicalDecimals,
  formatDecimalMoney,
  formatDecimalRateAsPercent,
  formatDecimalShares,
  formatDecimalUsdMicro,
  isDecimalString,
  parseLexicalDecimal,
} from './decimal.model';

void describe('ADR-0010 Lexical DecimalString Formatting (Zero Float Math)', () => {
  void it('validates base-10 decimal strings and rejects non-decimal strings or floats', () => {
    assert.equal(isDecimalString('10000.00'), true);
    assert.equal(isDecimalString('-0.065000'), true);
    assert.equal(isDecimalString('0.01300311330711695516760690677'), true);
    assert.equal(isDecimalString(10000), false);
    assert.equal(isDecimalString('1e5'), false);
    assert.equal(isDecimalString('NaN'), false);
  });

  void it('normalizes negative zero and leading zeros lexically', () => {
    const negZero = parseLexicalDecimal('-000.000');
    assert.deepEqual(negZero, {
      negative: false,
      integerPart: '0',
      fractionPart: '000',
    });
  });

  void it('formats EUR amounts and preserves high-precision fractional tails', () => {
    assert.equal(formatDecimalMoney('38193.67', 'EUR'), '38,193.67 EUR');
    assert.equal(formatDecimalMoney('16000', 'EUR'), '16,000.00 EUR');
    assert.equal(formatDecimalMoney('-1137.15', 'EUR'), '-1,137.15 EUR');
  });

  void it('formats micro-USD shadow tariffs to 6 decimal places', () => {
    assert.equal(formatDecimalUsdMicro('0.000000'), '$0.000000');
    assert.equal(formatDecimalUsdMicro('0.000244'), '$0.000244');
    assert.equal(formatDecimalUsdMicro('-0.065000'), '-$0.065000');
  });

  void it('shifts decimal points 2 places right lexically without IEEE-754 truncation', () => {
    assert.equal(formatDecimalRateAsPercent('0.0007', 'compact'), '0.07%');
    assert.equal(formatDecimalRateAsPercent('0.07', 'compact'), '7.00%');
    assert.equal(formatDecimalRateAsPercent('0.0150', 'compact'), '1.50%');

    // 29-digit Python Decimal output from trace_replay_catalog.json
    const highPrecisionDrag = '0.2459960188253947370652692424';
    assert.equal(
      formatDecimalRateAsPercent(highPrecisionDrag, 'exact'),
      '24.59960188253947370652692424%',
    );
    assert.equal(formatDecimalRateAsPercent(highPrecisionDrag, 'compact'), '24.59%');
  });

  void it('formats 6-decimal fractional shares lexically', () => {
    assert.equal(formatDecimalShares('100.000000'), '100.000000');
    assert.equal(formatDecimalShares('1250.5'), '1,250.500000');
  });

  void it('compares arbitrary-precision DecimalString magnitudes lexically without float math', () => {
    assert.equal(compareLexicalDecimals('0.000310', '0.003000'), -1);
    assert.equal(compareLexicalDecimals('0.003', '0.003000'), 0);
    assert.equal(compareLexicalDecimals('0.007379', '0.003000'), 1);
    assert.equal(compareLexicalDecimals('-10.50', '-2.00'), -1);
    assert.equal(compareLexicalDecimals('-0.00', '0.0000'), 0);
  });
});
