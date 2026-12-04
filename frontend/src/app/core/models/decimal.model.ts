/**
 * ADR-0010: Exact Base-10 Decimal string boundary representation.
 * Financial amounts, share quantities, rates, and USD token costs travel as JSON strings
 * and are formatted strictly via lexical string manipulation — never converted to `number`
 * for arithmetic.
 */
export type DecimalString = string;

const DECIMAL_PATTERN = /^(-?)(\d+)(?:\.(\d+))?$/;

export interface ParsedLexicalDecimal {
  readonly negative: boolean;
  readonly integerPart: string;
  readonly fractionPart: string;
}

export function isDecimalString(value: unknown): value is DecimalString {
  return typeof value === 'string' && DECIMAL_PATTERN.test(value.trim());
}

export function parseLexicalDecimal(raw: DecimalString): ParsedLexicalDecimal | null {
  const match = DECIMAL_PATTERN.exec(raw.trim());
  if (!match) {
    return null;
  }

  const negative = match[1] === '-';
  const normalizedInt = match[2].replace(/^0+(?=\d)/, '') || '0';
  const fractionPart = match[3] ?? '';
  const isZero = normalizedInt === '0' && /^0*$/.test(fractionPart);

  return {
    negative: isZero ? false : negative,
    integerPart: normalizedInt,
    fractionPart,
  };
}

/**
 * Compares two base-10 `DecimalString` values purely lexically (`-1`, `0`, `1`)
 * without converting either operand to IEEE 754 `number`.
 */
export function compareLexicalDecimals(left: DecimalString, right: DecimalString): -1 | 0 | 1 {
  const a = parseLexicalDecimal(left);
  const b = parseLexicalDecimal(right);
  if (!a || !b) {
    return left === right ? 0 : left < right ? -1 : 1;
  }

  if (a.negative !== b.negative) {
    return a.negative ? -1 : 1;
  }

  const compareMagnitude = (): -1 | 0 | 1 => {
    if (a.integerPart.length !== b.integerPart.length) {
      return a.integerPart.length < b.integerPart.length ? -1 : 1;
    }
    if (a.integerPart !== b.integerPart) {
      return a.integerPart < b.integerPart ? -1 : 1;
    }
    const maxFracLen = Math.max(a.fractionPart.length, b.fractionPart.length);
    const fracA = a.fractionPart.padEnd(maxFracLen, '0');
    const fracB = b.fractionPart.padEnd(maxFracLen, '0');
    if (fracA === fracB) {
      return 0;
    }
    return fracA < fracB ? -1 : 1;
  };

  const mag = compareMagnitude();
  if (mag === 0) {
    return 0;
  }
  return a.negative ? (mag === 1 ? -1 : 1) : mag;
}

export function groupThousandsLexically(digits: string, separator = ','): string {
  return digits.replace(/\B(?=(\d{3})+(?!\d))/g, separator);
}

/**
 * Formats an exact DecimalString monetary amount without float conversion.
 * Preserves all existing fractional digits (padding to at least 2 decimal places).
 */
export function formatDecimalMoney(amount: DecimalString, currency = 'EUR'): string {
  const parsed = parseLexicalDecimal(amount);
  if (!parsed) {
    return `${amount} ${currency}`.trim();
  }

  const sign = parsed.negative ? '-' : '';
  const groupedInt = groupThousandsLexically(parsed.integerPart);
  const paddedFraction = parsed.fractionPart.padEnd(2, '0');

  return `${sign}${groupedInt}.${paddedFraction} ${currency}`;
}

/**
 * Formats a 6-decimal micro-USD cost string (e.g. "0.000172" -> "$0.000172").
 */
export function formatDecimalUsdMicro(amount: DecimalString): string {
  const parsed = parseLexicalDecimal(amount);
  if (!parsed) {
    return `$${amount}`;
  }

  const sign = parsed.negative ? '-$' : '$';
  const groupedInt = groupThousandsLexically(parsed.integerPart);
  const paddedFraction = parsed.fractionPart.padEnd(6, '0');

  return `${sign}${groupedInt}.${paddedFraction}`;
}

/**
 * Shifts the decimal point 2 positions to the right lexically to render a rate as a percentage
 * (e.g. "0.0007" -> "0.07%", "0.07" -> "7.00%") with zero IEEE 754 float math.
 */
export function formatDecimalRateAsPercent(
  rate: DecimalString,
  precisionMode: 'compact' | 'exact' = 'compact',
): string {
  const parsed = parseLexicalDecimal(rate);
  if (!parsed) {
    return `${rate}%`;
  }

  const sign = parsed.negative ? '-' : '';
  const paddedFraction = parsed.fractionPart.padEnd(4, '0');
  const rawPercentInt = `${parsed.integerPart}${paddedFraction.slice(0, 2)}`;
  const normalizedPercentInt = rawPercentInt.replace(/^0+(?=\d)/, '') || '0';
  const groupedPercentInt = groupThousandsLexically(normalizedPercentInt);
  const rawRemainder = paddedFraction.slice(2);

  if (precisionMode === 'exact') {
    const trimmedExact = rawRemainder.replace(/0+$/, '');
    const exactFraction = trimmedExact.length >= 2 ? trimmedExact : rawRemainder.slice(0, 2);
    return `${sign}${groupedPercentInt}.${exactFraction}%`;
  }

  const compactFraction = rawRemainder.slice(0, 2).padEnd(2, '0');
  return `${sign}${groupedPercentInt}.${compactFraction}%`;
}

/**
 * Formats fractional share quantities preserving exact 6-decimal scale (ADR-0010).
 */
export function formatDecimalShares(quantity: DecimalString): string {
  const parsed = parseLexicalDecimal(quantity);
  if (!parsed) {
    return quantity;
  }

  const sign = parsed.negative ? '-' : '';
  const groupedInt = groupThousandsLexically(parsed.integerPart);
  const paddedFraction = parsed.fractionPart.padEnd(6, '0');

  return `${sign}${groupedInt}.${paddedFraction}`;
}
