import { Pipe, PipeTransform } from '@angular/core';

import {
  DecimalString,
  formatDecimalMoney,
  formatDecimalRateAsPercent,
  formatDecimalShares,
  formatDecimalUsdMicro,
} from '../../core';

export type DecimalDisplayFormat =
  | 'money'
  | 'usdMicro'
  | 'percent'
  | 'percentExact'
  | 'shares';

@Pipe({
  name: 'decimalDisplay',
  pure: true,
})
export class DecimalDisplayPipe implements PipeTransform {
  transform(
    value: DecimalString | null | undefined,
    format: DecimalDisplayFormat = 'money',
    currency = 'EUR',
  ): string {
    if (value === null || value === undefined || value.trim() === '') {
      return '—';
    }

    switch (format) {
      case 'money':
        return formatDecimalMoney(value, currency);
      case 'usdMicro':
        return formatDecimalUsdMicro(value);
      case 'percent':
        return formatDecimalRateAsPercent(value, 'compact');
      case 'percentExact':
        return formatDecimalRateAsPercent(value, 'exact');
      case 'shares':
        return formatDecimalShares(value);
    }
  }
}
