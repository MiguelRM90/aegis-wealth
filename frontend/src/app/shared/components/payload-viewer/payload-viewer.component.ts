import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

import { JsonObject, JsonValue, isDecimalString } from '../../../core';

export interface FlattenedPayloadRow {
  readonly path: string;
  readonly rawValue: string;
  readonly valueKind: 'decimal-string' | 'string' | 'number' | 'boolean' | 'null';
}

export function flattenJsonPayload(
  source: JsonObject,
  prefix = '',
): readonly FlattenedPayloadRow[] {
  const rows: FlattenedPayloadRow[] = [];

  const visit = (value: JsonValue, currentPath: string): void => {
    if (value === null) {
      rows.push({ path: currentPath, rawValue: 'null', valueKind: 'null' });
      return;
    }

    if (typeof value === 'string') {
      rows.push({
        path: currentPath,
        rawValue: value,
        valueKind: isDecimalString(value) ? 'decimal-string' : 'string',
      });
      return;
    }

    if (typeof value === 'number') {
      rows.push({ path: currentPath, rawValue: String(value), valueKind: 'number' });
      return;
    }

    if (typeof value === 'boolean') {
      rows.push({ path: currentPath, rawValue: String(value), valueKind: 'boolean' });
      return;
    }

    if (Array.isArray(value)) {
      if (value.length === 0) {
        rows.push({ path: currentPath, rawValue: '[]', valueKind: 'string' });
        return;
      }
      value.forEach((entry, idx) => {
        visit(entry, `${currentPath}[${idx}]`);
      });
      return;
    }

    const entries = Object.entries(value);
    if (entries.length === 0 && currentPath) {
      rows.push({ path: currentPath, rawValue: '{}', valueKind: 'string' });
      return;
    }

    for (const [key, nested] of entries) {
      const nextPath = currentPath ? `${currentPath}.${key}` : key;
      visit(nested, nextPath);
    }
  };

  visit(source, prefix);
  return rows;
}

@Component({
  selector: 'app-payload-viewer',
  templateUrl: './payload-viewer.component.html',
  styleUrl: './payload-viewer.component.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class PayloadViewerComponent {
  readonly payload = input.required<JsonObject>();
  readonly emptyLabel = input<string>('No parameters recorded.');

  readonly rows = computed<readonly FlattenedPayloadRow[]>(() =>
    flattenJsonPayload(this.payload()),
  );
}
