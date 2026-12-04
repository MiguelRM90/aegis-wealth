import * as assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { parseStructuredMarkdown } from './structured-markdown.component';
import { flattenJsonPayload } from '../payload-viewer/payload-viewer.component';

void describe('StructuredMarkdown AST Parser & Payload Flattener', () => {
  void it('parses paragraphs, bullet lists, and nested inline code inside bold spans', () => {
    const sample = [
      'Según el KID del **Vanguard FTSE All-World (`IE00BK5BQT80`)**:',
      '',
      '- **TER**: `0,22%` anual.',
      '- *Test de Idoneidad* requerido.',
    ].join('\n');

    const blocks = parseStructuredMarkdown(sample);
    assert.equal(blocks.length, 2);
    assert.equal(blocks[0]?.kind, 'paragraph');
    assert.equal(blocks[1]?.kind, 'bullet-list');

    if (blocks[0]?.kind === 'paragraph') {
      const boldRun = blocks[0].runs.find((r) => r.kind === 'bold');
      assert.ok(boldRun && boldRun.kind === 'bold');
      assert.equal(
        boldRun.children.some((leaf) => leaf.kind === 'code' && leaf.text === 'IE00BK5BQT80'),
        true,
      );
    }
  });

  void it('keeps raw HTML/script payloads as inert text tokens (zero XSS surface)', () => {
    const malicious = '<script>alert("xss")</script> **safe**';
    const blocks = parseStructuredMarkdown(malicious);
    assert.equal(blocks.length, 1);
    if (blocks[0]?.kind === 'paragraph') {
      assert.deepEqual(blocks[0].runs[0], {
        kind: 'text',
        text: '<script>alert("xss")</script> ',
      });
    }
  });

  void it('flattens nested ToolRegistry JSON payloads tagging DecimalString values', () => {
    const rows = flattenJsonPayload({
      years: 20,
      net_wealth_difference: {
        amount: '9016.10',
        currency: 'EUR',
      },
      lots: [{ shares_quantity: '100.000000' }],
    });

    assert.deepEqual(rows, [
      { path: 'years', rawValue: '20', valueKind: 'number' },
      {
        path: 'net_wealth_difference.amount',
        rawValue: '9016.10',
        valueKind: 'decimal-string',
      },
      {
        path: 'net_wealth_difference.currency',
        rawValue: 'EUR',
        valueKind: 'string',
      },
      {
        path: 'lots[0].shares_quantity',
        rawValue: '100.000000',
        valueKind: 'decimal-string',
      },
    ]);
  });
});
