import test from 'node:test';
import assert from 'node:assert/strict';
import { renderMarkdown } from '../src/lib/markdown.ts';

test('renders bold, italic and code inline', () => {
  assert.equal(renderMarkdown('**1. Hips** lead *a little* at `2.53 s`'),
    '<p><strong>1. Hips</strong> lead <em>a little</em> at <code>2.53 s</code></p>');
});

test('escapes HTML from agent text', () => {
  assert.equal(renderMarkdown('<img src=x onerror=alert(1)> **ok**'),
    '<p>&lt;img src=x onerror=alert(1)&gt; <strong>ok</strong></p>');
});

test('splits paragraphs and lists', () => {
  assert.equal(renderMarkdown('Two things:\n\n- one\n- two\n\n1. first\n2. second'),
    '<p>Two things:</p>\n<ul>\n<li>one</li>\n<li>two</li>\n</ul>\n<ol>\n<li>first</li>\n<li>second</li>\n</ol>');
});

test('keeps single line breaks inside a paragraph', () => {
  assert.equal(renderMarkdown('a\nb'), '<p>a<br>\nb</p>');
});

test('uses semantic headings, preserves list nesting and ordered starts', () => {
  const html = renderMarkdown('## Clip summary\n\n3. Compare\n   - Left\n   - Right\n\n> Check the angle.');
  assert.match(html, /<h2>Clip summary<\/h2>/);
  assert.match(html, /<ol start="3">\s*<li>Compare\s*<ul>\s*<li>Left<\/li>/);
  assert.match(html, /<blockquote>\s*<p>Check the angle\.<\/p>/);
});

test('renders pipe tables and preserves the alignment of numeric columns', () => {
  const html = renderMarkdown('| Joint | Angle |\n| --- | ---: |\n| Elbow | 98° |');
  assert.match(html, /<div class="md-table"><table>/);
  assert.match(html, /<th style="text-align:right">Angle<\/th>/);
  assert.match(html, /<td style="text-align:right">98°<\/td>/);
});

test('keeps literal bullet lists and escapes fenced code without rewriting markers', () => {
  const html = renderMarkdown('• First\n• Second\n\n```text\n• **literal** <tag>\n```');
  assert.match(html, /<ul>\s*<li>First<\/li>\s*<li>Second<\/li>/);
  assert.match(html, /<pre><code class="language-text">• \*\*literal\*\* &lt;tag&gt;\n<\/code><\/pre>/);
});

test('opens web links externally and displays image descriptions as text', () => {
  const html = renderMarkdown('[Reference](https://example.com) ![&lt;tag&gt;](https://example.com/fig.png) [Local](file:///tmp/demo)');
  assert.match(html, /<a href="https:\/\/example.com" target="_blank" rel="noopener noreferrer">Reference<\/a>/);
  assert.match(html, /&lt;tag&gt;/);
  assert.doesNotMatch(html, /<img|<tag>|href="file:/);
});
