const fs = require('node:fs');
const asciidoctor = require('@asciidoctor/core');

async function main() {
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const logger = new asciidoctor.MemoryLogger();
asciidoctor.LoggerManager.setLogger(logger);
const doc = await asciidoctor.load(input.text, { safe: 'secure', sourcemap: true });
await doc.convert();
const tables = await Promise.all(doc.findBy({ context: 'table' }).map(async (table) => {
  const headings = [];
  for (let parent = table.getParent(); parent; parent = parent.getParent()) {
    if (parent.getContext() === 'section') headings.unshift(parent.getTitle());
  }
  return { line: table.getLineNumber(), title: table.getTitle() || '', headings, html: await table.convert() };
}));
const errors = logger.getMessages().filter((item) =>
  ['ERROR', 'FATAL'].includes(item.severity) ||
  (item.severity === 'WARN' && /table|cell|column|unterminated/i.test(item.text)));
if (errors.length) throw new Error(errors.map((item) => item.text).join('; '));
process.stdout.write(JSON.stringify({ tables }));
}
main().catch((error) => { process.stderr.write(String(error)); process.exitCode = 1; });
