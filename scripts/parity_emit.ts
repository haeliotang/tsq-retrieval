/**
 * Parity bridge: invoke the REAL TS TSQ encoder so the Python port can be
 * checked byte-for-byte against the source of truth.
 *
 * The reference `TernarySemanticEncoder` lives in a private codebase; point
 * TSQ_TS_ENCODER at its file path to run the live parity layer. Without it,
 * the committed golden vectors (tests/fixtures/golden_ternary.json) are the
 * source of truth.
 *
 * Reads JSON {"vectors": number[][]} from stdin, emits
 * {"results": [{latent:number[], scale:number, sparsity:number}, ...]} to stdout.
 *
 * Run:  TSQ_TS_ENCODER=/path/to/ternary-semantic.ts bun run scripts/parity_emit.ts
 *       (or: npx tsx scripts/parity_emit.ts)
 */
const encoderPath = process.env.TSQ_TS_ENCODER;
if (!encoderPath) {
  process.stderr.write("TSQ_TS_ENCODER not set; reference encoder unavailable\n");
  process.exit(2);
}
const { TernarySemanticEncoder } = await import(encoderPath);

async function readStdin(): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks).toString("utf8");
}

const encoder = new TernarySemanticEncoder();
const input = JSON.parse(await readStdin()) as { vectors: number[][] };
const results = input.vectors.map((v) => {
  const r = encoder.encode(Float32Array.from(v));
  return { latent: Array.from(r.latent), scale: r.scale, sparsity: r.sparsity };
});
process.stdout.write(JSON.stringify({ results }));
