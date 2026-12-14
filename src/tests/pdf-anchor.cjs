const fs = require("node:fs");
const path = require("node:path");
const pdf = require("../web/assets/vendor/pdf.min.js");
pdf.GlobalWorkerOptions.workerSrc = require.resolve("../web/assets/vendor/pdf.worker.min.js");
global.document = { createElement: () => ({ style: {} }) };

async function run() {
  const data = new Uint8Array(fs.readFileSync(path.join(__dirname, "fixtures/review.pdf")));
  const doc = await pdf.getDocument({ data, useSystemFonts: true }).promise;
  try {
    const page = await doc.getPage(1);
    const textContent = await page.getTextContent();
    const viewport = page.getViewport({ scale: 1 });
    const lines = textContent.items.map(item => item.str).filter(Boolean);
    const src = fs.readFileSync(path.join(__dirname, "../web/assets/js/app.js"), "utf8");
    const begin = src.indexOf("  function multiplyPdfTransform(");
    const end = src.indexOf('  const prevBtn = document.getElementById("pdfPrevPageBtn");', begin);
    if (begin < 0 || end <= begin) throw Error("PDF matcher boundary moved");
    const match = Function(src.slice(begin, end) + ";return applyYellowHighlightOnTextLayer;")();
    const results = {};
    for (const [name, quote] of Object.entries({
      exact: lines[0], wrong_number: lines[0].replace("92", "99"),
      wrong_split: lines[0].replace("training", "test"), duplicate: lines[1],
      different_page: "A different page about information extraction.",
    })) {
      const el = { querySelectorAll: () => [], getBoundingClientRect: () => ({ width: 0, height: 0 }) };
      const ribbons = [];
      const result = match(el, quote, { textContent, viewport, scale: 1,
        highlightLayer: { appendChild: node => ribbons.push(node.style) } });
      results[name] = { count: result.matchedCount, ribbons: ribbons.length };
    }
    console.log(JSON.stringify(results));
  } finally {
    await doc.destroy();
  }
}
run().catch(err => { console.error(err); process.exitCode = 1; });
