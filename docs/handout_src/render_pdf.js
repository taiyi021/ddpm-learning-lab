#!/usr/bin/env node
/*
 * 用 Paged.js + 无头 Edge/Chrome 把 .build/handout.html 渲染成
 * docs/DDPM_实验与消融讲义.pdf。
 *
 * 用法：node docs/handout_src/render_pdf.js
 * 依赖：Node.js 18+、puppeteer-core（设置 PUPPETEER_CORE_PATH 或放在
 *       <repo>/../.buildtools/node_modules/puppeteer-core）、Microsoft Edge 或 Chrome。
 */
const http = require('http');
const fs = require('fs');
const path = require('path');

const SRC_DIR = __dirname;
const REPO_ROOT = path.resolve(SRC_DIR, '..', '..');
const BUILD = path.join(SRC_DIR, '.build');
const OUT_PDF = path.join(REPO_ROOT, 'docs', 'DDPM_实验与消融讲义.pdf');

function loadPuppeteer() {
  const candidates = [
    process.env.PUPPETEER_CORE_PATH,
    'puppeteer-core',
    path.join(REPO_ROOT, 'node_modules', 'puppeteer-core'),
    path.join(REPO_ROOT, '..', '.buildtools', 'node_modules', 'puppeteer-core'),
  ].filter(Boolean);
  let lastErr;
  for (const c of candidates) {
    try {
      return require(c);
    } catch (e) {
      lastErr = e;
    }
  }
  throw new Error('puppeteer-core not found. Set PUPPETEER_CORE_PATH. ' + (lastErr ? lastErr.message : ''));
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
};

function findBrowser() {
  const cands = [
    process.env.EDGE_PATH,
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ].filter(Boolean);
  for (const p of cands) if (fs.existsSync(p)) return p;
  throw new Error('No Edge/Chrome executable found. Set EDGE_PATH.');
}

const server = http.createServer((req, res) => {
  try {
    const urlPath = decodeURIComponent(req.url.split('?')[0]);
    const filePath = path.normalize(path.join(REPO_ROOT, urlPath));
    if (!filePath.startsWith(REPO_ROOT)) {
      res.writeHead(403);
      res.end('forbidden');
      return;
    }
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end('not found: ' + urlPath);
      return;
    }
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream',
    });
    fs.createReadStream(filePath).pipe(res);
  } catch (e) {
    res.writeHead(500);
    res.end(String(e));
  }
});

async function main() {
  if (!fs.existsSync(path.join(BUILD, 'handout.html'))) {
    throw new Error('缺少 .build/handout.html，请先运行 python docs/handout_src/build.py');
  }
  const puppeteer = loadPuppeteer();
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const browser = await puppeteer.launch({
    executablePath: findBrowser(),
    headless: 'new',
    args: ['--no-sandbox', '--disable-gpu', '--font-render-hinting=none'],
  });
  try {
    const page = await browser.newPage();
    const problems = [];
    page.on('pageerror', (e) => problems.push('PAGE ERROR: ' + e.message));
    page.on('requestfailed', (req) => problems.push('REQUEST FAILED: ' + req.url()));
    page.on('console', (msg) => {
      if (msg.type() === 'error') problems.push('CONSOLE ERROR: ' + msg.text());
    });
    await page.setViewport({ width: 1000, height: 1400 });
    const url = `http://127.0.0.1:${port}/docs/handout_src/.build/handout.html`;
    await page.goto(url, { waitUntil: 'networkidle0', timeout: 180000 });
    await page.evaluate(() => document.fonts.ready);
    await page.waitForFunction(() => document.querySelectorAll('.pagedjs_page').length > 0, { timeout: 120000 });

    // 等 Paged.js 完成分页（页数连续 3 次不变）
    let prev = -1;
    let stable = 0;
    for (let i = 0; i < 60; i++) {
      const n = await page.evaluate(() => document.querySelectorAll('.pagedjs_page').length);
      if (n === prev) stable++;
      else {
        stable = 0;
        prev = n;
      }
      if (stable >= 3) break;
      await new Promise((r) => setTimeout(r, 350));
    }

    const info = await page.evaluate(() => {
      const pages = [...document.querySelectorAll('.pagedjs_page')];
      const empty = pages.filter((p) => (p.innerText || '').trim().length < 5).length;
      const overflow = [];
      pages.forEach((p, i) => {
        const pr = p.getBoundingClientRect();
        p.querySelectorAll('.eq-block, .callout, table, figure, img, h1, h2, h3, pre, .code-label').forEach((el) => {
          const r = el.getBoundingClientRect();
          if (r.width > 0 && (r.right > pr.right + 2 || r.left < pr.left - 2)) overflow.push(i + 1);
        });
      });
      const splitSel = '.code-card, div.sourceCode, pre, figure, table, .eq-block, .callout, .lead';
      const split = {};
      document.querySelectorAll(splitSel).forEach((el) => {
        if (el.hasAttribute('data-split-from') || el.hasAttribute('data-split-to')) {
          const key = el.className || el.tagName;
          split[key] = (split[key] || 0) + 1;
        }
      });
      return {
        pages: pages.length,
        empty,
        overflow: [...new Set(overflow)].slice(0, 20),
        split,
        htmlClass: document.documentElement.className,
      };
    });
    console.log('Paged.js layout:', JSON.stringify(info));
    if (problems.length) console.log('problems:', JSON.stringify(problems.slice(0, 10), null, 2));

    await page.pdf({
      path: OUT_PDF,
      format: 'A4',
      printBackground: true,
      preferCSSPageSize: true,
      outline: true,
      tagged: true,
    });
    console.log('wrote', OUT_PDF, fs.statSync(OUT_PDF).size, 'bytes');
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  server.close();
  process.exit(1);
});
