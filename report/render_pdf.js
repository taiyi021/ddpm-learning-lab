#!/usr/bin/env node
/* Render report/.build/report.html with Paged.js in headless Edge/Chrome -> report/ddpm_learning_report.pdf */
const http = require('http');
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const REPORT = __dirname;
const BUILD = path.join(REPORT, '.build');
let puppeteer;
try {
  puppeteer = require('puppeteer-core');
} catch (e) {
  puppeteer = require(path.join(ROOT, '..', '.buildtools', 'node_modules', 'puppeteer-core'));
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
  '.pdf': 'application/pdf',
  '.md': 'text/markdown; charset=utf-8',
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
  ].filter(Boolean);
  for (const p of cands) if (fs.existsSync(p)) return p;
  throw new Error('No Edge/Chrome executable found. Set EDGE_PATH.');
}

const server = http.createServer((req, res) => {
  try {
    const urlPath = decodeURIComponent(req.url.split('?')[0]);
    const filePath = path.normalize(path.join(ROOT, urlPath));
    if (!filePath.startsWith(ROOT)) { res.writeHead(403); res.end('forbidden'); return; }
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) { res.writeHead(404); res.end('not found'); return; }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  } catch (e) {
    res.writeHead(500); res.end(String(e));
  }
});

async function main() {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const browser = await puppeteer.launch({
    executablePath: findBrowser(),
    headless: 'new',
    args: ['--no-sandbox', '--disable-gpu', '--font-render-hinting=none'],
  });
  try {
    const page = await browser.newPage();
    page.on('pageerror', e => console.error('PAGE ERROR:', e.message));
    page.on('requestfailed', req => console.error('REQUEST FAILED:', req.url(), req.failure() && req.failure().errorText));
    await page.setViewport({ width: 1000, height: 1400 });
    const url = `http://127.0.0.1:${port}/report/.build/report.html`;
    await page.goto(url, { waitUntil: 'networkidle0', timeout: 180000 });
    await page.evaluate(() => document.fonts.ready);
    await page.waitForFunction(() => document.querySelectorAll('.pagedjs_page').length > 0, { timeout: 120000 });
    let prev = -1, stable = 0;
    for (let i = 0; i < 50; i++) {
      const n = await page.evaluate(() => document.querySelectorAll('.pagedjs_page').length);
      if (n === prev) stable++; else { stable = 0; prev = n; }
      if (stable >= 3) break;
      await new Promise(r => setTimeout(r, 350));
    }
    const info = await page.evaluate(() => {
      const pages = [...document.querySelectorAll('.pagedjs_page')];
      const empty = pages.filter(p => (p.innerText || '').trim().length < 5).length;
      const overflow = [];
      pages.forEach((p, i) => {
        const pr = p.getBoundingClientRect();
        p.querySelectorAll('.box, .keypoints, .expcard, .callout, table, pre, figure, img, h1, h2, h3, math, p').forEach(el => {
          const r = el.getBoundingClientRect();
          if (r.width > 0 && (r.right > pr.right + 2 || r.left < pr.left - 2)) overflow.push(i + 1);
        });
      });
      return { pages: pages.length, empty, overflow: [...new Set(overflow)].slice(0, 20) };
    });
    console.log('Paged.js layout:', JSON.stringify(info));
    const out = path.join(REPORT, 'ddpm_learning_report.pdf');
    await page.pdf({
      path: out, format: 'A4', printBackground: true,
      preferCSSPageSize: true, outline: true, tagged: true,
    });
    console.log('wrote', out);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch(err => { console.error(err); server.close(); process.exit(1); });
