// Run with Node, Playwright and Chrome installed. No server or internet needed.
const { chromium } = require('playwright')
const { pathToFileURL } = require('node:url')
const fs = require('node:fs')
const assert = require('node:assert/strict')
;(async () => {
  const browser = await chromium.launch({channel:'chrome',headless:true})
  try {
    fs.mkdirSync('outputs/paper',{recursive:true})
    const page = await browser.newPage({viewport:{width:1200,height:1000},offline:true})
    await page.goto(pathToFileURL('docs/report.html').href)
    await page.evaluate(()=>document.fonts.ready)
    await page.screenshot({path:'outputs/paper/desktop.png'})
    await page.setViewportSize({width:390,height:844})
    await page.screenshot({path:'outputs/paper/mobile.png'})
    await page.getByLabel('章节').selectOption('s15')
    for (const [step,expected] of [[5,'64.4%'],[10,'82.9%'],[179,'89.8%'],[180,'100.0%']]) {
      await page.locator('#finishStep').fill(String(step))
      assert.equal(await page.locator('#finishCounts span').nth(2).textContent(),'Hard '+expected)
    }
    await page.getByLabel('章节').selectOption('s06')
    await page.locator('#conf').fill('9990')
    assert.equal(await page.locator('#step').textContent(),'100.0%')
    for (const [v,n] of [[1,39],[3,44],[9,55],[12,81]]) {
      await page.locator('#clockStep').fill(String(v))
      assert.equal(await page.locator('#nfixed').textContent(),n+' / 81 格')
    }
    await page.getByText('字 ＋',{exact:true}).click()
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
    await page.reload()
    await page.setViewportSize({width:1100,height:1000})
    await page.emulateMedia({media:'print'})
    assert.equal(await page.locator('#s14 svg rect title').count(),36)
    await page.locator('#s14').screenshot({path:'outputs/paper/probability-page.png'})
    await page.locator('#s14 svg').screenshot({path:'docs/probability.png'})
    await page.locator('#s15').screenshot({path:'outputs/paper/completion.png'})
    await page.locator('#s15 svg').screenshot({path:'docs/completion.png'})
    const gaps = await page.locator('section').evaluateAll(nodes=>nodes.map(n=>{
      const foot=n.querySelector('footer')
      return Math.floor(foot.getBoundingClientRect().top-foot.previousElementSibling.getBoundingClientRect().bottom)
    }))
    console.log('Print clearance (px)',gaps)
    await page.pdf({path:'outputs/paper/sudoku-flm.pdf',printBackground:true,preferCSSPageSize:true,tagged:true,outline:true})
    assert(gaps.every(g=>g>=8))
    fs.copyFileSync('outputs/paper/sudoku-flm.pdf','docs/sudoku-flm.pdf')
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
