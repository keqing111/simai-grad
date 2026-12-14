/* Convert the repository's SVG plots to print-resolution PNGs for Word. */
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const root = path.resolve(__dirname,'..');
const folder = path.join(root,'build','browser');
const {chromium} = require(require.resolve('playwright-core',{paths:[folder]}));
(async()=>{
    const options = {};
    let binary = process.env.CHROME;
    if (!binary) {
        const chrome = require(require.resolve('@sparticuz/chromium',{paths:[folder]}));
        binary = await chrome.executablePath();
        options.args = chrome.args;
    }
    const config = path.join(folder,'paper-fontconfig.xml');
    fs.writeFileSync(config,'<fontconfig><dir>'+root+'/build/font</dir><dir>/usr/share/fonts</dir><cachedir>'+folder+'/cache</cachedir></fontconfig>');
    const browser = await chromium.launch({...options,executablePath:binary,headless:true,env:{...process.env,FONTCONFIG_FILE:config}});
    try {
        const page = await browser.newPage({viewport:{width:1600,height:1200},deviceScaleFactor:2,offline:true});
        for (const src of process.argv.slice(2)) {
            await page.goto(pathToFileURL(path.resolve(src)).href);
            await page.evaluate(()=>document.fonts.ready);
            await page.locator('svg').first().screenshot({path:path.join(root,'build','formats',path.basename(src)+'.png')});
        }
    } finally {
        await browser.close();
    }
})().catch(e=>{console.error(e);process.exit(1);});
